"""Analyze prediction degradation on a labeled time series. No training or network."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PERIODS = ["reference", "recent"]
MISSING = "<missing>"


def numeric(s):
    return pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)


def timestamps(s, timezone):
    t = pd.to_datetime(s, format="mixed", errors="raise")
    if t.isna().any():
        raise ValueError("Missing times. Fill from the source or remove invalid rows explicitly.")
    try:
        tz = t.dt.tz
    except AttributeError as exc:
        raise ValueError("Use uniform naive timestamps or consistent offsets; normalize mixed offsets upstream.") from exc
    return t.dt.tz_localize(timezone) if tz is None else t.dt.tz_convert(timezone)


def metrics(z):
    return {
        "n": len(z), "mae": z.abs_error.mean(), "bias_pred_minus_actual": z.error.mean(),
        "p90_abs_error": z.abs_error.quantile(.90),
        "actual_median": z.actual.median(), "prediction_median": z.prediction.median(),
    }


def compare_mix(z):
    """Exact symmetric decomposition within shared strata, with separate non-overlap terms."""
    t = z.groupby(["stratum", "period"], sort=True).abs_error.agg(n="size", mae="mean").unstack()
    t.columns = [f"{metric}_{period}" for metric, period in t.columns]
    for p in PERIODS:
        t[f"n_{p}"] = t[f"n_{p}"].fillna(0).astype(int)
        t[f"share_{p}"] = t[f"n_{p}"] / t[f"n_{p}"].sum()
    w0, w1 = t.share_reference, t.share_recent
    m0, m1 = t.mae_reference, t.mae_recent
    shared = (w0 > 0) & (w1 > 0)
    t["support"] = np.select([shared, w1 > 0], ["shared", "recent_only"], default="reference_only")
    t["mix_effect"] = ((w1 - w0) * (m1 + m0) / 2).where(shared, 0)
    t["within_effect"] = ((w1 + w0) * (m1 - m0) / 2).where(shared, 0)
    t["nonoverlap_effect"] = (w1 * m1.fillna(0) - w0 * m0.fillna(0)).where(~shared, 0)
    cols = ["mix_effect", "within_effect", "nonoverlap_effect"]
    t["total_effect"] = t[cols].sum(axis=1)
    observed = z.groupby("period").abs_error.mean()
    np.testing.assert_allclose(t.total_effect.sum(), observed.recent - observed.reference, atol=1e-9)
    return t.sort_values("total_effect", ascending=False).reset_index()


def drift_table(df, features, min_n):
    """Compare model inputs within the same regime; flag small/constant reference strata."""
    rows = []
    for name, g in df.groupby("stratum", sort=True):
        if set(g.period) != set(PERIODS):
            continue
        for col in features:
            x, y = [numeric(g.loc[g.period == p, col]) for p in PERIODS]
            n0, n1 = x.count(), y.count()
            q0, q1 = x.quantile([.10, .25, .50, .75, .90]), y.quantile([.10, .50, .90])
            iqr = q0.loc[.75] - q0.loc[.25]
            outside = (
                ((y.dropna() < q0.loc[.10]) | (y.dropna() > q0.loc[.90])).mean()
                if n0 and n1 else np.nan
            )
            rows.append(dict(
                stratum=name, feature=col, n_reference=n0, n_recent=n1,
                low_support=min(n0, n1) < min_n,
                missing_ref=x.isna().mean(), missing_recent=y.isna().mean(),
                median_ref=q0.loc[.50], median_recent=q1.loc[.50], iqr_ref=iqr,
                median_shift_over_ref_iqr=(q1.loc[.50] - q0.loc[.50]) / iqr if iqr > 0 else np.nan,
                p10_ref=q0.loc[.10], p90_ref=q0.loc[.90],
                p10_recent=q1.loc[.10], p90_recent=q1.loc[.90], recent_outside_ref_p10_p90=outside,
            ))
    return pd.DataFrame(rows)


def group_report(z, columns):
    rows = []
    for group, d in z.groupby(columns, sort=True):
        rows.append(dict(zip(columns, group, strict=True)) | metrics(d))
    return pd.DataFrame(rows)


def compare_models(df, model_columns):
    if not model_columns:
        return None
    pair = df[["actual", "prediction"]].notna().all(axis=1)
    rows = []
    for name, values in model_columns.items():
        valid = pair & values.notna()
        for p in PERIODS:
            for stratum in [None, *sorted(df.stratum.unique())]:
                mask = valid & (df.period == p)
                if stratum is not None:
                    mask &= df.stratum == stratum
                a = df.loc[mask, "actual"]
                if a.empty:
                    continue
                current = (df.loc[mask, "prediction"] - a).abs().mean()
                alt = (values.loc[mask] - a).abs().mean()
                rows.append(dict(model=name, period=p, stratum=stratum or "<all>",
                                 n_common=len(a), mae_main=current, mae_alternative=alt,
                                 alternative_minus_main=alt-current))
    return pd.DataFrame(rows)


def analyze(source, args):
    df = source.copy()
    columns = [args.timestamp, args.actual, args.prediction, args.mode, args.regime_value,
               *args.features, *args.compare]
    if missing := sorted({c for c in columns if c is not None and c not in df}):
        raise ValueError(f"Unknown columns: {missing}")
    if internal := sorted(set(args.features) & {"time", "period", "actual", "prediction",
                                                    "mode", "band", "stratum", "day", "error", "abs_error"}):
        raise ValueError(f"Rename these feature columns or omit them from --features: {internal}")

    df["time"] = timestamps(source[args.timestamp], args.timezone)
    df["actual"] = numeric(source[args.actual])
    df["prediction"] = numeric(source[args.prediction])
    df["mode"] = source[args.mode].astype("string").str.strip().replace("", pd.NA).fillna(MISSING) if args.mode else "<not supplied>"
    df["band"] = "<not supplied>"
    if args.regime_value:
        cut = args.cuts
        if not cut or not np.isfinite(cut).all() or sorted(set(cut)) != cut:
            raise ValueError("--cuts must be finite, strictly increasing boundaries.")
        labels = [f"<{cut[0]:g}", *(f"[{lo:g},{hi:g})" for lo, hi in zip(cut, cut[1:])), f">={cut[-1]:g}"]
        df["band"] = pd.cut(numeric(source[args.regime_value]), [-np.inf, *cut, np.inf],
                            labels=labels, right=False).astype("string").fillna(MISSING)
    if args.strata == "mode" and not args.mode or args.strata == "both" and not (args.mode and args.regime_value) or args.strata == "band" and not args.regime_value:
        raise ValueError("--strata needs the corresponding --mode and/or --regime-value.")
    strata = args.strata or ("band" if args.regime_value else "mode")
    df["stratum"] = df["mode"] + " | " + df["band"] if strata == "both" else df[strata]

    a, b, c, d = timestamps(pd.Series([*args.reference, *args.recent]), args.timezone)
    if not a < b <= c < d:
        raise ValueError("Use ordered disjoint windows [reference_start, reference_end) then [recent_start, recent_end).")
    df["period"] = np.select([df.time.ge(a) & df.time.lt(b), df.time.ge(c) & df.time.lt(d)], PERIODS, default="")
    df = df.loc[df.period != ""].sort_values("time")
    if df.time.duplicated().any():
        raise ValueError("Multiple rows per target timestamp. Filter to one equipment/model/horizon and check joins.")
    df["day"] = df.time.dt.strftime("%Y-%m-%d")
    df["error"] = df.prediction - df.actual
    df["abs_error"] = df.error.abs()
    valid = df.actual.notna() & df.prediction.notna()
    z = df.loc[valid]
    quality = []
    for p in PERIODS:
        frame, ok = df.loc[df.period == p], z.loc[z.period == p]
        if ok.empty:
            raise ValueError(f"No valid actual/prediction pairs in {p}; source rows: {len(frame)}")
        quality.append({"period": p, **metrics(ok), "target_mae": args.target_mae,
                        "mae_minus_target": ok.abs_error.mean() - args.target_mae,
                        "n_input": len(frame), "n_valid": len(ok), "coverage": len(ok)/len(frame),
                        "n_bad_actual": int(frame.actual.isna().sum()),
                        "n_bad_prediction": int(frame.prediction.isna().sum()),
                        "first_time": frame.time.min(), "last_time": frame.time.max()})
    tables = {
        "01_summary": pd.DataFrame(quality),
        "02_daily": group_report(z, ["period", "day"]),
        "03_by_mode_band": group_report(z, ["period", "mode", "band"]),
        "04_mae_decomposition": compare_mix(z),
        "05_feature_drift": drift_table(df, args.features, args.min_n),
        "06_model_comparison": compare_models(df, {c: numeric(source.loc[df.index, c]) for c in args.compare}),
        "07_coverage_by_stratum": df.assign(valid=valid).groupby(["period", "stratum"], as_index=False)
                                             .agg(n_input=("valid", "size"), n_valid=("valid", "sum")),
    }
    mix = tables["04_mae_decomposition"]
    mix["low_shared_support"] = mix.support.eq("shared") & mix[["n_reference", "n_recent"]].min(axis=1).lt(args.min_n)
    if args.pair_minutes:
        dt = pd.Timedelta(minutes=args.pair_minutes)
        rows = []
        for p, f in df.groupby("period", sort=True):
            pairs = f.time.diff().eq(dt) & valid.loc[f.index] & valid.loc[f.index].shift(fill_value=False)
            delta = f[["actual", "prediction"]].diff().loc[pairs]
            motion = delta.actual.std()
            rows.append(dict(period=p, n_pairs=len(delta),
                             delta_mae=(delta.prediction-delta.actual).abs().mean(),
                             delta_std_ratio=delta.prediction.std()/motion if motion > 0 else np.nan,
                             delta_corr=delta.prediction.corr(delta.actual) if len(delta) > 1
                             and motion > 0 and delta.prediction.std() > 0 else np.nan))
        tables["08_change_tracking"] = pd.DataFrame(rows)
    return tables


def plots(daily, target, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(2, 1, sharex=True, figsize=(10, 5), layout="constrained")
    for p in PERIODS:
        z = daily.loc[daily.period == p]
        a.plot(pd.to_datetime(z.day), z.mae, ".-", label=p)
        b.plot(pd.to_datetime(z.day), z.n, ".-", label=p)
    a.axhline(target, color="gray", linestyle="--", label="target")
    a.set_ylabel("Daily MAE")
    b.set_ylabel("Valid pairs")
    a.legend()
    fig.autofmt_xdate()
    fig.savefig(out / "daily_mae.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv", type=Path)
    p.add_argument("--timestamp", default="timestamp")
    p.add_argument("--actual", default="actual")
    p.add_argument("--prediction", default="prediction")
    p.add_argument("--mode")
    p.add_argument("--regime-value")
    p.add_argument("--cuts", nargs="+", type=float)
    p.add_argument("--strata", choices=["mode", "band", "both"])
    p.add_argument("--features", nargs="*", default=[])
    p.add_argument("--compare", nargs="*", default=[])
    p.add_argument("--reference", nargs=2, required=True, metavar=("START", "END"))
    p.add_argument("--recent", nargs=2, required=True, metavar=("START", "END"))
    p.add_argument("--timezone", default="Asia/Tokyo")
    p.add_argument("--target-mae", type=float, required=True)
    p.add_argument("--min-n", type=int, default=30)
    p.add_argument("--pair-minutes", type=float)
    p.add_argument("--out", type=Path, required=True, help="New local output directory")
    p.add_argument("--plots", action="store_true")
    args = p.parse_args()
    if not np.isfinite(args.target_mae) or args.target_mae < 0 or args.min_n < 1 or (
        args.pair_minutes is not None and (not np.isfinite(args.pair_minutes) or args.pair_minutes <= 0)
    ):
        p.error("Use a nonnegative finite target, positive min-n and positive pair-minutes.")
    try:
        tables = analyze(pd.read_csv(args.csv), args)
        args.out.mkdir(parents=True, exist_ok=False)
    except (ValueError, FileExistsError) as exc:
        p.error(str(exc))
    for stem, table in tables.items():
        if table is not None and not table.empty:
            table.to_csv(args.out / f"{stem}.csv", index=False, encoding="utf-8-sig")
    if args.plots:
        plots(tables["02_daily"], args.target_mae, args.out)
    print(tables["01_summary"][["period", "n_valid", "coverage", "mae", "mae_minus_target"]].to_string(index=False))
    cols = ["mix_effect", "within_effect", "nonoverlap_effect", "total_effect"]
    print("\nMAE difference (recent minus reference):")
    print(tables["04_mae_decomposition"][cols].sum().round(6).to_string())


if __name__ == "__main__":
    main()
