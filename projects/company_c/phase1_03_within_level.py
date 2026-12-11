import pandas as pd
import numpy as np

TARGET = "target"
TAGS = ["tag_a", "tag_b"]
BIN_WIDTH = 5
LEVELS = [65, 70, 75, 80]
PERIODS = {
    "Train": ("2021-01-01", "2024-12-01"),
    "Good": ("2026-07-01", "2026-09-01"),
    "Bad": ("2026-09-01", "2026-11-01"),
}
df = df.copy()
df.index = pd.to_datetime(df.index)
df = df.sort_index()
if not df.index.is_unique:
    raise ValueError("Timestamp index must be unique")
df = df[[TARGET] + TAGS].replace([np.inf, -np.inf], np.nan)
df["mode_bin"] = np.floor(df[TARGET] / BIN_WIDTH + .5) * BIN_WIDTH
rows = []
for period, (start, end) in PERIODS.items():
    sub = df.loc[(df.index >= pd.Timestamp(start, tz=df.index.tz)) &
                 (df.index < pd.Timestamp(end, tz=df.index.tz))]
    for level in LEVELS:
        g = sub[sub["mode_bin"] == level]
        for tag in TAGS:
            valid = g[[tag, TARGET]].dropna()
            if valid.empty:
                continue
            x = valid[tag]
            q = x.quantile([.05, .25, .5, .75, .95])
            rows.append(dict(period=period, mode_bin=level, tag=tag,
                count=len(x), days=valid.index.normalize().nunique(),
                mean=x.mean(), std=x.std(), p05=q.loc[.05],
                p25=q.loc[.25], median=q.loc[.5], p75=q.loc[.75],
                p95=q.loc[.95], IQR=q.loc[.75]-q.loc[.25],
                **{TARGET: valid[TARGET].mean()}))
columns = ["period", "mode_bin", "tag", "count", "days", "mean", "std",
           "p05", "p25", "median", "p75", "p95", "IQR", TARGET]
result = pd.DataFrame(rows, columns=columns)
# Synthetic unique timestamps, not observation times.
result.index = pd.date_range("2000-01-01", periods=len(result), freq="min")
result.index.name = "time"
df = result
