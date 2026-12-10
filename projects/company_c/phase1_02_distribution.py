import pandas as pd
import numpy as np

TARGET = "target"
TAGS = ["tag_a", "tag_b"]
# Example periods: adjust to the actual evaluation boundaries.
PERIODS = {
    "Train": ("2021-01-01", "2024-12-01"),
    "Good": ("2026-07-01", "2026-09-01"),
    "Bad": ("2026-09-01", "2026-11-01"),
}
df = df.copy()
df.index = pd.to_datetime(df.index)
df = df.sort_index()
records = []
for period, (start, end) in PERIODS.items():
    sub = df.loc[(df.index >= pd.Timestamp(start, tz=df.index.tz)) &
                 (df.index < pd.Timestamp(end, tz=df.index.tz))]
    for tag in TAGS:
        valid = sub[[tag, TARGET]].replace([np.inf, -np.inf], np.nan).dropna()
        if valid.empty:
            continue
        s = valid[tag]
        q = s.quantile([.05, .25, .50, .75, .95])
        records.append({"period": period, "tag": tag, "count": len(s),
                        "mean": s.mean(), "std": s.std(), "p05": q.loc[.05],
                        "p25": q.loc[.25], "median": q.loc[.50],
                        "p75": q.loc[.75], "p95": q.loc[.95],
                        "IQR": q.loc[.75]-q.loc[.25], TARGET: valid[TARGET].mean()})
columns = ["period", "tag", "count", "mean", "std", "p05", "p25",
           "median", "p75", "p95", "IQR", TARGET]
result = pd.DataFrame(records, columns=columns)
base = result[result["period"] == "Train"].set_index("tag")
result["base_median"] = result["tag"].map(base["median"])
result["base_IQR"] = result["tag"].map(base["IQR"])
result["median_shift"] = result["median"] - result["base_median"]
result["normalized_shift"] = result["median_shift"] / result["base_IQR"].replace(0, np.nan)
# Synthetic unique timestamps, not observation times.
result.index = pd.date_range("2000-01-01", periods=len(result), freq="min")
result.index.name = "time"
df = result
