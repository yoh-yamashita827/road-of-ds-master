import pandas as pd
import numpy as np

TARGET = "target"
PRED = "prediction"
TAGS = ["tag_a", "tag_b"]  # replace with candidate tags
CUTOFF = "2026-09-01"  # example; adjust to evaluation boundary
BIN_WIDTH = 5

df = df.copy()
df.index = pd.to_datetime(df.index)
df = df.sort_index()
if not df.index.is_unique:
    raise ValueError("Timestamp index must be unique")
df = df.replace([np.inf, -np.inf], np.nan)
df["mode_bin"] = np.floor(df[TARGET] / BIN_WIDTH + .5) * BIN_WIDTH
df["period"] = np.where(df.index < pd.Timestamp(CUTOFF, tz=df.index.tz), "before", "after")
df["_time"] = df.index
START = "2026-07-01"
END = "2026-11-01"
df = df.loc[(df.index >= pd.Timestamp(START,tz=df.index.tz)) & (df.index < pd.Timestamp(END,tz=df.index.tz))]
rows = []
for (period,mode),g in df.dropna(subset=[TARGET]).groupby(["period","mode_bin"]):
    for tag in TAGS:
        pair = g[[tag,TARGET]].dropna()
        rows.append(dict(period=period, mode_bin=mode, tag=tag, count=len(pair), corr=pair[tag].corr(pair[TARGET]) if len(pair)>=30 else np.nan, **{TARGET:g[TARGET].mean()}))
df = pd.DataFrame(rows)

# Synthetic unique timestamps for summary rows; not observation times.
if df.empty:
    raise ValueError("No rows in analysis interval")
df.index = pd.date_range("2000-01-01", periods=len(df), freq="min")
df.index.name = "time"
