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
# Retrospective proxy: sustained changes in rounded trailing median.
WINDOW = 15
df["residual"] = df[TARGET]-df[PRED]
df["abs_error"] = df["residual"].abs()
segment = df["_time"].diff().ne(pd.Timedelta(minutes=1)).cumsum()
smooth = df.groupby(segment)[TARGET].transform(lambda x:x.rolling(WINDOW,min_periods=WINDOW).median())
level = np.floor(smooth/BIN_WIDTH+.5)*BIN_WIDTH
changed = level.notna() & level.shift().notna() & level.ne(level.shift()) & segment.eq(segment.shift())
last = df["_time"].where(changed).groupby(segment).ffill()
elapsed = (df["_time"]-last).dt.total_seconds()/60
df["elapsed_bin"] = pd.cut(elapsed,[-1,14,29,59,119,np.inf],labels=["0-14","15-29","30-59","60-119","120+"]).astype(object).fillna("unknown")
df = df.dropna(subset=[TARGET,PRED]).groupby(["period","elapsed_bin"]).agg(count=(TARGET,"size"), MAE=("abs_error","mean"), Bias=("residual","mean"), **{TARGET:(TARGET,"mean")}).reset_index()

# Synthetic unique timestamps for summary rows; not observation times.
if df.empty:
    raise ValueError("No rows in analysis interval")
df.index = pd.date_range("2000-01-01", periods=len(df), freq="min")
df.index.name = "time"
