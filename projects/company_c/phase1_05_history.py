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
# Use full historical data, not the previous aggregated output.
df["year"] = df.index.year
df["_day"] = df.index.normalize()
new_run = df["mode_bin"].ne(df["mode_bin"].shift()) | df["_time"].diff().ne(pd.Timedelta(minutes=1)) | df["year"].ne(df["year"].shift())
df["_run"] = new_run.cumsum()
runs = df.dropna(subset=[TARGET]).groupby(["year","mode_bin","_run"]).agg(minutes=(TARGET,"size"), first=("_time","min"), target_mean=(TARGET,"mean"))
stats = runs.groupby(level=[0,1]).agg(count=("minutes","sum"), episodes=("minutes","size"), median_run_minutes=("minutes","median"), max_run_minutes=("minutes","max"), first=("first","min"))
valid = df.dropna(subset=[TARGET]).groupby(["year","mode_bin"])
stats["days"] = valid["_day"].nunique()
stats[TARGET] = valid[TARGET].mean()
stats["data_ratio"] = stats["count"] / stats.groupby(level=0)["count"].transform("sum")
df = stats.reset_index().set_index("first").sort_index()
