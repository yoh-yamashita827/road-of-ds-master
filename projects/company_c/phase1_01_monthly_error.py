import pandas as pd
import numpy as np

TARGET = "target"
PRED = "prediction"
BIN_WIDTH = 5  # 探索用の例。実データに合わせて変更。

df = df[[TARGET, PRED]].copy()
df.index = pd.to_datetime(df.index, errors="raise")
df = df.sort_index()
df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[TARGET, PRED])
df["month"] = df.index.strftime("%Y-%m")
df["mode_bin"] = np.floor(df[TARGET] / BIN_WIDTH + 0.5) * BIN_WIDTH
df["residual"] = df[TARGET] - df[PRED]
df["abs_error"] = df["residual"].abs()
df["_observed_at"] = df.index

result = df.groupby(["month", "mode_bin"]).agg(
    count=(TARGET, "size"),
    target_mean=(TARGET, "mean"),
    pred_mean=(PRED, "mean"),
    MAE=("abs_error", "mean"),
    Bias=("residual", "mean"),
    P95=("abs_error", lambda x: x.quantile(0.95)),
    target_std=(TARGET, "std"),
    pred_std=(PRED, "std"),
    observed_at=("_observed_at", "min"),
).reset_index()
result[TARGET] = result["target_mean"]
result[PRED] = result["pred_mean"]
result["data_ratio"] = result["count"] / result.groupby("month")["count"].transform("sum")
result["MAE_contribution"] = result["MAE"] * result["data_ratio"]
result = result.set_index("observed_at").sort_index()
result.index.name = df.index.name
df = result.round(4)
