import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(df: pd.DataFrame) -> plt.Figure:
    monthly = df.assign(weighted_error=df["MAE"] * df["count"]).groupby("month")[["weighted_error", "count"]].sum().sort_index()
    mae = monthly["weighted_error"] / monthly["count"]
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(mae.index, mae.values, color="steelblue")
    for bar, v in zip(bars, mae.values):
        ax.annotate(f"{v:.3f}", (bar.get_x() + bar.get_width()/2, v), xytext=(0, 5), textcoords="offset points", ha="center")
    ax.axhline(.75, color="red", linestyle="--", label="Goal: 0.75")
    ax.set_ylim(0, max(.75, mae.max()) * 1.2)
    ax.set(xlabel="Month", ylabel="MAE", title="Monthly MAE")
    ax.legend()
    fig.tight_layout()
    return fig
