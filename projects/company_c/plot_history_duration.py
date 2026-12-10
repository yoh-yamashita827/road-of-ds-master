import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, max(5, df["tag"].nunique()*.32) if "tag" in df else 5))
    if df.empty or ("period" in df and not {"before","after"}.issubset(set(df["period"])) and "history_duration" != "transition"):
        ax.set_title("Insufficient comparison data")
        return fig
    p = df.pivot(index="year",columns="mode_bin",values="median_run_minutes")
    p.plot.bar(ax=ax)
    ax.set_ylabel("Median segment minutes")
    ax.set_title("history duration")
    fig.tight_layout()
    return fig
