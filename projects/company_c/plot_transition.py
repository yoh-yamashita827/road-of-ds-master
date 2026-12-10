import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, max(5, df["tag"].nunique()*.32) if "tag" in df else 5))
    if df.empty or ("period" in df and not {"before","after"}.issubset(set(df["period"])) and "transition" != "transition"):
        ax.set_title("Insufficient comparison data")
        return fig
    p = df.pivot(index="elapsed_bin",columns="period",values="MAE").reindex(["0-14","15-29","30-59","60-119","120+","unknown"])
    p.plot.bar(ax=ax)
    ax.set_ylabel("MAE")
    ax.set_xlabel("Minutes since detected change")
    ax.set_title("transition")
    fig.tight_layout()
    return fig
