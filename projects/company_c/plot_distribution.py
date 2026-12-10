import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, max(5, df["tag"].nunique()*.32) if "tag" in df else 5))
    if df.empty or ("period" in df and not {"before","after"}.issubset(set(df["period"])) and "distribution" != "transition"):
        ax.set_title("Insufficient comparison data")
        return fig
    p = df.pivot(index="tag",columns="period",values="median")
    scale = df[df["period"]=="before"].set_index("tag")["std"].reindex(p.index).replace(0,np.nan)
    shift = (p["after"]-p["before"])/scale
    shift.sort_values().plot.barh(ax=ax)
    ax.axvline(0,color="gray")
    ax.set_xlabel("Median shift / before SD")
    ax.set_title("distribution")
    fig.tight_layout()
    return fig
