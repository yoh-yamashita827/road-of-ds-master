import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def draw_heatmap(ax,p,fig,label):
    a = p.to_numpy(dtype=float)
    finite = a[np.isfinite(a)]
    lim = max(np.abs(finite).max(),1e-9) if finite.size else 1
    im = ax.imshow(np.ma.masked_invalid(a),aspect="auto",cmap="RdBu_r",vmin=-lim,vmax=lim)
    ax.set_xticks(range(len(p.columns)))
    ax.set_xticklabels(p.columns)
    ax.set_yticks(range(len(p.index)))
    ax.set_yticklabels(p.index)
    for i,j in np.ndindex(a.shape):
        if np.isfinite(a[i,j]):
            ax.text(j,i,f"{a[i,j]:.2f}",ha="center",va="center",fontsize=8)
    fig.colorbar(im,ax=ax,label=label)

def main(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, max(5, df["tag"].nunique()*.32) if "tag" in df else 5))
    if df.empty or ("period" in df and not {"before","after"}.issubset(set(df["period"])) and "within_level" != "transition"):
        ax.set_title("Insufficient comparison data")
        return fig
    p = df.pivot(index=["tag","mode_bin"],columns="period",values="median")
    scale = df[df["period"]=="before"].set_index(["tag","mode_bin"])["std"].reindex(p.index).replace(0,np.nan)
    p = ((p["after"]-p["before"])/scale).unstack("mode_bin")
    draw_heatmap(ax,p,fig,"Median shift / before SD")
    ax.set_title("within level")
    fig.tight_layout()
    return fig
