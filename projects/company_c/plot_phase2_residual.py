import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, max(5, len(df)*.18)))
    if df.empty:
        ax.set_title("No data")
        return fig
    p=df.pivot(index="tag",columns="level",values="corr")
    a=p.to_numpy(dtype=float)
    im=ax.imshow(np.ma.masked_invalid(a),aspect="auto",cmap="RdBu_r",vmin=-1,vmax=1)
    ax.set_xticks(range(len(p.columns)))
    ax.set_xticklabels(p.columns)
    ax.set_yticks(range(len(p.index)))
    ax.set_yticklabels(p.index)
    for i,j in np.ndindex(a.shape):
        if np.isfinite(a[i,j]):
            ax.text(j,i,f"{a[i,j]:.2f}",ha="center",va="center")
    fig.colorbar(im,ax=ax,label="Residual correlation")
    ax.set_title("residual")
    fig.tight_layout()
    return fig
