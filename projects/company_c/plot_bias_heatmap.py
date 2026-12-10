import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(df: pd.DataFrame) -> plt.Figure:
    pivot = df.pivot(index="month", columns="mode_bin", values="Bias").sort_index().sort_index(axis=1)
    values = pivot.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(12, 5))
    if values.size == 0:
        ax.set_title("No data")
        return fig
    finite = values[np.isfinite(values)]
    vmax = max(np.abs(finite).max(), 1e-9) if finite.size else 1
    im = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i, j in np.ndindex(values.shape):
        v = values[i, j]
        if np.isfinite(v):
            lum = np.dot(im.cmap(im.norm(v))[:3], [0.299, 0.587, 0.114])
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="black" if lum > .55 else "white")
    ax.set(xlabel="Target level", ylabel="Month", title="Monthly Bias by target level")
    fig.colorbar(im, ax=ax, label="Bias")
    fig.tight_layout()
    return fig
