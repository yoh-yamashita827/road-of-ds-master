import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

def main(df: pd.DataFrame) -> plt.Figure:
    pivot = df.pivot(index="month", columns="mode_bin", values="MAE").sort_index().sort_index(axis=1)
    values = pivot.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(12, 5))
    if values.size == 0:
        ax.set_title("No data")
        return fig
    categories = np.digitize(values, bins=[0.75, 1.0, 2.0], right=True).astype(float)
    categories[~np.isfinite(values)] = np.nan
    cmap = ListedColormap(["#239b76", "#f4d35e", "#ed9455", "#c0392b"])
    cmap.set_bad("#d9d9d9")
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)
    im = ax.imshow(np.ma.masked_invalid(categories), aspect="auto", cmap=cmap, norm=norm)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    for i, j in np.ndindex(values.shape):
        v = values[i, j]
        if np.isfinite(v):
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", color="white" if v <= 0.75 or v > 2.0 else "black")
    cbar = fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3])
    cbar.ax.set_yticklabels(["<= 0.75", "0.75 - 1.0", "1.0 - 2.0", "> 2.0"])
    cbar.set_label("MAE")
    ax.set(xlabel="Target level", ylabel="Month", title="Monthly MAE by target level")
    fig.tight_layout()
    return fig
