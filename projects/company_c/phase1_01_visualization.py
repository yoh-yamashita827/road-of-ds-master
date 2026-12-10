import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Input: aggregated df from phase1_01_monthly_error.py
GOAL = 0.75
months = sorted(df["month"].unique())
modes = sorted(df["mode_bin"].unique())

def matrix(col):
    return df.pivot(index="month", columns="mode_bin", values=col).reindex(index=months, columns=modes)

def heatmap(col, cmap, center=False):
    p = matrix(col)
    a = p.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(10, 4))
    kw = {}
    if center:
        lim = max(float(np.nanmax(np.abs(a))), 1e-9)
        kw = dict(vmin=-lim, vmax=lim)
    im = ax.imshow(np.ma.masked_invalid(a), aspect="auto", cmap=cmap, **kw)
    ax.set_xticks(range(len(modes)), labels=modes)
    ax.set_yticks(range(len(months)), labels=months)
    for i, j in np.ndindex(a.shape):
        if np.isfinite(a[i, j]):
            rgba = im.cmap(im.norm(a[i, j]))
            lum = sum(c*w for c,w in zip(rgba[:3], [0.299, 0.587, 0.114]))
            ax.text(j, i, f"{a[i,j]:.2f}", ha="center", va="center",
                    color="black" if lum > .55 else "white")
    ax.set(xlabel="Target level", title=col)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    plt.show()

heatmap("MAE", "YlOrRd")
heatmap("Bias", "RdBu_r", center=True)

# Weighted monthly MAE (not an unweighted average of bins)
monthly = df.assign(weighted_error=df["MAE"] * df["count"]).groupby("month")[["weighted_error", "count"]].sum()
fig, ax = plt.subplots(figsize=(9, 4))
(monthly["weighted_error"] / monthly["count"]).plot.bar(ax=ax)
ax.axhline(GOAL, color="red", linestyle="--", label="Goal")
ax.set(ylabel="MAE", title="Monthly MAE")
ax.legend()
fig.tight_layout()
plt.show()

for col, title, ylabel, scale in [
    ("data_ratio", "Target level composition", "Share (%)", 100),
    ("MAE_contribution", "MAE contribution", "MAE", 1),
]:
    fig, ax = plt.subplots(figsize=(10, 4))
    (matrix(col).fillna(0) * scale).plot.bar(stacked=True, ax=ax, colormap="tab20")
    ax.set(title=title, ylabel=ylabel)
    ax.legend(title="Target level", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    plt.show()

# df remains unchanged. Plot display requires a matplotlib-capable environment.
