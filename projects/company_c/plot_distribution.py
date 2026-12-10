import pandas as pd
import matplotlib.pyplot as plt
import math

def main(df: pd.DataFrame) -> plt.Figure:
    periods = ["Train", "Good", "Bad"]
    colors = {"Train": "#64748b", "Good": "#239b76", "Bad": "#c0392b"}
    tags = df["tag"].dropna().unique()
    ncols = 4
    nrows = max(1, math.ceil(len(tags) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.5*nrows), squeeze=False)
    axes = axes.flatten()
    if not len(tags):
        axes[0].set_title("No data")
        for ax in axes[1:]:
            ax.set_visible(False)
        return fig
    for ax, tag in zip(axes, tags):
        sub = df[df["tag"] == tag]
        for pos, period in enumerate(periods, 1):
            rows = sub[sub["period"] == period]
            if rows.empty:
                continue
            r = rows.iloc[0]
            stats = [{"med": r["median"], "q1": r["p25"], "q3": r["p75"],
                      "whislo": r["p05"], "whishi": r["p95"], "fliers": []}]
            ax.bxp(stats, positions=[pos], widths=.55, showfliers=False,
                   patch_artist=True, manage_ticks=False,
                   boxprops={"facecolor": colors[period], "alpha": .65},
                   medianprops={"color": "black", "linewidth": 1.8})
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(periods)
        ax.set_xlim(.4, 3.6)
        ax.set_title(str(tag), fontsize=10)
        ax.grid(axis="y", alpha=.2)
    for ax in axes[len(tags):]:
        ax.set_visible(False)
    fig.suptitle("Feature distribution comparison", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, .97])
    return fig
