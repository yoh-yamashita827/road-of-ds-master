import pandas as pd
import matplotlib.pyplot as plt
import math

LEVEL = 75  # Change to 65, 70, 75 or 80.

PERIODS = ["Train", "Bad"] if LEVEL == 75 else ["Train", "Good", "Bad"]

def main(df: pd.DataFrame) -> plt.Figure:
    periods = PERIODS
    colors = {"Train": "#64748b", "Good": "#239b76", "Bad": "#c0392b"}
    tags = df["tag"].dropna().unique()
    data = df[df["mode_bin"] == LEVEL]
    ncols = 4
    nrows = max(1, math.ceil(len(tags) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 4*nrows), squeeze=False)
    axes = axes.flatten()
    if data.empty:
        axes[0].set_title(f"No data at level {LEVEL}")
        for ax in axes[1:]:
            ax.set_visible(False)
        return fig
    for ax, tag in zip(axes, tags):
        sub = data[data["tag"] == tag]
        labels = []
        for pos, period in enumerate(periods, 1):
            rows = sub[sub["period"] == period]
            if rows.empty:
                labels.append(f"{period}\nn=0")
                continue
            r = rows.iloc[0]
            labels.append(f"{period}\nn={int(r['count']):,}\n{int(r['days'])} days")
            stats = [{"med": r["median"], "q1": r["p25"], "q3": r["p75"],
                      "whislo": r["p05"], "whishi": r["p95"], "fliers": []}]
            ax.bxp(stats, positions=[pos], widths=.55, showfliers=False,
                   patch_artist=True, manage_ticks=False,
                   boxprops={"facecolor": colors[period], "alpha": .65},
                   medianprops={"color": "black", "linewidth": 1.8})
        ax.set_xticks(range(1, len(periods) + 1))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_xlim(.4, len(periods) + .6)
        ax.set_title(str(tag), fontsize=10)
        ax.grid(axis="y", alpha=.2)
    for ax in axes[len(tags):]:
        ax.set_visible(False)
    fig.suptitle(f"Feature distribution at target level {LEVEL}", fontsize=16)
    fig.tight_layout(rect=[0, 0, 1, .96])
    return fig
