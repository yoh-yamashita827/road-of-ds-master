import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(df: pd.DataFrame) -> plt.Figure:
    pivot = df.pivot(index="year", columns="mode_bin", values="count").fillna(0).sort_index().sort_index(axis=1)
    fig, axes = plt.subplots(2, 1, figsize=(12, 9))
    if pivot.empty:
        axes[0].set_title("No data")
        return fig
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(pivot.columns)))
    pivot.plot.bar(stacked=True, ax=axes[0], color=colors, width=0.7)
    axes[0].set_title("Historical data count")
    axes[0].set_ylabel("Count")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=0)
    axes[0].legend(title="Target level", bbox_to_anchor=(1.02, 1), loc="upper left")
    ratio = pivot.div(pivot.sum(axis=1), axis=0) * 100
    ratio.plot.bar(stacked=True, ax=axes[1], color=colors, width=0.7, legend=False)
    for container in axes[1].containers:
        axes[1].bar_label(container, labels=[f"{v:.1f}%" if v >= 5 else "" for v in container.datavalues], label_type="center", fontsize=9)
    axes[1].set_title("Historical data composition")
    axes[1].set_ylabel("Share (%)")
    axes[1].set_xlabel("Year")
    axes[1].set_ylim(0, 100)
    axes[1].tick_params(axis="x", rotation=0)
    fig.tight_layout()
    return fig
