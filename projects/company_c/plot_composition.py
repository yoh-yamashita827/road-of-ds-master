import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(df: pd.DataFrame) -> plt.Figure:
    pivot = df.pivot(index="month", columns="mode_bin", values="count").fillna(0).sort_index().sort_index(axis=1)
    ratio = pivot.div(pivot.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(12, 5))
    if ratio.empty:
        ax.set_title("No data")
        return fig
    ratio.plot.bar(stacked=True, ax=ax, colormap="tab20", width=.7)
    for container in ax.containers:
        ax.bar_label(container, labels=[f"{v:.1f}%" if v >= 5 else "" for v in container.datavalues], label_type="center", fontsize=9)
    ax.set(ylim=(0,100), xlabel="Month", ylabel="Share (%)", title="Target level composition")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Target level", bbox_to_anchor=(1.02,1), loc="upper left")
    fig.tight_layout()
    return fig
