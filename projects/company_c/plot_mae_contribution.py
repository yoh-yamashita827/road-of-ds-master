import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(df: pd.DataFrame) -> plt.Figure:
    contribution = df["MAE"] * df["count"] / df.groupby("month")["count"].transform("sum")
    pivot = df.assign(contribution=contribution).pivot(index="month", columns="mode_bin", values="contribution").fillna(0).sort_index().sort_index(axis=1)
    fig, ax = plt.subplots(figsize=(12, 5))
    if pivot.empty:
        ax.set_title("No data")
        return fig
    pivot.plot.bar(stacked=True, ax=ax, colormap="tab20", width=.7)
    for container in ax.containers:
        ax.bar_label(container, labels=[f"{v:.2f}" if v >= .1 else "" for v in container.datavalues], label_type="center", fontsize=9)
    ax.axhline(.75, color="red", linestyle="--", label="Goal: 0.75")
    total = pivot.sum(axis=1)
    for i, v in enumerate(total):
        ax.annotate(f"{v:.3f}", (i,v), xytext=(0,5), textcoords="offset points", ha="center")
    ax.set(ylim=(0,max(.75,total.max())*1.2), xlabel="Month", ylabel="MAE", title="MAE contribution by target level")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title="Target level", bbox_to_anchor=(1.02,1), loc="upper left")
    fig.tight_layout()
    return fig
