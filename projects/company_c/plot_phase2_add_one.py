import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, max(5, len(df)*.18)))
    if df.empty:
        ax.set_title("No data")
        return fig
    p=df.sort_values("improvement").set_index("tag")
    p["improvement"].plot.barh(ax=ax)
    ax.axvline(0,color="gray")
    ax.set_xlabel("Baseline MAE - added MAE")
    ax.set_title("add one")
    fig.tight_layout()
    return fig
