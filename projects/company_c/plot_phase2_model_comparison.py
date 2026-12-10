import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, max(5, len(df)*.18)))
    if df.empty:
        ax.set_title("No data")
        return fig
    p=df.pivot(index="level",columns="model",values="MAE")
    p.plot.bar(ax=ax)
    ax.axhline(.75,linestyle="--",color="red")
    ax.set_ylabel("MAE")
    ax.set_title("model comparison")
    fig.tight_layout()
    return fig
