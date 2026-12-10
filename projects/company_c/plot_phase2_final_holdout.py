import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, max(5, len(df)*.18)))
    if df.empty:
        ax.set_title("No data")
        return fig
    df.set_index("level")["MAE"].plot.bar(ax=ax)
    ax.axhline(.75,linestyle="--",color="red")
    ax.set_ylabel("MAE")
    ax.set_title("final holdout")
    fig.tight_layout()
    return fig
