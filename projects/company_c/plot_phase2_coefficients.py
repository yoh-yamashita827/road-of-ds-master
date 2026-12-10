import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main(df: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(12, max(5, len(df)*.18)))
    if df.empty:
        ax.set_title("No data")
        return fig
    p=df.pivot(index=["tag","level"],columns="period",values="coefficient")
    p.plot.barh(ax=ax)
    ax.set_xlabel("Coefficient per early-period SD")
    ax.set_title("coefficients")
    fig.tight_layout()
    return fig
