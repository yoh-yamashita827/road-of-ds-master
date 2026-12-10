import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

TARGET = "target"
OLD = ["tag_a", "tag_b", "tag_c"]  # replace with original feature list
NEW = ["tag_a", "tag_b"]  # replace with reduced feature list
CANDIDATES = ["tag_c"]  # replace with unused candidate tags
START = "2026-09-01"
VALID = "2026-10-01"
TEST = "2026-10-15"
END = "2026-11-01"
df = df.copy()
df.index = pd.to_datetime(df.index)
df = df.sort_index()
if not df.index.is_unique:
    raise ValueError("Duplicate timestamps")
cols = list(dict.fromkeys([TARGET]+OLD+NEW+CANDIDATES))
data = df[cols].replace([np.inf,-np.inf],np.nan)
def boundary(s):
    return pd.Timestamp(s,tz=data.index.tz)
train = data.loc[(data.index>=boundary(START)) & (data.index<boundary(VALID))]
valid = data.loc[(data.index>=boundary(VALID)) & (data.index<boundary(TEST))]
test = data.loc[(data.index>=boundary(TEST)) & (data.index<boundary(END))]
def fit_predict(features, tr, ev):
    model = LinearRegression().fit(tr[features],tr[TARGET])
    return model, ev[TARGET]-model.predict(ev[features])
def metrics(e):
    return dict(count=len(e),MAE=e.abs().mean(),Bias=e.mean(),P95=e.abs().quantile(.95))
def finish(rows):
    out = pd.DataFrame(rows)
    if out.empty:
        raise ValueError("No analysis rows")
    out.index = pd.date_range("2000-01-01",periods=len(out),freq="min")
    out.index.name = "time"
    return out
# Diagnostic fits on two historical intervals; never use test rows.
# Common feature scaling fitted on the earlier interval.
EARLY_START="2026-07-01"
EARLY_END="2026-09-01"
early=data.loc[(data.index>=boundary(EARLY_START)) & (data.index<boundary(EARLY_END))]
rows=[]
for level in ["all"]+sorted(set(np.floor(early[TARGET].dropna()/5+.5)*5)&set(np.floor(train[TARGET].dropna()/5+.5)*5)):
    groups=[]
    for name,g in [("early",early),("late",train)]:
        if level!="all":
            g=g.loc[np.floor(g[TARGET]/5+.5)*5==level]
        groups.append((name,g.dropna(subset=[TARGET]+NEW)))
    a=groups[0][1]
    if any(len(g)<=len(NEW) for _,g in groups):
        continue
    center=a[NEW].mean()
    scale=a[NEW].std(ddof=0)
    if (scale<=0).any():
        continue
    for name,g in groups:
        x=(g[NEW]-center)/scale
        model=LinearRegression().fit(x,g[TARGET])
        rank=np.linalg.matrix_rank(x.to_numpy()-x.to_numpy().mean(axis=0))
        for tag,coef in zip(NEW,model.coef_):
            rows.append(dict(period=name,level=str(level),tag=tag,coefficient=coef,count=len(g),rank=rank,**{TARGET:g[TARGET].mean()}))
df=finish(rows)
