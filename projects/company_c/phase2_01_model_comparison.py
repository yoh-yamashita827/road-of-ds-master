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
# Identical complete-case rows for fair comparison; validation only.
required = list(dict.fromkeys([TARGET]+OLD+NEW))
tr = train.dropna(subset=required)
ev = valid.dropna(subset=required)
if len(tr)<=max(len(OLD),len(NEW)) or ev.empty:
    raise ValueError("Insufficient complete cases")
rows=[]
for name,features in [("original",OLD),("reduced",NEW)]:
    model,e = fit_predict(features,tr,ev)
    for level in ["all"]+sorted((np.floor(ev[TARGET]/5+.5)*5).unique()):
        mask = np.ones(len(ev),dtype=bool) if level=="all" else (np.floor(ev[TARGET]/5+.5)*5==level)
        rows.append(dict(model=name,level=str(level),train_count=len(tr),**metrics(e[mask]),**{TARGET:ev.loc[mask,TARGET].mean()}))
df=finish(rows)
