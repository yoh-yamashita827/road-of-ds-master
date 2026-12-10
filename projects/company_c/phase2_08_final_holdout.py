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
# Run only after feature selection is frozen. Do not tune on this result.
FEATURES=NEW  # replace with frozen selected list
tr=pd.concat([train,valid]).dropna(subset=[TARGET]+FEATURES)
ev=test.dropna(subset=[TARGET]+FEATURES)
if len(tr)<=len(FEATURES) or ev.empty:
    raise ValueError("Insufficient data")
_,e=fit_predict(FEATURES,tr,ev)
rows=[]
for level in ["all"]+sorted((np.floor(ev[TARGET]/5+.5)*5).unique()):
    mask=np.ones(len(ev),dtype=bool) if level=="all" else (np.floor(ev[TARGET]/5+.5)*5==level)
    rows.append(dict(level=str(level),train_count=len(tr),**metrics(e[mask]),**{TARGET:ev.loc[mask,TARGET].mean()}))
df=finish(rows)
