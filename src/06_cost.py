import json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd, numpy as np

from src.features import ROOT, load  # noqa: E402

d = load()
d["q"] = d["issue_d"].dt.to_period("Q").astype(str)
x = d[d["q"] >= "2014Q1"]
print(pd.crosstab(x["q"], x["initial_list_status"], normalize="index").round(3).to_string())
print(x.groupby("q")["mort_acc"].apply(lambda s: round(s.isna().mean(), 3)).to_string())

va, te = d[d["split"] == "valid"], d[d["split"] == "test"]
p = pd.read_parquet(ROOT / "data/preds.parquet")
pv, pt = p[p["split"] == "valid"], p[p["split"] == "test"]
assert len(pv) == len(va) and len(pt) == len(te)
assert (pv["bad"].values == va["bad"].values).all() and (pt["bad"].values == te["bad"].values).all()

def value(y, amt, m, L):
    return np.where(y == 1, -L, m) * amt

def best_cut(s, y, amt, m, L):
    o = np.argsort(s)
    c = np.cumsum(value(y, amt, m, L)[o])
    k = int(np.argmax(c))
    return float(s[o][k]) if c[k] > 0 else -np.inf

rows = []
yv, av, st, yt, at = va["bad"].values, va["loan_amnt"].values, pt["p_platt"].values, te["bad"].values, te["loan_amnt"].values
sv = pv["p_platt"].values
for m in [0.05, 0.10, 0.15]:
    for L in [0.5, 0.6, 0.7, 0.8]:
        cut = best_cut(sv, yv, av, m, L)
        app = st <= cut
        v = value(yt, at, m, L)
        rows.append({"m": m, "L": L, "breakeven_p": round(m / (m + L), 3), "cut_valid": round(cut, 3), "approve_rate_test": round(float(app.mean()), 3), "bad_rate_approved": round(float(yt[app].mean()), 3) if app.any() else None, "profit_per_$_applied_model": round(float(v[app].sum() / at.sum()), 4), "profit_per_$_applied_all": round(float(v.sum() / at.sum()), 4)})
t = pd.DataFrame(rows)
t.to_csv(ROOT / "results/cost_threshold.csv", index=False)
print(t.to_string(index=False))

