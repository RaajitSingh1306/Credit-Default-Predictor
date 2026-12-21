"""Benchmarks for the headline claims, from saved predictions (no refit).

1. Paired bootstrap 95% intervals for test AUC and for AUC differences
   (calibrated-GBM vs lender interest rate, vs FICO alone).
2. Cost-cutoff policies compared on the same test loans: the GBM, the lender's own
   interest rate, FICO alone, and approve-all. Each cutoff is chosen on valid only.
Writes results/benchmarks.json and results/benchmarks_cost.csv.  Run after calib.py.
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from src.features import ROOT, load  # noqa: E402

B, SEED = 500, 0
d = load()
va, te = d[d["split"] == "valid"], d[d["split"] == "test"]
p = pd.read_parquet(ROOT / "data/preds.parquet")
pv, pt = p[p["split"] == "valid"], p[p["split"] == "test"]
assert len(pv) == len(va) and len(pt) == len(te)
assert (pv["bad"].values == va["bad"].values).all() and (pt["bad"].values == te["bad"].values).all()

y = te["bad"].values
scores_te = {"gbm": pt["p_platt"].values, "lender_int_rate": te["int_rate"].values.astype(float), "fico_alone": -te["fico_range_low"].values.astype(float)}
scores_va = {"gbm": pv["p_platt"].values, "lender_int_rate": va["int_rate"].values.astype(float), "fico_alone": -va["fico_range_low"].values.astype(float)}

rng = np.random.default_rng(SEED)
aucs = {k: [] for k in scores_te}
for _ in range(B):
    i = rng.integers(0, len(y), len(y))
    for k, s in scores_te.items():
        aucs[k].append(roc_auc_score(y[i], s[i]))
aucs = {k: np.array(v) for k, v in aucs.items()}
ci = lambda v: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
out = {"bootstrap_resamples": B, "seed": SEED, "n_test": int(len(y)), "auc": {}, "auc_diff": {}}
for k, s in scores_te.items():
    out["auc"][k] = {"point": round(float(roc_auc_score(y, s)), 4), "ci95": ci(aucs[k])}
for a, b in [("gbm", "lender_int_rate"), ("gbm", "fico_alone")]:
    dv = aucs[a] - aucs[b]
    out["auc_diff"][a + "_minus_" + b] = {"point": round(out["auc"][a]["point"] - out["auc"][b]["point"], 4), "ci95": ci(dv), "excludes_zero": bool(np.percentile(dv, 2.5) > 0 or np.percentile(dv, 97.5) < 0)}

def value(yy, amt, m, L):
    return np.where(yy == 1, -L, m) * amt

def best_cut(s, yy, amt, m, L):
    o = np.argsort(s, kind="stable")
    c = np.cumsum(value(yy, amt, m, L)[o])
    k = int(np.argmax(c))
    return float(s[o][k]) if c[k] > 0 else -np.inf

yv, av, at = va["bad"].values, va["loan_amnt"].values, te["loan_amnt"].values
rows = []
for m in [0.05, 0.10, 0.15]:
    for L in [0.5, 0.6, 0.7, 0.8]:
        v = value(y, at, m, L)
        r = {"m": m, "L": L, "approve_all": round(float(v.sum() / at.sum()), 4)}
        for k in scores_te:
            cut = best_cut(scores_va[k], yv, av, m, L)
            app = scores_te[k] <= cut
            r[k + "_approve_rate"] = round(float(app.mean()), 3)
            r[k + "_profit"] = round(float(v[app].sum() / at.sum()), 4)
        rows.append(r)
t = pd.DataFrame(rows)
t.to_csv(ROOT / "results/benchmarks_cost.csv", index=False)
out["cost_grid_wins"] = {k: int((t[k + "_profit"] > t["gbm_profit"]).sum()) for k in ["lender_int_rate", "fico_alone"]}
with open(ROOT / "results/benchmarks.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
print(t.to_string(index=False))
