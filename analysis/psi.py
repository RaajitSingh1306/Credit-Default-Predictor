import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd, numpy as np, json
from src.features import CAT, NUM, ROOT, load  # noqa: E402

d = load()
tr, va, te = (d[d["split"] == s] for s in ["train", "valid", "test"])

def dist_num(s, e):
    b = pd.cut(s, e, labels=False, include_lowest=True)
    return b.fillna(-1).astype(int).value_counts(normalize=True)

def psi(a, b):
    k = a.index.union(b.index)
    a = a.reindex(k).fillna(0) + 1e-4
    b = b.reindex(k).fillna(0) + 1e-4
    return float(((b - a) * np.log(b / a)).sum())

rows = []
for c in NUM:
    e = np.unique(tr[c].quantile(np.linspace(0, 1, 11)).dropna().values).astype(float)
    if len(e) < 3:
        e = np.array([0.0, 1.0, 2.0])
    e[0], e[-1] = -np.inf, np.inf
    a = dist_num(tr[c], e)
    rows.append((c, psi(a, dist_num(va[c], e)), psi(a, dist_num(te[c], e))))
for c in CAT:
    k = c + "_c"
    f = lambda x: x[k].fillna(-1).astype(int).value_counts(normalize=True)
    a = f(tr)
    rows.append((c, psi(a, f(va)), psi(a, f(te))))
t = pd.DataFrame(rows, columns=["feature", "psi_train_to_valid", "psi_train_to_test"]).sort_values("psi_train_to_test", ascending=False)
t.round(4).to_csv(ROOT / "results/psi_features.csv", index=False)
print(t.round(4).to_string(index=False))

p = pd.read_parquet(ROOT / "data/preds.parquet")
pv, pt = p[p["split"] == "valid"]["p_raw"], p[p["split"] == "test"]["p_raw"]
e = np.unique(np.quantile(pv, np.linspace(0, 1, 11))).astype(float)
e[0], e[-1] = -np.inf, np.inf
score = {"score_psi_valid_to_test": round(psi(dist_num(pv, e), dist_num(pt, e)), 4)}
with open(ROOT / "results/psi_score.json", "w", newline="", encoding="utf-8") as f:
    json.dump(score, f, indent=2)
print(score)
