import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

from src.features import ROOT  # noqa: E402

d = pd.read_csv(ROOT / "data/UCI_Credit_Card.csv")
T = "default.payment.next.month"
d["sex"] = d["SEX"].map({1: "male", 2: "female"})
d["marr"] = d["MARRIAGE"].map({1: "married", 2: "single", 3: "other", 0: "other"})
d["age_band"] = pd.cut(d["AGE"], [0, 29, 39, 49, 200], labels=["<30", "30-39", "40-49", "50+"]).astype(str)
PROT = ["SEX", "MARRIAGE", "AGE"]
base = [c for c in d.columns if c not in PROT + ["ID", T, "sex", "marr", "age_band"]]
tr, tmp = train_test_split(d, test_size=0.4, stratify=d[T], random_state=0)
va, te = train_test_split(tmp, test_size=0.5, stratify=tmp[T], random_state=0)
m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, max_leaf_nodes=8, min_samples_leaf=100, l2_regularization=1.0, random_state=0).fit(tr[base], tr[T])
pv, pt = m.predict_proba(va[base])[:, 1], m.predict_proba(te[base])[:, 1]
thr = np.quantile(pv, 1 - tr[T].mean())
x = te.reset_index(drop=True)
flag = (pt >= thr).astype(int)
y = x[T].values
print("check: AUC", round(roc_auc_score(y, pt), 4), "flag rate", round(flag.mean(), 3))

pairs = [("sex", "male", "female"), ("age_band", "<30", "30-39"), ("age_band", "40-49", "30-39"), ("age_band", "50+", "30-39"), ("marr", "single", "married")]
def diffs(g, y, f, a, b):
    ma, mb = g == a, g == b
    return (y[ma].mean() - y[mb].mean(), f[ma].mean() - f[mb].mean(), f[ma & (y == 0)].mean() - f[mb & (y == 0)].mean())
rng = np.random.default_rng(0)
n = len(x)
rows = []
for attr, a, b in pairs:
    g = x[attr].values
    pt_est = diffs(g, y, flag, a, b)
    boot = np.array([diffs(g[i], y[i], flag[i], a, b) for i in (rng.integers(0, n, n) for _ in range(1000))])
    for k, name in enumerate(["default_rate", "flag_rate", "fpr"]):
        rows.append({"attr": attr, "group": a, "ref": b, "n_group": int((g == a).sum()), "n_ref": int((g == b).sum()), "metric": name, "diff": round(pt_est[k], 4), "ci_lo": round(np.percentile(boot[:, k], 2.5), 4), "ci_hi": round(np.percentile(boot[:, k], 97.5), 4)})
t = pd.DataFrame(rows)
t.to_csv(ROOT / "results/fairness_uci_pairs.csv", index=False)
print(t.to_string(index=False))
