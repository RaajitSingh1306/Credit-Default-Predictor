import json, sys, joblib
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np, pandas as pd, sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.features import CAT, CATS, FEATS, NUM, ROOT, load, monotonic_for  # noqa: E402

d = load()
tr, va, te = (d[d["split"] == s] for s in ["train", "valid", "test"])
iters = json.load(open(ROOT / "results/gbm.json", encoding="utf-8"))["gbm_no_grade"]["best_iter_on_valid"]
mask = [f in CATS for f in FEATS]
mono = [0 if f in CATS else m for f, m in zip(FEATS, monotonic_for(FEATS))]
m = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=iters,
    max_leaf_nodes=15,
    min_samples_leaf=500,
    l2_regularization=1.0,
    categorical_features=mask,
    monotonic_cst=mono,
    early_stopping=False,
    random_state=0,
).fit(tr[FEATS], tr["bad"])


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


platt = LogisticRegression(C=1e6).fit(logit(m.predict_proba(va[FEATS])[:, 1]), va["bad"])
cat_maps = {c: {v: i for i, v in enumerate(sorted(tr[c].astype("object").fillna("Missing").unique()))} for c in CAT}
ref = {f: (np.nan if tr[f].isna().mean() > 0.5 else float(tr[f].median())) for f in NUM}
ref.update({c + "_c": int(tr[c + "_c"].mode().iloc[0]) for c in CAT})
cost = pd.read_csv(ROOT / "results/cost_threshold.csv")
row = cost[np.isclose(cost["m"], 0.10) & np.isclose(cost["L"], 0.60)].iloc[0]
art = {
    "model": m,
    "platt": platt,
    "feats": FEATS,
    "num": NUM,
    "cat": CAT,
    "cat_maps": cat_maps,
    "ref": ref,
    "monotonic_cst": dict(zip(FEATS, mono)),
    "cutoff": float(row["cut_valid"]),
    "cutoff_assumptions": {"margin": 0.10, "lgd": 0.60},
    "versions": {
        "python": sys.version.split()[0],
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    },
}
joblib.dump(art, ROOT / "models/credit_pd.joblib")

a2 = joblib.load(ROOT / "models/credit_pd.joblib")
raw = a2["model"].predict_proba(te[FEATS])[:, 1]
pt = a2["platt"].predict_proba(logit(raw))[:, 1]
print("reloaded test AUC", round(roc_auc_score(te["bad"], pt), 4))
print("reloaded mean calibrated pred", round(float(pt.mean()), 4))
print("cutoff", a2["cutoff"], "approve rate test", round(float((pt <= a2["cutoff"]).mean()), 3))
print(a2["versions"])
