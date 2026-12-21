import json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np, pandas as pd, sklearn
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from src.features import CATS, FEATS, ROOT, load, monotonic_for  # noqa: E402

d = load()
tr_sub = d.loc[d["split"] == "train", "sub_grade"].astype("object").fillna("Missing")
sub_mp = {v: i for i, v in enumerate(sorted(tr_sub.unique()))}
sub_fb = sub_mp.get("Missing", sub_mp[tr_sub.mode().iloc[0]])
d["sub_grade_c"] = d["sub_grade"].astype("object").fillna("Missing").map(sub_mp).fillna(sub_fb).astype(int)
tr, va, te = (d[d["split"] == s] for s in ["train", "valid", "test"])


def run(name, feats, cats):
    mask = [f in cats for f in feats]
    mono = [0 if f in cats else m for f, m in zip(feats, monotonic_for(feats))]
    m = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=600,
        max_leaf_nodes=15,
        min_samples_leaf=500,
        l2_regularization=1.0,
        categorical_features=mask,
        monotonic_cst=mono,
        early_stopping=False,
        random_state=0,
    )
    m.fit(tr[feats], tr["bad"])
    best, bi = 0.0, 0
    for i, p in enumerate(m.staged_predict_proba(va[feats]), 1):
        if i % 25 == 0:
            a = roc_auc_score(va["bad"], p[:, 1])
            if a > best:
                best, bi = a, i
    res = {"best_iter_on_valid": bi, "monotonic_cst": dict(zip(feats, mono))}
    for sp, x in [("train", tr), ("valid", va), ("test", te)]:
        p = None
        for i, q in enumerate(m.staged_predict_proba(x[feats]), 1):
            if i == bi:
                p = q[:, 1]
                break
        auc = roc_auc_score(x["bad"], p)
        ks = ks_2samp(p[x["bad"].values == 1], p[x["bad"].values == 0]).statistic
        res[sp] = {"auc": round(auc, 4), "gini": round(2 * auc - 1, 4), "ks": round(float(ks), 4)}
    print(name, json.dumps(res))
    return res


out = {"env": {"python": sys.version.split()[0], "pandas": pd.__version__, "sklearn": sklearn.__version__}}
out["gbm_no_grade"] = run("gbm_no_grade", FEATS, CATS)
out["gbm_with_rate_and_subgrade"] = run("gbm_with_rate", FEATS + ["int_rate", "sub_grade_c"], CATS + ["sub_grade_c"])
with open(ROOT / "results/gbm.json", "w", newline="", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
