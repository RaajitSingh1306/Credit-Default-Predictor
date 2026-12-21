import json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.features import CATS, FEATS, ROOT, load, monotonic_for  # noqa: E402

d = load()
tr, va, te = (d[d["split"] == s] for s in ["train", "valid", "test"])
mask = [f in CATS for f in FEATS]
mono = [0 if f in CATS else m for f, m in zip(FEATS, monotonic_for(FEATS))]
m = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=json.load(open(ROOT / "results/gbm.json", encoding="utf-8"))["gbm_no_grade"]["best_iter_on_valid"],
    max_leaf_nodes=15,
    min_samples_leaf=500,
    l2_regularization=1.0,
    categorical_features=mask,
    monotonic_cst=mono,
    early_stopping=False,
    random_state=0,
)
m.fit(tr[FEATS], tr["bad"])
pv = m.predict_proba(va[FEATS])[:, 1]
pt = m.predict_proba(te[FEATS])[:, 1]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


platt = LogisticRegression(C=1e6).fit(logit(pv), va["bad"])
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, va["bad"])
variants = {"raw": pt, "platt": platt.predict_proba(logit(pt))[:, 1], "isotonic": iso.predict(pt)}


def ece(y, p, n=10):
    g = (
        pd.DataFrame({"y": y.values, "p": p, "b": pd.qcut(p, n, duplicates="drop")})
        .groupby("b", observed=True)
        .agg(n=("y", "size"), mp=("p", "mean"), by=("y", "mean"))
    )
    return float((g["n"] / g["n"].sum() * (g["mp"] - g["by"]).abs()).sum()), g


out, rows = {"actual_test_bad_rate": round(float(te["bad"].mean()), 4)}, []
for k, p in variants.items():
    e, g = ece(te["bad"], p)
    out[k] = {
        "mean_pred": round(float(p.mean()), 4),
        "brier": round(brier_score_loss(te["bad"], p), 5),
        "ece": round(e, 4),
        "auc": round(roc_auc_score(te["bad"], p), 4),
    }
    g = g.reset_index(drop=True)
    g["variant"] = k
    g["bin"] = range(1, len(g) + 1)
    rows.append(g.rename(columns={"mp": "mean_pred", "by": "bad_rate"})[["variant", "bin", "n", "mean_pred", "bad_rate"]])
pd.concat(rows).to_csv(ROOT / "results/calibration_table.csv", index=False)
with open(ROOT / "results/calibration.json", "w", newline="", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
pd.DataFrame(
    {
        "issue_d": pd.concat([va["issue_d"], te["issue_d"]]).values,
        "split": ["valid"] * len(va) + ["test"] * len(te),
        "bad": np.r_[va["bad"].values, te["bad"].values],
        "p_raw": np.r_[pv, pt],
        "p_platt": np.r_[platt.predict_proba(logit(pv))[:, 1], variants["platt"]],
        "p_iso": np.r_[iso.predict(pv), variants["isotonic"]],
    }
).to_parquet(ROOT / "data/preds.parquet", index=False)
print(json.dumps(out, indent=2))
