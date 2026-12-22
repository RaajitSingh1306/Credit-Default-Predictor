"""Train and serialize the final served monotonic GBM + Platt calibrator bundle.

Inputs:
    data/cohort.parquet (via src.features.load)
    results/gbm.json
    results/cost_threshold.csv

Outputs:
    models/credit_pd.joblib
"""
import json
import sys
from pathlib import Path

import joblib

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.features import (  # noqa: E402
    CATEGORICAL_COLS,
    ENCODED_CAT_COLS,
    FEATURE_COLS,
    NUMERIC_COLS,
    ROOT,
    load,
    monotonic_for,
)

df = load()
train_df, valid_df, test_df = (df[df["split"] == split] for split in ["train", "valid", "test"])
with open(ROOT / "results/gbm.json", encoding="utf-8") as file_handle:
    best_iter = json.load(file_handle)["gbm_no_grade"]["best_iter_on_valid"]

cat_mask = [feat in ENCODED_CAT_COLS for feat in FEATURE_COLS]
monotonic_cst = [
    0 if feat in ENCODED_CAT_COLS else constraint
    for feat, constraint in zip(FEATURE_COLS, monotonic_for(FEATURE_COLS))
]
model = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=best_iter,
    max_leaf_nodes=15,
    min_samples_leaf=500,
    l2_regularization=1.0,
    categorical_features=cat_mask,
    monotonic_cst=monotonic_cst,
    early_stopping=False,
    random_state=0,
).fit(train_df[FEATURE_COLS], train_df["bad"])


def to_logit(probs):
    clipped = np.clip(probs, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


valid_raw = model.predict_proba(valid_df[FEATURE_COLS])[:, 1]
platt = LogisticRegression(C=1e6).fit(to_logit(valid_raw), valid_df["bad"])

cat_maps = {
    col: {
        val: idx
        for idx, val in enumerate(sorted(train_df[col].astype("object").fillna("Missing").unique()))
    }
    for col in CATEGORICAL_COLS
}
reference_profile = {
    col: (np.nan if train_df[col].isna().mean() > 0.5 else float(train_df[col].median()))
    for col in NUMERIC_COLS
}
reference_profile.update(
    {f"{col}_c": int(train_df[f"{col}_c"].mode().iloc[0]) for col in CATEGORICAL_COLS}
)

cost_df = pd.read_csv(ROOT / "results/cost_threshold.csv")
headline_row = cost_df[np.isclose(cost_df["m"], 0.10) & np.isclose(cost_df["L"], 0.60)].iloc[0]

artifact = {
    "model": model,
    "platt": platt,
    "feats": FEATURE_COLS,
    "num": NUMERIC_COLS,
    "cat": CATEGORICAL_COLS,
    "cat_maps": cat_maps,
    "ref": reference_profile,
    "monotonic_cst": dict(zip(FEATURE_COLS, monotonic_cst)),
    "cutoff": float(headline_row["cut_valid"]),
    "cutoff_assumptions": {"margin": 0.10, "lgd": 0.60},
    "versions": {
        "python": sys.version.split()[0],
        "sklearn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
    },
}
joblib.dump(artifact, ROOT / "models/credit_pd.joblib")

reloaded = joblib.load(ROOT / "models/credit_pd.joblib")
reloaded_raw = reloaded["model"].predict_proba(test_df[FEATURE_COLS])[:, 1]
reloaded_calibrated = reloaded["platt"].predict_proba(to_logit(reloaded_raw))[:, 1]
print("reloaded test AUC", round(roc_auc_score(test_df["bad"], reloaded_calibrated), 4))
print("reloaded mean calibrated pred", round(float(reloaded_calibrated.mean()), 4))
print(
    "cutoff",
    reloaded["cutoff"],
    "approve rate test",
    round(float((reloaded_calibrated <= reloaded["cutoff"]).mean()), 3),
)
print(reloaded["versions"])
