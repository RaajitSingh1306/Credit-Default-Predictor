"""Calibrate monotonic GBM probabilities with Platt scaling and isotonic regression.

Inputs:
    data/cohort.parquet (via src.features.load)
    results/gbm.json

Outputs:
    data/preds.parquet
    results/calibration.json
    results/calibration_table.csv
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.features import ENCODED_CAT_COLS, FEATURE_COLS, ROOT, load, monotonic_for  # noqa: E402

df = load()
train_df, valid_df, test_df = (df[df["split"] == split] for split in ["train", "valid", "test"])
cat_mask = [feat in ENCODED_CAT_COLS for feat in FEATURE_COLS]
monotonic_cst = [
    0 if feat in ENCODED_CAT_COLS else constraint
    for feat, constraint in zip(FEATURE_COLS, monotonic_for(FEATURE_COLS))
]
with open(ROOT / "results/gbm.json", encoding="utf-8") as file_handle:
    best_iter = json.load(file_handle)["gbm_no_grade"]["best_iter_on_valid"]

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
)
model.fit(train_df[FEATURE_COLS], train_df["bad"])
valid_scores = model.predict_proba(valid_df[FEATURE_COLS])[:, 1]
test_scores = model.predict_proba(test_df[FEATURE_COLS])[:, 1]


def to_logit(probs):
    clipped = np.clip(probs, 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped)).reshape(-1, 1)


platt = LogisticRegression(C=1e6).fit(to_logit(valid_scores), valid_df["bad"])
isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(
    valid_scores, valid_df["bad"]
)
variants = {
    "raw": test_scores,
    "platt": platt.predict_proba(to_logit(test_scores))[:, 1],
    "isotonic": isotonic.predict(test_scores),
}


def compute_ece(y_true, probs, n_bins=10):
    bins = pd.qcut(probs, n_bins, duplicates="drop")
    grouped = (
        pd.DataFrame({"y": y_true.values, "p": probs, "b": bins})
        .groupby("b", observed=True)
        .agg(n=("y", "size"), mp=("p", "mean"), by=("y", "mean"))
    )
    ece_value = float((grouped["n"] / grouped["n"].sum() * (grouped["mp"] - grouped["by"]).abs()).sum())
    return ece_value, grouped


summary = {"actual_test_bad_rate": round(float(test_df["bad"].mean()), 4)}
table_rows = []
for variant_name, variant_probs in variants.items():
    ece_value, grouped = compute_ece(test_df["bad"], variant_probs)
    summary[variant_name] = {
        "mean_pred": round(float(variant_probs.mean()), 4),
        "brier": round(brier_score_loss(test_df["bad"], variant_probs), 5),
        "ece": round(ece_value, 4),
        "auc": round(roc_auc_score(test_df["bad"], variant_probs), 4),
    }
    grouped = grouped.reset_index(drop=True)
    grouped["variant"] = variant_name
    grouped["bin"] = range(1, len(grouped) + 1)
    grouped = grouped.rename(columns={"mp": "mean_pred", "by": "bad_rate"})
    table_rows.append(grouped[["variant", "bin", "n", "mean_pred", "bad_rate"]])

pd.concat(table_rows).to_csv(ROOT / "results/calibration_table.csv", index=False)
with open(ROOT / "results/calibration.json", "w", newline="", encoding="utf-8") as file_handle:
    json.dump(summary, file_handle, indent=2)

preds_df = pd.DataFrame(
    {
        "issue_d": pd.concat([valid_df["issue_d"], test_df["issue_d"]]).values,
        "split": ["valid"] * len(valid_df) + ["test"] * len(test_df),
        "bad": np.r_[valid_df["bad"].values, test_df["bad"].values],
        "p_raw": np.r_[valid_scores, test_scores],
        "p_platt": np.r_[platt.predict_proba(to_logit(valid_scores))[:, 1], variants["platt"]],
        "p_iso": np.r_[isotonic.predict(valid_scores), variants["isotonic"]],
    }
)
preds_df.to_parquet(ROOT / "data/preds.parquet", index=False)
print(json.dumps(summary, indent=2))
