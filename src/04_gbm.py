"""Train monotonically constrained HistGradientBoosting models (with and without lender fields).

Inputs:
    data/cohort.parquet (via src.features.load)

Outputs:
    results/gbm.json
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
import sklearn
from scipy.stats import ks_2samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from src.features import ENCODED_CAT_COLS, FEATURE_COLS, ROOT, load, monotonic_for  # noqa: E402

df = load()
train_subgrade = df.loc[df["split"] == "train", "sub_grade"].astype("object").fillna("Missing")
subgrade_map = {val: idx for idx, val in enumerate(sorted(train_subgrade.unique()))}
subgrade_fallback = subgrade_map.get("Missing", subgrade_map[train_subgrade.mode().iloc[0]])
df["sub_grade_c"] = (
    df["sub_grade"].astype("object").fillna("Missing").map(subgrade_map).fillna(subgrade_fallback).astype(int)
)
train_df, valid_df, test_df = (df[df["split"] == split] for split in ["train", "valid", "test"])


def evaluate_gbm(model_name, feature_cols, categorical_cols):
    cat_mask = [feat in categorical_cols for feat in feature_cols]
    monotonic_cst = [
        0 if feat in categorical_cols else constraint
        for feat, constraint in zip(feature_cols, monotonic_for(feature_cols))
    ]
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=600,
        max_leaf_nodes=15,
        min_samples_leaf=500,
        l2_regularization=1.0,
        categorical_features=cat_mask,
        monotonic_cst=monotonic_cst,
        early_stopping=False,
        random_state=0,
    )
    model.fit(train_df[feature_cols], train_df["bad"])

    best_auc, best_iter = 0.0, 0
    for step, probs in enumerate(model.staged_predict_proba(valid_df[feature_cols]), 1):
        if step % 25 == 0:
            auc = roc_auc_score(valid_df["bad"], probs[:, 1])
            if auc > best_auc:
                best_auc, best_iter = auc, step

    result = {
        "best_iter_on_valid": best_iter,
        "monotonic_cst": dict(zip(feature_cols, monotonic_cst)),
    }
    for split_name, split_df in [("train", train_df), ("valid", valid_df), ("test", test_df)]:
        selected_probs = None
        for step, stage_probs in enumerate(model.staged_predict_proba(split_df[feature_cols]), 1):
            if step == best_iter:
                selected_probs = stage_probs[:, 1]
                break
        auc = roc_auc_score(split_df["bad"], selected_probs)
        ks = ks_2samp(
            selected_probs[split_df["bad"].values == 1],
            selected_probs[split_df["bad"].values == 0],
        ).statistic
        result[split_name] = {
            "auc": round(auc, 4),
            "gini": round(2 * auc - 1, 4),
            "ks": round(float(ks), 4),
        }
    print(model_name, json.dumps(result))
    return result


output = {
    "env": {
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
    }
}
output["gbm_no_grade"] = evaluate_gbm("gbm_no_grade", FEATURE_COLS, ENCODED_CAT_COLS)
output["gbm_with_rate_and_subgrade"] = evaluate_gbm(
    "gbm_with_rate",
    FEATURE_COLS + ["int_rate", "sub_grade_c"],
    ENCODED_CAT_COLS + ["sub_grade_c"],
)
with open(ROOT / "results/gbm.json", "w", newline="", encoding="utf-8") as file_handle:
    json.dump(output, file_handle, indent=2)
