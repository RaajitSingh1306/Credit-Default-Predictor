"""Evaluate subgroup performance with and without protected attributes on UCI data.

Inputs:
    data/UCI_Credit_Card.csv

Outputs:
    results/fairness_uci_groups.csv
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.features import ROOT  # noqa: E402

TARGET_COL = "default.payment.next.month"
PROTECTED_COLS = ["SEX", "MARRIAGE", "AGE"]

df = pd.read_csv(ROOT / "data/UCI_Credit_Card.csv")
df["sex"] = df["SEX"].map({1: "male", 2: "female"})
df["marr"] = df["MARRIAGE"].map({1: "married", 2: "single", 3: "other", 0: "other"})
df["age_band"] = pd.cut(
    df["AGE"], [0, 29, 39, 49, 200], labels=["<30", "30-39", "40-49", "50+"]
).astype(str)

excluded_cols = PROTECTED_COLS + ["ID", TARGET_COL, "sex", "marr", "age_band"]
base_features = [col for col in df.columns if col not in excluded_cols]

train_df, temp_df = train_test_split(df, test_size=0.4, stratify=df[TARGET_COL], random_state=0)
valid_df, test_df = train_test_split(
    temp_df, test_size=0.5, stratify=temp_df[TARGET_COL], random_state=0
)


def evaluate_model(model_name, feature_cols):
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=200,
        max_leaf_nodes=8,
        min_samples_leaf=100,
        l2_regularization=1.0,
        random_state=0,
    ).fit(train_df[feature_cols], train_df[TARGET_COL])

    valid_scores = model.predict_proba(valid_df[feature_cols])[:, 1]
    test_scores = model.predict_proba(test_df[feature_cols])[:, 1]
    threshold = np.quantile(valid_scores, 1 - train_df[TARGET_COL].mean())
    scored_df = test_df.assign(p=test_scores, flag=(test_scores >= threshold).astype(int))
    print(
        model_name,
        "overall test AUC",
        round(roc_auc_score(scored_df[TARGET_COL], scored_df["p"]), 4),
        "flag rate",
        round(scored_df["flag"].mean(), 3),
    )

    rows = []
    for attr in ["sex", "age_band", "marr"]:
        for group_name, group_df in scored_df.groupby(attr):
            rows.append(
                {
                    "model": model_name,
                    "attr": attr,
                    "group": group_name,
                    "n": len(group_df),
                    "default_rate": round(group_df[TARGET_COL].mean(), 3),
                    "mean_pred": round(group_df["p"].mean(), 3),
                    "flag_rate": round(group_df["flag"].mean(), 3),
                    "fpr": round(group_df.loc[group_df[TARGET_COL] == 0, "flag"].mean(), 3),
                    "auc": round(roc_auc_score(group_df[TARGET_COL], group_df["p"]), 3),
                }
            )
    return rows


rows_without = evaluate_model("without_protected", base_features)
rows_with = evaluate_model("with_protected", base_features + PROTECTED_COLS)
results_df = pd.DataFrame(rows_without + rows_with)
results_df.to_csv(ROOT / "results/fairness_uci_groups.csv", index=False)
print(results_df.to_string(index=False))
