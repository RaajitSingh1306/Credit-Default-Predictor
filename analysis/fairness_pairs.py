"""Compute bootstrapped pairwise fairness gaps on the UCI credit-card dataset.

Inputs:
    data/UCI_Credit_Card.csv

Outputs:
    results/fairness_uci_pairs.csv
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
model = HistGradientBoostingClassifier(
    learning_rate=0.05,
    max_iter=200,
    max_leaf_nodes=8,
    min_samples_leaf=100,
    l2_regularization=1.0,
    random_state=0,
).fit(train_df[base_features], train_df[TARGET_COL])

valid_scores = model.predict_proba(valid_df[base_features])[:, 1]
test_scores = model.predict_proba(test_df[base_features])[:, 1]
threshold = np.quantile(valid_scores, 1 - train_df[TARGET_COL].mean())
scored_df = test_df.reset_index(drop=True)
flags = (test_scores >= threshold).astype(int)
y_test = scored_df[TARGET_COL].values
print("check: AUC", round(roc_auc_score(y_test, test_scores), 4), "flag rate", round(flags.mean(), 3))

GROUP_PAIRS = [
    ("sex", "male", "female"),
    ("age_band", "<30", "30-39"),
    ("age_band", "40-49", "30-39"),
    ("age_band", "50+", "30-39"),
    ("marr", "single", "married"),
]


def pairwise_diffs(group_values, y_true, flagged, group_a, group_b):
    mask_a = group_values == group_a
    mask_b = group_values == group_b
    default_diff = y_true[mask_a].mean() - y_true[mask_b].mean()
    flag_diff = flagged[mask_a].mean() - flagged[mask_b].mean()
    fpr_diff = flagged[mask_a & (y_true == 0)].mean() - flagged[mask_b & (y_true == 0)].mean()
    return default_diff, flag_diff, fpr_diff


rng = np.random.default_rng(0)
n_rows = len(scored_df)
rows = []
for attr, group_name, ref_name in GROUP_PAIRS:
    group_values = scored_df[attr].values
    point_est = pairwise_diffs(group_values, y_test, flags, group_name, ref_name)
    boot_samples = np.array(
        [
            pairwise_diffs(group_values[idx], y_test[idx], flags[idx], group_name, ref_name)
            for idx in (rng.integers(0, n_rows, n_rows) for _ in range(1000))
        ]
    )
    for metric_idx, metric_name in enumerate(["default_rate", "flag_rate", "fpr"]):
        rows.append(
            {
                "attr": attr,
                "group": group_name,
                "ref": ref_name,
                "n_group": int((group_values == group_name).sum()),
                "n_ref": int((group_values == ref_name).sum()),
                "metric": metric_name,
                "diff": round(point_est[metric_idx], 4),
                "ci_lo": round(np.percentile(boot_samples[:, metric_idx], 2.5), 4),
                "ci_hi": round(np.percentile(boot_samples[:, metric_idx], 97.5), 4),
            }
        )

results_df = pd.DataFrame(rows)
results_df.to_csv(ROOT / "results/fairness_uci_pairs.csv", index=False)
print(results_df.to_string(index=False))
