"""Compute Population Stability Index (PSI) for features and model scores across splits.

Inputs:
    data/cohort.parquet (via src.features.load)
    data/preds.parquet

Outputs:
    results/psi_features.csv
    results/psi_score.json
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from src.features import CATEGORICAL_COLS, NUMERIC_COLS, ROOT, load  # noqa: E402

df = load()
train_df, valid_df, test_df = (df[df["split"] == split] for split in ["train", "valid", "test"])


def numeric_distribution(series, edges):
    bins = pd.cut(series, edges, labels=False, include_lowest=True)
    return bins.fillna(-1).astype(int).value_counts(normalize=True)


def compute_psi(expected_dist, actual_dist):
    all_bins = expected_dist.index.union(actual_dist.index)
    expected = expected_dist.reindex(all_bins).fillna(0) + 1e-4
    actual = actual_dist.reindex(all_bins).fillna(0) + 1e-4
    return float(((actual - expected) * np.log(actual / expected)).sum())


rows = []
for col in NUMERIC_COLS:
    edges = np.unique(train_df[col].quantile(np.linspace(0, 1, 11)).dropna().values).astype(float)
    if len(edges) < 3:
        edges = np.array([0.0, 1.0, 2.0])
    edges[0], edges[-1] = -np.inf, np.inf
    train_dist = numeric_distribution(train_df[col], edges)
    rows.append(
        (
            col,
            compute_psi(train_dist, numeric_distribution(valid_df[col], edges)),
            compute_psi(train_dist, numeric_distribution(test_df[col], edges)),
        )
    )

for col in CATEGORICAL_COLS:
    encoded_col = f"{col}_c"

    def cat_distribution(split_df, key=encoded_col):
        return split_df[key].fillna(-1).astype(int).value_counts(normalize=True)

    train_dist = cat_distribution(train_df)
    rows.append(
        (
            col,
            compute_psi(train_dist, cat_distribution(valid_df)),
            compute_psi(train_dist, cat_distribution(test_df)),
        )
    )

psi_df = pd.DataFrame(
    rows, columns=["feature", "psi_train_to_valid", "psi_train_to_test"]
).sort_values("psi_train_to_test", ascending=False)
psi_df.round(4).to_csv(ROOT / "results/psi_features.csv", index=False)
print(psi_df.round(4).to_string(index=False))

preds_df = pd.read_parquet(ROOT / "data/preds.parquet")
valid_scores = preds_df[preds_df["split"] == "valid"]["p_raw"]
test_scores = preds_df[preds_df["split"] == "test"]["p_raw"]
score_edges = np.unique(np.quantile(valid_scores, np.linspace(0, 1, 11))).astype(float)
score_edges[0], score_edges[-1] = -np.inf, np.inf
score_psi = {
    "score_psi_valid_to_test": round(
        compute_psi(
            numeric_distribution(valid_scores, score_edges),
            numeric_distribution(test_scores, score_edges),
        ),
        4,
    )
}
with open(ROOT / "results/psi_score.json", "w", newline="", encoding="utf-8") as file_handle:
    json.dump(score_psi, file_handle, indent=2)
print(score_psi)
