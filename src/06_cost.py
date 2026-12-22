"""Select validation-optimal PD approval cutoffs across a margin x LGD grid.

Inputs:
    data/cohort.parquet (via src.features.load)
    data/preds.parquet

Outputs:
    results/cost_threshold.csv
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd

from src.features import ROOT, load  # noqa: E402

df = load()
df["q"] = df["issue_d"].dt.to_period("Q").astype(str)
recent_df = df[df["q"] >= "2014Q1"]
print(pd.crosstab(recent_df["q"], recent_df["initial_list_status"], normalize="index").round(3).to_string())
print(recent_df.groupby("q")["mort_acc"].apply(lambda series: round(series.isna().mean(), 3)).to_string())

valid_df = df[df["split"] == "valid"]
test_df = df[df["split"] == "test"]
preds_df = pd.read_parquet(ROOT / "data/preds.parquet")
valid_preds = preds_df[preds_df["split"] == "valid"]
test_preds = preds_df[preds_df["split"] == "test"]
assert len(valid_preds) == len(valid_df) and len(test_preds) == len(test_df)
assert (valid_preds["bad"].values == valid_df["bad"].values).all()
assert (test_preds["bad"].values == test_df["bad"].values).all()


def loan_value(y_true, loan_amnt, margin, lgd):
    return np.where(y_true == 1, -lgd, margin) * loan_amnt


def best_cutoff(scores, y_true, loan_amnt, margin, lgd):
    order = np.argsort(scores)
    cum_profit = np.cumsum(loan_value(y_true, loan_amnt, margin, lgd)[order])
    best_idx = int(np.argmax(cum_profit))
    return float(scores[order][best_idx]) if cum_profit[best_idx] > 0 else -np.inf


rows = []
valid_y = valid_df["bad"].values
valid_amnt = valid_df["loan_amnt"].values
valid_scores = valid_preds["p_platt"].values
test_y = test_df["bad"].values
test_amnt = test_df["loan_amnt"].values
test_scores = test_preds["p_platt"].values

for margin in [0.05, 0.10, 0.15]:
    for lgd in [0.5, 0.6, 0.7, 0.8]:
        cutoff = best_cutoff(valid_scores, valid_y, valid_amnt, margin, lgd)
        approved = test_scores <= cutoff
        test_values = loan_value(test_y, test_amnt, margin, lgd)
        rows.append(
            {
                "m": margin,
                "L": lgd,
                "breakeven_p": round(margin / (margin + lgd), 3),
                "cut_valid": round(cutoff, 3),
                "approve_rate_test": round(float(approved.mean()), 3),
                "bad_rate_approved": round(float(test_y[approved].mean()), 3) if approved.any() else None,
                "profit_per_$_applied_model": round(float(test_values[approved].sum() / test_amnt.sum()), 4),
                "profit_per_$_applied_all": round(float(test_values.sum() / test_amnt.sum()), 4),
            }
        )

cost_df = pd.DataFrame(rows)
cost_df.to_csv(ROOT / "results/cost_threshold.csv", index=False)
print(cost_df.to_string(index=False))

