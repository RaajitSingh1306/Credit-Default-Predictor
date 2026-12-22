"""Benchmarks for the headline claims, from saved predictions (no refit).

1. Paired bootstrap 95% intervals for test AUC and for AUC differences
   (calibrated-GBM vs lender interest rate, vs FICO alone).
2. Cost-cutoff policies compared on the same test loans: the GBM, the lender's own
   interest rate, FICO alone, and approve-all. Each cutoff is chosen on valid only.

Inputs:
    data/cohort.parquet (via src.features.load)
    data/preds.parquet

Outputs:
    results/benchmarks.json
    results/benchmarks_cost.csv
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.features import ROOT, load  # noqa: E402

N_BOOTSTRAP = 500
SEED = 0

df = load()
valid_df = df[df["split"] == "valid"]
test_df = df[df["split"] == "test"]
preds_df = pd.read_parquet(ROOT / "data/preds.parquet")
valid_preds = preds_df[preds_df["split"] == "valid"]
test_preds = preds_df[preds_df["split"] == "test"]
assert len(valid_preds) == len(valid_df) and len(test_preds) == len(test_df)
assert (valid_preds["bad"].values == valid_df["bad"].values).all()
assert (test_preds["bad"].values == test_df["bad"].values).all()

y_test = test_df["bad"].values
test_scores = {
    "gbm": test_preds["p_platt"].values,
    "lender_int_rate": test_df["int_rate"].values.astype(float),
    "fico_alone": -test_df["fico_range_low"].values.astype(float),
}
valid_scores = {
    "gbm": valid_preds["p_platt"].values,
    "lender_int_rate": valid_df["int_rate"].values.astype(float),
    "fico_alone": -valid_df["fico_range_low"].values.astype(float),
}

rng = np.random.default_rng(SEED)
boot_aucs = {name: [] for name in test_scores}
for _ in range(N_BOOTSTRAP):
    idx = rng.integers(0, len(y_test), len(y_test))
    for name, scores in test_scores.items():
        boot_aucs[name].append(roc_auc_score(y_test[idx], scores[idx]))
boot_aucs = {name: np.array(vals) for name, vals in boot_aucs.items()}


def ci95(values):
    return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]


summary = {
    "bootstrap_resamples": N_BOOTSTRAP,
    "seed": SEED,
    "n_test": int(len(y_test)),
    "auc": {},
    "auc_diff": {},
}
for name, scores in test_scores.items():
    summary["auc"][name] = {
        "point": round(float(roc_auc_score(y_test, scores)), 4),
        "ci95": ci95(boot_aucs[name]),
    }
for model_a, model_b in [("gbm", "lender_int_rate"), ("gbm", "fico_alone")]:
    diff_vals = boot_aucs[model_a] - boot_aucs[model_b]
    summary["auc_diff"][f"{model_a}_minus_{model_b}"] = {
        "point": round(summary["auc"][model_a]["point"] - summary["auc"][model_b]["point"], 4),
        "ci95": ci95(diff_vals),
        "excludes_zero": bool(np.percentile(diff_vals, 2.5) > 0 or np.percentile(diff_vals, 97.5) < 0),
    }


def loan_value(y_true, loan_amnt, margin, lgd):
    return np.where(y_true == 1, -lgd, margin) * loan_amnt


def best_cutoff(scores, y_true, loan_amnt, margin, lgd):
    order = np.argsort(scores, kind="stable")
    cum_profit = np.cumsum(loan_value(y_true, loan_amnt, margin, lgd)[order])
    best_idx = int(np.argmax(cum_profit))
    return float(scores[order][best_idx]) if cum_profit[best_idx] > 0 else -np.inf


y_valid = valid_df["bad"].values
valid_amnt = valid_df["loan_amnt"].values
test_amnt = test_df["loan_amnt"].values

rows = []
for margin in [0.05, 0.10, 0.15]:
    for lgd in [0.5, 0.6, 0.7, 0.8]:
        test_values = loan_value(y_test, test_amnt, margin, lgd)
        row = {"m": margin, "L": lgd, "approve_all": round(float(test_values.sum() / test_amnt.sum()), 4)}
        for name in test_scores:
            cutoff = best_cutoff(valid_scores[name], y_valid, valid_amnt, margin, lgd)
            approved = test_scores[name] <= cutoff
            row[f"{name}_approve_rate"] = round(float(approved.mean()), 3)
            row[f"{name}_profit"] = round(float(test_values[approved].sum() / test_amnt.sum()), 4)
        rows.append(row)

cost_df = pd.DataFrame(rows)
cost_df.to_csv(ROOT / "results/benchmarks_cost.csv", index=False)
summary["cost_grid_wins"] = {
    name: int((cost_df[f"{name}_profit"] > cost_df["gbm_profit"]).sum())
    for name in ["lender_int_rate", "fico_alone"]
}
with open(ROOT / "results/benchmarks.json", "w", encoding="utf-8") as file_handle:
    json.dump(summary, file_handle, indent=2)
print(json.dumps(summary, indent=2))
print(cost_df.to_string(index=False))
