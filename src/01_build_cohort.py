"""Build the resolved 36-month Lending Club cohort and time-based splits.

Inputs:
    accepted_2007_to_2018Q4.csv (in data/ or project root)

Outputs:
    data/cohort.parquet
    results/cohort_summary.json
    results/vintage_table.csv
    results/feature_nulls.csv
    results/feature_decisions.csv
    results/baseline_lc_grade.json
"""
import json
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from src.features import ROOT  # noqa: E402

SRC_PATH = (
    ROOT / "data/accepted_2007_to_2018Q4.csv"
    if (ROOT / "data/accepted_2007_to_2018Q4.csv").exists()
    else ROOT / "accepted_2007_to_2018Q4.csv"
)
FEATURE_INPUT_COLS = [
    "loan_amnt",
    "installment",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "purpose",
    "addr_state",
    "dti",
    "delinq_2yrs",
    "earliest_cr_line",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "initial_list_status",
    "application_type",
    "mort_acc",
    "pub_rec_bankruptcies",
]
BENCHMARK_COLS = ["grade", "sub_grade", "int_rate"]
SPLITS = {
    "train": ("2012-01-01", "2014-12-31"),
    "valid": ("2015-01-01", "2015-06-30"),
    "test": ("2015-07-01", "2015-12-31"),
}

os.makedirs(ROOT / "data", exist_ok=True)
os.makedirs(ROOT / "results", exist_ok=True)

header_cols = list(pd.read_csv(SRC_PATH, nrows=0).columns)
missing_cols = [col for col in FEATURE_INPUT_COLS + BENCHMARK_COLS if col not in header_cols]
assert not missing_cols, missing_cols

df = pd.read_csv(
    SRC_PATH,
    usecols=["issue_d", "loan_status", "term"] + FEATURE_INPUT_COLS + BENCHMARK_COLS,
    low_memory=False,
)
summary = {"rows_raw": len(df)}

df = df.dropna(subset=["issue_d", "loan_status", "term"])
summary["after_blank_drop"] = len(df)

df = df[df["term"].str.strip() == "36 months"]
summary["after_36m"] = len(df)

df = df[~df["loan_status"].str.startswith("Does not meet")]
summary["after_policy_drop"] = len(df)

df["issue_d"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
df["bad"] = df["loan_status"].isin(["Charged Off", "Default"]).astype(int)
df["resolved"] = df["bad"].eq(1) | df["loan_status"].eq("Fully Paid")
df["q"] = df["issue_d"].dt.to_period("Q").astype(str)

vintage_table = df.groupby("q").agg(
    n=("bad", "size"),
    unresolved_share=("resolved", lambda col: round(1 - col.mean(), 4)),
)
vintage_table["bad_rate_resolved"] = df[df["resolved"]].groupby("q")["bad"].mean().round(4)
vintage_table.to_csv(ROOT / "results/vintage_table.csv")

df = df[df["resolved"]]
summary["after_unresolved_drop"] = len(df)
assert summary["after_unresolved_drop"] == 1020768, summary["after_unresolved_drop"]

split_masks = [
    (df["issue_d"] >= pd.Timestamp(start_date)) & (df["issue_d"] <= pd.Timestamp(end_date))
    for start_date, end_date in SPLITS.values()
]
df["split"] = np.select(split_masks, list(SPLITS), default="")
df = df[df["split"] != ""]

summary["splits"] = {}
for split_name, (start_date, end_date) in SPLITS.items():
    split_mask = df["split"] == split_name
    summary["splits"][split_name] = {
        "from": start_date,
        "to": end_date,
        "n": int(split_mask.sum()),
        "bad_rate": round(float(df.loc[split_mask, "bad"].mean()), 4),
    }

for split_name, expected_n in {"train": 306462, "valid": 120790, "test": 162236}.items():
    assert summary["splits"][split_name]["n"] == expected_n, (
        split_name,
        summary["splits"][split_name]["n"],
        expected_n,
    )

with open(ROOT / "results/cohort_summary.json", "w", encoding="utf-8") as file_handle:
    json.dump(summary, file_handle, indent=2)

df = df.drop(columns=["loan_status", "term", "resolved", "q"])
df.to_parquet(ROOT / "data/cohort.parquet", index=False)

train_df = df[df["split"] == "train"]
pd.DataFrame(
    {
        "null_share_train": train_df.isna().mean().round(4),
        "n_unique": train_df.nunique(),
        "dtype": train_df.dtypes.astype(str),
    }
).to_csv(ROOT / "results/feature_nulls.csv")

feature_decisions = [
    ("application_type", "drop", "constant in train"),
    ("installment", "drop", "with loan_amnt and fixed term it reveals int_rate"),
    ("fico_range_high", "drop", "fico_range_low + 4"),
    ("addr_state", "drop", "geographic proxy"),
    ("zip_code", "drop", "geographic proxy, not loaded"),
    ("issue_d", "split only", "not a feature"),
    ("grade", "benchmark only", "lender underwriting output"),
    ("sub_grade", "benchmark only", "lender underwriting output"),
    ("int_rate", "benchmark only", "lender underwriting output"),
    (
        "mths_since_last_record",
        "transform",
        "85% null -> record_recency = 1/(1+mths), 0 if null (monotonic +1)",
    ),
    (
        "mths_since_last_delinq",
        "transform",
        "53% null -> delinq_recency = 1/(1+mths), 0 if null (monotonic +1)",
    ),
    ("emp_length", "keep, missing bin", "5% null"),
    ("mort_acc", "keep, missing bin", "2% null"),
    ("revol_util", "keep, missing bin", "0.06% null"),
    ("earliest_cr_line", "transform", "credit history months at issue_d"),
    ("loan_amnt", "keep, add loan_amnt/annual_inc", "rate does not enter ratio"),
    ("initial_list_status", "drop", "listing mix shift (PSI 0.42 to test) and IV 0.0009"),
]
pd.DataFrame(feature_decisions, columns=["column", "decision", "reason"]).to_csv(
    ROOT / "results/feature_decisions.csv", index=False
)

df["sub_grade_ord"] = df["sub_grade"].astype("category").cat.codes
df["neg_fico"] = -df["fico_range_low"]
baseline_results = {
    "env": {
        "python": sys.version.split()[0],
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
    }
}
for split_name in ["valid", "test"]:
    split_df = df[df["split"] == split_name]
    for score_col in ["int_rate", "sub_grade_ord", "neg_fico"]:
        auc = roc_auc_score(split_df["bad"], split_df[score_col])
        ks = ks_2samp(
            split_df.loc[split_df["bad"] == 1, score_col],
            split_df.loc[split_df["bad"] == 0, score_col],
        ).statistic
        baseline_results[f"{split_name}_{score_col}"] = {
            "auc": round(auc, 4),
            "gini": round(2 * auc - 1, 4),
            "ks": round(float(ks), 4),
        }

with open(ROOT / "results/baseline_lc_grade.json", "w", encoding="utf-8") as file_handle:
    json.dump(baseline_results, file_handle, indent=2)

print(json.dumps(summary, indent=2))
print(json.dumps(baseline_results, indent=2))
