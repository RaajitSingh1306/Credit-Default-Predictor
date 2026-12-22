"""Check missing-vs-present bad rates and recency PD monotonicity in the served API.

Inputs:
    data/cohort.parquet
    models/credit_pd.joblib (loaded via app.api)

Outputs:
    results/missing_field_check.json
"""
import importlib
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd

from app import api as credit_api  # noqa: E402
from src.features import ROOT  # noqa: E402

importlib.reload(credit_api)

df = pd.read_parquet(ROOT / "data/cohort.parquet")
train_df = df[df["split"] == "train"]
output = {
    "missing_vs_present_train": {},
    "home_ownership_train": {},
    "pd_sweep_typical_applicant": {},
    "monotonic_ok": {},
}

for col in ["mths_since_last_delinq", "mths_since_last_record"]:
    is_missing = train_df[col].isna()
    output["missing_vs_present_train"][col] = {
        "missing_share": round(float(is_missing.mean()), 3),
        "bad_rate_missing": round(float(train_df.loc[is_missing, "bad"].mean()), 4),
        "bad_rate_present": round(float(train_df.loc[~is_missing, "bad"].mean()), 4),
    }

home_stats = train_df.groupby("home_ownership")["bad"].agg(["mean", "size"])
output["home_ownership_train"] = {
    str(category): {"bad_rate": round(float(row["mean"]), 4), "n": int(row["size"])}
    for category, row in home_stats.iterrows()
}

SAMPLE_PAYLOAD = {
    "loan_amnt": 12000,
    "annual_inc": 55000,
    "fico_range_low": 690,
    "dti": 18.0,
    "delinq_2yrs": 0,
    "inq_last_6mths": 1,
    "mths_since_last_delinq": None,
    "mths_since_last_record": None,
    "open_acc": 9,
    "pub_rec": 0,
    "revol_bal": 9500,
    "revol_util": 45.0,
    "total_acc": 20,
    "mort_acc": 1,
    "pub_rec_bankruptcies": 0,
    "cr_hist_months": 150,
    "emp_length": "5 years",
    "home_ownership": "RENT",
    "verification_status": "Verified",
    "purpose": "debt_consolidation",
}

sweep_grids = [
    ("mths_since_last_delinq", [None, 6, 12, 24, 36, 60, 96]),
    ("mths_since_last_record", [None, 6, 24, 60, 100]),
]
for col, values in sweep_grids:
    sweep = {}
    for val in values:
        features_df = credit_api.build(dict(SAMPLE_PAYLOAD, **{col: val}))
        sweep[str(val)] = round(float(credit_api.calibrated(features_df)[0]), 4)
    output["pd_sweep_typical_applicant"][col] = sweep
    # Ordered from least risk (None, then oldest, ..., most recent): PD must be non-decreasing
    non_null_desc = sorted([val for val in values if val is not None], reverse=True)
    ordered_pds = [sweep["None"]] + [sweep[str(val)] for val in non_null_desc]
    is_monotonic = all(
        ordered_pds[idx] <= ordered_pds[idx + 1] + 1e-6 for idx in range(len(ordered_pds) - 1)
    )
    output["monotonic_ok"][col] = bool(is_monotonic)
    assert is_monotonic, f"Non-monotonic PD sweep for {col}: {sweep}"

with open(ROOT / "results/missing_field_check.json", "w", encoding="utf-8") as file_handle:
    json.dump(output, file_handle, indent=2)
print(json.dumps(output, indent=2))
