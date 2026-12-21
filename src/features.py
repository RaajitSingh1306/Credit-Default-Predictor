from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

NUM = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "inq_last_6mths",
    "delinq_recency",
    "record_recency",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "mort_acc",
    "pub_rec_bankruptcies",
    "cr_hist_months",
    "loan_to_inc",
]
CAT = ["emp_length", "home_ownership", "verification_status", "purpose"]
FEATS = NUM + [c + "_c" for c in CAT]
CATS = [c + "_c" for c in CAT]

MONO_MAP = {
    "fico_range_low": -1,
    "dti": 1,
    "delinq_2yrs": 1,
    "inq_last_6mths": 1,
    "delinq_recency": 1,
    "record_recency": 1,
    "pub_rec": 1,
    "pub_rec_bankruptcies": 1,
    "loan_to_inc": 1,
}


def encode_recency(s):
    arr = pd.to_numeric(s, errors="coerce")
    if isinstance(arr, pd.Series):
        out = pd.Series(0.0, index=arr.index, dtype=float)
        mask = arr.notna()
        out.loc[mask] = 1.0 / (1.0 + np.clip(arr.loc[mask].astype(float), 0.0, None))
        return out
    if arr is None or pd.isna(arr):
        return 0.0
    return float(1.0 / (1.0 + max(float(arr), 0.0)))


def monotonic_for(feats):
    return [MONO_MAP.get(f, 0) for f in feats]


def load():
    d = pd.read_parquet(ROOT / "data/cohort.parquet")
    cr = pd.to_datetime(d["earliest_cr_line"], format="%b-%Y", errors="coerce")
    d["cr_hist_months"] = (d["issue_d"] - cr).dt.days / 30.44
    d["loan_to_inc"] = d["loan_amnt"] / d["annual_inc"].replace(0, np.nan)
    d.loc[(d["dti"] < 0) | (d["dti"] > 100), "dti"] = np.nan
    d["delinq_recency"] = encode_recency(d["mths_since_last_delinq"])
    d["record_recency"] = encode_recency(d["mths_since_last_record"])
    tr = d[d["split"] == "train"]
    for c in CAT:
        tr_vals = tr[c].astype("object").fillna("Missing")
        mp = {v: i for i, v in enumerate(sorted(tr_vals.unique()))}
        fallback = mp.get("Missing", mp[tr_vals.mode().iloc[0]])
        d[c + "_c"] = d[c].astype("object").fillna("Missing").map(mp).fillna(fallback).astype(int)
    return d.copy()
