"""Shared feature definitions, recency encoding, and cohort loading utilities.

Inputs:
    data/cohort.parquet

Outputs:
    In-memory DataFrame with engineered numeric features and train-fitted
    categorical integer encodings (`*_c`).
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

NUMERIC_COLS = [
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
CATEGORICAL_COLS = ["emp_length", "home_ownership", "verification_status", "purpose"]
ENCODED_CAT_COLS = [f"{col}_c" for col in CATEGORICAL_COLS]
FEATURE_COLS = NUMERIC_COLS + ENCODED_CAT_COLS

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


def encode_recency(series):
    numeric = pd.to_numeric(series, errors="coerce")
    if isinstance(numeric, pd.Series):
        recency = pd.Series(0.0, index=numeric.index, dtype=float)
        present_mask = numeric.notna()
        recency.loc[present_mask] = 1.0 / (
            1.0 + np.clip(numeric.loc[present_mask].astype(float), 0.0, None)
        )
        return recency
    if numeric is None or pd.isna(numeric):
        return 0.0
    return float(1.0 / (1.0 + max(float(numeric), 0.0)))


def monotonic_for(features):
    return [MONO_MAP.get(feat, 0) for feat in features]


def load():
    df = pd.read_parquet(ROOT / "data/cohort.parquet")
    earliest_cr = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    df["cr_hist_months"] = (df["issue_d"] - earliest_cr).dt.days / 30.44
    df["loan_to_inc"] = df["loan_amnt"] / df["annual_inc"].replace(0, np.nan)
    df.loc[(df["dti"] < 0) | (df["dti"] > 100), "dti"] = np.nan
    df["delinq_recency"] = encode_recency(df["mths_since_last_delinq"])
    df["record_recency"] = encode_recency(df["mths_since_last_record"])

    train_df = df[df["split"] == "train"]
    for col in CATEGORICAL_COLS:
        train_vals = train_df[col].astype("object").fillna("Missing")
        category_map = {val: idx for idx, val in enumerate(sorted(train_vals.unique()))}
        fallback = category_map.get("Missing", category_map[train_vals.mode().iloc[0]])
        encoded_col = f"{col}_c"
        df[encoded_col] = (
            df[col].astype("object").fillna("Missing").map(category_map).fillna(fallback).astype(int)
        )
    return df.copy()
