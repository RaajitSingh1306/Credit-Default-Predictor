"""Fit the Weight-of-Evidence (WoE) logistic regression scorecard baseline.

Inputs:
    data/cohort.parquet

Outputs:
    results/iv_table.csv
    results/scorecard_coefs.csv
    results/scorecard.json
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.features import ROOT  # noqa: E402

NUMERIC_COLS = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "inq_last_6mths",
    "mths_since_last_delinq",
    "mths_since_last_record",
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


def assign_bin_keys(series, bin_spec, is_numeric):
    if is_numeric:
        codes = pd.cut(series, bin_spec, labels=False, include_lowest=True)
        labels = np.where(
            codes.isna(),
            "Missing",
            codes.astype("float").fillna(0).astype(int).astype(str),
        )
        return pd.Series(labels, index=series.index)
    filled = series.astype("object").fillna("Missing")
    return filled.where(filled.isin(bin_spec), "Other")


def main():
    df = pd.read_parquet(ROOT / "data/cohort.parquet")
    earliest_cr = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    df["cr_hist_months"] = (df["issue_d"] - earliest_cr).dt.days / 30.44
    df["loan_to_inc"] = df["loan_amnt"] / df["annual_inc"].replace(0, np.nan)
    invalid_dti = (df["dti"] < 0) | (df["dti"] > 100)
    print("dti set to NaN:", int(invalid_dti.sum()))
    df.loc[invalid_dti, "dti"] = np.nan

    train_df = df[df["split"] == "train"]
    bin_specs, woe_maps, iv_rows = {}, {}, []
    for col in NUMERIC_COLS + CATEGORICAL_COLS:
        is_numeric = col in NUMERIC_COLS
        if is_numeric:
            edges = np.unique(train_df[col].quantile(np.linspace(0, 1, 11)).dropna().values)
            if len(edges) < 3:
                edges = np.array([0.0, 1.0])
            edges = edges.astype(float)
            edges[0] = -np.inf
            edges[-1] = np.inf
            bin_specs[col] = edges
        else:
            value_shares = train_df[col].astype("object").fillna("Missing").value_counts(normalize=True)
            bin_specs[col] = set(value_shares[value_shares >= 0.01].index) | {"Missing"}

        bin_keys = assign_bin_keys(train_df[col], bin_specs[col], is_numeric)
        grouped = pd.DataFrame({"k": bin_keys, "y": train_df["bad"]}).groupby("k")["y"].agg(["sum", "count"])
        total_bad = grouped["sum"].sum()
        total_good = (grouped["count"] - grouped["sum"]).sum()
        n_bins = len(grouped)
        bad_share = (grouped["sum"] + 0.5) / (total_bad + 0.5 * n_bins)
        good_share = (grouped["count"] - grouped["sum"] + 0.5) / (total_good + 0.5 * n_bins)
        woe = np.log(bad_share / good_share)
        woe_maps[col] = woe.to_dict()
        iv_rows.append((col, float(((bad_share - good_share) * woe).sum()), n_bins))

    iv_df = pd.DataFrame(iv_rows, columns=["feature", "iv", "n_bins"]).sort_values("iv", ascending=False)
    iv_df.to_csv(ROOT / "results/iv_table.csv", index=False)
    print(iv_df.round(4).to_string(index=False))

    def woe_frame(split_df):
        return pd.DataFrame(
            {
                col: assign_bin_keys(split_df[col], bin_specs[col], col in NUMERIC_COLS)
                .map(woe_maps[col])
                .fillna(0.0)
                for col in NUMERIC_COLS + CATEGORICAL_COLS
            }
        )

    X_train = woe_frame(train_df)
    model = LogisticRegression(C=1.0, max_iter=2000).fit(X_train, train_df["bad"])
    coefs = pd.Series(model.coef_[0], index=X_train.columns)
    coefs.to_csv(ROOT / "results/scorecard_coefs.csv", header=["coef"])
    print(
        "negative coefs (WoE is bad/good so these are unexpected):",
        coefs[coefs < 0].round(3).to_dict(),
    )

    metrics = {
        "env": {
            "python": sys.version.split()[0],
            "pandas": pd.__version__,
            "sklearn": sklearn.__version__,
        }
    }
    for split_name in ["train", "valid", "test"]:
        split_df = df[df["split"] == split_name]
        probs = model.predict_proba(woe_frame(split_df))[:, 1]
        auc = roc_auc_score(split_df["bad"], probs)
        ks = ks_2samp(
            probs[split_df["bad"].values == 1],
            probs[split_df["bad"].values == 0],
        ).statistic
        metrics[split_name] = {
            "auc": round(auc, 4),
            "gini": round(2 * auc - 1, 4),
            "ks": round(float(ks), 4),
        }

    with open(ROOT / "results/scorecard.json", "w", newline="", encoding="utf-8") as file_handle:
        json.dump(metrics, file_handle, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

