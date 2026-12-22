"""Convert the WoE logistic scorecard into standard points (Base=600, PDO=20).

Inputs:
    data/cohort.parquet

Outputs:
    results/scorecard_points_table.csv
    results/scorecard_points_summary.json
"""
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from src.features import ROOT  # noqa: E402

BASE_SCORE = 600.0
PDO = 20.0
BASE_ODDS = 50.0  # 50:1 good:bad odds at 600 points (higher score = lower default risk)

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


def bin_label(bin_spec, bin_key, is_numeric):
    if not is_numeric or bin_key == "Missing":
        return str(bin_key)
    idx = int(bin_key)
    lo, hi = bin_spec[idx], bin_spec[idx + 1]
    lo_str = "-inf" if np.isneginf(lo) else f"{lo:.2f}"
    hi_str = "+inf" if np.isposinf(hi) else f"{hi:.2f}"
    return f"({lo_str}, {hi_str}]"


def main():
    df = pd.read_parquet(ROOT / "data/cohort.parquet")
    earliest_cr = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    df["cr_hist_months"] = (df["issue_d"] - earliest_cr).dt.days / 30.44
    df["loan_to_inc"] = df["loan_amnt"] / df["annual_inc"].replace(0, np.nan)
    df.loc[(df["dti"] < 0) | (df["dti"] > 100), "dti"] = np.nan

    train_df = df[df["split"] == "train"]
    bin_specs, woe_maps = {}, {}
    for col in NUMERIC_COLS + CATEGORICAL_COLS:
        is_numeric = col in NUMERIC_COLS
        if is_numeric:
            edges = np.unique(train_df[col].quantile(np.linspace(0, 1, 11)).dropna().values)
            if len(edges) < 3:
                edges = np.array([0.0, 1.0])
            edges = edges.astype(float)
            edges[0], edges[-1] = -np.inf, np.inf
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
        woe_maps[col] = np.log(bad_share / good_share).to_dict()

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
    intercept = float(model.intercept_[0])

    # Standard PDO scaling: Score = offset - factor * (intercept + sum(beta_i * woe_i))
    # Every +PDO points doubles good:bad odds (reduces bad:good odds by half)
    factor = PDO / np.log(2.0)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    n_features = len(NUMERIC_COLS + CATEGORICAL_COLS)
    base_points = offset - factor * intercept

    point_rows = []
    for col in NUMERIC_COLS + CATEGORICAL_COLS:
        is_numeric = col in NUMERIC_COLS
        beta = float(coefs[col])
        for bin_key, woe_val in sorted(woe_maps[col].items(), key=lambda kv: (kv[0] == "Missing", kv[0])):
            # Points contribution for this bin (base_points / n_features + feature bin contribution)
            bin_pts = -factor * beta * float(woe_val)
            point_rows.append(
                {
                    "feature": col,
                    "bin_key": str(bin_key),
                    "bin_label": bin_label(bin_specs[col], bin_key, is_numeric),
                    "woe": round(float(woe_val), 4),
                    "coef": round(beta, 4),
                    "points": round(bin_pts, 2),
                }
            )
    points_df = pd.DataFrame(point_rows)
    points_df.to_csv(ROOT / "results/scorecard_points_table.csv", index=False)

    # Score test cohort
    test_df = df[df["split"] == "test"].copy()
    X_test = woe_frame(test_df)
    log_odds_bad = intercept + X_test.to_numpy() @ coefs.to_numpy()
    test_df["score"] = np.round(offset - factor * log_odds_bad, 1)
    test_df["pd_scorecard"] = model.predict_proba(X_test)[:, 1]

    # Higher score = lower risk, so AUC on -score equals AUC on pd_scorecard
    auc = roc_auc_score(test_df["bad"], -test_df["score"])
    ks = ks_2samp(
        test_df.loc[test_df["bad"] == 1, "score"],
        test_df.loc[test_df["bad"] == 0, "score"],
    ).statistic

    test_df["score_decile"] = pd.qcut(test_df["score"], 10, duplicates="drop")
    decile_rows = []
    for decile, group in test_df.groupby("score_decile", observed=False):
        decile_rows.append(
            {
                "score_band": str(decile),
                "loans": int(len(group)),
                "defaults": int(group["bad"].sum()),
                "bad_rate": round(float(group["bad"].mean()), 4),
                "mean_pd": round(float(group["pd_scorecard"].mean()), 4),
            }
        )

    summary = {
        "scaling": {
            "base_score": BASE_SCORE,
            "pdo": PDO,
            "base_odds_good_to_bad": BASE_ODDS,
            "factor": round(float(factor), 4),
            "offset": round(float(offset), 4),
            "base_points_intercept": round(float(base_points), 2),
            "n_features": n_features,
        },
        "test_metrics": {
            "rows": int(len(test_df)),
            "auc": round(float(auc), 4),
            "gini": round(float(2 * auc - 1), 4),
            "ks": round(float(ks), 4),
            "score_min": float(test_df["score"].min()),
            "score_median": float(test_df["score"].median()),
            "score_max": float(test_df["score"].max()),
        },
        "test_deciles": decile_rows,
    }
    with open(ROOT / "results/scorecard_points_summary.json", "w", encoding="utf-8", newline="") as file_handle:
        json.dump(summary, file_handle, indent=2)
    print(
        f"Scorecard points (Base={BASE_SCORE}, PDO={PDO}): "
        f"test AUC={summary['test_metrics']['auc']} KS={summary['test_metrics']['ks']} "
        f"range=[{summary['test_metrics']['score_min']}, {summary['test_metrics']['score_max']}]"
    )


if __name__ == "__main__":
    main()
