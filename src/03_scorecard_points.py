"""scorecard_points.py - Convert the WoE logistic scorecard into standard points (Base=600, PDO=20)."""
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

NUM = [
    "loan_amnt", "annual_inc", "dti", "delinq_2yrs", "fico_range_low", "inq_last_6mths",
    "mths_since_last_delinq", "mths_since_last_record", "open_acc", "pub_rec", "revol_bal",
    "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies", "cr_hist_months", "loan_to_inc",
]
CAT = ["emp_length", "home_ownership", "verification_status", "purpose"]


def keys(s, spec, num):
    if num:
        codes = pd.cut(s, spec, labels=False, include_lowest=True)
        return pd.Series(
            np.where(codes.isna(), "Missing", codes.astype("float").fillna(0).astype(int).astype(str)),
            index=s.index,
        )
    s2 = s.astype("object").fillna("Missing")
    return s2.where(s2.isin(spec), "Other")


def bin_label(spec, k, num):
    if not num or k == "Missing":
        return str(k)
    idx = int(k)
    lo, hi = spec[idx], spec[idx + 1]
    lo_s = "-inf" if np.isneginf(lo) else f"{lo:.2f}"
    hi_s = "+inf" if np.isposinf(hi) else f"{hi:.2f}"
    return f"({lo_s}, {hi_s}]"


def main():
    d = pd.read_parquet(ROOT / "data/cohort.parquet")
    cr = pd.to_datetime(d["earliest_cr_line"], format="%b-%Y", errors="coerce")
    d["cr_hist_months"] = (d["issue_d"] - cr).dt.days / 30.44
    d["loan_to_inc"] = d["loan_amnt"] / d["annual_inc"].replace(0, np.nan)
    d.loc[(d["dti"] < 0) | (d["dti"] > 100), "dti"] = np.nan

    tr = d[d["split"] == "train"]
    specs, woes = {}, {}
    for c in NUM + CAT:
        num = c in NUM
        if num:
            e = np.unique(tr[c].quantile(np.linspace(0, 1, 11)).dropna().values)
            if len(e) < 3:
                e = np.array([0.0, 1.0])
            e = e.astype(float)
            e[0], e[-1] = -np.inf, np.inf
            specs[c] = e
        else:
            vc = tr[c].astype("object").fillna("Missing").value_counts(normalize=True)
            specs[c] = set(vc[vc >= 0.01].index) | {"Missing"}
        g = pd.DataFrame({"k": keys(tr[c], specs[c], num), "y": tr["bad"]}).groupby("k")["y"].agg(["sum", "count"])
        B, G, nb = g["sum"].sum(), (g["count"] - g["sum"]).sum(), len(g)
        bad = (g["sum"] + 0.5) / (B + 0.5 * nb)
        good = (g["count"] - g["sum"] + 0.5) / (G + 0.5 * nb)
        woes[c] = np.log(bad / good).to_dict()

    def woe_frame(x):
        return pd.DataFrame({c: keys(x[c], specs[c], c in NUM).map(woes[c]).fillna(0.0) for c in NUM + CAT})

    Xtr = woe_frame(tr)
    m = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, tr["bad"])
    coefs = pd.Series(m.coef_[0], index=Xtr.columns)
    intercept = float(m.intercept_[0])

    # Standard PDO scaling: Score = offset - factor * (intercept + sum(beta_i * woe_i))
    # Every +PDO points doubles good:bad odds (reduces bad:good odds by half)
    factor = PDO / np.log(2.0)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    n_feat = len(NUM + CAT)
    base_points = offset - factor * intercept

    pt_rows = []
    for c in NUM + CAT:
        num = c in NUM
        beta = float(coefs[c])
        for k, w in sorted(woes[c].items(), key=lambda kv: (kv[0] == "Missing", kv[0])):
            # Points contribution for this bin (base_points / n_feat + feature bin contribution)
            bin_pts = -factor * beta * float(w)
            pt_rows.append(
                {
                    "feature": c,
                    "bin_key": str(k),
                    "bin_label": bin_label(specs[c], k, num),
                    "woe": round(float(w), 4),
                    "coef": round(beta, 4),
                    "points": round(bin_pts, 2),
                }
            )
    pt_df = pd.DataFrame(pt_rows)
    pt_df.to_csv(ROOT / "results/scorecard_points_table.csv", index=False)

    # Score test cohort
    te = d[d["split"] == "test"].copy()
    Xte = woe_frame(te)
    log_odds_bad = intercept + Xte.to_numpy() @ coefs.to_numpy()
    te["score"] = np.round(offset - factor * log_odds_bad, 1)
    te["pd_scorecard"] = m.predict_proba(Xte)[:, 1]

    # Higher score = lower risk, so AUC on -score equals AUC on pd_scorecard
    auc = roc_auc_score(te["bad"], -te["score"])
    ks = ks_2samp(te.loc[te["bad"] == 1, "score"], te.loc[te["bad"] == 0, "score"]).statistic

    te["score_decile"] = pd.qcut(te["score"], 10, duplicates="drop")
    dec_rows = []
    for dec, g in te.groupby("score_decile", observed=False):
        dec_rows.append(
            {
                "score_band": str(dec),
                "loans": int(len(g)),
                "defaults": int(g["bad"].sum()),
                "bad_rate": round(float(g["bad"].mean()), 4),
                "mean_pd": round(float(g["pd_scorecard"].mean()), 4),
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
            "n_features": n_feat,
        },
        "test_metrics": {
            "rows": int(len(te)),
            "auc": round(float(auc), 4),
            "gini": round(float(2 * auc - 1), 4),
            "ks": round(float(ks), 4),
            "score_min": float(te["score"].min()),
            "score_median": float(te["score"].median()),
            "score_max": float(te["score"].max()),
        },
        "test_deciles": dec_rows,
    }
    with open(ROOT / "results/scorecard_points_summary.json", "w", encoding="utf-8", newline="") as f:
        json.dump(summary, f, indent=2)
    print(f"Scorecard points (Base={BASE_SCORE}, PDO={PDO}): test AUC={summary['test_metrics']['auc']} KS={summary['test_metrics']['ks']} range=[{summary['test_metrics']['score_min']}, {summary['test_metrics']['score_max']}]")


if __name__ == "__main__":
    main()
