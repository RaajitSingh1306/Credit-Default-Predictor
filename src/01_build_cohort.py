import json, os, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np, pandas as pd, sklearn
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from src.features import ROOT  # noqa: E402

SRC = ROOT / "data/accepted_2007_to_2018Q4.csv" if (ROOT / "data/accepted_2007_to_2018Q4.csv").exists() else ROOT / "accepted_2007_to_2018Q4.csv"
F = ["loan_amnt","installment","emp_length","home_ownership","annual_inc","verification_status","purpose","addr_state","dti","delinq_2yrs","earliest_cr_line","fico_range_low","fico_range_high","inq_last_6mths","mths_since_last_delinq","mths_since_last_record","open_acc","pub_rec","revol_bal","revol_util","total_acc","initial_list_status","application_type","mort_acc","pub_rec_bankruptcies"]
B = ["grade", "sub_grade", "int_rate"]
SPLITS = {"train": ("2012-01-01", "2014-12-31"), "valid": ("2015-01-01", "2015-06-30"), "test": ("2015-07-01", "2015-12-31")}
os.makedirs(ROOT / "data", exist_ok=True)
os.makedirs(ROOT / "results", exist_ok=True)

hdr = list(pd.read_csv(SRC, nrows=0).columns)
miss = [c for c in F + B if c not in hdr]
assert not miss, miss
d = pd.read_csv(SRC, usecols=["issue_d", "loan_status", "term"] + F + B, low_memory=False)
s = {"rows_raw": len(d)}
d = d.dropna(subset=["issue_d", "loan_status", "term"])
s["after_blank_drop"] = len(d)
d = d[d["term"].str.strip() == "36 months"]
s["after_36m"] = len(d)
d = d[~d["loan_status"].str.startswith("Does not meet")]
s["after_policy_drop"] = len(d)
d["issue_d"] = pd.to_datetime(d["issue_d"], format="%b-%Y")
d["bad"] = d["loan_status"].isin(["Charged Off", "Default"]).astype(int)
d["resolved"] = d["bad"].eq(1) | d["loan_status"].eq("Fully Paid")
d["q"] = d["issue_d"].dt.to_period("Q").astype(str)
vt = d.groupby("q").agg(n=("bad", "size"), unresolved_share=("resolved", lambda x: round(1 - x.mean(), 4)))
vt["bad_rate_resolved"] = d[d["resolved"]].groupby("q")["bad"].mean().round(4)
vt.to_csv(ROOT / "results/vintage_table.csv")
d = d[d["resolved"]]
s["after_unresolved_drop"] = len(d)
assert s["after_unresolved_drop"] == 1020768, s["after_unresolved_drop"]

conds = [(d["issue_d"] >= pd.Timestamp(a)) & (d["issue_d"] <= pd.Timestamp(b)) for a, b in SPLITS.values()]
d["split"] = np.select(conds, list(SPLITS), default="")
d = d[d["split"] != ""]
s["splits"] = {k: {"from": a, "to": b, "n": int((d["split"] == k).sum()), "bad_rate": round(float(d.loc[d["split"] == k, "bad"].mean()), 4)} for k, (a, b) in SPLITS.items()}
for k, n in {"train": 306462, "valid": 120790, "test": 162236}.items():
    assert s["splits"][k]["n"] == n, (k, s["splits"][k]["n"], n)
with open(ROOT / "results/cohort_summary.json", "w", encoding="utf-8") as f:
    json.dump(s, f, indent=2)

d = d.drop(columns=["loan_status", "term", "resolved", "q"])
d.to_parquet(ROOT / "data/cohort.parquet", index=False)
tr = d[d["split"] == "train"]
pd.DataFrame({"null_share_train": tr.isna().mean().round(4), "n_unique": tr.nunique(), "dtype": tr.dtypes.astype(str)}).to_csv(ROOT / "results/feature_nulls.csv")

dec = [
 ("application_type", "drop", "constant in train"),
 ("installment", "drop", "with loan_amnt and fixed term it reveals int_rate"),
 ("fico_range_high", "drop", "fico_range_low + 4"),
 ("addr_state", "drop", "geographic proxy"),
 ("zip_code", "drop", "geographic proxy, not loaded"),
 ("issue_d", "split only", "not a feature"),
 ("grade", "benchmark only", "lender underwriting output"),
 ("sub_grade", "benchmark only", "lender underwriting output"),
 ("int_rate", "benchmark only", "lender underwriting output"),
 ("mths_since_last_record", "transform", "85% null -> record_recency = 1/(1+mths), 0 if null (monotonic +1)"),
 ("mths_since_last_delinq", "transform", "53% null -> delinq_recency = 1/(1+mths), 0 if null (monotonic +1)"),
 ("emp_length", "keep, missing bin", "5% null"),
 ("mort_acc", "keep, missing bin", "2% null"),
 ("revol_util", "keep, missing bin", "0.06% null"),
 ("earliest_cr_line", "transform", "credit history months at issue_d"),
 ("loan_amnt", "keep, add loan_amnt/annual_inc", "rate does not enter ratio"),
 ("initial_list_status", "drop", "listing mix shift (PSI 0.42 to test) and IV 0.0009"),
]
pd.DataFrame(dec, columns=["column", "decision", "reason"]).to_csv(ROOT / "results/feature_decisions.csv", index=False)

d["sub_grade_ord"] = d["sub_grade"].astype("category").cat.codes
d["neg_fico"] = -d["fico_range_low"]
out = {"env": {"python": sys.version.split()[0], "pandas": pd.__version__, "sklearn": sklearn.__version__}}
for sp in ["valid", "test"]:
    x = d[d["split"] == sp]
    for sc in ["int_rate", "sub_grade_ord", "neg_fico"]:
        auc = roc_auc_score(x["bad"], x[sc])
        ks = ks_2samp(x.loc[x["bad"] == 1, sc], x.loc[x["bad"] == 0, sc]).statistic
        out[sp + "_" + sc] = {"auc": round(auc, 4), "gini": round(2 * auc - 1, 4), "ks": round(float(ks), 4)}
with open(ROOT / "results/baseline_lc_grade.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(json.dumps(s, indent=2))
print(json.dumps(out, indent=2))
