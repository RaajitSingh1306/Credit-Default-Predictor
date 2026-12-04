import pandas as pd, numpy as np, json, sys, sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from scipy.stats import ks_2samp

d = pd.read_parquet("data/cohort.parquet")
cr = pd.to_datetime(d["earliest_cr_line"], format="%b-%Y", errors="coerce")
d["cr_hist_months"] = (d["issue_d"] - cr).dt.days / 30.44
d["loan_to_inc"] = d["loan_amnt"] / d["annual_inc"].replace(0, np.nan)
d.loc[(d["dti"] < 0) | (d["dti"] > 100), "dti"] = np.nan
NUM = ["loan_amnt","annual_inc","dti","delinq_2yrs","fico_range_low","inq_last_6mths","mths_since_last_delinq","mths_since_last_record","open_acc","pub_rec","revol_bal","revol_util","total_acc","mort_acc","pub_rec_bankruptcies","cr_hist_months","loan_to_inc"]
CAT = ["emp_length","home_ownership","verification_status","purpose"]
tr = d[d["split"] == "train"]
for c in CAT + ["sub_grade"]:
    mp = {v: i for i, v in enumerate(sorted(tr[c].astype("object").fillna("Missing").unique()))}
    d[c + "_c"] = d[c].astype("object").fillna("Missing").map(mp)
d = d.copy()
tr, va, te = (d[d["split"] == s] for s in ["train", "valid", "test"])

def run(name, feats, cats):
    mask = [f in cats for f in feats]
    m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=600, max_leaf_nodes=15, min_samples_leaf=500, l2_regularization=1.0, categorical_features=mask, early_stopping=False, random_state=0)
    m.fit(tr[feats], tr["bad"])
    best, bi = 0, 0
    for i, p in enumerate(m.staged_predict_proba(va[feats]), 1):
        if i % 25 == 0:
            a = roc_auc_score(va["bad"], p[:, 1])
            if a > best: best, bi = a, i
    res = {"best_iter_on_valid": bi}
    for sp, x in [("train", tr), ("valid", va), ("test", te)]:
        p = None
        for i, q in enumerate(m.staged_predict_proba(x[feats]), 1):
            if i == bi: p = q[:, 1]; break
        auc = roc_auc_score(x["bad"], p)
        ks = ks_2samp(p[x["bad"].values == 1], p[x["bad"].values == 0]).statistic
        res[sp] = {"auc": round(auc, 4), "gini": round(2 * auc - 1, 4), "ks": round(float(ks), 4)}
    print(name, json.dumps(res))
    return res

base = NUM + [c + "_c" for c in CAT]
cats = [c + "_c" for c in CAT]
out = {"env": {"python": sys.version.split()[0], "pandas": pd.__version__, "sklearn": sklearn.__version__}}
out["gbm_no_grade"] = run("gbm_no_grade", base, cats)
out["gbm_with_rate_and_subgrade"] = run("gbm_with_rate", base + ["int_rate", "sub_grade_c"], cats + ["sub_grade_c"])
with open("results/gbm.json", "w", newline="", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

