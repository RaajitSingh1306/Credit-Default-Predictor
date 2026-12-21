import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd, numpy as np, json, sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import ks_2samp

from src.features import ROOT  # noqa: E402

d = pd.read_parquet(ROOT / "data/cohort.parquet")
cr = pd.to_datetime(d["earliest_cr_line"], format="%b-%Y", errors="coerce")
d["cr_hist_months"] = (d["issue_d"] - cr).dt.days / 30.44
d["loan_to_inc"] = d["loan_amnt"] / d["annual_inc"].replace(0, np.nan)
bad_dti = (d["dti"] < 0) | (d["dti"] > 100)
print("dti set to NaN:", int(bad_dti.sum()))
d.loc[bad_dti, "dti"] = np.nan

NUM = ["loan_amnt","annual_inc","dti","delinq_2yrs","fico_range_low","inq_last_6mths","mths_since_last_delinq","mths_since_last_record","open_acc","pub_rec","revol_bal","revol_util","total_acc","mort_acc","pub_rec_bankruptcies","cr_hist_months","loan_to_inc"]
CAT = ["emp_length","home_ownership","verification_status","purpose"]
tr = d[d["split"] == "train"]

def keys(s, spec, num):
    if num:
        codes = pd.cut(s, spec, labels=False, include_lowest=True)
        return pd.Series(np.where(codes.isna(), "Missing", codes.astype("float").fillna(0).astype(int).astype(str)), index=s.index)
    s2 = s.astype("object").fillna("Missing")
    return s2.where(s2.isin(spec), "Other")

specs, woes, iv_rows = {}, {}, []
for c in NUM + CAT:
    num = c in NUM
    if num:
        e = np.unique(tr[c].quantile(np.linspace(0, 1, 11)).dropna().values)
        if len(e) < 3: e = np.array([0.0, 1.0])
        e = e.astype(float); e[0] = -np.inf; e[-1] = np.inf
        specs[c] = e
    else:
        vc = tr[c].astype("object").fillna("Missing").value_counts(normalize=True)
        specs[c] = set(vc[vc >= 0.01].index) | {"Missing"}
    g = pd.DataFrame({"k": keys(tr[c], specs[c], num), "y": tr["bad"]}).groupby("k")["y"].agg(["sum", "count"])
    B, G, nb = g["sum"].sum(), (g["count"] - g["sum"]).sum(), len(g)
    bad = (g["sum"] + 0.5) / (B + 0.5 * nb)
    good = (g["count"] - g["sum"] + 0.5) / (G + 0.5 * nb)
    w = np.log(bad / good)
    woes[c] = w.to_dict()
    iv_rows.append((c, float(((bad - good) * w).sum()), nb))

iv = pd.DataFrame(iv_rows, columns=["feature", "iv", "n_bins"]).sort_values("iv", ascending=False)
iv.to_csv(ROOT / "results/iv_table.csv", index=False)
print(iv.round(4).to_string(index=False))

def woe_frame(x):
    return pd.DataFrame({c: keys(x[c], specs[c], c in NUM).map(woes[c]).fillna(0.0) for c in NUM + CAT})

Xtr = woe_frame(tr)
m = LogisticRegression(C=1.0, max_iter=2000).fit(Xtr, tr["bad"])
coef = pd.Series(m.coef_[0], index=Xtr.columns)
coef.to_csv(ROOT / "results/scorecard_coefs.csv", header=["coef"])
print("negative coefs (WoE is bad/good so these are unexpected):", coef[coef < 0].round(3).to_dict())

out = {"env": {"python": sys.version.split()[0], "pandas": pd.__version__, "sklearn": sklearn.__version__}}
for sp in ["train", "valid", "test"]:
    x = d[d["split"] == sp]
    p = m.predict_proba(woe_frame(x))[:, 1]
    auc = roc_auc_score(x["bad"], p)
    ks = ks_2samp(p[x["bad"].values == 1], p[x["bad"].values == 0]).statistic
    out[sp] = {"auc": round(auc, 4), "gini": round(2 * auc - 1, 4), "ks": round(float(ks), 4)}
with open(ROOT / "results/scorecard.json", "w", newline="", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))

