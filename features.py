import pandas as pd, numpy as np
NUM = ["loan_amnt","annual_inc","dti","delinq_2yrs","fico_range_low","inq_last_6mths","mths_since_last_delinq","mths_since_last_record","open_acc","pub_rec","revol_bal","revol_util","total_acc","mort_acc","pub_rec_bankruptcies","cr_hist_months","loan_to_inc"]
CAT = ["emp_length","home_ownership","verification_status","purpose"]
FEATS = NUM + [c + "_c" for c in CAT]
CATS = [c + "_c" for c in CAT]
def load():
    d = pd.read_parquet("data/cohort.parquet")
    cr = pd.to_datetime(d["earliest_cr_line"], format="%b-%Y", errors="coerce")
    d["cr_hist_months"] = (d["issue_d"] - cr).dt.days / 30.44
    d["loan_to_inc"] = d["loan_amnt"] / d["annual_inc"].replace(0, np.nan)
    d.loc[(d["dti"] < 0) | (d["dti"] > 100), "dti"] = np.nan
    tr = d[d["split"] == "train"]
    for c in CAT:
        mp = {v: i for i, v in enumerate(sorted(tr[c].astype("object").fillna("Missing").unique()))}
        d[c + "_c"] = d[c].astype("object").fillna("Missing").map(mp)
    return d.copy()

