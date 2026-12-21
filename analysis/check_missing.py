import importlib, json, sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
from app import api as A  # noqa: E402
from src.features import ROOT  # noqa: E402

importlib.reload(A)

d = pd.read_parquet(ROOT / "data/cohort.parquet")
tr = d[d["split"] == "train"]
out = {"missing_vs_present_train": {}, "home_ownership_train": {}, "pd_sweep_typical_applicant": {}, "monotonic_ok": {}}
for c in ["mths_since_last_delinq", "mths_since_last_record"]:
    na = tr[c].isna()
    out["missing_vs_present_train"][c] = {
        "missing_share": round(float(na.mean()), 3),
        "bad_rate_missing": round(float(tr.loc[na, "bad"].mean()), 4),
        "bad_rate_present": round(float(tr.loc[~na, "bad"].mean()), 4),
    }
g = tr.groupby("home_ownership")["bad"].agg(["mean", "size"])
out["home_ownership_train"] = {str(k): {"bad_rate": round(float(r["mean"]), 4), "n": int(r["size"])} for k, r in g.iterrows()}

BODY = dict(
    loan_amnt=12000,
    annual_inc=55000,
    fico_range_low=690,
    dti=18.0,
    delinq_2yrs=0,
    inq_last_6mths=1,
    mths_since_last_delinq=None,
    mths_since_last_record=None,
    open_acc=9,
    pub_rec=0,
    revol_bal=9500,
    revol_util=45.0,
    total_acc=20,
    mort_acc=1,
    pub_rec_bankruptcies=0,
    cr_hist_months=150,
    emp_length="5 years",
    home_ownership="RENT",
    verification_status="Verified",
    purpose="debt_consolidation",
)
for c, vals in [("mths_since_last_delinq", [None, 6, 12, 24, 36, 60, 96]), ("mths_since_last_record", [None, 6, 24, 60, 100])]:
    sweep = {str(v): round(float(A.calibrated(A.build(dict(BODY, **{c: v})))[0]), 4) for v in vals}
    out["pd_sweep_typical_applicant"][c] = sweep
    # Ordered from least risk (None, then oldest, ..., most recent): PD must be non-decreasing
    ordered = [sweep["None"]] + [sweep[str(v)] for v in sorted([v for v in vals if v is not None], reverse=True)]
    ok = all(ordered[i] <= ordered[i + 1] + 1e-6 for i in range(len(ordered) - 1))
    out["monotonic_ok"][c] = bool(ok)
    assert ok, f"Non-monotonic PD sweep for {c}: {sweep}"

with open(ROOT / "results/missing_field_check.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
