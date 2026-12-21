"""bench_latency.py - in-process latency of app.score (no HTTP). Run from project root.
Writes results/latency.json. Quote that file, not a guess."""
import json, platform, sys, time, warnings
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
warnings.filterwarnings("ignore")

from app import api as A  # noqa: E402
from src.features import ROOT  # noqa: E402

BODY = dict(loan_amnt=12000, annual_inc=55000, fico_range_low=690, dti=18.0, delinq_2yrs=0,
            inq_last_6mths=1, mths_since_last_delinq=None, mths_since_last_record=None,
            open_acc=9, pub_rec=0, revol_bal=9500, revol_util=45.0, total_acc=20, mort_acc=1,
            pub_rec_bankruptcies=0, cr_hist_months=150, emp_length="5 years",
            home_ownership="RENT", verification_status="Verified", purpose="debt_consolidation")
for c in A.CAT:
    assert BODY[c] in A.MAPS[c], (c, BODY[c], list(A.MAPS[c]))

def run(**kw):
    return A.score(A.Application(**dict(BODY, **kw)))

for _ in range(5):
    run()
ts = []
for _ in range(200):
    t = time.perf_counter()
    run()
    ts.append((time.perf_counter() - t) * 1000.0)
ts.sort()
samples = {"typical": run(),
           "low_risk": run(fico_range_low=760, dti=8.0, annual_inc=120000),
           "high_risk": run(fico_range_low=660, dti=30.0, annual_inc=30000, loan_amnt=20000, revol_util=90.0)}
out = {"what": "in-process app.score: HGB predict_proba + Platt + 21-row occlusion batch; no HTTP",
       "n": 200, "p50_ms": round(ts[100], 2), "p95_ms": round(ts[189], 2), "max_ms": round(ts[-1], 2),
       "python": platform.python_version(), "platform": platform.platform(), "samples": samples}
with open(ROOT / "results" / "latency.json", "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
