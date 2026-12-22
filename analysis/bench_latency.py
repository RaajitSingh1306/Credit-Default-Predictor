"""Benchmark in-process latency of app.api.score (no HTTP overhead).

Inputs:
    models/credit_pd.joblib (loaded via app.api)

Outputs:
    results/latency.json
"""
import json
import platform
import sys
import time
import warnings
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
warnings.filterwarnings("ignore")

from app import api as credit_api  # noqa: E402
from src.features import ROOT  # noqa: E402

SAMPLE_PAYLOAD = {
    "loan_amnt": 12000,
    "annual_inc": 55000,
    "fico_range_low": 690,
    "dti": 18.0,
    "delinq_2yrs": 0,
    "inq_last_6mths": 1,
    "mths_since_last_delinq": None,
    "mths_since_last_record": None,
    "open_acc": 9,
    "pub_rec": 0,
    "revol_bal": 9500,
    "revol_util": 45.0,
    "total_acc": 20,
    "mort_acc": 1,
    "pub_rec_bankruptcies": 0,
    "cr_hist_months": 150,
    "emp_length": "5 years",
    "home_ownership": "RENT",
    "verification_status": "Verified",
    "purpose": "debt_consolidation",
}
for col in credit_api.CAT:
    assert SAMPLE_PAYLOAD[col] in credit_api.MAPS[col], (
        col,
        SAMPLE_PAYLOAD[col],
        list(credit_api.MAPS[col]),
    )


def score_applicant(**overrides):
    payload = dict(SAMPLE_PAYLOAD, **overrides)
    return credit_api.score(credit_api.Application(**payload))


for _ in range(5):
    score_applicant()

latencies_ms = []
for _ in range(200):
    start_time = time.perf_counter()
    score_applicant()
    latencies_ms.append((time.perf_counter() - start_time) * 1000.0)
latencies_ms.sort()

samples = {
    "typical": score_applicant(),
    "low_risk": score_applicant(fico_range_low=760, dti=8.0, annual_inc=120000),
    "high_risk": score_applicant(
        fico_range_low=660, dti=30.0, annual_inc=30000, loan_amnt=20000, revol_util=90.0
    ),
}
output = {
    "what": "in-process app.score: HGB predict_proba + Platt + 21-row occlusion batch; no HTTP",
    "n": 200,
    "p50_ms": round(latencies_ms[100], 2),
    "p95_ms": round(latencies_ms[189], 2),
    "max_ms": round(latencies_ms[-1], 2),
    "python": platform.python_version(),
    "platform": platform.platform(),
    "samples": samples,
}
with open(ROOT / "results" / "latency.json", "w", encoding="utf-8") as file_handle:
    json.dump(output, file_handle, indent=2)
print(json.dumps(output, indent=2))
