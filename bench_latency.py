"""bench_latency.py - in-process latency of app.predict (model + TreeSHAP). No HTTP.
Run from project root AFTER run_all.py:  python bench_latency.py
Writes results/latency.json. Quote that file, not a guess.
"""
import json
import os
import platform
import time
import warnings

warnings.filterwarnings("ignore")
import app as A

BODY = dict(person_age=28, person_gender=1, person_education=2.0, person_income=45000,
            loan_amnt=12000, loan_int_rate=14.5, loan_percent_income=0.2667,
            cb_person_cred_hist_length=4, credit_score=620,
            previous_loan_defaults_on_file=0, person_home_ownership_OTHER=0,
            person_home_ownership_OWN=0, person_home_ownership_RENT=1,
            loan_intent_EDUCATION=0, loan_intent_HOMEIMPROVEMENT=0, loan_intent_MEDICAL=0,
            loan_intent_PERSONAL=0, loan_intent_VENTURE=0)


def run(prior):
    return A.predict(A.LoanApplication(**dict(BODY, previous_loan_defaults_on_file=prior)))


for _ in range(5):
    run(0)
ts = []
for _ in range(200):
    t = time.perf_counter()
    run(0)
    ts.append((time.perf_counter() - t) * 1000.0)
ts.sort()
samples = {}
for name, prior in (("prior_default_no", 0), ("prior_default_yes", 1)):
    r = run(prior)
    samples[name] = {"prediction": r["prediction"], "label": r["label"],
                     "approval_probability": r["approval_probability"]}
out = {"what": "in-process app.predict: model.predict + predict_proba + TreeSHAP; no HTTP",
       "n": 200, "p50_ms": round(ts[100], 2), "p95_ms": round(ts[189], 2),
       "max_ms": round(ts[-1], 2), "python": platform.python_version(),
       "platform": platform.platform(), "samples": samples}
os.makedirs("results", exist_ok=True)
with open(os.path.join("results", "latency.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(json.dumps(out, indent=2))
