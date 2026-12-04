import json, os, subprocess, sys, time
import numpy as np, pandas as pd

STEPS = ["build_cohort.py", "scorecard.py", "gbm.py", "calib.py", "psi.py", "cost.py", "train_final.py", "bench_latency.py"]
FAIR = ["fairness.py", "fairness_pairs.py"]
os.makedirs("results/logs", exist_ok=True)

def run(script):
    t = time.time()
    log = "results/logs/" + script + ".log"
    with open(log, "w", encoding="utf-8") as lg:
        r = subprocess.run([sys.executable, script], stdout=lg, stderr=subprocess.STDOUT)
    print("%-20s %-7s %5.0fs" % (script, "ok" if r.returncode == 0 else "FAILED", time.time() - t), flush=True)
    if r.returncode != 0:
        print(open(log, encoding="utf-8", errors="replace").read()[-1500:])
        sys.exit(1)

for s in STEPS:
    run(s)
if os.path.exists("data/UCI_Credit_Card.csv"):
    for s in FAIR:
        run(s)
    # fairness.py also writes a max-minus-min bootstrap file whose intervals are invalid; the pairs table replaces it
    if os.path.exists("results/fairness_uci_gaps.json"):
        os.remove("results/fairness_uci_gaps.json")
else:
    print("skipped fairness: data/UCI_Credit_Card.csv not found")

def jl(p):
    return json.load(open(p, encoding="utf-8"))
cs = jl("results/cohort_summary.json")["splits"]
cost = pd.read_csv("results/cost_threshold.csv")
h = cost[np.isclose(cost["m"], 0.10) & np.isclose(cost["L"], 0.60)].iloc[0]
checks = [
    ("train n", cs["train"]["n"], 306462, 0),
    ("valid n", cs["valid"]["n"], 120790, 0),
    ("test n", cs["test"]["n"], 162236, 0),
    ("lender int_rate test AUC", jl("results/baseline_lc_grade.json")["test_int_rate"]["auc"], 0.6812, 5e-4),
    ("scorecard test AUC", jl("results/scorecard.json")["test"]["auc"], 0.6562, 5e-4),
    ("GBM no-grade test AUC", jl("results/gbm.json")["gbm_no_grade"]["test"]["auc"], 0.6764, 5e-4),
    ("GBM + lender rate test AUC", jl("results/gbm.json")["gbm_with_rate_and_subgrade"]["test"]["auc"], 0.697, 5e-4),
    ("raw ECE", jl("results/calibration.json")["raw"]["ece"], 0.0147, 5e-4),
    ("Platt ECE", jl("results/calibration.json")["platt"]["ece"], 0.0033, 5e-4),
    ("score PSI valid to test", jl("results/psi_score.json")["score_psi_valid_to_test"], 0.0046, 5e-4),
    ("headline approve rate", float(h["approve_rate_test"]), 0.520, 5e-4),
    ("headline profit per $", float(h["profit_per_$_applied_model"]), 0.0227, 5e-4),
]
bad = 0
for name, got, exp, tol in checks:
    ok = abs(got - exp) <= tol
    bad += not ok
    print("%-28s got %-10s expected %-10s %s" % (name, got, exp, "PASS" if ok else "FAIL"))
sys.exit(1 if bad else 0)
