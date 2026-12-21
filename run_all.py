"""run_all.py - rebuild pipeline or verify frozen numbers offline.

Usage:
    python run_all.py --check   # fast offline check from tracked results/ + README sync (no raw CSV needed)
    python run_all.py           # full rebuild from accepted_2007_to_2018Q4.csv, then check
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

STEPS = [
    "src/01_build_cohort.py",
    "src/02_scorecard.py",
    "src/03_scorecard_points.py",
    "src/04_gbm.py",
    "src/05_calib.py",
    "analysis/psi.py",
    "src/06_cost.py",
    "src/07_ecl_model.py",
    "analysis/benchmarks.py",
    "src/08_train_final.py",
    "analysis/check_missing.py",
    "analysis/bench_latency.py",
]
FAIR = ["analysis/fairness.py", "analysis/fairness_pairs.py"]


def run_step(script: str):
    os.makedirs("results/logs", exist_ok=True)
    t = time.time()
    log = f"results/logs/{Path(script).name}.log"
    with open(log, "w", encoding="utf-8") as lg:
        r = subprocess.run([sys.executable, script], stdout=lg, stderr=subprocess.STDOUT)
    print("%-20s %-7s %5.0fs" % (script, "ok" if r.returncode == 0 else "FAILED", time.time() - t), flush=True)
    if r.returncode != 0:
        print(open(log, encoding="utf-8", errors="replace").read()[-1500:])
        sys.exit(1)


def jl(p: str):
    return json.loads((ROOT / p).read_text(encoding="utf-8"))


def run_checks() -> int:
    cs = jl("results/cohort_summary.json")["splits"]
    cost = pd.read_csv(ROOT / "results/cost_threshold.csv")
    h = cost[np.isclose(cost["m"], 0.10) & np.isclose(cost["L"], 0.60)].iloc[0]
    mf = jl("results/missing_field_check.json")
    bm = jl("results/benchmarks.json")
    sp_pts = jl("results/scorecard_points_summary.json")
    ecl = jl("results/ecl_summary.json")

    checks = [
        ("train n", cs["train"]["n"], 306462, 0),
        ("valid n", cs["valid"]["n"], 120790, 0),
        ("test n", cs["test"]["n"], 162236, 0),
        ("lender int_rate test AUC", jl("results/baseline_lc_grade.json")["test_int_rate"]["auc"], 0.6812, 5e-4),
        ("FICO alone test AUC", jl("results/baseline_lc_grade.json")["test_neg_fico"]["auc"], 0.6034, 5e-4),
        ("scorecard test AUC", jl("results/scorecard.json")["test"]["auc"], 0.6562, 5e-4),
        ("GBM no-grade test AUC", jl("results/gbm.json")["gbm_no_grade"]["test"]["auc"], 0.6748, 5e-4),
        ("GBM + lender rate test AUC", jl("results/gbm.json")["gbm_with_rate_and_subgrade"]["test"]["auc"], 0.6969, 5e-4),
        ("raw ECE", jl("results/calibration.json")["raw"]["ece"], 0.0135, 5e-4),
        ("Platt ECE", jl("results/calibration.json")["platt"]["ece"], 0.0043, 5e-4),
        ("score PSI valid to test", jl("results/psi_score.json")["score_psi_valid_to_test"], 0.0043, 5e-4),
        ("headline cutoff valid", float(h["cut_valid"]), 0.140, 5e-4),
        ("headline approve rate", float(h["approve_rate_test"]), 0.525, 5e-4),
        ("headline profit per $", float(h["profit_per_$_applied_model"]), 0.0223, 5e-4),
        ("benchmark AUC diff vs rate", bm["auc_diff"]["gbm_minus_lender_int_rate"]["point"], -0.0064, 5e-4),
        ("benchmark AUC diff vs FICO", bm["auc_diff"]["gbm_minus_fico_alone"]["point"], 0.0714, 5e-4),
        ("delinq recency monotonic", mf["monotonic_ok"]["mths_since_last_delinq"], True, 0),
        ("record recency monotonic", mf["monotonic_ok"]["mths_since_last_record"], True, 0),
        ("scorecard points test AUC", sp_pts["test_metrics"]["auc"], 0.6562, 5e-4),
        ("ECL LGD=0.6 ratio", ecl["lgd_grid"][1]["ecl_to_realized_ratio"], 0.9822, 5e-4),
        ("served artifact exists", (ROOT / "models/credit_pd.joblib").exists(), True, 0),
    ]

    bad = 0
    for name, got, exp, tol in checks:
        if isinstance(exp, bool):
            ok = got is exp
        else:
            ok = abs(got - exp) <= tol
        bad += not ok
        print("%-28s got %-10s expected %-10s %s" % (name, got, exp, "PASS" if ok else "FAIL"))

    r = subprocess.run([sys.executable, "analysis/make_results.py", "--check"], capture_output=True, text=True)
    readme_ok = r.returncode == 0
    bad += not readme_ok
    print("%-28s %s" % ("RESULTS/README sync check", "PASS" if readme_ok else f"FAIL ({r.stdout.strip()})"))
    print(f"{len(checks) + 1} checks, {bad} FAIL")
    return bad


if __name__ == "__main__":
    offline_check = "--check" in sys.argv
    if not offline_check:
        for s in STEPS:
            run_step(s)
        if os.path.exists("data/UCI_Credit_Card.csv"):
            for s in FAIR:
                run_step(s)
        else:
            print("skipped fairness: data/UCI_Credit_Card.csv not found")
        run_step("analysis/make_results.py")
    bad = run_checks()
    if not offline_check:
        print("results files changed vs HEAD (empty means byte-identical):")
        print(subprocess.run(["git", "status", "--short", "results"], capture_output=True, text=True).stdout)
    sys.exit(1 if bad else 0)
