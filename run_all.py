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

PIPELINE_STEPS = [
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
FAIRNESS_STEPS = ["analysis/fairness.py", "analysis/fairness_pairs.py"]


def run_step(script: str):
    os.makedirs("results/logs", exist_ok=True)
    start_time = time.time()
    log_path = f"results/logs/{Path(script).name}.log"
    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.run([sys.executable, script], stdout=log_file, stderr=subprocess.STDOUT)
    status = "ok" if proc.returncode == 0 else "FAILED"
    elapsed_s = time.time() - start_time
    print("%-20s %-7s %5.0fs" % (script, status, elapsed_s), flush=True)
    if proc.returncode != 0:
        print(open(log_path, encoding="utf-8", errors="replace").read()[-1500:])
        sys.exit(1)


def load_json(rel_path: str):
    return json.loads((ROOT / rel_path).read_text(encoding="utf-8"))


def run_checks() -> int:
    cohort_splits = load_json("results/cohort_summary.json")["splits"]
    cost_df = pd.read_csv(ROOT / "results/cost_threshold.csv")
    headline = cost_df[np.isclose(cost_df["m"], 0.10) & np.isclose(cost_df["L"], 0.60)].iloc[0]
    missing_check = load_json("results/missing_field_check.json")
    benchmarks = load_json("results/benchmarks.json")
    scorecard_points = load_json("results/scorecard_points_summary.json")
    ecl_summary = load_json("results/ecl_summary.json")

    checks = [
        ("train n", cohort_splits["train"]["n"], 306462, 0),
        ("valid n", cohort_splits["valid"]["n"], 120790, 0),
        ("test n", cohort_splits["test"]["n"], 162236, 0),
        ("lender int_rate test AUC", load_json("results/baseline_lc_grade.json")["test_int_rate"]["auc"], 0.6812, 5e-4),
        ("FICO alone test AUC", load_json("results/baseline_lc_grade.json")["test_neg_fico"]["auc"], 0.6034, 5e-4),
        ("scorecard test AUC", load_json("results/scorecard.json")["test"]["auc"], 0.6562, 5e-4),
        ("GBM no-grade test AUC", load_json("results/gbm.json")["gbm_no_grade"]["test"]["auc"], 0.6748, 5e-4),
        ("GBM + lender rate test AUC", load_json("results/gbm.json")["gbm_with_rate_and_subgrade"]["test"]["auc"], 0.6969, 5e-4),
        ("raw ECE", load_json("results/calibration.json")["raw"]["ece"], 0.0135, 5e-4),
        ("Platt ECE", load_json("results/calibration.json")["platt"]["ece"], 0.0043, 5e-4),
        ("score PSI valid to test", load_json("results/psi_score.json")["score_psi_valid_to_test"], 0.0043, 5e-4),
        ("headline cutoff valid", float(headline["cut_valid"]), 0.140, 5e-4),
        ("headline approve rate", float(headline["approve_rate_test"]), 0.525, 5e-4),
        ("headline profit per $", float(headline["profit_per_$_applied_model"]), 0.0223, 5e-4),
        ("benchmark AUC diff vs rate", benchmarks["auc_diff"]["gbm_minus_lender_int_rate"]["point"], -0.0064, 5e-4),
        ("benchmark AUC diff vs FICO", benchmarks["auc_diff"]["gbm_minus_fico_alone"]["point"], 0.0714, 5e-4),
        ("delinq recency monotonic", missing_check["monotonic_ok"]["mths_since_last_delinq"], True, 0),
        ("record recency monotonic", missing_check["monotonic_ok"]["mths_since_last_record"], True, 0),
        ("scorecard points test AUC", scorecard_points["test_metrics"]["auc"], 0.6562, 5e-4),
        ("ECL LGD=0.6 ratio", ecl_summary["lgd_grid"][1]["ecl_to_realized_ratio"], 0.9822, 5e-4),
        ("served artifact exists", (ROOT / "models/credit_pd.joblib").exists(), True, 0),
    ]

    failures = 0
    for name, actual, expected, tolerance in checks:
        if isinstance(expected, bool):
            passed = actual is expected
        else:
            passed = abs(actual - expected) <= tolerance
        failures += not passed
        print("%-28s got %-10s expected %-10s %s" % (name, actual, expected, "PASS" if passed else "FAIL"))

    readme_proc = subprocess.run(
        [sys.executable, "analysis/make_results.py", "--check"],
        capture_output=True,
        text=True,
    )
    readme_ok = readme_proc.returncode == 0
    failures += not readme_ok
    status_label = "PASS" if readme_ok else f"FAIL ({readme_proc.stdout.strip()})"
    print("%-28s %s" % ("README results sync check", status_label))
    print(f"{len(checks) + 1} checks, {failures} FAIL")
    return failures


if __name__ == "__main__":
    offline_check = "--check" in sys.argv
    if not offline_check:
        for script in PIPELINE_STEPS:
            run_step(script)
        if os.path.exists("data/UCI_Credit_Card.csv"):
            for script in FAIRNESS_STEPS:
                run_step(script)
        else:
            print("skipped fairness: data/UCI_Credit_Card.csv not found")
        run_step("analysis/make_results.py")
    failures = run_checks()
    if not offline_check:
        print("results files changed vs HEAD (empty means byte-identical):")
        print(subprocess.run(["git", "status", "--short", "results"], capture_output=True, text=True).stdout)
    sys.exit(1 if failures else 0)
