"""Interleaved latency runs: 3 reps x {1 thread, all cores}. Overwrites results/latency_repeats.json."""
import json, os, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
BENCH_SCRIPT = str(Path(__file__).with_name("bench_latency.py"))

D = subprocess.DEVNULL
runs = []
for rep in range(3):
    for label, thr in [("1_thread", "1"), ("all_cores", str(os.cpu_count()))]:
        subprocess.run([sys.executable, BENCH_SCRIPT], env=dict(os.environ, OMP_NUM_THREADS=thr), stdin=D, stdout=D, check=True)
        r = json.load(open("results/latency.json"))
        runs.append({"setting": label, "threads": thr, "rep": rep, "p50_ms": r["p50_ms"], "p95_ms": r["p95_ms"], "max_ms": r["max_ms"]})
        print(runs[-1])
subprocess.run([sys.executable, BENCH_SCRIPT], stdin=D, stdout=D, check=True)
json.dump({"cpu_count": os.cpu_count(), "runs": runs}, open("results/latency_repeats.json", "w"), indent=2)
