"""Interleaved latency runs: 3 reps x {1 thread, all cores}. Overwrites results/latency_repeats.json."""
import json, os, subprocess, sys
D = subprocess.DEVNULL
runs = []
for rep in range(3):
    for label, thr in [("1_thread", "1"), ("all_cores", str(os.cpu_count()))]:
        subprocess.run([sys.executable, "bench_latency.py"], env=dict(os.environ, OMP_NUM_THREADS=thr), stdin=D, stdout=D, check=True)
        r = json.load(open("results/latency.json"))
        runs.append({"setting": label, "threads": thr, "rep": rep, "p50_ms": r["p50_ms"], "p95_ms": r["p95_ms"], "max_ms": r["max_ms"]})
        print(runs[-1])
subprocess.run([sys.executable, "bench_latency.py"], stdin=D, stdout=D, check=True)
json.dump({"cpu_count": os.cpu_count(), "runs": runs}, open("results/latency_repeats.json", "w"), indent=2)
