"""Recompute published summaries offline. No model, network or GPU."""
import csv
import math
import statistics
import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
for cmd in ("k23/scripts/verify.py", "k24/benchmarks/final_grid.py"):
    subprocess.run([sys.executable, root / cmd], check=True)

def rows(name):
    with (root / "k24/results" / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))

audit = rows("audit")
assert len({r["pair"] for r in audit}) == len(audit) == 19
assert [sum(int(r[k]) for r in audit) for k in ("ordered","reorder","changed")] == [7989,962,379]
for arm in "AC":
    swaps = [r for r in rows("swaps") if r["recipient"] == arm and r["mode"] == "a" and r["layer"] == "-1"]
    assert {r["pair"] for r in audit} == {r["pair"] for r in swaps}
    assert len(swaps) == 19 and sum(int(r["ordered"]) for r in swaps) == 9330
    assert all(r["passive_ok"] == r["donor_match"] == "1" and r["reordered"] == r["changed"] == "0" for r in swaps)

raw = rows("diagnose-raw")
assert len(raw) == 264
for cell in rows("diagnose"):
    times = []
    for arm in "ab":
        sample = [r for r in raw if r["tree"] == arm and r["same"] == cell["identical"] and r["mode"] == cell["mode"] and r["batch"] == cell["batch"] and int(r["rep"]) >= 0]
        assert len(sample) == 10 and all(r["sampler_steps"] == "256" for r in sample)
        times.append(statistics.median(float(r["seconds"]) for r in sample))
    assert math.isclose(100*(times[0]/times[1]-1),float(cell["speedup_pct"]))
for tree, outcome in zip("ABC",("fail","pass","fail")):
    tests = [r for r in rows("tests-empty") if r["tree"] == tree]
    assert len(tests) == 12 and all(r["outcome"] == outcome for r in tests)
print("Verified ID substitutions, diagnostic latency changes and recorded dispatch results.")
