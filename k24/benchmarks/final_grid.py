"""Audit the clean paired grid, then create the review table from raw CSV."""

import csv
import statistics
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
folder = root / "results"


def read(name):
    with (folder / name).open() as f:
        return list(csv.DictReader(f))


raw = read("clean-raw.csv")
summary = read("clean.csv")
assert len(raw) == 400
assert len(summary) == 68
cells = {(b, c) for b in [*range(1, 21), 24, 32, 64] for c in (64, 2048, 8192)}
cells.remove((64, 8192))
measurements = {}
starts = {}
for r in raw:
    b, c, i = (int(r[k]) for k in ("batch", "context", "block"))
    arm = r["tree"]
    starts.setdefault((i, arm), float(r["time"]))
    if r["warmup"] == "False":
        key = b, c, i, arm
        assert key not in measurements
        measurements[key] = float(r["decode_tps"])
assert len(measurements) == 190
assert len(starts) == 20
ab = sum(starts[i, "A"] < starts[i, "B"] for i in range(10))
print(f"AB {ab}, BA {10 - ab}")
lines = [
    "# Full BF16 Gemma on H100 PCIe",
    "",
    (
        "Upstream Python trees at 7ac6bdd52a8d (base) and 300ecb073904 (head). "
        "256 generated tokens per request. Warmup and profiler windows excluded. "
        "Rate is 255 × batch divided by seconds from the first output to completion. "
        "Long inputs may overlap prefill and decode. The rates are marginal medians. "
        "Change is the median paired ratio minus one, in percent. Intervals use "
        "10,000 paired block resamples with seed 42. A single pair is exploratory."
    ),
    "",
    (
        f"Ten fresh engine pairs at B1, B4 and B16 with 64 input tokens. "
        f"Base ran first {ab} times. Head ran first {10 - ab} times. "
        "B64 at 8192 needs 540,672 tokens, exceeding the 496,586-token budget."
    ),
    "",
    "|Batch|Input|Pairs|Base tok/s|Head tok/s|Change|95% CI|Identical output batches|",
    "|---:|---:|---:|---:|---:|---:|---:|---:|",
]
rng = np.random.default_rng(42)
for r in summary:
    b, c, n = (int(r[k]) for k in ("batch", "context", "blocks"))
    cells.remove((b, c))
    assert n == (10 if c == 64 and b in (1, 4, 16) else 1)
    pairs = [(measurements[b, c, i, "A"], measurements[b, c, i, "B"]) for i in range(n)]
    ratios = [100 * (y / x - 1) for x, y in pairs]
    a, h, d = (float(r[k]) for k in ("base_tps", "head_tps", "paired_pct"))
    np.testing.assert_allclose(
        [a, h, d], [*map(statistics.median, zip(*pairs)), statistics.median(ratios)]
    )
    ci = "—"
    if n > 1:
        draws = rng.integers(0, n, (10000, n))
        lo, hi = np.quantile(
            np.median(np.asarray(ratios)[draws], axis=1), [0.025, 0.975]
        )
        np.testing.assert_allclose([lo, hi], [float(r["low"]), float(r["high"])])
        ci = f"[{lo:+.2f}%, {hi:+.2f}%]"
    line = f"|{b}|{c}|{n}|{a:.2f}|{h:.2f}|{d:+.2f}%|{ci}|{r['equal_hashes']}/{n}|"
    if n > 1:
        print(line)
    lines.append(line)
assert not cells
(folder / "GRID.md").write_text("\n".join(lines) + "\n")
