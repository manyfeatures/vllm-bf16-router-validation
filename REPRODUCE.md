# Reproduction and integrity

Run from the root with Python and NumPy. No accelerator, credentials or model needed.

```bash
python verify.py
```

This checks the archived K23 summaries, regenerates k24/results/GRID.md from CSV, and checks substitutions, diagnostic times and recorded test results. It cannot regenerate private activations or rerun hardware tests. [K23 instructions](k23/REPRODUCE.md) describe the release backport. The older rank-based experiment is preserved for comparison.

## Author handoff

For #74547 use [the three-way resolution](handoff/74547/README.md). For #75503 use a disposable clean checkout at ae6b0d38ca90b33e9277a8bbd8622b59c1556668. Set KIT to this package's absolute path. Apply only the test change in a local review checkout.

```bash
git am --keep-non-patch "$KIT/handoff/75503/patch-c.patch"
git diff --check HEAD^ HEAD
git diff --stat HEAD^ HEAD
```

See the [final CPU protocol](k24/tests/final/README.md). In an upstream environment run `uv run --no-sync pytest -q tests/kernels/test_ll_bf16_router_dispatch.py`. For the negative control copy the final test to a neutral directory and run with the resolved parent modules on PYTHONPATH and `-k dispatch_limit`. For the auxiliary CPU controls place the test file and a copy named focused.py next to k24/tests scripts in scratch, run setup.py, then include guards.py and test_fp32_guard.py in pytest with VLLM_TARGET_DEVICE=cpu. Do not mix this with hardware timings.

## Hardware study reference

The archived [versions](k24/environment.json) label A/B/C as benchmark base, head and pilot main. Patch letters have a different meaning. Python source overlays shared the installed native extensions for A/B. The model revision was not captured. A complete clean rebuild and bitwise reproduction across environments are unverified.

Use private scratch outside Git. The K24 benchmark drivers require MODEL, a fresh OUT directory and k24/routing on PYTHONPATH. Set VLLM_BATCH_INVARIANT=0. Use the same H100 PCIe and fixed 22 GiB KV budget. k24/benchmarks/e2e.py takes the block number 0–9 in fresh engines. Block 0 covers the grid. The other nine cover the primary cells. Use random.Random(75503 + block).sample("AB", 2) for arm order. Each measured cell follows warmup. Do not use profiler or diagnostic plugins for clean timing.

Diagnostic drivers are study source excerpts. Register observe:register as the observe vllm.general_plugins entry point in private scratch. For the workload control use AUDIT=frozen and run k24/benchmarks/diagnose.py with the base output folder as its argument on both arms, base first. For the corrected replay use the K23 candidate backport, AUDIT=causal and k24/routing/diverge.py from a directory containing native-repro and candidate-repro from the K23 protocol. Run k24/routing/audit.py on its private output to inspect ID ordering. The original snapshots, private outputs and traces are excluded. This packaging pass performed only offline checks.
