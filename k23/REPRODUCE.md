# Reproduction guide

## Check the archive offline

Use the package root as the working directory. In a separate Python environment with NumPy 2.4.6 and Matplotlib 3.10.9, run

```bash
python scripts/verify.py
python scripts/figures.py
```

The check recomputes 31 median paired speed changes and percentile intervals from blocks.csv and checks consistency of the other summaries. Figures are generated from results/. The archive cannot reconstruct individual predictions or recompute errors from private tensors. For the quality intervals resample paired question outcomes 10,000 times and take percentiles 2.5 and 97.5 of the mean score difference. The observed counts of +1, −1 and 0 are gains, losses and the remaining questions. The exact two-sided McNemar test conditions on the discordant total.

## Optional new measurements

These commands are for an isolated Linux GPU workstation. Use a disposable copy outside Git. Keep this copy private after running any command below. It will contain model data, logs and other sensitive artifacts. Only the original archived runs were used for this report. The portable launcher and reduced reproduction scripts have been checked offline, without a new GPU run.

Supply an existing local Docker image in IMAGE matching environment.json, an absolute read-only BF16 checkpoint directory in WEIGHTS and an idle physical device index in GPU. Use a single 80 GB H100 PCIe. The container sees its one selected device as logical device zero. Match the tokenizer and chat template carefully. The image digest and model revision were not recorded. Require Bash, Python, patch, Docker with NVIDIA support and sufficient private scratch space for captures, compiler caches and traces.

```bash
: "${IMAGE:?}" "${WEIGHTS:?}" "${GPU:?}"
export IMAGE WEIGHTS GPU
mkdir stock
cid=$(docker create --pull=never --network none --entrypoint python3 "$IMAGE" -V)
docker cp "$cid:/usr/local/lib/python3.14/dist-packages/vllm" stock/
docker rm "$cid"
python3 scripts/backport.py stock overlay
```

This extracts the installed sources from a new, unstarted container. The backport script checks six file hashes and refuses an existing output directory. Only candidate runs mount the three patched files. Each output directory must be new. No serving endpoint is required.

### Greedy generation, interventions and matched inputs

```bash
for a in native candidate; do
  bash scripts/launch.sh "$a-repro" scripts/repro.py
done
AUDIT=causal bash scripts/launch.sh candidate-causal scripts/diverge.py
python3 scripts/pairs.py . analysis
AUDIT=record bash scripts/launch.sh native-capture scripts/capture.py
for a in native candidate; do
  bash scripts/launch.sh "$a-replay" scripts/replay.py native-capture
done
python3 scripts/stats.py . analysis
```

Inspect the passive checks before interpreting swaps. A denotes stock, C the backport, D the reference. The diagnostic graph changes only single-row decode routing. The three swap modes are IDs (i), coefficients (w) and both (iw). Compare donor predictions through the first different token. Discard unpadded controls for the primary aggregates. Use layer −1 only and weight each MAE by its row count. The per-layer rows describe the same inputs.

### Clean timing

```bash
for i in {0..9}; do
  order=$(python3 -c 'import random,sys; print(*random.Random(42+int(sys.argv[1])).sample(["native","candidate"],2))' "$i")
  for a in $order; do
    bash scripts/launch.sh "$a-bench-$i" scripts/run.py "$i"
  done
done
```

Keep warmup=false rows of timings.jsonl. Match block, batch and context. Use decode_tps for tokens_s. See scripts/verify.py for the bootstrap calculation. This two-arm rerun uses fresh randomized order. It cannot reproduce the original run chronology or GPU load.

### Four quality tasks

Use a separate host environment with PyArrow, curl and access to the pinned public datasets. Check dataset terms before downloading. Only prepared inputs are needed in the offline container.

```bash
python3 scripts/fetch.py data
(cd data && sha256sum -c ../scripts/sources.sha256)
python3 scripts/prepare.py data
ln -s data/datasets datasets
for a in native candidate; do
  bash scripts/launch.sh "$a-quality" scripts/eval.py gsm hellaswag ai2_arc-test mmlu
  bash scripts/launch.sh "$a-letters" scripts/letters.py
done
```

Pair quality.jsonl records by task and zero-based idx. The extra GSM8K run uses original indices 768–895. Compare its prefix with the original digest for truncated answers only. The reduced harness omits unrelated evaluation passes, which can change scheduling and warmup history.

### Separate profiling

Set NSYS_DIR to an existing Nsight Systems installation containing target-linux-x64/nsys. Use its matching nsys on PATH for export. Do not mix profile timings with clean runs.

```bash
for a in native candidate; do
  for mode in compile nocompile; do
    bash scripts/launch.sh "$a-trace-$mode" scripts/full.py scripts/control.py
  done
done
for file in *-trace-*/window.*.nsys-rep; do
  nsys export --type=sqlite --output="${file%.nsys-rep}.sqlite" "$file"
done
python3 scripts/attribution.py *-trace-* > analysis/profile.csv
```

Expect six windows per run in batch order 1, 4, 5, 16, 17, 32. Confirm all 24 valid flags and inspect classification when kernel names change. The compilation-off control retains decode graphs. Inclusive CPU synchronization overlaps GPU activity.
