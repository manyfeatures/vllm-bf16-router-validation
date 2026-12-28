# BF16 router validation for vLLM

Independent measurements of [#75503](https://github.com/vllm-project/vllm/pull/75503) and local integration with [#74547](https://github.com/vllm-project/vllm/pull/74547). Full BF16 Gemma-4-26B-A4B-it, one H100 PCIe 80 GB, greedy decoding, CUDA Graphs and torch.compile. No speculative decoding.

## Compatibility update · 2026-12-28

[Patch C](handoff/75503/patch-c.patch) applies cleanly to #75503 at `ae6b0d38ca90b33e9277a8bbd8622b59c1556668`. All 12 focused CPU cases passed with mocked platforms. The other 18 module cases were deselected. A local merge of the unpatched PR with main `9114aa516541` was clean. The PR already contains #74547's commit and can proceed independently. The CI eligibility check is separate from Git mergeability.

[CPU and merge evidence](k24/tests/final/HEAD-ae6b0d38.md)

The GPU results below remain pinned to the original K23 backport of `300ecb073904` and K24 Python trees `7ac6bdd52a8d` vs `300ecb073904`. No GPU validation was performed on the new head.

## Original measurements

**A faster router did not consistently accelerate generation.** The K23 backport reduced batch-one router time 2.93×. In K24, decode throughput improved 2.10% at batch 1 and fell 4.44% and 3.78% at batches 4 and 16. In separate instrumented runs, fixing both tokens and routes reversed both regressions.

| Evidence | Scope |
|---|---|
| [K23](k23/REPORT.md) | Physical SM90, vLLM 0.36.0 backport, FP64 comparison and quality |
| [K24](k24/results/GRID.md) | Physical SM90, upstream Python base vs head with shared binary dependencies, 68 configurations |
| [ID-matched correction](k24/routing/RESULTS.md) | Physical SM90, selected K23 trajectories replayed on the backport |
| [Patch verification](CONTRIBUTING_REVIEW.md) | CPU with mocked SM90/100/120 platforms. No physical SM100 or SM12x measurements |

Read the [combined report](REPORT.md), [reproduction notes](REPRODUCE.md) and [complete review diffs](DIFFS.md). Run `python verify.py` with NumPy for offline checks. The [standalone test](handoff/75503/patch-c.patch) has no contributor sign-off. See [original CPU controls](k24/tests/final/README.md). On the earlier revision, the full staged pre-commit run passed with Linux as the ty target. Native macOS type checking reported the same 32 diagnostics on the unchanged head and with C.

![First paired sweep, single observation per cell](k24/figures/grid.png)

The historical K23 rank intervention is superseded by the ID-matched analysis. No weights, raw activations, model responses or hardware traces are included. AI assistance was used for scripts, patches, documentation and analysis.

## License

The original research materials, scripts, prompts, tables and figures are licensed under the [Apache License 2.0](LICENSE). Upstream vLLM code and patches retain their original [copyright and license notices](k23/patches/NOTICES.md). External models, datasets and dependencies remain subject to their own terms.
