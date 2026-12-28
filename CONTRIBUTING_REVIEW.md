# Local contribution review · 2026-12-28

Checked [upstream rules](https://github.com/vllm-project/vllm/blob/31f9bd03b1e86ecfeaf42666074b59aa8f779931/docs/contributing/README.md), [agent workflow](https://github.com/vllm-project/vllm/blob/31f9bd03b1e86ecfeaf42666074b59aa8f779931/AGENTS.md) and [test guidance](https://github.com/vllm-project/vllm/blob/31f9bd03b1e86ecfeaf42666074b59aa8f779931/tests/AGENTS.md). At the December 28 snapshot both were open. #75503 is out of draft, includes #74547 and can proceed independently. See [the merge check](k24/tests/final/HEAD-ae6b0d38.md). Coordinate on those PRs. [#60681](https://github.com/vllm-project/vllm/pull/60681) overlaps the runtime dispatch work.

## Patch ownership and handoff

The research handoff contains two contributions. The original implementation belongs to [aabbccddwasd](https://github.com/vllm-project/vllm/commit/aaf07665358cb00cbcb36dc2d14a5a6552174afd) and [moritzscheele](https://github.com/vllm-project/vllm/commit/300ecb0739044fe422e5492009f6242ebc61f520). Keep their commits and history. Earlier reconstructions were private integration aids and are excluded from the current snapshot.

1. For #74547, offer the [conflict-only delta](handoff/74547/gate-resolution.diff) and [three-way recipe](handoff/74547/README.md). It targets one intermediate file during rebase. It should not be applied directly to main or the parent head.
2. For #75503, offer the [standalone test mail](handoff/75503/patch-c.patch) from manyfeatures after human review and sign-off. Its sole parent is ae6b0d38ca90. No production files change. Disclose AI assistance.

## Does C add coverage?

The [original test](https://github.com/vllm-project/vllm/blob/300ecb0739044fe422e5492009f6242ebc61f520/tests/kernels/test_ll_bf16_router_dispatch.py#L138-L175) already tested eager and compiled SM120 with 40, 33, 32, 1 rows. The [kernel suite](https://github.com/vllm-project/vllm/blob/300ecb0739044fe422e5492009f6242ebc61f520/tests/kernels/test_ll_bf16_gemm.py) covers low-level numerics and dispatch. C extends GateLinear under dropped guards.

| Case | Original | C |
|---|---|---|
| Platforms and limits | SM120 32/33 | Also SM90 and SM100 16/17 |
| Trace order | Large first | Both large and small first |
| Empty input | Absent from this test | FP32 shape and no kernel call |
| Parametrized cases | 2 | 12, net +10 |

The original large-first 32/33 coverage remains. Six eager failures on the resolved parent were calls at zero. Three compiled cases kept mm for small input and three kept ll_bf16 at 40. All 12 passed after B. Dynamo is reset before each compiled case to avoid cross-platform cache reuse. [Stage totals](k24/results/stack-tests.csv) and [original source-tree outcomes](k24/results/tests-empty.csv) refer to different baselines. All are CPU checks with simulated capabilities. Extra FP32, bias, invariant, quantization and strided controls are local probes outside C.

On the original 300ecb073904 revision, full staged pre-commit completed on the test-only change with ty configured for Linux. 17 hooks passed, 28 had no matching files. The unmodified macOS type target reported 32 diagnostics identical on both revisions. Standard upstream pytest with repository conftests, real hardware CI, human review and DCO remain open. No publication or CI trigger.
