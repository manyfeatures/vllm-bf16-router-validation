# What changes when the BF16 router is dispatched at runtime?

With Dynamo guards dropped, a Python choice based on the number of input rows M can persist from tracing. Tracing prefill first can leave decode using torch.mm. Tracing a small batch first can send prefill into the low-latency path. The child PR moves the choice into a runtime operator.

## December 28 compatibility check

The new test-only commit `52fa07bd44c35c994ac8da3e2f37600c7ad4ecf4` applies to `ae6b0d38ca90b33e9277a8bbd8622b59c1556668`. The refreshed CPU run passed 12/12 focused cases. No other tests or GPU benchmarks were repeated. The original PR merged cleanly in a local simulation with main 9114aa516541. See [CPU and merge evidence](k24/tests/final/HEAD-ae6b0d38.md). The following GPU and 48-case results retain their original revisions.

## Physical H100 PCIe · K23

Stock vLLM 0.36.0 versus a backport of 300ecb073904. The batch-one router dropped from 187.48 to 64.09 µs per step. At 131,072 input tokens and B1, median decode throughput rose from 123.97 to 126.03 tok/s (+1.68%, paired 95% interval +1.59 to +1.81%). This context result belongs only to K23.

Across 1,163,340 matched router rows in 30 layers, mean absolute logit error against FP64 decreased from 3.108785e−6 to 1.964133e−6 (36.82%). The unordered top-eight set differed from FP64 on five stock rows and four backport rows. A lower average error does not guarantee identical greedy tokens. Eighteen of 108 prompts diverged within 32 tokens, consistently across three passes.

| Evaluation | Stock correct | Backport correct | Total |
|---|---:|---:|---:|
| GSM8K | 1263 | 1262 | 1319 |
| HellaSwag | 5508 | 5507 | 10042 |
| ARC-Challenge | 1130 | 1130 | 1172 |
| MMLU subset | 459 | 459 | 570 |

See [quality data](k23/results/quality.csv) and [method caveats](k23/REPORT.md). These observations cannot establish quality equivalence. Anomalous raw-text likelihoods preclude a reassuring perplexity claim.

## Physical H100 PCIe · corrected intervention

K23 assigned coefficients by rank. K24 replayed the same 18 divergent prompts plus one synthetic control using fixed prefixes. At every decode layer, the recipient kept its expert IDs. Each shared expert received the donor's post-scale coefficient by ID. An absent ID would retain its own coefficient without renormalization. All 9,330 pre-swap lists per direction matched in order during this intervention, so that fallback was never exercised.

| Intervention | Backport into stock | Stock into backport |
|---|---:|---:|
| IDs only, preserving weights by slot | 12/19 | 14/19 |
| Coefficients by rank | 19/19 | 19/19 |
| Coefficients by ID | 19/19 | 19/19 |
| Reorder intact pairs for equal sets | 2/19 | 1/19 |
| Both | 19/19 | 19/19 |

Success required matching the donor through the first different token. The passive paths contained 7,989 identical ordered lists, 962 reorderings and 379 set changes across 311 decode steps × 30 layers. Starting the substitution early kept subsequent routing aligned in this selected sample. Expert switches can still matter. The experiment does not isolate a unique responsible layer. [Paired records](k24/results/swaps.csv) and [passive audit](k24/results/audit.csv).

## Physical H100 PCIe · K24 source comparison

Base 7ac6bdd52a8df98ebb461b154887216195c33882 versus head 300ecb0739044fe422e5492009f6242ebc61f520. Python 3.14.11, PyTorch 2.14.0+cu132, FlashInfer 0.7.6.post1 instead of the upstream 0.7.7 pin. Both Python trees used shared prebuilt extensions from the 0.36.0 environment. No separate clean native builds. No GPU measurements of the later rebased stack.

| Batch | Base tok/s | Head tok/s | Median paired change | 95% interval |
|---:|---:|---:|---:|---:|
| 1 | 151.44 | 154.61 | +2.10% | +2.06 to +2.13% |
| 4 | 431.45 | 412.25 | −4.44% | −4.48 to −4.39% |
| 16 | 1105.00 | 1063.35 | −3.78% | −3.86 to −3.72% |

64 synthetic input tokens, 256 greedy outputs, 10 randomized pairs after warmup. Base ran first three times. Intervals use 10,000 paired block resamples. They cover run variation on fixed inputs. None of the 30 primary output batches matched exactly. The other 65 cells in the [grid](k24/results/GRID.md) have one pair each. B64 at 8192 exceeded the KV budget.

### Separate workload controls

Median total milliseconds including prefill, varied prompts, synchronous instrumentation, one warmup and ten repetitions within each engine. Change is base median time divided by head median time minus one. Forced mode emits identical tokens. Frozen mode also replaces expert IDs and coefficients with the base replay after computing the router.

| Batch | Mode | Base ms | Head ms | Speed change |
|---:|---|---:|---:|---:|
| 4 | Free | 2781.77 | 2863.13 | −2.84% |
| 4 | Forced tokens | 2304.80 | 2270.41 | +1.51% |
| 4 | Frozen routing | 2310.90 | 2272.58 | +1.69% |
| 16 | Free | 4224.61 | 4360.46 | −3.12% |
| 16 | Forced tokens | 2909.00 | 2864.30 | +1.56% |
| 16 | Frozen routing | 2906.27 | 2865.22 | +1.43% |

During free generation the average number of active experts per layer rose from 20.78 to 23.18 at B4 and from 43.85 to 47.48 at B16 in the diagnostic warmup. With identical prompts within a batch, free generation favored head by 1.58% and 1.07%. In separate 256-token traces, router work fell by approximately 115/86 µs per step while expert work rose by 656/662 µs. One profiled B4 response differed from its clean counterpart. Do not sum overlapping components or interpret these runs as a decomposition of clean decode time. The evidence supports a change in expert workload after divergence. Forced tokens alone already reversed the sign. A threshold change based solely on these batches is unwarranted.

[Diagnostic data](k24/results/diagnose.csv) · [Expert histograms](k24/results/experts.csv) · [Profiling summary](k24/results/profile-summary.csv)

![Separate instrumented controls](k24/figures/diagnostic.png)

## CPU only · mocked platform tests

The resolved parent passed 33 checks. Parent plus child passed 37. With the test extension and extra probes, 62 passed. Counts overlap. The 12 focused scenarios failed on the parent and passed on the child. These results validate dispatch logic. Real SM100 and SM12x execution, human review and upstream CI remain outstanding. See [coverage and provenance](CONTRIBUTING_REVIEW.md).

## Final CPU validation of Patch C · 48 focused cases

The [48 recorded outcomes](k24/tests/final/cases.csv) are four independent pytest invocations with 12 parameter combinations each. All runs used CPU, a mocked platform, real GateLinear and Dynamo's eager backend. The parent was #74547 locally reconciled with main 31f9bd03b1e8. The head was the original #75503 source at 300ecb0739044fe422e5492009f6242ebc61f520. The nonzero control removes only the final empty-input block.

| Tree | M=0 included | Passed | Empty call | Frozen dispatch | Wrong threshold | Other |
|---|---|---:|---:|---:|---:|---:|
| Parent | Yes | 0 | 6 | 6 | 0 | 0 |
| Parent | No | 6 | 0 | 6 | 0 | 0 |
| Head + C | Yes | 12 | 0 | 0 | 0 | 0 |
| Head + C | No | 12 | 0 | 0 | 0 | 0 |

On the parent, all six eager sequences reached M=0 and recorded an unwanted ll_bf16 call. All six compiled sequences failed before that check. Three large-first traces kept mm at M=16 (SM90 and SM100) or 32 (SM120). Three small-first traces kept ll_bf16 at M=40. Removing M=0 reproduced exactly these six failures. All eager nonzero boundaries passed. This isolates branch reuse under dropped guards for this shape. It provides no evidence of an incorrect architecture threshold.

The separate full-module runs passed 20/20 on the original head and 30/30 on head with C. The extended module also passed 30/30 without the empty check. Do not add these overlapping counts to the 48 focused cases. Six additional child tests outside the focused test fail on the parent because they expect child-only behavior. See [CPU protocol](k24/tests/final/README.md).

## Local contribution status

The earlier standalone test commit `98ee8d82e11291abddc81abe3ecf987c3207b333` had 300ecb073904 as its parent. Author manyfeatures. AI assistance is recorded in the commit. No DCO sign-off. The full staged pre-commit run on macOS with Linux selected as the ty target passed 17 hooks. Another 28 had no matching files. The default macOS type target produced 32 identical diagnostics on pristine head and head plus C. No type rules were suppressed. This was a staged-file run, not an all-files CI job.

See [both diffs](DIFFS.md). The only contribution for #74547 is a one-file rebase aid. Neither author's original implementation is submitted as our own.
