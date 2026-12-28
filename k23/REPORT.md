# BF16 Gemma router validation

## Scope and baseline

We compared stock vLLM 0.36.0 with a backport of [the tested PR revision](https://github.com/vllm-project/vllm/pull/75503/changes/300ecb0739044fe422e5492009f6242ebc61f520). The stock graph contained 30 FP32-output torch.mm projections. In the backport each projection uses a runtime custom operator. The original Python size branch selected the large-M path during tracing. The runtime operator can reach the existing small-M implementation during graph capture. No upstream head-versus-base build was benchmarked. Hardware, software versions and digests are recorded in environment.json. The checkpoint revision was not captured.

## Matched-input numerics

One row is one valid token at one router. We collected 1,082,700 decode rows and 80,640 prefill rows across 30 layers. Fixed continuations were forced after prompts made from the evaluation inputs. Only the first prefill step and up to 128 rows per layer were retained. For larger prefill matrices the replay preserved M and filled uncaptured rows with zeros. Native replay matched the retained model logits bit for bit. Batch 5 and 17 padded to M=8 and 24. Unpadded controls were excluded from pooled results.

Both projections used identical BF16 inputs and weights. The reference multiplies their exact FP64 conversions, with independent CPU checks on 3,240 dot products. The mean absolute error (MAE) pools 148,907,520 logits, weighting groups by valid count. It changed from 3.108785e-6 to 1.964133e-6 (36.8199% lower). In the 4,500 B1/64 decode rows it changed from 3.087161e-6 to 8.791494e-8, a ratio of 35.115. Across all 14,460 M=1 rows the ratio was 35.227. At M≤16 the backport had lower per-row L2 in 472,290/472,290 actual rows. All 691,050 larger rows tied.

The reference sorts equal logits by ascending ID and applies top-8 softmax renormalization and per-expert scale. The implementations use Gemma's installed routing function. Relative to FP64, top-1 mismatches were 1 versus 0, unordered top-8 mismatches 5 versus 4, ordered mismatches 28 versus 19. These categories overlap. One stock/PR set difference occurred at batch 8, context 64, layer 28 (zero-based). The eighth expert changed from 70 to 82, which matched the reference. Its reference margin was 5.35e-7. One event cannot establish a general distribution of switch probabilities.

## Greedy divergence and intervention

Of 108 distinct prompts, 18 differed within 32 tokens. We ran three passes in one engine per variant. The 18 prompts are counted once. One separate 64-token synthetic control brings the diagnostic sample to 19 pairs. The diagnostic graph evaluated both paths. Each passive branch matched clean predictions up to and including the first divergent token. Forcing the stock prefix removed differences in previously sampled tokens. Hidden states could still diverge. At the first decode step all pairs had identical layer-zero router inputs and different projection scores and coefficients. Expert sets later differed in 18 pairs and order changed without set changes in one.

| All-layer substitution | PR into stock | Stock into PR |
|---|---:|---:|
| IDs by rank | 12/19 | 14/19 |
| Coefficients by rank | 19/19 | 19/19 |
| Both | 19/19 | 19/19 |

Success means matching every donor prediction through the first differing token on a shared prefix. At each step and layer we substituted the donor's eight post-scale coefficients in rank order, retaining the recipient's current IDs in the coefficient-only arm. The diagnostic graph did not record the intervened IDs at every step. ID-aligned errors in the isolated comparison and rank-based swaps in the intervention are different operations. We cannot conclude that the same experts always received the same coefficients, or that expert switches are unnecessary. This is a selected set of divergences and does not estimate a population causal effect.

## Timing

See results/performance.csv for all 31 cells and results/blocks.csv for 135 paired observations. Synthetic inputs, greedy 256-token generation and a fresh engine per variant per randomized block. Each cell has a separate warmup. For the six main cells we measured ten pairs. The other 25 cells have three pairs, so their intervals are exploratory. Each throughput is a median. Changes are medians of within-block percentage differences. We resampled matched blocks 10,000 times and report percentile 95% intervals. No token-level resampling. With B simultaneous requests the decode rate is B × 255 divided by the time from the earliest first token to the final token. Later chunked prefill may overlap. The overall rate counts all B × 256 tokens from enqueueing.

The B1/64 gain was 2.10% [2.05%, 2.17%]. At 131,072 tokens the decode gain was 1.68% [1.59%, 1.81%], while total request latency moved from 8.585 to 8.557 seconds. B4/64 regressed 4.45% and B16/64 regressed 3.69%. The sign changed at some longer contexts. These results do not isolate fixed expert workloads.

Nsight Systems used separate English prompts, 64 input and 24 generated tokens. Profiling times were excluded from the clean runs. For B1, 21 interior decode steps per compiled path showed 60 versus 30 projection launches per step and a 2.9254× projection speedup. With compilation disabled, stock and patched projections took 64.13 and 64.37 µs per step. At B4, the projection saved 115.60 µs while measured expert time increased 214.85 µs. At B16 the English trace favored the patch, so the clean regression remains unexplained. CPU waits overlap GPU work. Do not sum inclusive waits, graph activity and step time.

## Evaluation limits

See results/quality.csv for paired changes. Five-shot GSM8K used the first five training demonstrations and strict numeric extraction after ####. Stock scored 1263/1319 and the PR 1262/1319. The one loss had zero-based index 831. Stock finished in 497 tokens. The PR hit 512 tokens and produced the correct answer at 640 on a post-hoc 1024-token rerun of the same 128-question group. SHA-256 matched the decoded first 512 tokens to the earlier text. This does not certify token-ID equality. The original grade stands. The paired difference was −0.076 percentage points [−0.227, 0.000].

HellaSwag uses all 10,042 validation questions, scored by continuation likelihood normalized by character length. There was one gain and two losses. ARC-Challenge uses 1,172 questions and MMLU uses 10 per subject across 57 subjects, with greedy letter answers. Exact two-sided McNemar p=1 for GSM8K and HellaSwag. Unusual raw-text likelihoods warrant caution about absolute likelihood-based scores. We draw no quality conclusion from perplexity. Neither identical aggregate scores nor these intervals establish equivalence.
