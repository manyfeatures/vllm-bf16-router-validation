# BF16 router dispatch on H100 PCIe

Independent comparison of [vLLM PR #75503](https://github.com/vllm-project/vllm/pull/75503) backported to 0.36.0 against stock 0.36.0. This study covers one SM90 GPU and one BF16 model. It does not evaluate the SM12x tuning change.

The backport reduced batch-one router time from 187.48 to 64.09 µs per step. Whole-model decode improved by 2.10% at 64 input tokens and regressed at batches 4 and 16. The intervention analysis distinguishes rank-based coefficient swaps from matching coefficients by expert ID.

- [Corrected expert-ID intervention](../k24/routing/RESULTS.md)
- [Methods, evidence and limits](REPORT.md)
- [Reproduction and offline checks](REPRODUCE.md)
- [Environment and patch digests](environment.json)
- [Source notices](patches/NOTICES.md)

![Decode performance](figures/01-throughput.png)
![Context sweep](figures/02-context.png)
![FP64 error](figures/03-error.png)
![Router timing](figures/04-latency.png)
![Routing disagreements](figures/05-routing.png)

The results folder contains summaries and per-block measurements. The bundle excludes checkpoints, activations, generated text, dataset records and profiler traces. The 108 original evaluation prompts are included. Keep fresh run outputs separate from any files you share.
