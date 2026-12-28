# Source provenance

`75503.patch` contains changes derived from [vLLM 0.36.0](https://github.com/vllm-project/vllm/tree/v0.36.0) and [PR #75503 at the tested commit](https://github.com/vllm-project/vllm/tree/300ecb0739044fe422e5492009f6242ebc61f520).

SPDX-License-Identifier: Apache-2.0

SPDX-FileCopyrightText: Copyright contributors to the vLLM project

The patch replaces gate_linear.py and ll_bf16.py with the PR versions and adapts kernel_warmup.py to the 0.36.0 API. The original source headers remain present when applied. The [Apache License 2.0 text](LICENSE) is identical at both revisions. Neither repository root listed a separate NOTICE file at review time. The patch is a study backport, not an upstream release.

The original research materials, including scripts, prompts, tables and plots, are licensed under the [Apache License 2.0](../../LICENSE). Imported libraries, benchmark datasets, the Gemma model and NVIDIA tools remain subject to their own terms and are not redistributed. The data preparation script retrieves public datasets only when run separately.
