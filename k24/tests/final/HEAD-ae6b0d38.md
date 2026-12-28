# Patch C compatibility · 2026-12-28

The [new PR head](https://github.com/vllm-project/vllm/commit/ae6b0d38ca90b33e9277a8bbd8622b59c1556668) merges 60d790863c710ca0b44a0630a876e14a30db8caf into the previously tested 300ecb0739044fe422e5492009f6242ebc61f520. The five PR files match the previous revision byte for byte. The original Patch C passed git apply --check --index. Reapplying it as a standalone email changed only the commit identifier in the exported patch.

## Focused CPU run

The exact head's vllm Python tree was exported with git archive. The test module was patched in that checkout and copied into a neutral directory, outside the upstream conftests. The isolated environment reused K24's prebuilt dependencies, including the pilot _C extension from 8215411643d993d06e1fbcc9b0806f58b68cdfef. No source patches to production modules. No GPU device or network inside the container.

The first setup attempt preceded archive extraction and stopped before pytest. After extraction one focused pytest invocation completed. Use the same neutral layout with the head's Python package and compatible compiled dependencies on PYTHONPATH.

```bash
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void VLLM_TARGET_DEVICE=cpu OMP_NUM_THREADS=1
python -m pytest -vv -k test_gate_linear_dispatch_limit test_ll_bf16_router_dispatch.py --tb=short
```

12 passed, 18 deselected, 3 deprecation warnings (8.95 s). [Case results](cases-ae6b0d38.csv). The three platform mocks used two trace orders and eager/compiled execution. Each sequence ends at M=0. The historical 48-case control and full-module results were not repeated.

## Merge check

Both REST snapshots returned open, non-draft, mergeable=true and mergeable_state=unstable for #75503. #74547 returned false/dirty. GitHub's generated merge commit 13ee6d6336be4c4b8a5b8ad04558749fd8cc751b had an older main parent 54247c01c88f4df7c5f4dde15d0350dbcee3fae0. We checked current main separately. The [comparison](https://github.com/vllm-project/vllm/compare/9114aa5165413dbe06ef5e763b88bc4ec91bc17a...ae6b0d38ca90b33e9277a8bbd8622b59c1556668) identified the merge base used with shallow checkouts.

```bash
git merge-tree --write-tree --merge-base=60d790863c710ca0b44a0630a876e14a30db8caf \
  9114aa5165413dbe06ef5e763b88bc4ec91bc17a ae6b0d38ca90b33e9277a8bbd8622b59c1556668
```

Exit 0. Result tree 5e832ebee645af1c73f28feb229ef815fc6cb384. No conflicts. Main also changed kernels.yaml and kernel_warmup.py, but their edits merged automatically. The comparison used the original PR tip without Patch C. The PR contains aaf07665358cb00cbcb36dc2d14a5a6552174afd, so a separate parent merge is not a technical prerequisite. The older conflict aid for #74547 does not apply here.

The [pre-run-check annotation](https://github.com/vllm-project/vllm/actions/runs/52017089099/job/160832555600) reported one prior merged PR and no qualifying label under the [CI eligibility policy](https://github.com/vllm-project/vllm/blob/ae6b0d38ca90b33e9277a8bbd8622b59c1556668/.github/workflows/_reusable-pre-commit.yml#L18-L49). No labels requested or changed, no workflow reruns. This does not establish a source conflict or a test failure. A previous report of mergeable=false for #75503 could not be reproduced.
