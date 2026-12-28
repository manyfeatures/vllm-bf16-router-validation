# Final CPU validation of Patch C

The parent here is #74547 rebased locally onto 31f9bd03b1e8 with the GateLinear conflict resolved. The child is the original upstream Python tree at 300ecb0739044fe422e5492009f6242ebc61f520. The child test file was patched directly. No GPU was visible. The tests used mocked platform capabilities, kernel spies and PyTorch Dynamo with the eager backend and guards dropped. No real GPU kernel ran.

| Focused suite | Pass | Empty input | Frozen compiled dispatch | Wrong threshold | Other |
|---|---:|---:|---:|---:|---:|
| Parent, full | 0 | 6 | 6 | 0 | 0 |
| Parent, nonzero | 6 | 0 | 6 | 0 | 0 |
| Child, full | 12 | 0 | 0 | 0 | 0 |
| Child, nonzero | 12 | 0 | 0 | 0 | 0 |

Counts use the first failing assertion per case. The six compiled failures occurred before the empty check. The six eager runs reached M=0 and recorded ll_bf16. Removing the empty block left the same six compiled failures. In each architecture, large-first retained mm at the inclusive limit. Small-first retained ll_bf16 at 40. Eager tests selected the correct path on both sides of each limit. These counts describe the tested shape and orders.

The entire original child module passed 20/20 on head, then 30/30 with C, and 30/30 in the nonzero control. Running the entire child module against the parent produced six additional expected failures outside the focused test (three broader shape guards, one force_fp32_compute and two split-K defaults). Full and nonzero parent totals were 12/30 and 18/30 passing respectively. The parent's own test module is different.

To reproduce, use the same test file for both Python trees in a neutral pytest directory. Set CUDA_VISIBLE_DEVICES empty, NVIDIA_VISIBLE_DEVICES=void and VLLM_TARGET_DEVICE=cpu. Keep the corresponding tree first on PYTHONPATH. A neutral directory avoids the root vLLM conftests. Use the same binary dependencies as the study.

```bash
cp "$PATCHED/tests/kernels/test_ll_bf16_router_dispatch.py" full.py
sed '/^    empty = x.new_empty/,/^    assert not calls/d' full.py >nonzero.py
# Run each command with tree=parent and tree=head in the matching environment.
python -m pytest -q full.py -k gate_linear_dispatch_limit --tb=short --junitxml="focus-$tree-full.xml"
python -m pytest -q nonzero.py -k gate_linear_dispatch_limit --tb=short --junitxml="focus-$tree-nonzero.xml"
```

Parent pytest exit code 1 is expected. Run classify.py with the directory containing the four JUnit reports to regenerate cases.csv. The XML contains local environment metadata and is excluded.
