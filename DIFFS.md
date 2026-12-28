# Two proposed changes

These changes target different authors. They are not a patch series.

## #74547 · gate_linear.py conflict delta

````diff
--- a/vllm/model_executor/layers/fused_moe/router/gate_linear.py
+++ b/vllm/model_executor/layers/fused_moe/router/gate_linear.py
@@ -62,6 +62,9 @@
     # Largest batch for which tier 1 beats the cuBLAS epilogue. Subclasses
     # whose router shape stays ahead further up the range may raise it.
     LL_BF16_MAX_TOKENS = 16
+    # DeepSeek-V4.1 router shape (K, N) with an SM120-tuned ll_bf16 config.
+    SM120_LL_BF16_ROUTER_SHAPE = (5120, 384)
+    SM120_LL_BF16_MAX_TOKENS = 32
     # Largest batch for which tier 3 (ll_fp32w) beats cuBLAS.
     LL_FP32W_MAX_TOKENS = 32
     # On SM12x, ll_fp32w beats cuBLAS across measured router shapes up to
@@ -127,6 +130,13 @@
         can_use_specialized_kernels &= self.is_unquantized
 
         self.allow_specialized_router_gemm = can_use_specialized_kernels
+        self._sm120_ll_bf16_router = (
+            is_sm120
+            and self.is_unquantized
+            and not bias
+            and not batch_invariant
+            and (input_size, output_size) == self.SM120_LL_BF16_ROUTER_SHAPE
+        )
         self._sm120_ll_fp32w_router = (
             is_sm120 and self.is_unquantized and not bias and not batch_invariant
         )
@@ -208,6 +218,7 @@
         # SM90+ required because:
         # 1. PDL support. Both dot-product and split-K kernels.
         # 2. Thread Block Clusters. Split-K kernel for cross-CTA reduction.
+        # SM120 supports ll_bf16_gemm for the tuned DeepSeek-V4.1 router shape.
         # SM12x supports ll_fp32w_gemm (dot-product only, no clusters) for any
         # fp32-weight router shape up to SM120_LL_FP32W_MAX_TOKENS (bf16/fp16)
         # and SM120_LL_FP32W_FP32_MAX_TOKENS (fp32).
@@ -251,7 +262,18 @@
             self._ll_fp32w_fp32_max_tokens = min(
                 self._ll_fp32w_max_tokens, self.SM120_LL_FP32W_FP32_MAX_TOKENS
             )
+        if self._sm120_ll_bf16_router:
+            from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import (
+                is_available as is_ll_bf16_gemm_available,
+            )
 
+            self.allow_ll_bf16_gemm = (
+                is_ll_bf16_gemm_available()
+                and self.weight.dtype == torch.bfloat16
+                and self.out_dtype == torch.float32
+            )
+            self.LL_BF16_MAX_TOKENS = self.SM120_LL_BF16_MAX_TOKENS
+
         self._register_ll_fp32w_warmup()
         if self.allow_bf16x3_router_gemm and is_hopper:
             self._register_sm90_bf16x3_warmup()
````

## #75503 · test-only Patch C

````diff
diff --git a/tests/kernels/test_ll_bf16_router_dispatch.py b/tests/kernels/test_ll_bf16_router_dispatch.py
index 9e00ee6..de3fa05 100644
--- a/tests/kernels/test_ll_bf16_router_dispatch.py
+++ b/tests/kernels/test_ll_bf16_router_dispatch.py
@@ -1,6 +1,6 @@
 # SPDX-License-Identifier: Apache-2.0
 # SPDX-FileCopyrightText: Copyright contributors to the vLLM project
-"""Device-free dispatch and split-K default tests for the SM12x ll_bf16 router path."""
+"""Device-free dispatch and split-K default tests for the ll_bf16 router path."""
 
 import pytest
 import torch
@@ -20,7 +20,9 @@ class _Platform:
         return False
 
     def is_device_capability(self, capability) -> bool:
-        return False
+        if isinstance(capability, tuple):
+            capability = 10 * capability[0] + capability[1]
+        return self._capability == capability
 
     def is_device_capability_family(self, capability: int) -> bool:
         return self._capability // 10 == capability // 10
@@ -136,13 +138,17 @@ def test_sm120_gate_linear_ll_bf16_guards(monkeypatch, params_dtype, bias, out_d
 
 
 @pytest.mark.parametrize("compiled", [False, True])
-def test_sm120_gate_linear_dispatch_limit(monkeypatch, compiled):
+@pytest.mark.parametrize(("capability", "limit"), [(90, 16), (100, 16), (120, 32)])
+@pytest.mark.parametrize("small_first", [False, True])
+def test_gate_linear_dispatch_limit(
+    monkeypatch, compiled, capability, limit, small_first
+):
     """The batch size selects the kernel at run time, also in a compiled graph.
 
     vLLM drops the Dynamo guards, so a Python branch on the batch size keeps
     the choice of the first traced batch.
     """
-    gate = _make_router_gate_linear(monkeypatch).to(_DEVICE)
+    gate = _make_router_gate_linear(monkeypatch, capability=capability).to(_DEVICE)
     from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16
 
     calls = []
@@ -158,13 +164,18 @@ def test_sm120_gate_linear_dispatch_limit(monkeypatch, compiled):
     monkeypatch.setattr(ll_bf16, "ll_bf16_gemm", fake_ll_bf16)
     monkeypatch.setattr(torch, "mm", fake_mm)
     if compiled:
+        # Dropped guards can reuse a previous case's platform-specific limit.
+        torch.compiler.reset()
         gate.compile(
             backend="eager",
             fullgraph=True,
             dynamic=True,
             options={"guard_filter_fn": torch.compiler.skip_all_guards_unsafe},
         )
-    for tokens, kernel in ((40, "mm"), (33, "mm"), (32, "ll_bf16"), (1, "ll_bf16")):
+    cases = [(40, "mm"), (limit + 1, "mm"), (limit, "ll_bf16"), (1, "ll_bf16")]
+    if small_first:
+        cases = cases[2:3] + cases[:2] + cases[3:]
+    for tokens, kernel in cases:
         x = torch.randn(tokens, 5120, dtype=torch.bfloat16, device=_DEVICE)
         out, bias = gate(x)
         assert bias is None
@@ -172,6 +183,12 @@ def test_sm120_gate_linear_dispatch_limit(monkeypatch, compiled):
         assert out.dtype == torch.float32
         assert calls.pop() == (kernel, tokens)
 
+    empty = x.new_empty((0, x.shape[1]))
+    out, _ = gate(empty)
+    assert out.shape == (0, 384)
+    assert out.dtype == torch.float32
+    assert not calls
+
 
 @pytest.mark.parametrize(
     ("capability", "K", "N", "M", "backend", "split_k", "num_stages", "bs"),
````
