"""Preserve upstream's SM12x FP32-weight path while rebasing BF16."""

import pytest
import torch
from test_ll_bf16_router_dispatch import _make_router_gate_linear


@pytest.mark.parametrize("shape", [(5120, 384), (2816, 128)])
@pytest.mark.parametrize("deferred", [False, True])
def test_fp32_eligibility(monkeypatch, shape, deferred):
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w.is_available",
        lambda: True,
    )
    gate = _make_router_gate_linear(
        monkeypatch,
        input_size=shape[0],
        output_size=shape[1],
        params_dtype=torch.float32,
        out_dtype=None if deferred else torch.float32,
    )
    if deferred:
        assert not gate.allow_ll_fp32w_gemm
        gate.set_out_dtype(torch.float32)
    assert gate.allow_ll_fp32w_gemm
    assert not gate.allow_ll_bf16_gemm
    assert gate._ll_fp32w_max_tokens == 16
    assert gate._ll_fp32w_fp32_max_tokens == 4


@pytest.mark.parametrize(
    "weight,activation,limit",
    [
        (torch.float32, torch.float32, 4),
        (torch.float32, torch.bfloat16, 16),
        (torch.float32, torch.float16, 16),
        (torch.bfloat16, torch.bfloat16, 32),
    ],
)
def test_forward(monkeypatch, weight, activation, limit):
    from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16, ll_fp32w
    from vllm.model_executor.layers.fused_moe.router import gate_linear as gl

    monkeypatch.setattr(ll_fp32w, "is_available", lambda: True)
    gate = _make_router_gate_linear(monkeypatch, params_dtype=weight)
    calls = []

    def record(name):
        def fake(x, w, **kwargs):
            calls.append(name)
            return x.new_zeros((x.size(0), 384), dtype=torch.float32)

        return fake

    monkeypatch.setattr(ll_fp32w, "LL_FP32W_GEMM_KERNEL", record("fp32w"))
    monkeypatch.setattr(ll_bf16, "ll_bf16_gemm", record("bf16"))
    monkeypatch.setattr(torch, "mm", record("mm"))
    monkeypatch.setattr(torch.nn.functional, "linear", record("linear"))
    for m in (0, 1, 4, 5, 16, 17, 32, 33):
        out, bias = gate(torch.zeros((m, 5120), dtype=activation))
        assert bias is None and out.dtype == torch.float32 and out.shape == (m, 384)
        if weight == torch.float32:
            expected = [] if not m else ["fp32w" if m <= limit else "linear"]
        elif not m and hasattr(gl, "ll_bf16_router_gemm_dispatch_impl"):
            expected = []
        else:
            # Parent still forwards empty BF16 to CuTe. Only the child fixes it.
            expected = ["bf16" if m <= limit else "mm"]
        assert calls == expected
        calls.clear()


@pytest.mark.parametrize("weight", [torch.bfloat16, torch.float32, torch.float16])
@pytest.mark.parametrize("guard", ["invariant", "bias", "output"])
def test_guard(monkeypatch, weight, guard):
    from vllm.model_executor.layers.fused_moe.router import gate_linear as gl

    monkeypatch.setattr(gl.envs, "VLLM_BATCH_INVARIANT", guard == "invariant")
    monkeypatch.setattr(
        "vllm.model_executor.kernels.linear.cute_dsl.ll_fp32w.is_available",
        lambda: True,
    )
    gate = _make_router_gate_linear(
        monkeypatch,
        params_dtype=weight,
        bias=guard == "bias",
        out_dtype=torch.bfloat16 if guard == "output" else torch.float32,
    )
    assert not gate.allow_ll_fp32w_gemm and not gate.allow_ll_bf16_gemm
