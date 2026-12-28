import torch
import pytest
from quant_fixture import _make_router_gate_linear
from vllm.config import VllmConfig, set_current_vllm_config

@pytest.fixture(autouse=True)
def config(tmp_path):
    from transformers import LlamaConfig
    from vllm.config import ModelConfig
    LlamaConfig(dtype="bfloat16").save_pretrained(tmp_path)
    model = ModelConfig(model=str(tmp_path), skip_tokenizer_init=True, dtype="bfloat16")
    with set_current_vllm_config(VllmConfig(model_config=model)):
        yield

@pytest.mark.parametrize('arch',[90,100,120])
@pytest.mark.parametrize('guard',['bias','fp16','invariant','quantized'])
def test_guard(monkeypatch, arch, guard):
    from vllm.model_executor.layers.fused_moe.router import gate_linear as gl
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    monkeypatch.setattr(gl.envs,'VLLM_BATCH_INVARIANT',guard=='invariant')
    kw={}
    if guard=='quantized':
        # Instantiate the real linear method with serialized FP8 weights.
        kw['quant_config']=Fp8Config(is_checkpoint_fp8_serialized=True)
    gate=_make_router_gate_linear(monkeypatch,capability=arch,bias=guard=='bias',
        params_dtype=torch.float16 if guard=='fp16' else torch.bfloat16,**kw)
    if guard=='quantized':
        assert not gate.is_unquantized
    assert not gate.allow_ll_bf16_gemm

@pytest.mark.parametrize('arch',[90,100,120])
def test_empty_and_strided(monkeypatch,arch):
    from vllm.model_executor.kernels.linear.cute_dsl import ll_bf16
    gate=_make_router_gate_linear(monkeypatch,capability=arch)
    def dot(x,w):
        assert x.is_contiguous() and x.numel()>0
        return x.float()@w.float().T
    monkeypatch.setattr(ll_bf16,'ll_bf16_gemm',dot)
    with torch.no_grad():
        gate.weight.fill_(1)
        for m in (0,4):
            x=torch.ones((m,10240),dtype=torch.bfloat16)[:,::2]
            y,_=gate(x)
            assert y.dtype==torch.float32 and y.shape==(m,384)
            assert torch.all(y==5120)
