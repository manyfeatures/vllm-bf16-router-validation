import os,json
from pathlib import Path
out=Path(os.environ['OUT'])
def engine(**kw):
    from vllm import LLM
    return LLM(model=os.environ['MODEL'], dtype='bfloat16',max_model_len=132096,
            gpu_memory_utilization=.92,kv_cache_memory_bytes=23622320128,
            enable_prefix_caching=False,max_num_seqs=128,max_num_batched_tokens=8192,seed=42,
            limit_mm_per_prompt={'image':0,'video':0,'audio':0},**kw)
def generate(llm,ps,length):
    from vllm import SamplingParams
    opt=SamplingParams(max_tokens=length,temperature=0,ignore_eos=True,seed=42,detokenize=False)
    return [list(z.outputs[0].token_ids) for z in llm.generate([{'prompt_token_ids':p} for p in ps],opt,use_tqdm=False)]
