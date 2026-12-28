"""E2E dispatch audit. Trace and unprofiled metrics must not be aggregated."""
from common import *
import time,sys
def main():
    prof='trace' in out.name
    compile_on='nocompile' not in out.name
    kw={} if compile_on else {'compilation_config':{'mode':0,'cudagraph_mode':'FULL_DECODE_ONLY'}}
    if prof:kw['profiler_config']={'profiler':'cuda'}
    t=time.perf_counter()
    llm=engine(**kw)
    print('engine seconds',time.perf_counter()-t)
    f=open(out/'runs.jsonl','w',buffering=1)
    if prof:
        from english import english
        texts=english(llm)
    for b in (1,4,5,16,17,32):
        prompts=texts[:b] if prof else [[2]+[1000+(i+17*j)%8000 for i in range(63)] for j in range(b)]
        for rep in range(-1,1 if prof else 4):
            if prof and rep==0:llm.start_profile()
            t=time.perf_counter()
            ids=generate(llm,prompts,24 if prof else 64)
            elapsed=time.perf_counter()-t
            if prof and rep==0:llm.stop_profile()
            print(json.dumps(dict(batch=b,rep=rep,warmup=rep<0,profiled=prof,compile=compile_on,
                                  seconds=elapsed,ids=ids)),file=f)
if __name__=='__main__':main()
