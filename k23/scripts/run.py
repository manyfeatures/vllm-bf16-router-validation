"""Offline vLLM step timings, no profiling. Use a fresh process for each block."""
import sys,json,time,statistics,math,hashlib,random,subprocess
from pathlib import Path
sys.path.insert(0,'scripts')
from common import engine,out
clock=time.perf_counter
def main():
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    start=clock()
    llm=engine()
    load=clock()-start
    runner=llm.llm_engine
    block=int(sys.argv[1])
    options=SamplingParams(max_tokens=256,temperature=0,seed=42,ignore_eos=True,detokenize=False,output_kind=RequestOutputKind.DELTA)
    plan=[(b,n) for n in (64,2048,8192,32768,131072) for b in (1,2,4,8,16,17,32,64,128)
          if b*(n+256)<=496586]
    rng=random.Random(23000+block)
    rng.shuffle(plan)
    f=open(out/'timings.jsonl','w',buffering=1)
    def run(b,n,warm):
        ps=[[2]+[1000+(i+17*j)%8000 for i in range(n-1)] for j in range(b)]
        seq=[[] for _ in ps];stamps=[[] for _ in ps]
        t=clock()
        for i,p in enumerate(ps):
            runner.add_request(str(i),{'prompt_token_ids':p},options)
        while runner.has_unfinished_requests():
            events=runner.step()
            now=clock()
            for resp in events:
                j=int(resp.request_id)
                ids=resp.outputs[0].token_ids
                stamps[j].extend([now]*len(ids));seq[j].extend(ids)
        assert all(len(s)==256 for s in seq)
        ts=sorted((z-a)*1000 for row in stamps for a,z in zip(row,row[1:]))
        first=[s[0]-t for s in stamps];end=max(s[-1] for s in stamps)-t
        print(json.dumps(dict(batch=b,context=n,block=block,variant=out.name.split('-')[0],warmup=warm,init_s=load,
            time=time.time(),ttft_ms=statistics.median(first)*1000,latency_s=end,decode_tps=255*b/(end-min(first)),
            throughput=b*256/end,tpot_ms=statistics.mean((s[-1]-s[0])/255 for s in stamps)*1000,
            itl_ms=[ts[math.ceil(q*len(ts))-1] for q in (.5,.95,.99)],
            sha=hashlib.sha256(json.dumps(seq).encode()).hexdigest())),file=f)
        print('warm' if warm else 'measure',b,n,end)
    run(1,64,True)
    for b,n in plan:
        if block>=3 and (b,n) not in [(1,64),(4,64),(16,64),(17,64),(32,64),(1,131072)]:continue
        run(b,n,True)
        run(b,n,False)
if __name__=='__main__':main()
