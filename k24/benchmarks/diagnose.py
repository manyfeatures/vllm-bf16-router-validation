from common import *
import sys,time,random,hashlib
os.environ['VLLM_ENABLE_V1_MULTIPROCESSING']='0'
llm=engine(async_scheduling=False,worker_extension_cls='frozen.Worker')
donor=sys.argv[1]
f=open(out/'diagnostics.jsonl','w',buffering=1)
for b in (4,16):
    for same in (False,True):
        name=f'b{b}-same{int(same)}'
        ps=[[2]+[1000+(i+17*(0 if same else j))%8000 for i in range(63)] for j in range(b)]
        generate(llm,ps,256)
        for rep in range(-1,10):
            modes=['teacher','free','frozen']
            if rep>=0:random.Random(42+rep).shuffle(modes)
            for mode in modes:
                llm.collective_rpc('start24',args=(name,mode,b,donor))
                start=time.perf_counter()
                ids=generate(llm,ps,256)
                sec=time.perf_counter()-start
                m,steps=llm.collective_rpc('end24',args=(rep==-1,))[0]
                if mode!='free':assert ids==[list(range(1000,1256))]*b,[(len(x),x[:3],x[-3:]) for x in ids]
                print(json.dumps(dict(batch=b,same=same,mode=mode,rep=rep,m=m,sampler_steps=steps,seconds=sec,
                    digest=hashlib.sha256(json.dumps(ids).encode()).hexdigest())),file=f)
