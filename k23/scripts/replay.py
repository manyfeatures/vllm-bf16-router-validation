"""One image per implementation. Keep raw vectors in private scratch."""
import torch as t,os,json,sys,time
from pathlib import Path
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.model_executor.models.gemma4 import gemma4_fused_routing_kernel_triton as route
out=Path(os.environ['OUT'])
root=Path(sys.argv[1])
arm=out.name.split('-')[0]
w,s=t.load(root/'params.pt',map_location='cuda',weights_only=True)
assert w.shape==(30,128,2816) and w.dtype==t.bfloat16
def project(x,z):
    if arm=='candidate':return t.ops.vllm.ll_bf16_router_gemm_dispatch(x,z,16)
    return t.mm(x,z.T,out_dtype=t.float32)
def write(f,z):
    z.contiguous().view(t.uint8).cpu().numpy().tofile(f)
def inputs():
    xs=open(root/'x','rb')
    ys=open(root/'y','rb')
    for line in open(root/'meta'):
        d=json.loads(line)
        n=min(d['m'],128)
        def take(f,k,dt,size):
            a=bytearray(f.read(n*30*k*size))
            return t.frombuffer(a,dtype=dt).view(30,n,k).cuda()
        x=take(xs,2816,t.bfloat16,2)
        y=take(ys,128,t.float32,4)
        yield d,x,y
    assert not xs.read(1) and not ys.read(1)
@t.inference_mode()
def trace():
    d,x,_=next(inputs())
    assert x.shape[1]>=32
    for m in (1,2,4,5,8,16,17,24,32):
        project(x[0,:m],w[0])
    t.cuda.synchronize()
    t.cuda.cudart().cudaProfilerStart()
    for m in (1,2,4,5,8,16,17,24,32):
        with t.cuda.nvtx.range(f'{arm}_{m}'):
            for i in range(30):project(x[i,:m],w[i])
            t.cuda.synchronize()
    t.cuda.cudart().cudaProfilerStop()
@t.inference_mode()
def replay():
    fs={k:open(out/k,'wb') for k in ('scores','ids','weights','ref')}
    meta=open(out/'meta','w')
    wd=w.double()
    count=bad=0
    for d,x,y in inputs():
        cases=[(d,x)]
        if d['phase']=='decode' and d['m']!=d['valid']:
            cases.append(({**d,'phase':'unpadded','m':d['valid']},x[:,:d['valid']]))
        for cfg,z in cases:
            n=cfg['valid']
            if cfg['m']>128:
                # Retain exact M and first 128 captured rows. GEMM rows are independent.
                assert cfg['phase']=='prefill'
                padded=z.new_zeros((cfg['m'],2816))
                def row(a,b):
                    padded[:len(a)].copy_(a)
                    return project(padded,b)[:n].clone()
                scores=t.stack([row(a,b) for a,b in zip(z,w)])
            else:
                scores=t.stack([project(a,b) for a,b in zip(z,w)])
            if arm=='native' and cfg['phase']!='unpadded':
                bad+=int((scores[:,:n].view(t.int32)!=y[:,:n].view(t.int32)).sum())
            scores=scores[:,:n].contiguous()
            wt,ids=zip(*(route(u,8,v) for u,v in zip(scores,s)))
            write(fs['scores'],scores)
            write(fs['ids'],t.stack(ids).int())
            write(fs['weights'],t.stack(wt).float())
            if arm=='native':write(fs['ref'],t.bmm(z[:,:n].double(),wd.transpose(1,2)))
            print(json.dumps(cfg),file=meta)
            count+=30*n
    print('rows including controls',count,'stock mismatch elements',bad)
    write(open(out/'scale','wb'),s.float())
    assert bad==0
if __name__=='__main__':
    if 'trace' in out.name:trace()
    else:replay()
