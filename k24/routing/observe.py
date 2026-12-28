"""Diagnostic-only graph writes. No Python decisions during replay."""
import os,json
from pathlib import Path
routers=[]
buf={}
state={}
registered=False
def register():
    global registered
    if registered or os.getenv('AUDIT','off')=='off':return
    registered=True
    import torch as t
    from vllm.model_executor.models.gemma4 import Gemma4Router
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    if os.getenv('AUDIT')=='frozen':
        import frozen
        frozen.install()
        return
    if os.getenv('AUDIT')=='causal':
        import causal
        causal.install()
        return
    init,forward,sample=Gemma4Router.__init__,GateLinear.forward,Sampler.__call__
    def setup(self,*args,**kwargs):
        init(self,*args,**kwargs)
        self.proj._audit_index=len(routers)
        routers.append(self)
    @t.library.custom_op("audit23::record",mutates_args=())
    def record(x:t.Tensor,y:t.Tensor,index:int)->t.Tensor:
        if not buf:
            buf.update(x=x.new_empty((30,128,2816)),y=y.new_empty((30,128,128)),
                       m=x.new_empty((30,),dtype=t.int32))
        n=min(128,len(x))
        buf['x'][index,:n].copy_(x[:n])
        buf['y'][index,:n].copy_(y[:n])
        buf['m'][index].fill_(len(x))
        return y.clone()
    @record.register_fake
    def fake(x,y,index):return t.empty_like(y)
    def project(self,x):
        result=forward(self,x)
        if not hasattr(self,'_audit_index'):return result
        y=result[0] if self.return_bias else result
        return self._return(record(x,y,self._audit_index))
    def observe(self,logits,input_batch):
        out=sample(self,logits,input_batch)
        if not state:return out
        b,c,teacher=state['config']
        n=input_batch.num_tokens
        m=buf['m'].tolist()
        assert len(routers)==30 and len(set(m))==1 and m[0]>=n,(n,m)
        j=state['j']
        decode=n==input_batch.num_reqs and n==b
        if decode or j==0:
            take=min(128,m[0])
            desc=dict(b=b,c=c,step=j,m=m[0],valid=min(n,take),phase='decode' if decode else 'prefill')
            for k in ('x','y'):
                z=buf[k][:,:take].contiguous().view(t.uint8).cpu().numpy()
                z.tofile(state[k])
            print(json.dumps(desc),file=state['meta'],flush=True)
        out.sampled_token_ids.fill_(teacher)
        state['j']+=1
        return out
    Gemma4Router.__init__=setup
    GateLinear.forward=project
    Sampler.__call__=observe

class Worker:
    def swap23(self,*args):
        import causal
        import torch
        with torch.inference_mode():causal.begin(*args)
    def read23(self):
        import causal
        return causal.finish()
    def arm23(self,b,c,teacher):
        import torch as t
        assert registered and not state and len(routers)==30
        path=Path(os.environ['OUT'])
        if not (path/'params.pt').exists():
            t.save(tuple(t.stack([z.detach().cpu() for z in zs]) for zs in
                    ([r.proj.weight for r in routers],[r.per_expert_scale for r in routers])),path/'params.pt')
        state.update(config=(b,c,teacher),j=0,meta=open(path/'meta','a'),
                     x=open(path/'x','ab'),y=open(path/'y','ab'))
    def finish23(self):
        for k in ('meta','x','y'):state[k].close()
        state.clear()
