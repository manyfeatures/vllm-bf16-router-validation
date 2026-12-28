"""Diagnostic graph for matched-prefix A/C interventions, batch one only."""
import torch as t
from pathlib import Path
import os,json
from vllm.model_executor.models.gemma4 import Gemma4Router,Gemma4DecoderLayer
from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear
from vllm.v1.worker.gpu.sample.sampler import Sampler
from observe import routers,state
buf={}
def install():
    init,forward,route,sample=Gemma4DecoderLayer.__init__,GateLinear.forward,Gemma4Router.routing_function,Sampler.__call__
    def setup(self,*args,**kw):
        init(self,*args,**kw)
        if self.router is not None:
            i=len(routers)
            routers.append(self.router)
            self.router.proj._audit_index=i
            layer=self.post_feedforward_layernorm_2
            norm=layer.forward
            def wrapped(x):
                return norm(snapshot(x,i))
            layer.forward=wrapped
    @t.library.custom_op('causal23::snapshot',mutates_args=())
    def snapshot(x:t.Tensor,i:int)->t.Tensor:
        if len(x)==1:buf['moe'][i].copy_(x[0])
        return x.clone()
    @snapshot.register_fake
    def snap_fake(x,i):return t.empty_like(x)
    @t.library.custom_op('causal23::gate',mutates_args=())
    def gate(x:t.Tensor,w:t.Tensor,i:int)->t.Tensor:
        if not buf:
            for k,n,dt in [('x',2816,x.dtype),('moe',2816,x.dtype),('gate',128,t.float32),('ids',8,t.int32),
                           ('wt',8,t.float32),('forceids',8,t.int32),('forcewt',8,t.float32),('mask',5,t.bool),('status',1,t.int32)]:
                buf[k]=t.zeros((30,n),device=x.device,dtype=dt)
        a=t.mm(x,w.T,out_dtype=t.float32)
        if len(x)!=1:return a
        c=t.ops.vllm.ll_bf16_router_gemm_dispatch(x,w,16)
        y=t.where(buf['mask'][i,0],c,a)
        buf['x'][i].copy_(x[0])
        buf['gate'][i].copy_(y[0])
        return y
    @gate.register_fake
    def gf(x,w,i):return x.new_empty((x.shape[0],w.shape[0]),dtype=t.float32)
    def project(self,x):
        if not hasattr(self,'_audit_index'):return forward(self,x)
        return self._return(gate(x,self.weight,self._audit_index))
    def routed(self,*args,**kw):
        wt,ids=route(self,*args,**kw)
        if len(wt)==1:
            i=self.proj._audit_index
            donor=buf['forceids'][i]
            same=ids.unsqueeze(-1)==donor[None,None,:]
            found=same.any(-1)
            exact=(ids==donor).all()
            category=t.where(exact,0,t.where(found.all(),1,2))
            buf['status'][i].copy_(category)
            # Retain recipient weights for missing IDs. No implicit renormalization.
            aligned=t.where(found,(same*buf['forcewt'][i]).sum(-1),wt)
            wt=t.where(buf['mask'][i,3],aligned,wt)
            # Reorder intact ID-weight pairs only for equal sets.
            reorder=buf['mask'][i,4]&found.all()
            ordered=(same*wt.unsqueeze(-1)).sum(1)
            wt=t.where(reorder,ordered,wt)
            ids=t.where(reorder,donor,ids)
            ids=t.where(buf['mask'][i,1],buf['forceids'][i],ids)
            wt=t.where(buf['mask'][i,2],buf['forcewt'][i],wt)
            buf['ids'][i].copy_(ids[0])
            buf['wt'][i].copy_(wt[0])
        return wt,ids
    def observe(self,logits,input_batch):
        out=sample(self,logits,input_batch)
        if not state:return out
        j=len(state['rows'])
        assert logits.shape[0]==1
        scores=logits[0].float()
        values,ids=scores.topk(2)
        token=int(out.sampled_token_ids.item())
        state['rows'].append(dict(step=j,pred=token,top=ids.tolist(),values=values.tolist(),margin=float(values[0]-values[1])))
        if j and 'donor' in state:
            state['rows'][-1]['categories']=buf['status'].flatten().tolist()
            state['rows'][-1]['ids']=buf['ids'].tolist()
        if state['save']:
            for k in ('x','gate','wt','ids','moe'):
                state[k].append(buf[k].cpu() if j else t.zeros_like(buf[k],device='cpu'))
            state['lm'].append(scores.cpu())
        out.sampled_token_ids.fill_(state['teacher'][j])
        if 'donor' in state and j+1<len(state['teacher']):
            for k in ('ids','wt'):buf['force'+k].copy_(state['donor'][k][j+1])
        return out
    Gemma4DecoderLayer.__init__=setup
    GateLinear.forward=project
    Gemma4Router.routing_function=routed
    Sampler.__call__=observe

def begin(arm,teacher,name,donor,kind,layer):
    assert not state and len(routers)==30
    state.update(teacher=teacher,rows=[],save=not donor,name=name,x=[],gate=[],wt=[],ids=[],moe=[],lm=[])
    buf['mask'].zero_()
    buf['mask'][:,0].fill_(arm=='C')
    if donor:
        state['donor']=t.load(Path(os.environ['OUT'])/(donor+'.pt'),weights_only=True)
        for k,letter in enumerate('iwap',1):
            if letter in kind:buf['mask'][:,k].fill_(True) if layer<0 else buf['mask'][layer,k].fill_(True)
def finish():
    if state['save']:
        data={k:t.stack(state[k]) for k in ('x','gate','wt','ids','moe','lm')}
        assert data['wt'][1].abs().sum(1).min()>0 and data['moe'][1].abs().sum(1).min()>0
        t.save(data,Path(os.environ['OUT'])/(state['name']+'.pt'))
    rows=state['rows']
    state.clear()
    return rows
