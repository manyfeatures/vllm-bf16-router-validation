"""Private matched-prefix replay. Data movement at request boundaries only."""
import os
from pathlib import Path
import torch as t
state={}
routers=[]
def install():
    from vllm.model_executor.models.gemma4 import Gemma4Router
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    init,route,sample=Gemma4Router.__init__,Gemma4Router.routing_function,Sampler.__call__
    def setup(self,*args,**kwargs):
        init(self,*args,**kwargs)
        self.idx24=len(routers)
        routers.append(self)

    def wrap(self,*args,**kwargs):
        w,i=route(self,*args,**kwargs)
        m=i.shape[0]
        if m>64:return w,i
        if not state:
            for name,dt in [('ids',i.dtype),('wt',w.dtype)]:
                state[name]=t.zeros((30,257,64,8),dtype=dt,device=i.device)
                state[name+'0']=t.zeros_like(state[name])
            state['pos']=t.zeros(30,dtype=t.long,device=i.device)
            state['freeze']=t.zeros((),dtype=t.bool,device=i.device)
            state['m']=t.zeros((30,257),dtype=t.int32,device=i.device)
        layer=self.idx24
        at=state['pos'][layer:layer+1].clamp(max=256)
        result=[]
        for k,y in [('wt',w),('ids',i)]:
            fixed=state[k+'0'][layer].index_select(0,at)[0,:m]
            z=t.where(state['freeze'],fixed,y)
            state[k][layer,:,:m].index_copy_(0,at,z.unsqueeze(0))
            result.append(z)
        state['m'][layer].index_fill_(0,at,m)
        state['pos'][layer].add_(1)
        return tuple(result)

    def sampler(self,logits,input_batch):
        out=sample(self,logits,input_batch)
        if 'mode' in state:
            if state['mode']!='free':
                out.sampled_token_ids.fill_(1000+state['j']%8000)
            state['j']+=1
        return out
    Gemma4Router.__init__=setup
    Gemma4Router.routing_function=wrap
    Sampler.__call__=sampler

class Worker:
    @t.inference_mode()
    def start24(self,name,mode,b,folder):
        assert len(routers)==30 and state and 'mode' not in state
        state.update(j=0,mode=mode,b=b,name=name)
        state['pos'].fill_(1)
        state['freeze'].fill_(mode=='frozen')
        state['m'].zero_()
        if mode=='frozen':
            saved=t.load(Path(folder)/(name+'.pt'),weights_only=True,map_location='cuda')
            for k in ('wt','ids'):
                state[k+'0'][:,:,:saved[k].shape[2]].copy_(saved[k])
            state['expected']=saved['m'].cpu()
    @t.inference_mode()
    def end24(self,save):
        assert state['j'] in (256,257),state['j']
        mode=state.pop('mode')
        b=state['b']
        sizes=state['m'][:,:256].cpu()
        observed=state['pos'].tolist()
        assert sizes[:,1:].min()>=b and min(observed)>=256,(observed,sizes[:,1:].amin(1).tolist(),sizes[0,:6].tolist())

        high=int(sizes.max())
        assert high<=64
        if mode=='frozen':
            assert t.equal(sizes,state.pop('expected'))
            for k in ('wt','ids'):
                assert t.equal(state[k][:,1:256,:b],state[k+'0'][:,1:256,:b])
        if save and mode=='teacher':
            t.save(dict(m=sizes,**{k:state[k][:,:,:high].cpu().contiguous() for k in ('ids','wt')}),
                   Path(os.environ['OUT'])/(state['name']+'.pt'))
        if save:
            idx=state['ids'][:,1:256,:b].long()
            hist=t.zeros(30,255,128,device='cuda',dtype=t.int32)
            hist.scatter_add_(2,idx.flatten(2),t.ones_like(idx.flatten(2),dtype=t.int32))
            assert (hist.sum(2)==b*8).all()
            t.save((sizes,hist.cpu()),Path(os.environ['OUT'])/(state['name']+'-'+mode+'.hist'))
        return high,state['j']
