"""Non-overlapping decode accounting from the six English Nsight windows per engine."""
import sqlite3,sys,csv
from pathlib import Path
from collections import Counter
def summarize(path,b):
    q=sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True).execute
    ks=list(q('select start,end,value,graphNodeId from CUPTI_ACTIVITY_KIND_KERNEL join StringIds on id=demangledName order by start'))
    ends=[z for _,z,s,_ in ks if s=='_post_update_kernel']
    # Drop prefill, the first decode and the last sample to avoid edge effects.
    assert len(ends)>=12,(path,len(ends))
    lo,hi=ends[1],ends[-2]
    steps=len(ends)-3
    events=[];calls=Counter()
    def add(a,z,k,node=False):
        if a<hi and z>lo:
            events.extend([(max(a,lo),1,k,int(bool(node))),(min(z,hi),-1,k,int(bool(node)))])
            calls[k]+=1
    for a,z,s,node in ks:
        if 'nvjet_sm90_tss_' in s:k='gate_mm'
        elif 'splitKreduce' in s and '__nv_bfloat16' not in s:k='gate_reduce'
        elif 'LLBf16Dotprod' in s:k='gate_dot'
        elif 'LLBf16SplitK' in s:k='gate_split'
        elif s=='_gemma4_routing_kernel':k='top8'
        elif 'flashinferfused_moe' in s.lower() or 'moeUnpermute' in s:k='expert'
        elif 'flash_fwd' in s:k='attention'
        else:k='other'
        add(a,z,k,node)
    for t in ('MEMCPY','MEMSET'):
        for a,z in q('select start,end from CUPTI_ACTIVITY_KIND_'+t):add(a,z,'copy')
    for a,z,s in q('select start,end,value from CUPTI_ACTIVITY_KIND_RUNTIME join StringIds on id=nameId where start<? and end>?',(hi,lo)):
        if 'synchronize' in s.lower():add(a,z,'sync')
        if 'graphlaunch' in s.lower():calls['graphlaunch']+=1
    active=Counter()
    time=Counter()
    last=lo
    sync=nodes=graph_ns=sync_ns=0
    for t,sign,k,node in sorted(events):
        delta=t-last
        if sync:sync_ns+=delta
        if nodes:graph_ns+=delta
        if active:
            total=sum(active.values())
            for key,amount in active.items():time[key]+=delta*amount/total
        else:time['sync_idle' if sync else 'idle']+=delta
        if k=='sync':sync+=sign
        else:
            active[k]+=sign
            if not active[k]:del active[k]
            nodes+=node*sign
        last=t
    assert abs(sum(time.values())-(hi-lo))<1
    gates=['gate_mm','gate_reduce','gate_dot','gate_split']
    valid=calls['top8']==steps*30==sum(calls[k] for k in gates if k!='gate_reduce')
    us=1/(steps*1000)
    router=sum(time[k] for k in gates)*us
    return dict(variant=path.parent.name,batch=b,steps=steps,valid=valid,step_us=(hi-lo)*us,
        launches_per_step=sum(calls[k] for k in gates)/steps,router_us_step=router,
        router_us_layer=router/30,router_us_token=router/b,graph_busy_us_step=graph_ns*us,
        graph_launches_step=calls['graphlaunch']/steps,cpu_sync_inclusive_us_step=sync_ns*us,
        **{k:time[k]*us for k in gates+['top8','expert','attention','copy','other','sync_idle','idle']})
if __name__=='__main__':
    w=csv.writer(sys.stdout,lineterminator='\n')
    first=True
    for folder in sys.argv[1:]:
        for i,b in enumerate((1,4,5,16,17,32),1):
            r=summarize(Path(folder)/f'window.{i}.sqlite',b)
            if first:w.writerow(r.keys());first=False
            w.writerow(r.values())
