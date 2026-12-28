"""CPU postprocessing. All pairs share input order and use expert-ID aligned weights."""
from pathlib import Path
import numpy as np,itertools,json,csv,sys
root=Path(sys.argv[1])
dest=Path(sys.argv[2])
dest.mkdir(exist_ok=True,parents=True)
arms=['native','candidate']
dirs=[root/(a+'-replay') for a in arms]
meta=(dirs[0]/'meta').read_bytes()
assert all((d/'meta').read_bytes()==meta for d in dirs)
def load(d,name,k,dt=np.float32):return np.memmap(d/name,mode='r',dtype=dt).reshape(-1,k)
raw=[(load(d,'scores',128),load(d,'ids',8,np.int32),load(d,'weights',8)) for d in dirs]
ref=load(dirs[0],'ref',128,np.float64)
scale=load(dirs[0],'scale',128)
rows=[]
for l in meta.splitlines():
    d=json.loads(l)
    rows.extend([(d['b'],d['c'],d['m'],d['phase'],i,d['step'],j) for i in range(30) for j in range(d['valid'])])
assert len(rows)==len(ref)==len(raw[0][0])
def writer(name):
    f=open(dest/(name+'.csv'),'w')
    def put(**kw):
        if not f.tell():csv.writer(f).writerow(kw.keys())
        csv.writer(f).writerow(kw.values())
    return put
num,pair,margin=map(writer,['errors','pairs','margin'])
examples=open(dest/'examples.jsonl','w')
groups={}
for i,r in enumerate(rows):groups.setdefault(r[:4],[]).append(i)
def ordered(x):
    z=x.astype('f').view('i').astype('int64')
    return np.where(z<0,-2147483648-z,z)
def bits(x,y):return (x.view('i')!=y.view('i'))
def metrics(a,b):
    v=a.astype('d')-b
    return np.sqrt((v*v).sum()/max((b*b).sum(),1e-300))
def diff(u,v):
    a,i,w=u
    b,j,t=v
    same=i[:,:,None]==j[:,None,:]
    both=same.sum((1,2))
    aligned=(same*t[:,None,:]).sum(2)
    dw=abs(w-aligned)
    extra=np.where(same.any(1),0,t)
    return dict(top1=(i[:,0]==j[:,0]).mean(),set8=(both==8).mean(),
        ordered8=(i==j).all(1).mean(),jaccard=(both/(16-both)).mean(),replaced=1-both.mean()/8,
        weight_mae_per_slot=(dw.sum()+abs(extra).sum())/w.size,
        weight_rel=np.sqrt(((dw**2).sum()+(extra**2).sum())/(t**2).sum()))
def quant(x,prefix):
    return {prefix+k:v for k,v in zip(['50','95','99','999'],np.percentile(x,[50,95,99,99.9]))}
seen=set()
for (b,c,m,phase),idx in groups.items():
    print(b,c,m,phase,len(idx),flush=True)
    label=dict(batch=b,context=c,M=m,phase=phase)
    idx=np.array(idx)
    layers=np.array([rows[i][4] for i in idx])
    d=ref[idx]
    ids=np.argsort(-d,axis=1,kind='stable')[:,:9]
    best=np.take_along_axis(d,ids,axis=1)
    gap=best[:,7]-best[:,8]
    prob=np.exp(best[:,:8]-best[:,:1])
    prob/=prob.sum(1,keepdims=True)
    prob*=scale[layers[:,None],ids[:,:8]]
    data=[tuple(a[idx] for a in v) for v in raw]+[(d,ids[:,:8],prob)]
    for i,(x,_,_) in enumerate(data[:2]):
        backend='mm' if i==0 or m>16 else ('dot' if m<=4 else 'splitK')
        for layer in [-1,*range(30)]:
            j=slice(None) if layer<0 else layers==layer
            a,r=x[j],d[j]
            err=a-r
            ulp=abs(ordered(a)-ordered(r))
            num(**label,layer=layer,arm='AC'[i],backend=backend,n=len(a),nan=np.isnan(a).sum(),inf=np.isinf(a).sum(),
                mae=abs(err).mean(),max_abs=abs(err).max(),bias=err.mean(),rmse=np.sqrt((err**2).mean()),rel=metrics(a,r),
                ulp_mean=ulp.mean(),ulp_max=ulp.max(),**quant(ulp,'ulp'),**quant(abs(err),'abs'))
    for i,j in itertools.combinations(range(3),2):
        u,v=data[i],data[j]
        key='ACD'[i]+'ACD'[j]
        changed=(np.sort(u[1],1)!=np.sort(v[1],1)).any(1)
        bit=bits(u[0],v[0]) if j<2 else None
        pair(**label,pair=key,n=len(idx),mismatch_elements=bit.sum() if j<2 else '',
            mismatch_rows=bit.any(1).sum() if j<2 else '',changed_sets=changed.sum(),
            weight_bit_rows=bits(u[2],v[2]).any(1).sum() if j<2 else '',**diff(u,v))
        cuts=[0,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3,1e-2,1e-1,np.inf]
        for lo,hi in zip(cuts,cuts[1:]):
            mask=(gap>=lo)&(gap<hi)
            if mask.any():margin(**label,pair=key,low=lo,high=hi,n=mask.sum(),changed=changed[mask].sum(),p=changed[mask].mean())
        order=(u[1]!=v[1]).any(1)
        for tag,test in [('set',changed),('order',order&~changed),('weight',~order&(u[2]!=v[2]).any(1))]:
            if (key,tag) in seen or not test.any():continue
            k=np.flatnonzero(test)[0]
            print(json.dumps(dict(pair=key,kind=tag,where=rows[idx[k]],margin=gap[k],
                results={arm:[z[k].tolist() for z in tup] for arm,tup in zip('ACD',data)})),file=examples)
            seen.add((key,tag))
