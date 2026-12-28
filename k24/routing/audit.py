"""Check saved ID trajectories, reconstruct pre-swap classifications, count expert changes."""
import sys,json,torch as t,csv
from pathlib import Path
root=Path(sys.argv[1])
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('pair steps ordered reorder changed differing_coeff_slots first_coeff_step first_set_step'.split())
def read(name):return t.load(root/(name+'.pt'),map_location='cpu',weights_only=True)
records=list(map(json.loads,open(root/'causal.jsonl')))
for a in [r for r in records if r['arm']=='A' and not r['kind']]:
    i=a['id']
    d={k:read(k+str(i)) for k in 'AC'}
    u,v=[d[k]['ids'][1:] for k in 'AC']
    def categories(x,y):
        same=(x==y).all(-1)
        sets=(x.sort(-1).values==y.sort(-1).values).all(-1)
        return (~same).long()+(~sets).long()
    c=categories(u,v)
    for r in records:
        if r['id']!=i or r['kind'] not in ['a','w']:continue
        z=r['rows'][1:]
        actual=t.tensor([p['ids'] for p in z])
        assert (categories(actual,v if r['arm']=='A' else u)==t.tensor([p['categories'] for p in z])).all()
    same=u[...,None]==v[...,None,:]
    diff=(d['A']['wt'][1:]!=(same*d['C']['wt'][1:,...,None,:]).sum(-1))&same.any(-1)
    def first(mask):return int(t.where(mask)[0][0])+1 if mask.any() else ''
    w.writerow([i,len(u),*t.bincount(c.flatten(),minlength=3).tolist(),int(diff.sum()),first(diff),first(c==2)])
