"""Recompute paired generation and full-layer swaps from private run outputs."""
import csv
import json
import sys
from pathlib import Path

root, output = map(Path, sys.argv[1:3])
output.mkdir(exist_ok=True, parents=True)
def read(name):
    with (root/name).open() as f:
        yield from map(json.loads, f)

def save(name, header, rows):
    with (output/name).open('x') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)

def clean(arm):
    result = {}
    for r in read(arm+'-repro/repro.jsonl'):
        if r['kind']=='order':
            continue
        key = r['id'], r['repeat']
        assert key not in result
        result[key] = r
    return result

runs = {'A':clean('native'), 'C':clean('candidate')}
assert runs['A'].keys()==runs['C'].keys()
diverged = {}
counts = []
for kind, size, repeats in [('main',108,3), ('control',1,1)]:
    for rep in range(repeats):
        ids = [i for (i,j),r in runs['A'].items() if j==rep and r['kind']==kind]
        assert len(ids)==size
        n = 0
        for i in ids:
            a,c = [d[i,rep] for d in runs.values()]
            assert a['prompt']==c['prompt'] and len(a['ids'])==len(c['ids'])
            if a['ids']!=c['ids']:
                n += 1
                if rep==0:
                    diverged[i] = next(k+1 for k,(u,v) in enumerate(zip(a['ids'],c['ids'])) if u!=v)
        counts.append([kind,rep,size,n,*[sum(d[i,rep]['ids']!=d[i,0]['ids'] for i in ids) for d in runs.values()]])
save('generation.csv',['sample','pass','pairs','different','stock_changed_vs_first','pr_changed_vs_first'],counts)
folder = sys.argv[3] if len(sys.argv)>3 else 'candidate-causal'
hits = {}
for r in read(folder+'/causal.jsonl'):
    if r['layer']!=-1:
        continue
    arm, kind, i = r['arm'],r['kind'],r['id']
    donor = {'A':'C','C':'A'}[arm] if kind else arm
    expected = runs[donor][i,0]['ids'][:diverged[i]]
    got = [x['pred'] for x in r['rows']]
    assert len(got)==len(expected)
    if not kind:
        assert got==expected, 'Passive path mismatch'
    key = arm,kind,i
    assert key not in hits
    hits[key] = got==expected
assert len(hits)==8*len(diverged)
save('interventions.csv',['recipient','swap','matched','total'],
     [[label,kind,sum(hits[arm,kind,i] for i in diverged),len(diverged)]
      for arm,label in [('A','stock'),('C','pr')] for kind in ('i','w','iw')])
