"""Offline cross-checks using the public summaries, without CUDA or network access."""
import csv, math, numpy as np
from pathlib import Path
folder=Path(__file__).resolve().parents[1]/'results'
def rows(f):
    with open(folder/(f+'.csv')) as file:
        return list(csv.DictReader(file))
blocks=rows('blocks')
perf=rows('performance')
assert len(perf)==31 and len(blocks)==270
rng=np.random.default_rng(42)
for r in sorted(perf,key=lambda z:(int(z['batch']),int(z['context']))):
    n=int(r['pairs'])
    def arm(k):
        subset=[z for z in blocks if z['batch']==r['batch'] and z['context']==r['context'] and z['arm']==k]
        subset.sort(key=lambda z:int(z['block']))
        assert [int(z['block']) for z in subset]==list(range(n))
        return np.array([float(z['tokens_s']) for z in subset])
    a,b=arm('native'),arm('candidate')
    change=100*(b-a)/a
    # The archived comparison occupied the second of three RNG slots per cell.
    draws=rng.integers(n,size=(3,10000,n))[1]
    lo,hi=np.percentile(np.median(change[draws],axis=1),[2.5,97.5])
    np.testing.assert_allclose([np.median(a),np.median(b),np.median(change),lo,hi],
        [float(r[k]) for k in ('stock','pr','pct','ci_low','ci_high')],atol=1e-10)
nums=rows('numerics')
for r in nums:
    assert int(r['logits'])==128*int(r['rows'])
    q=float(r['stock_mae'])/float(r['pr_mae'])
    assert math.isclose(q,float(r['ratio'])) and math.isclose(100*(1-1/q),float(r['reduction_pct']),abs_tol=1e-10)
parts=[r for r in nums if r['group'] not in ('all','B1_ctx64')]
assert sum(int(z['rows']) for z in parts)==1163340
for key in ('stock_mae','pr_mae'):
    assert math.isclose(sum(int(z['rows'])*float(z[key]) for z in parts)/1163340,float(nums[0][key]))
for r in rows('quality'):
    assert int(r['pr'])-int(r['stock'])==int(r['gains'])-int(r['losses'])
assert all(int(z['rows'])==1163340 for z in rows('routing'))
assert all(z['matched']==z['total']=='19' for z in rows('interventions') if z['swap']=='w')
assert all(z['valid']=='True' for z in rows('profile'))
gen=rows('generation')
assert [(r['pairs'],r['different']) for r in gen]==[('108','18')]*3+[('1','1')]
assert all(int(r['stock_changed_vs_first'])==int(r['pr_changed_vs_first'])==0 for r in gen)
profile={r['variant']:float(r['router_us_step']) for r in rows('profile') if r['batch']=='1'}
assert round(profile['native-trace-compile']/profile['candidate-trace-compile'],2)==2.93
print('Verified 31 paired speed estimates, bootstrap intervals and summary consistency.')
