from common import *
def main():
    llm=engine(worker_extension_cls='observe.Worker')
    def answers(arm):
        return {r['id']:r for r in map(json.loads,open(arm+'-repro/repro.jsonl')) if r['repeat']==0 and r['kind']!='order'}
    a,c=answers('native'),answers('candidate')
    f=open(out/'causal.jsonl','w',buffering=1)
    for i in a:
        if a[i]['ids']==c[i]['ids']:continue
        pos=next(j for j,(u,v) in enumerate(zip(a[i]['ids'],c[i]['ids'])) if u!=v)
        assert a[i]['prompt']==c[i]['prompt']
        target=a[i]['ids'][:pos+1]
        def run(arm,kind='',layer=-1):
            donor=('C' if arm=='A' else 'A')+str(i) if kind else ''
            llm.collective_rpc('swap23',args=(arm,target,arm+str(i),donor,kind,layer))
            got=generate(llm,[a[i]['prompt']],len(target))[0]
            assert got==target
            rows=llm.collective_rpc('read23')[0]
            match=[x['pred'] for x in rows]==(a if arm=='A' else c)[i]['ids'][:len(target)]
            print(json.dumps(dict(id=i,arm=arm,kind=kind,layer=layer,match=match,rows=rows)),file=f)
            return match
        ok=[run(k) for k in 'AC']
        print('passive',i,pos,ok)
        if not all(ok):continue
        for arm in 'AC':
            for kind in ('i','w','a','p','iw'):run(arm,kind)
            if i==-1:
                for layer in range(30):run(arm,'a',layer)
if __name__=='__main__':main()
