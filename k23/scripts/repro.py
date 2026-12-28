from common import *
def main():
    llm=engine()
    data=prompts(llm)
    f=open(out/'repro.jsonl','w',buffering=1)
    g=[2]+list(range(1000,1063))
    def run(kind,r,keys,length=32):
        ps=[data[k][1] if k>=0 else g for k in keys]
        vals=generate(llm,ps,length)
        for pos,(idx,inp,ans) in enumerate(zip(keys,ps,vals)):
            print(json.dumps(dict(kind=kind,repeat=r,b=len(keys),pos=pos,id=idx,
                  category=data[idx][0] if idx>=0 else 'synthetic',prompt=inp,ids=ans)),file=f)
    run('control',0,[-1],64)
    for r in range(3):
        for i in range(len(data)):run('main',r,[i])
        print('repeat',r,flush=True)
    for b in (1,2,4,8,15,16,17,18,24,32):
        for r in range(3):
            keys=list(range(b))
            if r==1:keys.reverse()
            if r==2:keys=keys[b//2:]+keys[:b//2]
            run('order',r,keys)
    print('complete')
if __name__=='__main__':main()
