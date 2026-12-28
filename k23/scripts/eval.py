"""Private offline evaluation, only numerical summaries are exported."""
import sys,json,re,math,time,os,hashlib
from pathlib import Path
sys.path.insert(0,'scripts')
from common import engine,out
root=Path('datasets')
def read(name):return [json.loads(x) for x in (root/(name+'.jsonl')).read_text().splitlines()]
def groups(x,n):
    for i in range(0,len(x),n):yield x[i:i+n]
def main():
    from vllm import SamplingParams
    llm=engine()
    tok=llm.get_tokenizer()
    def ids(s):return tok.encode(s,add_special_tokens=False)
    def chat(s):
        p=tok.apply_chat_template([dict(role='user',content=s)],tokenize=True,enable_thinking=False,add_generation_prompt=True)
        return list(p.input_ids if hasattr(p,'input_ids') else p)
    def run(ps,n=1,score=False,stop=None):
        opts=SamplingParams(max_tokens=n,temperature=0,seed=42,detokenize=not score,
                            prompt_logprobs=1 if score else None,stop=stop)
        return llm.generate([{'prompt_token_ids':p} for p in ps],opts,use_tqdm=False)
    f=open(out/'quality.jsonl','a',buffering=1)
    def record(task,idx,**kw):
        print(json.dumps(dict(task=task,idx=idx,**kw)),file=f)
        if idx%100==0:print(task,idx,time.time(),flush=True)
    def gsm():
        def q(r):return 'Question: '+r['question']+'\nAnswer:'
        few='\n\n'.join(q(r)+' '+r['answer'] for r in read('gsm8k-train'))
        data=read('gsm8k-test')
        assert len(data)==1319
        for g in groups(list(enumerate(data)),128):
            ps=[chat('Solve the last problem. End with #### and the numerical answer.\n\n'+few+'\n\n'+q(r)) for i,r in g]
            for (i,r),o in zip(g,run(ps,512,stop=['\nQuestion:'])):
                response=o.outputs[0]
                z=re.findall(r'####\s*\$?(-?[\d,]+(?:\.\d+)?)',response.text)
                clean=lambda a:float(a.replace(',','')) if a.replace(',','').strip() not in ('','-') else float('nan')
                good=bool(z) and clean(z[-1])==clean(r['answer'].split('####')[-1])
                record('gsm',i,correct=int(good),parsed=bool(z),length=len(response.token_ids),truncated=response.finish_reason=='length',
                       digest=hashlib.sha256(response.text.encode()).hexdigest())
    def hellaswag():
        clean=lambda s:re.sub(r'\[.*?\]','',s.strip().replace(' [title] ','. ')).replace('  ',' ')
        data=read('hellaswag-validation')
        assert len(data)==10042
        for g in groups(list(enumerate(data)),32):
            ps=[];tails=[]
            for i,r in g:
                p=[2]+ids(clean(r['activity_label']+': '+r['ctx_a']+' '+r['ctx_b'].capitalize()))
                for e in r['endings']:
                    e=clean(e)
                    z=ids(' '+e)
                    ps.append(p+z);tails.append((z,len(e)))
            ans=run(ps,score=True)
            scores=[sum(t[x].logprob for x,t in zip(z,o.prompt_logprobs[-len(z):])) for (z,l),o in zip(tails,ans)]
            for j,(i,r) in enumerate(g):
                options=range(4*j,4*j+4)
                choice=max(options,key=lambda k:scores[k]/tails[k][1])%4
                raw=max(options,key=lambda k:scores[k])%4
                record('hellaswag',i,correct=int(choice==int(r['label'])),raw=int(raw==int(r['label'])),choice=choice)
    def mc(name):
        def format_row(r):
            if name=='mmlu':options=r['choices'];gold=int(r['answer'])
            else:
                options=r['choices']['text'];gold=r['choices']['label'].index(r['answerKey'])
            return r['question']+'\n'+'\n'.join(chr(65+j)+'. '+s for j,s in enumerate(options))+'\nReply with only the letter.',chr(65+gold)
        items=list(map(format_row,read(name)))
        for g in groups(list(enumerate(items)),128):
            for (i,(_,gold)),o in zip(g,run([chat(q) for _,(q,a) in g],8)):
                m=re.match(r'^[\s*(]*([ABCDE])\b',o.outputs[0].text)
                record(name,i,correct=int(bool(m) and m[1]==gold),parsed=bool(m),choice=m[1] if m else '')
    for name in sys.argv[1:]:
        if name=='gsm':gsm()
        elif name=='hellaswag':hellaswag()
        else:mc(name)
        print('complete',name)
if __name__=='__main__':main()
