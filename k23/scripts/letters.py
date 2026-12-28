"""Repeat the full GSM8K group with a higher generation limit."""
from pathlib import Path
import json,sys
sys.path.insert(0,'scripts')
from common import engine,out
def main():
    from vllm import SamplingParams
    llm=engine()
    tok=llm.get_tokenizer()
    f=open(out/'quality.jsonl','w')
    # Secondary GSM test, same full group of 128, larger token limit.
    def read(name):return list(map(json.loads,open('datasets/'+name+'.jsonl')))
    def q(r):return 'Question: '+r['question']+'\nAnswer:'
    few='\n\n'.join(q(r)+' '+r['answer'] for r in read('gsm8k-train'))
    ps=[]
    group=read('gsm8k-test')[768:896]
    for r in group:
        s='Solve the last problem. End with #### and the numerical answer.\n\n'+few+'\n\n'+q(r)
        t=tok.apply_chat_template([dict(role='user',content=s)],tokenize=True,enable_thinking=False,add_generation_prompt=True)
        ps.append({'prompt_token_ids':list(t.input_ids if hasattr(t,'input_ids') else t)})
    import re,hashlib
    opts=SamplingParams(max_tokens=1024,temperature=0,seed=42,stop=['\nQuestion:'])
    for i,(r,o) in enumerate(zip(group,llm.generate(ps,opts,use_tqdm=False)),768):
        response=o.outputs[0]
        z=re.findall(r'####\s*\$?(-?[\d,]+(?:\.\d+)?)',response.text)
        good=bool(z) and float(z[-1].replace(',',''))==float(r['answer'].split('####')[-1].replace(',',''))
        first=tok.decode(list(response.token_ids[:512]),skip_special_tokens=True)
        print(json.dumps(dict(task='gsm_extended',idx=i-768,original=i,correct=int(good),length=len(response.token_ids),
            prefix=hashlib.sha256(first.encode()).hexdigest(),truncated=response.finish_reason=='length')),file=f)
if __name__=='__main__':main()
