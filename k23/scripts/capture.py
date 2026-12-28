from common import *
def main():
    llm=engine(worker_extension_cls='observe.Worker')
    data=prompts(llm)
    tok=llm.get_tokenizer()
    goal=tok.encode(' the',add_special_tokens=False)[0]
    source=sum([p[1][1:] for p in data],[])
    for c in (64,2048,8192,131072):
        for b in ((1,) if c==131072 else (1,2,4,5,8,16,17,32)):
            ps=[]
            for i in range(b):
                off=i*73
                ps.append([2]+(source*((off+c)//len(source)+1))[off:off+c-1])
            length=151 if c<131072 else 33
            if b==1 and c==64:
                print('free',generate(llm,[[2]+list(range(1000,1063))],64))
            llm.collective_rpc('arm23',args=(b,c,goal))
            vals=generate(llm,ps,length)
            llm.collective_rpc('finish23')
            assert vals==[[goal]*length]*b
            print('recorded',b,c,flush=True)
if __name__=='__main__':main()
