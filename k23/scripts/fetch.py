"""Public evaluation data only. Keep all downloads and prepared inputs out of Git."""
import hashlib,sys,subprocess,concurrent.futures as cf
from pathlib import Path
src={
 'openai/gsm8k':('740312add88f781978c0658806c59bc2815b9866','main',['train','test']),
 'Rowan/hellaswag':('218ec52e09a7e7462a5400043bb9a69a41d06b76','data',['validation']),
 'allenai/ai2_arc':('210d026faf9955653af8916fad021475a3f00453','ARC-Challenge',['test']),
 'cais/mmlu':('c30699e8356da336a370243923dbaf21066bb9fe','all',['test']),
}
root=Path(sys.argv[1]);root.mkdir(exist_ok=True)
def get(q):
    repo,sha,sub,split=q
    item=f'{sub}/{split}-00000-of-00001.parquet'
    dest=root/(repo.split('/')[-1]+'-'+split+Path(item).suffix)
    if not dest.exists():
        subprocess.run(['curl','-fsSL','--retry','3','--max-time','180',f'https://huggingface.co/datasets/{repo}/resolve/{sha}/{item}','-o',str(dest)+'.part'],check=True)
        Path(str(dest)+'.part').rename(dest)
    return (hashlib.sha256(dest.read_bytes()).hexdigest(),dest.name)
with cf.ThreadPoolExecutor(5) as pool:
    for sha,name in pool.map(get,[(repo,sha,sub,s) for repo,(sha,sub,ss) in src.items() for s in ss]):print(sha,name,flush=True)
