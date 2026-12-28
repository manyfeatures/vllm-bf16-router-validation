"""Generate private JSONL files from immutable source data."""
from pathlib import Path
import pyarrow.parquet as pq,json,sys,collections,random
root=Path(sys.argv[1])
dest=root/'datasets';dest.mkdir(exist_ok=True)
def load(name):return pq.read_table(root/(name+'.parquet')).to_pylist()
def save(name,items):
    with open(dest/(name+'.jsonl'),'w') as f:
        for i,row in enumerate(items):print(json.dumps(row,ensure_ascii=False),file=f)
    print(name,i+1)
for name in ('gsm8k-train','gsm8k-test','hellaswag-validation','ai2_arc-test'):
    data=load(name)
    save(name,data[:5] if name=='gsm8k-train' else data)
groups=collections.defaultdict(list)
for row in load('mmlu-test'):groups[row['subject']].append(row)
rng=random.Random(42)
save('mmlu',[r for k in sorted(groups) for r in rng.sample(groups[k],10)])
