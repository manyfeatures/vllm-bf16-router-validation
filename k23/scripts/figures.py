"""Render publication figures offline from the bundled CSV summaries."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).resolve().parents[1]
def data(key):
    with open(root/'results'/(key+'.csv')) as f:return list(csv.DictReader(f))
navy,teal,ink,muted,grid='#35568C','#007D70','#12233C','#445972','#E1E8F0'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':ink,
    'axes.labelcolor':muted,'axes.spines.top':False,'axes.spines.right':False,
    'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':ink,'ytick.color':muted,
    'xtick.major.size':0,'ytick.major.size':0,'svg.hashsalt':'75503','svg.fonttype':'none'})
def chart(title,subtitle,ylabel,foot):
    fig=plt.figure(figsize=(10.6,5.55))
    ax=fig.add_axes([.104,.198,.854,.54])
    fig.text(.054,.902,title,fontsize=19,weight='bold')
    fig.text(.055,.833,subtitle,fontsize=11.2,color=muted)
    fig.text(.055,.046,foot,fontsize=10,color=muted)
    ax.set_ylabel(ylabel,labelpad=9)
    ax.set_axisbelow(True);ax.grid(axis='y',color=grid,linewidth=.9)
    ax.tick_params(pad=7)
    return fig,ax
def save(fig,key,legend=True):
    if legend:fig.axes[0].legend(loc='lower left',bbox_to_anchor=(0,1.008),ncol=3,frameon=False,borderaxespad=0)
    for fmt in ('png','svg'):
        fig.savefig(root/'figures'/(key+'.'+fmt),dpi=155,metadata={'Date':None} if fmt=='svg' else {})
    svg=root/'figures'/(key+'.svg')
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)
p=data('performance')
stock='Stock vLLM 0.36.0'
pr='PR #75503 backport'
fig,ax=chart('Decode throughput by batch size','H100 PCIe   /   BF16 Gemma   /   64 input tokens and 256 output tokens','Aggregate tokens/s  ·  log scale','Numbers below each batch show the median paired change. B2, B8, B64 and B128 have three pairs each.')
rows=[r for r in p if r['context']=='64']
x=np.arange(len(rows))
for off,key,label,color,marker in [(-.09,'stock',stock,navy,'o'),(.09,'pr',pr,teal,'s')]:
    ax.plot(x+off,[float(r[key]) for r in rows],marker=marker,color=color,lw=2,ms=7,label=label)
ax.set_yscale('log');ax.minorticks_off();ax.set_ylim(115,5400)
ticks=[150,300,600,1200,2400,4800];ax.set_yticks(ticks,labels=[f'{t:,}' for t in ticks])
ax.set_xticks(x,labels=[f"B{r['batch']}\n{float(r['pct']):+.2f}%" for r in rows],fontsize=10)
ax.set_xlim(-.48,len(rows)-.52)
save(fig,'01-throughput')
fig,ax=chart('Single-request decode gains persist at 128K','PR #75503 versus stock   /   Batch 1   /   256 output tokens','Median paired change (%)','Whiskers show paired 95% bootstrap intervals. Three-pair estimates are exploratory. Context is in tokens.')
rows=[r for r in p if r['batch']=='1'];x=np.arange(5)
y=np.array([float(r['pct']) for r in rows])
ax.bar(x,y,color=teal,width=.55)
ax.errorbar(x,y,yerr=[y-[float(r['ci_low']) for r in rows],[float(r['ci_high']) for r in rows]-y],fmt='none',ecolor=ink,capsize=6,lw=1.6)
ax.set_xticks(x,labels=[f"{int(r['context']):,}\n{r['pairs']} pairs" for r in rows])
for i,z in enumerate(y):ax.text(i,z-.27,f'+{z:.2f}%',ha='center',color='white',weight='bold',fontsize=12)
ax.set_ylim(0,2.55);save(fig,'02-context',False)
fig,ax=chart('Router logit error against FP64','Mean absolute error across 148,907,520 logits   /   Lower is better','MAE  ×  10⁻⁶','M is the physical row count. The pooled MAE falls by 36.82%. Both paths use the same projection above M=16.')
rows=data('numerics')[1:7];x=np.arange(6)
def bars(ax,x,a,b,fmt,space):
    for off,y,color,label in [(-.18,a,navy,stock),(.18,b,teal,pr)]:
        ax.bar(x+off,y,.34,color=color,label=label)
        for i,v in enumerate(y):ax.text(i+off,v+space,format(v,fmt),ha='center',fontsize=10,weight='bold',color=color)
bars(ax,x,*[[float(r[k])*1e6 for r in rows] for k in ('stock_mae','pr_mae')],'.3f',.09)
ax.set_ylim(0,3.8);ax.set_xticks(x,labels=['M=1','M=2','M=4','M=8','M=16','M>16'])
save(fig,'03-error')
fig,ax=chart('Router GEMM speedup at batch 1 is 2.93×','English inputs   /   Nsight Systems   /   30 layers per decode step','Router time (µs per step)','Stock compiled uses 60 launches per step. The other three paths use 30. These windows exclude prefill.')
prof={r['variant']:r for r in data('profile') if r['batch']=='1'}
keys=['native-trace-compile','candidate-trace-compile','native-trace-nocompile','candidate-trace-nocompile']
x=np.arange(4);base=np.zeros(4)
for field,color,label in [('gate_mm',navy,'cuBLAS GEMM'),('gate_reduce','#8FAED8','cuBLAS reduction'),('gate_dot',teal,'CuTe dot product')]:
    vals=np.array([float(prof[k][field]) for k in keys])
    ax.bar(x,vals,bottom=base,color=color,label=label,width=.56)
    for i,v in enumerate(vals):
        if v>0 and i==0:ax.text(i,base[i]+v/2,f'{v:.2f}',ha='center',va='center',color='white' if base[i]==0 else ink,weight='bold')
    base+=vals
for i,y in enumerate(base):ax.text(i,y+6,f'{y:.2f}',ha='center',weight='bold')
ax.set_xticks(x,labels=['Stock\ncompiled','PR\ncompiled','Stock\ncompile off','PR\ncompile off']);ax.set_ylim(0,219)
save(fig,'04-latency')
fig,ax=chart('Expert routing disagreements with FP64','Counts over 1,163,340 valid router rows   /   Lower is better','Rows with a disagreement','Ordered top-8 includes set changes. Categories overlap. The only stock versus PR set change had a 5.35 × 10⁻⁷ margin.')
rows=data('routing')[:2];x=np.arange(3)
bars(ax,x,*[[int(r[k]) for k in ['top1','set8','ordered8']] for r in rows],'d',.65)
ax.set_xticks(x,labels=['Top-1 expert','Top-8 set','Ordered top-8'])
ax.set_ylim(0,32);save(fig,'05-routing')
