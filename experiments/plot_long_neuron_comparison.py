"""Replot verified sampled Actions logs. End-of-run summaries use full precision."""
import csv,json,sys
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root=Path(__file__).resolve().parents[1]
src=root/'docs/evaluations/long-10000'
out=root/'docs/book/figures'
rows=list(csv.DictReader((src/'progress-sampled.csv').open()))
summary=json.loads((src/'summaries.json').read_text())
colors=['#2a9d8f','#456eb5','#dd9341','#9d546c','#3d807d','#7868a5']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':'#233c55','axes.titleweight':'bold','figure.facecolor':'white','axes.grid':True,'grid.alpha':.19})
def pair(case):
    return [r for r in summary if r['name'].split(' seed')[0]==case]
def avg(case,k): return mean(r[k] for r in pair(case))
def series(case,field='val_f1_pct'):
    datasets=[]
    for seed in (45678,98765):
        seq=sorted((r for r in rows if r['case']==case and int(r['seed'])==seed),key=lambda r:int(r['generation']))
        datasets.append((np.array([int(r['generation']) for r in seq]),np.array([float(r[field]) for r in seq])))
    return datasets

def curves(ax,cases,labels,cols,field='val_f1_pct'):
    for case,label,color in zip(cases,labels,cols):
        seq=series(case,field)
        xx=seq[0][0]; yy=np.vstack([s[1] for s in seq])
        ax.plot(xx,yy.mean(axis=0),label=label,color=color,lw=2.2)
        ax.fill_between(xx,yy.min(axis=0),yy.max(axis=0),color=color,alpha=.12,linewidth=0)
    ax.set_xlabel('Generations'); ax.set_ylabel('Validation macro F1 (%)'); ax.set_xlim(0,10000)
    ax.set_ylim(0,100); ax.legend(loc='lower right',fontsize=8,frameon=False)
    ax.set_title('Learning curves (mean and seed range)',loc='left',fontsize=11)
def scatter(ax,cases,labels,cols):
    for case,label,color in zip(cases,labels,cols):
        rr=pair(case); x=avg(case,'links'); y=avg(case,'f1')*100
        ax.scatter([r['links'] for r in rr],[100*r['f1'] for r in rr],color=color,s=28,alpha=.48)
        ax.scatter(x,y,color=color,s=95,edgecolor='white',linewidth=1,zorder=3,label=label)
        # label on points through legend avoids overlap
    ax.set_xlabel('Active connections (fewer is better)');ax.set_ylabel('Validation macro F1 (%)')
    ax.set_title('Accuracy–complexity tradeoff',loc='left',fontsize=11)
    ax.legend(loc='upper right',fontsize=7.8,frameon=False)
cases=['winner-sigmoid-sum','control-no-hidden','runnerup-softsign-sum','control-mixed-sum']
labels=['Sigmoid','No hidden neurons','Softsign','Mixed activation']
fig,axs=plt.subplots(1,2,figsize=(10.5,4.0),layout='constrained')
curves(axs[0],cases,labels,colors); scatter(axs[1],cases,labels,colors)
fig.suptitle('10,000 generations: neuron formula and linear control',fontsize=14,fontweight='bold',color='#233c55')
fig.savefig(out/'14-formula-10000.png',dpi=180,bbox_inches='tight');plt.close(fig)

caps=[8,24,96]; hidden=[16,512]
fig,axs=plt.subplots(2,2,figsize=(10.5,6.6),layout='constrained')
for h,col,mark in zip(hidden,colors[:2],['o','s']):
    cs=[f'fanin-{c}-hidden-{h}' for c in caps]
    for ax,k,ylabel in [(axs[0,0],'f1','Validation macro F1 (%)'),(axs[0,1],'links','Active connections'),(axs[1,0],'nodes','Active neurons'),(axs[1,1],'observedPopulationFanInMax','Observed maximum fan-in')]:
        vals=[avg(c,k)*(100 if k=='f1' else 1) for c in cs]
        ax.plot(caps,vals,marker=mark,color=col,label=f'Hidden cap {h}',lw=2.2)
        for c,case in zip(caps,cs):
            for r in pair(case): ax.scatter(c,r[k]*(100 if k=='f1' else 1),color=col,s=15,alpha=.5)
        ax.set_xticks(caps);ax.set_xlabel('Allowed inputs per neuron');ax.set_ylabel(ylabel);ax.legend(frameon=False,fontsize=8)
axs[1,1].plot(caps,caps,ls='--',color='#aaa',lw=1,label='Allowed limit');axs[1,1].legend(frameon=False,fontsize=8)
fig.suptitle('Fan-in vs. hidden-neuron capacity (two matched seeds)',fontsize=14,fontweight='bold',color='#233c55')
fig.savefig(out/'13-fanin-10000.png',dpi=180,bbox_inches='tight');plt.close(fig)
# Third chart: generation trajectories for fan-in, with paired seeds pooled across capacity variants only for visual context.
fig,axs=plt.subplots(1,2,figsize=(10.5,4),layout='constrained')
for h,ax in zip(hidden,axs):
    cs=[f'fanin-{c}-hidden-{h}' for c in caps]
    curves(ax,cs,[f'Fan-in {c}' for c in caps],colors[:3]);ax.set_title(f'Hidden cap {h}',loc='left',fontsize=12)
fig.suptitle('Fan-in restrictions: learning curves at both hidden caps',fontsize=14,fontweight='bold',color='#233c55')
fig.savefig(out/'15-fanin-learning.png',dpi=180,bbox_inches='tight');plt.close(fig)
