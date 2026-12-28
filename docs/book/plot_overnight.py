"""Reproduce the verified overnight charts from the archived GitHub job summaries."""
import csv, json, pathlib, re
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
book=pathlib.Path(__file__).resolve().parent
evals=book.parent/'evaluations'
p=evals/'overnight-99'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.grid':True,'grid.alpha':.22,'figure.facecolor':'white'})
colors=['#238b8b','#d28b36','#4c6b99','#9272aa']
def read(n):return json.loads((p/n).read_text())
def rows(run):
    vals=read(f'evidence-1950-{run}.json')
    for f in sorted(p.glob('evidence-20*.json')):
        vals.extend(x for x in json.loads(f.read_text()) if x.get('run')==run)
    return list({x['job']:x for x in vals}.values())
def save(fig,n):
    fig.tight_layout(); fig.savefig(book/'figures'/n,dpi=155,bbox_inches='tight');plt.close(fig)
# Exact paired 10k to 100k results; no fabricated intermediate trajectory.
pairs=list(csv.DictReader((evals/'resolution-28-results/paired-comparisons.csv').open()))
configs=['fanin-24-hidden-512','fanin-96-hidden-512','control-no-hidden']
fig,axs=plt.subplots(1,2,figsize=(10,4.2),sharey=True)
for ax,res,run in zip(axs,[14,28],[52361930918,52363023756]):
    for i,c in enumerate(configs):
        starts=[];ends=[]
        for seed in [98765,45678]:
            start=next(x for x in pairs if x['reference_case']==c and x['seed']==str(seed) and x['generations']=='10000')
            end=next(x['results'][0]['data'] for x in rows(run) if c in x['name'] and str(seed) in x['name'])
            vals=[100*float(start[f'accuracy_{res}']),100*(end['accuracy'] if res==14 else end['evolvedGraph']['validation']['accuracy'])]
            ax.plot([0,1],vals,'o-',alpha=.35,color=colors[i],lw=1)
            starts.append(vals[0]);ends.append(vals[1])
        ax.plot([0,1],[np.mean(starts),np.mean(ends)],'o-',color=colors[i],lw=2.8,label=['Fan-in 24','Fan-in 96','No hidden'][i])
    ax.set_xticks([0,1],['10,000','100,000']);ax.set_title(f'{res}×{res} pixels');ax.set_xlabel('Generations')
    ax.set_ylim(84,93)
axs[0].set_ylabel('Validation accuracy (%)');axs[1].legend(loc='lower right',fontsize=8)
fig.suptitle('Raw pixels: ten times the generation budget',fontweight='bold')
save(fig,'19-overnight-long.png')
# Controlled deterministic feature screen.
pre=read('evidence-1950-preprocess.json'); g=defaultdict(list)
for row in pre:
    for l in row['lines']:
        m=re.search(r'validation acc=([\d.]+) %.*nodes=(\d+) links=(\d+)',l)
        if m and row['name'].startswith('screen '):
            group=row['name'][7:].rsplit('-',1)[0];g[group].append((float(m[1]),int(m[3])))
order=['raw-14','center-14','deskew-14','hog-14','deskew-hog-14','raw-28','deskew-28']
fig,axs=plt.subplots(1,2,figsize=(10,4.4))
for ax,metric,title in zip(axs,[0,1],['Validation accuracy (%)','Active graph connections']):
    for i,k in enumerate(order):
        vals=[x[metric] for x in g[k]]; ax.barh(i,np.mean(vals),color=colors[0 if k.endswith('14') else 2],alpha=.85)
        ax.scatter(vals,[i-.08,i+.08],c='#213b56',s=18,zorder=3)
    ax.set_yticks(range(len(order)),[k.replace('-14',' (14×14)').replace('-28',' (28×28)') for k in order] if metric==0 else [])
    ax.invert_yaxis();ax.set_xlabel(title)
axs[0].set_xlim(78,98)
fig.suptitle('Deterministic preprocessing: 10,000 generations, two seeds',fontweight='bold')
save(fig,'20-overnight-preprocess.png')
# Pruning: actual active link count, same-source retrain.
fig,ax=plt.subplots(figsize=(8.8,4.6))
for row in rows(52368034232):
    data=[x['data'] for x in row['results'] if x['label']=='FINAL_HYBRID_SUMMARY']
    mag=sorted([d for d in data if d['config']['pruneMethod']=='magnitude'],key=lambda x:x['activeLinks'])
    wide='wide' in row['name'];c=colors[0 if wide else 2 if '-14-' in row['name'] else 1]
    ax.plot([d['activeLinks'] for d in mag],[d['test']['accuracy']*100 for d in mag],'o-',color=c,alpha=1 if wide else .65,label='Wide 28×28' if wide else row['name'].replace('prune-small-','Small '))
    for d in data:
        if d['config']['pruneMethod']=='random':ax.scatter(d['activeLinks'],100*d['test']['accuracy'],marker='x',s=65,c=c)
    if wide:
        for d in mag:
            if d['config']['pruneFraction'] in (.5,.25,.1):ax.annotate(f"{d['test']['accuracy']*100:.2f}%",(d['activeLinks'],100*d['test']['accuracy']),xytext=(0,8),textcoords='offset points',ha='center',fontsize=8)
ax.set_xscale('log');ax.axhline(99,ls='--',c='#777',lw=1);ax.set_xlabel('Active connections (log scale)');ax.set_ylabel('Official test accuracy (%)')
ax.set_title('Sparse DAG: pruning by magnitude and retraining',fontweight='bold');ax.legend(fontsize=7,loc='lower right');ax.text(.02,.02,'× = random 25% control',transform=ax.transAxes,fontsize=8)
save(fig,'22-overnight-pruning.png')
# CNN encoders and readouts, count whole model not just sparse head.
fig,ax=plt.subplots(figsize=(9,4.7))
for run in [52365566600,52367795819]:
    for row in rows(run):
        d=row['results'][0]['data']
        for m in d['results']:
            typ=0 if m['model']=='cnn_dense' else 1 if 'gradient' in m['model'] else 2
            ax.scatter(m['total_trainable_params_used'],100*m['official_test']['accuracy'],marker=['o','s','^'][typ],alpha=.65,c=colors[typ],s=32)
        if run==52367795819 and d['training_mode']=='distill':
            m=max(d['results'],key=lambda m:m['validation']['f1'])
            ax.annotate(f"{d['architecture']}: {100*m['official_test']['accuracy']:.2f}%",(m['total_trainable_params_used'],100*m['official_test']['accuracy']),xytext=(7,5),textcoords='offset points',fontsize=9)
for i,n in enumerate(['Dense readout','Gradient-pruned readout','Genetic readout']):
    ax.scatter([],[],marker=['o','s','^'][i],c=colors[i],label=n)
ax.axhline(99,c='#777',ls='--',lw=1,label='99% target');ax.set_xscale('log');ax.set_xlabel('Total encoder + readout parameters (log scale)');ax.set_ylabel('Official test accuracy (%)');ax.set_ylim(97.2,100)
ax.set_title('Learned features: compact networks and full-size controls',fontweight='bold');ax.legend(fontsize=8,loc='lower right')
save(fig,'23-overnight-learned.png')
# Full-data initial screening, both seeds.
g=defaultdict(list)
for row in rows(52364959730):
    for r in row['results']:
        if r['label']=='FINAL_DATA_SUMMARY':
            d=r['data'];g[d['case']].append(d['summary']['evolvedGraph']['validation']['accuracy']*100)
fig,ax=plt.subplots(figsize=(8.8,4.2))
for i,(k,v) in enumerate(sorted(g.items())):
    ax.barh(i,np.mean(v),color=colors[0 if k.startswith('r14') else 2]);ax.scatter(v,[i-.08,i+.08],c='#213b56',s=18,zorder=3)
ax.set_yticks(range(len(g)),[k.replace('r14-','14×14 ').replace('r28-','28×28 ').replace('-b','; batch ').replace('sigmoid-fan24','Sigmoid fan-in 24') for k in sorted(g)]);ax.set_xlim(83,91);ax.set_xlabel('Validation accuracy (%)')
ax.set_title('50,000 training images: 10,000-generation screen',fontweight='bold')
save(fig,'21-overnight-full-data.png')
