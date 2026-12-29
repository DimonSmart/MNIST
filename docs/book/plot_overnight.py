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
    file=p/f'evidence-1950-{run}.json'
    vals=json.loads(file.read_text()) if file.exists() else []
    for f in sorted(p.glob('evidence-[0-9][0-9][0-9][0-9].json')):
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
# Proportional capacity conditions. Equal validation budget; actual graph size.
items=[]
for res in [14,28]:
    v=[x for x in pairs if x['reference_case']=='fanin-24-hidden-512' and x['generations']=='10000']
    items.append((f'{res}×{res} original',[float(x[f'accuracy_{res}'])*100 for x in v],[int(x[f'links_{res}']) for x in v]))
for variant,label in [('capacity-only','28×28 caps only'),('scaled-start','28×28 scaled start'),('scaled-penalty','28×28 low penalty'),('scaled-linear','28×28 linear')]:
    v=[x['results'][0]['data']['evolvedGraph'] for x in rows(52382859737) if x['name'].startswith('screen ') and variant in x['name']]
    items.append((label,[x['validation']['accuracy']*100 for x in v],[x['activeLinks'] for x in v]))
fig,axs=plt.subplots(1,2,figsize=(10,4.1))
for k,ax in enumerate(axs):
    for i,(name,acc,links) in enumerate(items):
        vals=acc if k==0 else links;c=colors[0] if i<2 else colors[2]
        ax.scatter(vals,[i-.08,i+.08],c='#213b56',s=24,zorder=3)
        ax.scatter(np.mean(vals),i,c=c,marker='D',s=65,zorder=4)
        ax.plot([min(vals),max(vals)],[i,i],c=c,lw=2,alpha=.6)
    ax.set_yticks(range(len(items)),[x[0] for x in items] if k==0 else [])
    ax.invert_yaxis();ax.set_xlabel('Validation accuracy (%)' if k==0 else 'Actual active connections')
axs[0].set_xlim(84,91);axs[1].set_xlim(180,530)
fig.suptitle('Equal vs proportional capacity: 10,000 generations',fontweight='bold')
save(fig,'24-overnight-proportional.png')
# Official full-data and small split matches after preprocessing.
selected=[x for x in rows(52365245869) if x['name'].startswith('official ')]
order=['long-small-raw-14-45678','long-small-deskew-hog-14-45678','long-small-deskew-hog-14-98765','long-full-raw-14-98765','long-full-deskew-hog-14-98765']
labels=['Raw / 6k, seed B','Deskew+HOG / 6k, seed B','Deskew+HOG / 6k, seed A','Raw / 50k, seed A','Deskew+HOG / 50k, seed A']
fig,axs=plt.subplots(1,2,figsize=(10.2,4.3))
for i,(k,label) in enumerate(zip(order,labels)):
    d=next(x['results'][0]['data'] for x in selected if k in x['name'])
    c=colors[0] if 'hog' in k else colors[2]
    axs[0].scatter(100*d['evolvedGraph']['test']['accuracy'],i,c=c,s=62)
    axs[0].scatter(100*d['denseBaseline']['test']['accuracy'],i,facecolors='none',edgecolors=c,s=65)
    a=d['inputPipelineMsPerImage']*1000;b=d['evolvedGraph']['inferenceMsPerImage']*1000
    axs[1].barh(i,a,color=colors[1],label='Preprocessing' if i==0 else None)
    axs[1].barh(i,b,left=a,color=c,label='Graph inference' if i==0 else None)
    axs[1].text(a+b+.3,i,f"{d['evolvedGraph']['activeLinks']} edges",va='center',fontsize=8)
axs[0].scatter([],[],c='#213b56',label='Evolved graph');axs[0].scatter([],[],facecolors='none',edgecolors='#213b56',label='Dense MLP')
for i,ax in enumerate(axs):
    ax.set_yticks(range(len(labels)),labels if i==0 else []);ax.invert_yaxis();ax.legend(fontsize=8,loc='lower right')
axs[0].set_xlabel('Official test accuracy (%)');axs[0].set_xlim(86,100);axs[1].set_xlabel('CPU time per image (µs)');axs[1].set_xlim(0,55)
fig.suptitle('Deterministic features: accuracy and processing cost',fontweight='bold')
save(fig,'25-overnight-preprocess-test.png')
# Genetic tuning: two seeds across 19 configurations; preserve distinct resolutions.
g=defaultdict(list)
for row in rows(52365247939):
    for r in row['results']:
        if r['label']=='FINAL_GENETIC_SUMMARY' and r['data']['phase']=='screen':
            d=r['data'];g[(d['case']['resolution'],d['case']['name'])].append((100*d['summary']['evolvedGraph']['validation']['accuracy'],d['summary']['evolvedGraph']['activeLinks']))
fig,axs=plt.subplots(1,2,figsize=(10.4,6.1),sharex=True)
for res,ax in zip([14,28],axs):
    v=sorted([(k[1],x) for k,x in g.items() if k[0]==res],key=lambda t:np.mean([p[0] for p in t[1]]))
    for i,(name,vals) in enumerate(v):
        xs=[x[0] for x in vals];c=colors[0] if name=='control' else colors[2]
        ax.scatter(xs,[i-.08,i+.08],color='#213b56',s=19)
        ax.scatter(np.mean(xs),i,color=c,marker='D',s=45)
    ax.set_yticks(range(len(v)),[name for name,_ in v]);ax.set_xlabel('Validation accuracy (%)');ax.set_title(f'{res}×{res}');ax.set_xlim(80,92)
fig.suptitle('Genetic algorithm settings, 10,000 generations and two seeds',fontweight='bold')
save(fig,'26-overnight-genetic-screen.png')
# Final HOG trajectories: archived stdout samples, not interpolation or synthetic data.
from datetime import datetime
samples=defaultdict(list)
for f in sorted(p.glob('progress-*.csv')):
    with f.open() as stream:
        for r in csv.DictReader(stream):
            if r['case'].startswith(('base-', 'wide-')) and r['run'] in ('52388043674','52402699435'):
                samples[r['case']].append(r)
fig,axs=plt.subplots(1,2,figsize=(10,4.2))
for case,v in sorted(samples.items()):
    v=sorted(v,key=lambda r:int(r['generation']))
    wide=case.startswith('wide-')
    seed=case.split('-')[-1]
    c=colors[0 if wide else 2]
    ls='-' if seed=='98765' else '--'
    g=np.array([int(r['generation']) for r in v])
    acc=np.array([float(r['validationAccuracyPct']) for r in v])
    t=[datetime.fromisoformat(r['logTimestamp'].replace('Z','+00:00')) for r in v]
    if not case.startswith('wide-continue'):
        axs[0].plot(g/1000,acc,color=c,ls=ls,lw=1.2,label=f"{'Wide' if wide else 'Base'} {seed}")
    else:
        axs[0].plot(g/1000,acc,color=c,ls=ls,lw=1.2)
    if case.startswith('base-'):
        axs[1].plot([(x-t[0]).total_seconds()/3600 for x in t],acc,color=c,ls=ls,lw=1.2,label=f"Base {seed}")
    elif case.startswith('wide-continue'):
        axs[1].plot([(x-t[0]).total_seconds()/3600 for x in t],acc,color=colors[0],ls=ls,lw=1.2,label=f"Wide continuation {seed}")
for ax in axs:
    ax.set_ylim(95,99.4);ax.axhline(99,c='#777',ls=':',lw=1)
    ax.set_ylabel('Validation accuracy (%)')
axs[0].set_xlabel('Generations (thousands)');axs[0].set_title('Generation budget');axs[0].legend(fontsize=7,loc='lower right')
axs[1].set_xlabel('Hours from first logged sample');axs[1].set_title('Individual long-run stages');axs[1].legend(fontsize=7,loc='lower right')
fig.suptitle('Deskew + HOG: observed learning curves',fontweight='bold')
save(fig,'27-overnight-hog-curves.png')
# Comparing frozen validation and official test at 100k and 250k, with matched seeds.
initial={r['results'][-1]['data']['config']['seed']:r['results'][-1]['data'] for r in rows(52388043674) if r['name'].startswith('wide-')}
continued={r['results'][-1]['data']['config']['seed']:r['results'][-1]['data'] for r in rows(52402699435)}
fig,axs=plt.subplots(1,2,figsize=(9,3.8),sharey=True)
for ax,seed in zip(axs,[45678,98765]):
    d=[initial[seed],continued[seed]]
    for key,c in [('validation',colors[0]),('test',colors[2])]:
        a=[100*x['evolvedGraph'][key]['accuracy'] for x in d]
        ax.plot([0,1],a,'o-',color=c,label='Validation' if key=='validation' else 'Official test')
        for i,y in enumerate(a):ax.annotate(f'{y:.2f}%',(i,y),xytext=(0,7),textcoords='offset points',ha='center',fontsize=9)
    ax.set_xticks([0,1],['100k','250k']);ax.set_xlim(-.3,1.3);ax.set_ylim(97.65,99.45)
    ax.set_xlabel('Generations');ax.set_title(f'Seed {seed}');ax.legend(fontsize=8,loc='lower center')
axs[0].set_ylabel('Accuracy (%)')
fig.suptitle('More generations improve validation, not held-out accuracy',fontweight='bold')
save(fig,'28-overnight-hog-gap.png')
