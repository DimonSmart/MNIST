"""Reproduce the night study figures from the archived CSV and frozen test summary."""
import csv, json, pathlib, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
source=pathlib.Path(sys.argv[1])
out=pathlib.Path(sys.argv[2])
out.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((source/'hourly.csv').open()))
summary=json.loads((source/'winner/summary.json').read_text())
colors={'control':'#667085','hard25':'#2563eb','adaptive':'#059669','accuracy-first':'#b45309'}
labels={'control':'Uniform control','hard25':'25% hard examples','adaptive':'Adaptive mutations','accuracy-first':'Accuracy-first champion'}
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.facecolor':'white','axes.grid':True,'grid.alpha':.22})
fig,ax=plt.subplots(figsize=(8.8,4.7),layout='constrained')
base={int(r['seed']):r for r in rows if r['hour']=='0'}
for v,c in colors.items():
    allseries=[]
    for seed in sorted(base):
        series=[base[seed]]+sorted([r for r in rows if r['variant']==v and int(r['seed'])==seed and r['hour']!='0'],key=lambda x:int(x['hour']))
        y=[100*float(r['validation']) for r in series]
        allseries.append(y)
        ax.plot(range(11),y,color=c,alpha=.24,lw=1)
    ax.plot(range(11),np.mean(allseries,axis=0),color=c,lw=2.6,marker='o',ms=4,label=labels[v])
ax.set(title='Ten-hour continuation: matched seeds',xlabel='Additional training hours',ylabel='Validation accuracy (%)',xticks=range(11))
ax.legend(loc='lower right',fontsize=9)
fig.savefig(out/'35-newyear-learning.png',dpi=180);plt.close(fig)
fig,(a,b)=plt.subplots(1,2,figsize=(9,4.2),layout='constrained')
for v,c in colors.items():
    end=[r for r in rows if r['variant']==v and r['hour']=='10']
    x=[int(r['generation'])-int(base[int(r['seed'])]['generation']) for r in end]
    a.bar(labels[v],np.mean(x),color=c);a.scatter([labels[v]]*2,x,c='black',s=18,zorder=3)
    b.scatter([int(r['links']) for r in end],[100*float(r['validation']) for r in end],c=c,s=75,label=labels[v])
a.set(title='Search progress in 10 hours',ylabel='New generations');a.tick_params(axis='x',rotation=24,labelsize=8);a.set_ylim(0,84000)
b.set(title='Accuracy vs. graph size',xlabel='Active synapses',ylabel='Validation accuracy (%)');b.legend(fontsize=7)
fig.savefig(out/'36-newyear-tradeoffs.png',dpi=180);plt.close(fig)
test=summary['evolvedGraph']['test']
fig,ax=plt.subplots(figsize=(8.8,3.8),layout='constrained')
digits=[r['digit'] for r in test['perClass']];recall=[100*r['recall'] for r in test['perClass']]
bars=ax.bar(digits,recall,color=['#2563eb' if v>=95 else '#d97706' for v in recall])
ax.bar_label(bars,fmt='%.1f',fontsize=9,padding=2)
ax.axhline(100*test['accuracy'],color='#334155',ls='--',label=f'Overall accuracy {100*test["accuracy"]:.2f}%')
ax.set(title='Frozen winner: official MNIST test',xlabel='Digit',ylabel='Recall (%)',xticks=digits,ylim=(0,106));ax.legend(loc='lower right',fontsize=9)
fig.savefig(out/'37-newyear-per-digit.png',dpi=180);plt.close(fig)
