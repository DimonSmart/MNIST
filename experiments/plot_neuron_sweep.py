#!/usr/bin/env python3
"""Plot paired validation results from neuron_sweep.py."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def load(path):
    groups=defaultdict(list)
    with path.open() as f:
        for x in csv.DictReader(f):
            groups[x["activation"],x["aggregation"]].append(x)
    return groups

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    groups=load(args.csv)
    pairs=sorted(groups,key=lambda pair:np.mean([float(r["f1"]) for r in groups[pair]]))
    labels=[a.title()+" / "+g.title() for a,g in pairs]
    seeds=sorted({r["seed"] for rows in groups.values() for r in rows})
    assert all(len(groups[p])==len(seeds) for p in pairs)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10.5,"axes.spines.top":False,"axes.spines.right":False})
    fig,axes=plt.subplots(1,2,figsize=(13,7),layout="constrained",facecolor="#f9fafb",gridspec_kw={"width_ratios":[1.45,1]})
    y=np.arange(len(pairs)); colors=["#248c8b","#426e9c","#c29556"]
    for i,seed in enumerate(seeds):
        vals=[100*float(next(r["f1"] for r in groups[p] if r["seed"]==seed)) for p in pairs]
        axes[0].scatter(vals,y+(i-(len(seeds)-1)/2)*.24,color=colors[i],s=40,label=f"Seed {seed}",zorder=3)
    means=[100*np.mean([float(r["f1"]) for r in groups[p]]) for p in pairs]
    for j,m in enumerate(means):
        axes[0].text(m+.25,j,f"{m:.1f}",fontsize=8,va="center",color="#20394d")
    axes[0].scatter(means,y,marker="|",s=150,color="#233d4d",label="Mean",zorder=2)
    axes[0].set(yticks=y,yticklabels=labels,xlabel="Validation macro F1 (%)",title="Paired quality comparison")
    axes[0].set_xlim(min(float(r["f1"])*100 for rows in groups.values() for r in rows)-3,max(float(r["f1"])*100 for rows in groups.values() for r in rows)+4)
    axes[0].legend(loc="lower right",fontsize=9); axes[0].grid(axis="x",alpha=.22)
    links=[np.mean([int(r["active_links"]) for r in groups[p]]) for p in pairs]
    nodes=[np.mean([int(r["active_neurons"]) for r in groups[p]]) for p in pairs]
    axes[1].barh(y,links,color="#6c92ab",height=.60,label="Active links")
    axes[1].scatter(nodes,y,color="#bc7350",label="Active neurons",zorder=3)
    for j,v in enumerate(links): axes[1].text(v+3,j,f"{v:.0f}",va="center",fontsize=8)
    axes[1].set(yticks=y,yticklabels=[],xlabel="Count (mean over seeds)",title="Size of selected graph")
    axes[1].set_xlim(0,max(links)*1.15);axes[1].legend(loc="lower right",fontsize=9);axes[1].grid(axis="x",alpha=.22)
    fig.suptitle(f"Hidden-neuron formula sweep • {groups[pairs[0]][0]['generations']} generations per run • validation only",fontsize=15,weight="bold")
    fig.savefig(args.output,dpi=150,bbox_inches="tight")
if __name__=="__main__": main()
