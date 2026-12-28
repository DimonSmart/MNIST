"""Match full-resolution reproductions to their exact prior 14x14 cases."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "docs/evaluations"
OUT = E / "resolution-28-results"
FIG = ROOT / "docs/book/figures"

def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

def graph(model, split):
    v=model[split]
    return dict(accuracy=v["accuracy"], precision=v.get("macroPrecision"), recall=v.get("macroRecall"),
                f1=v.get("macroF1"), loss=v.get("loss"), nodes=model["activeNeurons"],
                links=model["activeLinks"], seconds=model["trainingSeconds"],
                inference=model.get("inferenceMsPerImage"))

def old_data():
    old={}
    for file in ("structure-1000.csv","tuning-1000.csv","replication-1000.csv"):
        for r in rows(E/"structure-sweep"/file):
            case=f'structure-{r["case"]}-{r["seed"]}'
            old[case]=(dict(accuracy=float(r["validation_accuracy"]),precision=float(r["validation_precision"]),
                recall=float(r["validation_recall"]),f1=float(r["validation_f1"]), nodes=int(r["active_neurons"]),
                links=int(r["active_links"]),seconds=float(r["evolution_seconds"]),
                baseline_accuracy=float(r["baseline_accuracy"]), wall=float(r["invocation_wall_seconds"])), "validation")
    for r in rows(E/"neuron-sweep"/"screen-1000.csv"):
        old[f'screen-{r["activation"]}-{r["aggregation"]}-{r["seed"]}']=(dict(accuracy=float(r["accuracy"]),
            precision=float(r["precision"]),recall=float(r["recall"]),f1=float(r["f1"]),loss=float(r["loss"]),
            nodes=int(r["active_neurons"]),links=int(r["active_links"]),seconds=float(r["evolution_seconds"]),
            wall=float(r["wall_seconds"])), "validation")
    for cap,a,f,n,l in [(8,.662,.6511,11,81),(24,.763,.7560,12,187),(96,.763,.7560,12,187)]:
        old[f"smoke-fanin-{cap}-98765"]=(dict(accuracy=a,f1=f,nodes=n,links=l,rounded_reference=True),"validation")
    for filename,gen in [("smoke-run",50),("long-run",1000),("run-5000",5000)]:
        s=json.loads((E/"first-modern-run"/f"{filename}-summary.json").read_text())
        old[f'official-{gen}-{s["config"]["seed"]}']=(dict(graph(s["evolvedGraph"],"test"),
          baseline_accuracy=s["denseBaseline"]["test"]["accuracy"]), "test")
    for s in json.loads((E/"long-10000"/"summaries.json").read_text()):
        name=s["name"].split(" seed")[0]
        old[f'long-{name}-{s["config"]["seed"]}']=(dict(accuracy=s["accuracy"],precision=s["precision"],
            recall=s["recall"],f1=s["f1"],loss=s["loss"],nodes=s["nodes"],links=s["links"],
            seconds=s["seconds"],wall=s["wall"]),"validation")
    return old

def main():
    old=old_data()
    current=json.loads((OUT/"summaries.json").read_text())
    matches=[]
    for s in current:
        if s["id"] not in old:
            continue
        a,split=old[s["id"]]
        b=graph(s["evolvedGraph"],split)
        b["baseline_accuracy"]=s["denseBaseline"][split]["accuracy"]
        b["wall"]=s["wall"]
        case=s["id"]; row=dict(id=case,family=s["family"],phase=s["phase"],reference_case=s["reference_case"],
              seed=s["config"]["seed"],generations=s["generations"],split=split,job_id=s["job_id"])
        for k in ("accuracy","precision","recall","f1","loss","nodes","links","seconds","wall","baseline_accuracy","inference"):
            row[f"{k}_14"]=a.get(k);row[f"{k}_28"]=b.get(k)
        row["accuracy_delta_pp"]=100*(b["accuracy"]-a["accuracy"])
        row["f1_delta_pp"]=100*(b["f1"]-a["f1"])
        row["links_delta"]=b["links"]-a["links"]
        row["rounded_reference"]=a.get("rounded_reference",False)
        matches.append(row)
    with (OUT/"paired-comparisons.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=matches[0].keys());writer.writeheader();writer.writerows(matches)
    for family in sorted({r["family"] for r in matches}):
        rr=[r for r in matches if r["family"]==family]
        print(family,len(rr),f"mean delta {mean(r['accuracy_delta_pp'] for r in rr):+.3f} pp",f"mean links change {mean(r['links_delta'] for r in rr):+.1f}")
    # Show each seed as a point and each family separately. Mixed budgets are not aggregated into one conclusion.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,"grid.alpha":.18,"font.size":10})
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.2),layout="constrained")
    groups=[("structure","screen"),("formula","screen"),("fan-in-smoke","screen"),("initial modern","screen"),("formula","long"),("fan-in","long")]
    colors=["#4878ac","#2a9d8f","#ba8e42","#9756a6","#b6465f","#3d777f"]
    for (fam,phase),c in zip(groups,colors):
        subset=[r for r in matches if r["family"]==fam and r["phase"]==phase]
        if not subset:continue
        label={"structure":"Structure/tuning 1k","fan-in-smoke":"Fan-in smoke 1k","initial modern":"Initial official test"}.get(fam,f"{fam.title()} {1 if phase=='screen' else 10}k")
        ax[0].scatter([100*r["accuracy_14"] for r in subset],[100*r["accuracy_28"] for r in subset],label=label,color=c,alpha=.72,s=31)
        ax[1].scatter([r["links_14"] for r in subset],[r["links_28"] for r in subset],color=c,alpha=.72,s=31,label=label)
    for a,l in zip(ax,("Accuracy (%)","Active connections")):
        v=[*a.get_xlim(),*a.get_ylim()]
        lo=max(0,min(v));hi=max(v)
        a.plot([lo,hi],[lo,hi],"--",color="#888",lw=1,zorder=0)
        a.set(xlabel=f"14×14 {l}",ylabel=f"28×28 {l}");a.grid(True)
    ax[0].legend(loc="upper left",fontsize=7.6,frameon=False)
    ax[0].set_title("Paired quality (diagonal = equal)",loc="left");ax[1].set_title("Paired graph complexity",loc="left")
    fig.suptitle("Changing resolution alone: matched configurations",fontweight="bold",fontsize=14)
    fig.savefig(FIG/"16-resolution-paired.png",dpi=180,bbox_inches="tight");plt.close(fig)
    # 10k cases with both seeds present; do not aggregate incomplete pairs.
    longs=[r for r in matches if r["phase"]=="long"]
    order=["control-no-hidden","winner-sigmoid-sum","runnerup-softsign-sum","control-mixed-sum","fanin-8-hidden-16","fanin-8-hidden-512","fanin-24-hidden-16","fanin-24-hidden-512","fanin-96-hidden-16","fanin-96-hidden-512"]
    complete=[name for name in order if len([r for r in longs if r["reference_case"]==name])==2]
    labels=[name.replace("control-no-hidden","No hidden").replace("winner-sigmoid-sum","Sigmoid").replace("runnerup-softsign-sum","Softsign").replace("control-mixed-sum","Mixed").replace("fanin-","Fan ").replace("-hidden-"," / H") for name in complete]
    fig,axs=plt.subplots(1,2,figsize=(10.5,4.7),layout="constrained")
    x=np.arange(len(complete))
    for a,k,label in [(axs[0],"f1","Validation macro F1 (%)"),(axs[1],"links","Active connections")]:
        for offset,res,color in [(-.17,"14","#426e9c"),(.17,"28","#2a9d8f")]:
            vals=[mean(r[f"{k}_{res}"] for r in longs if r["reference_case"]==name)*(100 if k=="f1" else 1) for name in complete]
            a.barh(x+offset,vals,height=.32,label=f"{res}×{res}",color=color)
        a.set_yticks(x,labels);a.invert_yaxis();a.set_xlabel(label);a.grid(axis="x")
    axs[0].set_xlim(0,100);axs[0].set_title("Quality at 10,000 generations",loc="left")
    axs[1].set_title("Cost of the selected networks",loc="left")
    handles, legend_labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Same seed pairs, same genetic budget, different resolution",fontweight="bold",fontsize=14)
    fig.savefig(FIG/"17-resolution-10000.png",dpi=180,bbox_inches="tight");plt.close(fig)
    # The sampled logs contain rounded validation metrics; plot at equal generations.
    p14=rows(E/"long-10000"/"progress-sampled.csv")
    p28=rows(OUT/"progress-sampled.csv")
    fig,axs=plt.subplots(2,2,figsize=(10.5,6.2),layout="constrained")
    for a,name,label in zip(axs.ravel(),["winner-sigmoid-sum","control-no-hidden","fanin-24-hidden-512","fanin-8-hidden-512"],
                           ["Sigmoid","No hidden neurons","Fan-in 24 / H512","Fan-in 8 / H512"]):
        for res,progress,c in [("14",p14,"#426e9c"),("28",p28,"#2a9d8f")]:
            seq=[]
            for seed in (45678,98765):
                case=name if res=="14" else f"long-{name}-{seed}"
                seq.append(sorted((r for r in progress if r["case"]==case and int(r["seed"])==seed),key=lambda r:int(r["generation"])))
            if any(not v for v in seq):continue
            x=np.array([int(r["generation"]) for r in seq[0]])
            yy=np.array([[float(r["val_f1_pct"]) for r in v] for v in seq])
            a.plot(x,yy.mean(axis=0),color=c,label=f"{res}×{res}",lw=2)
            a.fill_between(x,yy.min(axis=0),yy.max(axis=0),color=c,alpha=.12)
        a.set(title=label,xlabel="Generations",ylabel="Validation macro F1 (%)",xlim=(0,10000),ylim=(0,100));a.legend(frameon=False,fontsize=8,loc="lower right");a.grid(True)
    fig.suptitle("Resolution and learning trajectories (mean, two-seed range)",fontweight="bold",fontsize=14)
    fig.savefig(FIG/"18-resolution-learning.png",dpi=180,bbox_inches="tight");plt.close(fig)

if __name__=="__main__":
    main()
