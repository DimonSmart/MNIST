"""Generate charts from the verified raw-pixel experiment artifacts."""
import csv
import json
from pathlib import Path
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

book = Path(__file__).resolve().parent
data = book.parent / "evaluations/raw28-overnight-20261231"
rows = list(csv.DictReader((data / "hourly-results.csv").open()))
for r in rows:
    for k in ("seed", "hours", "neurons", "links", "generations"):
        r[k] = int(r[k])
    for k in ("validation_accuracy", "validation_loss", "test_accuracy", "shift1", "shift2", "shift3"):
        r[k] = float(r[k]) if r[k] else None
colors = ["#237a83", "#d18c32", "#476a99", "#9272aa", "#747c85"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": .18, "figure.facecolor": "white"})

def group(prefix):
    return [r for r in rows if r["name"].startswith(prefix + "-s")]

def checkpoints(*prefixes):
    result = {}
    for prefix in prefixes:
        for r in group(prefix):
            key = (r["hours"], r["seed"])
            if key not in result or (result[key]["test_accuracy"] is not None and r["test_accuracy"] is None):
                result[key] = r
    return result

def pair(*prefixes, metric="validation_accuracy"):
    d = checkpoints(*prefixes)
    return [(h, mean(d[h,s][metric] for s in (45678,98765))) for h in sorted({h for h,s in d})
            if all((h,s) in d and d[h,s][metric] is not None for s in (45678,98765))]

def save(fig, name):
    fig.tight_layout()
    fig.savefig(book / "figures" / name, dpi=135, bbox_inches="tight")
    plt.close(fig)

def curves(ax, series, metric="validation_accuracy"):
    for i,(label,prefixes) in enumerate(series):
        p = pair(*prefixes, metric=metric)
        if p:
            x,y = zip(*p)
            ax.plot(x, np.array(y)*100, "o-", color=colors[i], lw=2, ms=4, label=label)
    ax.set_xlabel("Cumulative training time (hours)")
    ax.set_ylabel("Validation accuracy (%)" if metric=="validation_accuracy" else metric)
    ax.legend(fontsize=8, loc="lower right")

fig, ax = plt.subplots(figsize=(8,4.4))
curves(ax,[
 ("Unchanged control", ("raw28-long","raw28-capacity-control","raw28-long-batch-control","raw28-long-batch-extend-control","raw28-global-batch-h14-control")),
 ("Local links from start",("raw28-locality-r1","raw28-locality-zero")),
 ("Local links at hour 7",("raw28-late-locality","raw28-locality-half-control","raw28-local-control-h14-control")),
 ("Batch 6000 at hour 7",("raw28-long-batch-batch6000","raw28-long-batch-extend-batch6000","raw28-global-batch-h14-batch6000")),
 ("Half mutation at hour 8",("raw28-mutation-scale-half","raw28-mutation-half-extend-half","raw28-global-half-h14-half"))])
ax.set_title("Raw MNIST: paired learning trajectories",fontweight="bold")
save(fig,"29-raw28-trajectories.png")

fig, axs = plt.subplots(1,2,figsize=(10,4.2))
radii=[0,1,2,4]
yv=[100*pair("raw28-locality-r"+str(r))[0][1] for r in radii]
axs[0].bar([str(r) for r in radii],yv,color=[colors[0] if r==1 else "#a5b6be" for r in radii])
axs[0].set_ylim(89,92);axs[0].set_title("Locality: first hour");axs[0].set_xlabel("Pixel-neighborhood radius");axs[0].set_ylabel("Mean validation accuracy (%)")
for i,y in enumerate(yv): axs[0].text(i,y+.05,f"{y:.2f}",ha="center",fontsize=9)
variants=[("Sum\n1e-5","sum-1e-5"),("Sum\nzero","sum-zero"),("Sum\n1e-6","sum-1e-6"),("Product","product"),("Extended","extended"),("Abs diff","absdiff"),("Accuracy\nweight 1","accuracy-1"),("Accuracy\nweight 4","accuracy-4")]
v=[100*dict(pair("raw28-formulas-"+p))[1] for _,p in variants]
axs[1].bar(np.arange(len(v)),v,color=[colors[0]]+["#a5b6be"]*(len(v)-1))
axs[1].set_xticks(range(len(v)),[a for a,b in variants],rotation=35,ha="right",fontsize=8)
axs[1].set_ylim(87,92);axs[1].set_title("Neuron functions and fitness: first hour")
save(fig,"30-raw28-locality-formulas.png")

fig, axs=plt.subplots(1,2,figsize=(10,4.4))
curves(axs[0],[("Control",("raw28-long-batch-control","raw28-long-batch-extend-control","raw28-global-batch-h14-control")),
 ("Batch 6000",("raw28-long-batch-batch6000","raw28-long-batch-extend-batch6000","raw28-global-batch-h14-batch6000")),
 ("Half step",("raw28-mutation-scale-half","raw28-mutation-half-extend-half","raw28-global-half-h14-half")),
 ("Quarter step",("raw28-mutation-scale-quarter",))])
axs[0].set_title("Forks from mature global graph")
curves(axs[1],[("Unchanged locality",("raw28-late-locality","raw28-locality-half-control","raw28-local-control-h14-control")),
 ("Batch 6000",("raw28-locality-mature-batch6000","raw28-locality-batch-extend-batch6000")),
 ("Quarter step",("raw28-locality-mature-quarter",)),
 ("Half step",("raw28-locality-half-half",))])
axs[1].set_title("Forks from mature local graph")
save(fig,"31-raw28-mature-forks.png")

finals=[r for r in rows if r["test_accuracy"] is not None]
best=max(finals,key=lambda r:r["validation_accuracy"])
highest=max(finals,key=lambda r:r["test_accuracy"])
aug=[r for r in finals if r["name"].startswith("raw28-shift-r1") and r["shift1"] is not None]
fig,ax=plt.subplots(figsize=(8,4.5))
for label,vals,col in [
 ("Cranmer (reproduced)",[95.11,92.34,81.40,60.48],colors[2]),
 ("Original raw graph, 4h",[92.09,85.24,60.92,35.16],colors[4]),
 ("Shift augmentation, 3h",[mean(100*r["test_accuracy"] for r in aug)]+[mean(100*r[f"shift{i}"] for r in aug) for i in (1,2,3)],colors[1]),
 ("Best validation-selected frozen graph",[100*best["test_accuracy"]]+[100*best[f"shift{i}"] if best[f"shift{i}"] is not None else np.nan for i in (1,2,3)],colors[0])]:
    ax.plot(range(4),vals,"o-",lw=2,label=label,color=col)
ax.set_xticks(range(4));ax.set_xlabel("Translation (pixels; mean of four axial directions)")
ax.set_ylabel("Official test accuracy (%)");ax.set_title("One pixel matters: translation robustness",fontweight="bold")
ax.legend(fontsize=8);save(fig,"32-raw28-shifts.png")

fig,axs=plt.subplots(1,2,figsize=(10,4.2))
for r in finals:
    axs[0].scatter(r["links"],100*r["test_accuracy"],s=23,color=colors[0],alpha=.45)
axs[0].scatter(best["links"],100*best["test_accuracy"],s=55,marker="*",color=colors[1],label="Best by validation")
baseline = json.loads((data.parent / "raw28-three-hour/summary-3000.json").read_text())["denseBaseline"]
axs[0].scatter(baseline["activeLinks"],100*baseline["test"]["accuracy"],s=60,marker="D",color=colors[2],label="Dense MLP")
axs[0].set_xscale("log");axs[0].set_xlabel("Active connections (log scale)");axs[0].set_ylabel("Official test accuracy (%)")
axs[0].legend(fontsize=8);axs[0].set_title("Accuracy versus graph size")
digits=sorted([r for r in csv.DictReader((data/"test-per-digit.csv").open()) if int(r["artifact_id"])==int(best["id"])],key=lambda r:int(r["digit"]))
if digits:
    axs[1].bar([r["digit"] for r in digits],[100*float(r["recall"]) for r in digits],color=colors[0])
    axs[1].set_ylim(75,100);axs[1].set_xlabel("Digit");axs[1].set_ylabel("Recall (%)");axs[1].set_title("Best validation-selected graph")
save(fig,"33-raw28-size-digits.png")
print("Best by validation:",best["name"],best["validation_accuracy"],best["test_accuracy"])
print("Highest observed test:",highest["name"],highest["test_accuracy"])
