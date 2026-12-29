#!/usr/bin/env python3
"""Illustrate the exact hidden-neuron formulas implemented by GraphEvaluator."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(12, 6.7), facecolor="#f9fafb", layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 2.5])
    ax = fig.add_subplot(grid[0, :]); ax.set_axis_off()
    for x, box, body in [(0.015, "Weighted inputs", "pᵢ = wᵢxᵢ"), (.27, "Aggregation", "Σ  •  mean  •  max  •  min"), (.53, "Bias and clamp", "z = clamp(A + b, −32, 32)"), (.79, "Activation", "y = f(z)")]:
        ax.add_patch(plt.Rectangle((x,.2),.20,.62,facecolor="#e8f3f5",edgecolor="#275d70",lw=1.5,transform=ax.transAxes))
        ax.text(x+.1,.63,box,ha="center",va="center",weight="bold",transform=ax.transAxes)
        ax.text(x+.1,.39,body,ha="center",va="center",fontsize=10,transform=ax.transAxes)
    for x in [.235,.49,.755]:
        ax.annotate("",xy=(x+.025,.51),xytext=(x-.018,.51),xycoords="axes fraction",arrowprops=dict(arrowstyle="->",color="#275d70",lw=2))
    x=np.linspace(-4,4,500)
    ax=fig.add_subplot(grid[1,0]); ax.axhline(0,color="#b8c5cc",lw=1); ax.axvline(0,color="#b8c5cc",lw=1)
    for label,y in [("Linear",x),("ReLU",np.maximum(x,0)),("Leaky ReLU",np.where(x<0,.1*x,x)),
                    ("Tanh",np.tanh(x)),("Sigmoid",1/(1+np.exp(-x))),("Softsign",x/(1+np.abs(x)))]:
        ax.plot(x,y,label=label,lw=2)
    ax.set(title="Activation: response to z",xlabel="Pre-activation z",ylabel="Neuron output"); ax.legend(ncol=2,fontsize=9,loc="upper left"); ax.grid(alpha=.15)
    ax=fig.add_subplot(grid[1,1]); names=["Sum","Mean","Max","Min"]; vals=[0,0,2,-3]
    bars=ax.bar(names,vals,color=["#49769a","#49769a","#2b9b80","#bd5a58"]); ax.bar_label(bars,fmt="%g",padding=4)
    ax.axhline(0,color="#65778a",lw=1); ax.set_ylim(-3.8,3.8);ax.set(title="Aggregation: inputs [1, −3, 2], bias = 0",ylabel="Combined signal");ax.grid(axis="y",alpha=.15)
    fig.savefig(args.output,dpi=150,bbox_inches="tight")
if __name__=="__main__": main()
