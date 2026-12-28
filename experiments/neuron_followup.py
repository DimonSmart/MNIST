#!/usr/bin/env python3
"""Extend the two best formulas and original control, selected on validation F1."""
import argparse
import collections
import csv
import pathlib
import shutil
import statistics
import subprocess
import sys

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--screen",required=True,type=pathlib.Path)
    parser.add_argument("--output",required=True,type=pathlib.Path)
    parser.add_argument("--dotnet",default="dotnet")
    parser.add_argument("--generations",type=int,default=10000)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    groups=collections.defaultdict(list)
    with (args.screen/"summary.csv").open() as f:
        for row in csv.DictReader(f):
            groups[row["activation"],row["aggregation"]].append(row)
    if len(groups)!=12 or any(len(rows)!=2 for rows in groups.values()):
        raise ValueError("The complete paired 12-case screen is required.")
    seeds=sorted({r["seed"] for rows in groups.values() for r in rows})
    assert len(seeds)==2 and all({r["seed"] for r in rows}==set(seeds) for rows in groups.values())
    ranked=sorted(groups,key=lambda pair:statistics.mean(float(r["f1"]) for r in groups[pair]),reverse=True)
    candidates=list(dict.fromkeys([("mixed","sum"),*ranked[:2]]))
    print("Selected:",candidates,flush=True)
    args.output.mkdir(parents=True,exist_ok=True)
    for act,agg in candidates:
        for seed in seeds:
            dirname=f"{act}-{agg}-{seed}"
            target=args.output/dirname; target.mkdir(exist_ok=True)
            checkpoint=target/"checkpoint.json"
            if not checkpoint.exists():
                shutil.copy2(args.screen/dirname/"checkpoint.json", checkpoint)
    cmd=[sys.executable,str(pathlib.Path(__file__).with_name("neuron_sweep.py")),
         "--dotnet", args.dotnet, "--output", str(args.output), "--seeds", ",".join(seeds),
         "--generations", str(args.generations), "--workers", str(args.workers)]
    for a,g in candidates: cmd+=["--case",a+":"+g]
    subprocess.run(cmd,check=True)
if __name__=="__main__": main()
