#!/usr/bin/env python3
"""Paired genetic-only overnight screening and exact-state continuation."""
import argparse
import json
import pathlib
import statistics
import subprocess
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = json.loads((ROOT / "experiments/genetic-overnight-manifest.json").read_text())
BY_ID = {c["id"]: c for c in CASES}
CLI = ROOT / "src/Mnist.Cli/bin/Release/net10.0/Mnist.Cli.dll"

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def call(args):
    print("COMMAND", json.dumps(args), flush=True)
    subprocess.run(["dotnet", str(CLI), *args], cwd=ROOT, check=True)

def matrix():
    print(json.dumps([{"id": c["id"]} for c in CASES], separators=(",",":")))

def screen(case, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "case.json").write_text(json.dumps(case))
    args = [v for k,value in case["args"].items() for v in ("--"+k,str(value))]
    call(["train","--output",str(out),"--generations","10000","--hours",".4",
          "--report-every","100","--checkpoint-every","1000","--checkpoint-seconds","120",
          "--workers","0","--validation-only", *args])
    s=read(out/"summary.json")
    validate_identity(s,case)
    # Exact old cap-24 control is a regression sentinel, not a goal.
    expected={(14,98765): .879, (14,45678): .887, (28,98765): .859, (28,45678): .872}
    if case["name"]=="control" and s["completedGenerations"]==10000:
        assert abs(s["evolvedGraph"]["validation"]["accuracy"]-expected[(case["resolution"],case["seed"])])<1e-10
    record(s,case,"screen")

def validate_identity(s,case):
    config=s["config"]; assert config["seed"]==case["seed"] and config["resolution"]==case["resolution"]
    for k in ("population","trainCount","validationCount","batchSize"):
        source={"trainCount":"train-count","validationCount":"validation-count","batchSize":"batch-size"}.get(k,k)
        assert config[k]==case["args"][source], (k,config[k],case["args"][source])

def record(s,case,phase):
    print("FINAL_GENETIC_SUMMARY "+json.dumps({"phase":phase,"case":case,"summary":s}),flush=True)

def select(source,out):
    all_runs=[]
    for path in source.rglob("case.json"):
        case=read(path); summary=path.parent/"summary.json"
        if case["id"] not in BY_ID or not summary.exists(): continue
        s=read(summary); validate_identity(s,case)
        all_runs.append((case,s))
    groups={}
    for c,s in all_runs:
        if s["completedGenerations"]!=10000 or s["status"]!="complete-validation-only":continue
        groups.setdefault((c["resolution"],c["name"]),[]).append((c,s))
    ranking=[]
    for (res,name),rs in groups.items():
        if sorted(c["seed"] for c,_ in rs)!=[45678,98765]:continue
        v=[s["evolvedGraph"]["validation"] for _,s in rs]
        ranking.append({"resolution":res,"name":name,
          "accuracy":statistics.mean(x["accuracy"] for x in v),"f1":statistics.mean(x["macroF1"] for x in v),
          "loss":statistics.mean(x["loss"] for x in v),
          "links":statistics.mean(s["evolvedGraph"]["activeLinks"] for _,s in rs),
          "ids":[c["id"] for c,_ in rs]})
    ranking.sort(key=lambda r:(r["resolution"],-r["accuracy"],-r["f1"],r["loss"],r["links"],r["name"]))
    # The existing default is already being continued separately; promote alternatives only.
    winners=[]
    for res,count in [(14,2),(28,1)]:
        candidates=[r for r in ranking if r["resolution"]==res and r["name"]!="control"]
        winners.extend(candidates[:count])
    print("GENETIC_RANKING "+json.dumps(ranking),flush=True)
    if not winners: raise RuntimeError("No complete seed pairs, cannot select continuation")
    out.mkdir(parents=True,exist_ok=True)
    (out/"ranking.json").write_text(json.dumps(ranking,indent=2))
    (out/"promoted.json").write_text(json.dumps(winners,indent=2))
    matrix=[{"id":id} for winner in winners for id in winner["ids"]]
    (out/"matrix.json").write_text(json.dumps(matrix,separators=(",",":")))
    # Preserve matched panel even for cases that hit time limit; no imputed results.
    (out/"all-summaries.json").write_text(json.dumps([{"case":c,"summary":s} for c,s in all_runs],indent=2))

def resume(case,out,source):
    out.mkdir(parents=True,exist_ok=True)
    archives=list(source.rglob("result.zip"));assert len(archives)==1, archives
    with zipfile.ZipFile(archives[0]) as z:
        s=json.loads(z.read("summary.json"));validate_identity(s,case)
        assert s["completedGenerations"]==10000 and s["status"]=="complete-validation-only"
        for name in ("checkpoint.json","best.json","baseline.json","progress.csv","summary.json"):
            (out/name).write_bytes(z.read(name))
    (out/"case.json").write_text(json.dumps(case))
    call(["resume","--output",str(out),"--generations","100000","--hours","1.5",
          "--report-every","1000","--checkpoint-every","5000","--checkpoint-seconds","120","--workers","0","--validation-only"])
    s=read(out/"summary.json");validate_identity(s,case)
    assert s["completedGenerations"]>=10000
    # Freeze selected model; official test only after the predetermined end generation/time.
    call(["resume","--output",str(out),"--generations",str(s["completedGenerations"]),"--workers","0","--download-test"])
    s=read(out/"summary.json");validate_identity(s,case)
    assert s["evolvedGraph"]["test"]["samples"]==10000
    record(s,case,"long")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("command",choices=["matrix","screen","select","resume"])
    parser.add_argument("--case")
    parser.add_argument("--output",type=pathlib.Path)
    parser.add_argument("--source",type=pathlib.Path)
    a=parser.parse_args()
    if a.command=="matrix":matrix()
    elif a.command=="screen":screen(BY_ID[a.case],a.output.resolve())
    elif a.command=="select":select(a.source.resolve(),a.output.resolve())
    else:resume(BY_ID[a.case],a.output.resolve(),a.source.resolve())

if __name__=="__main__":main()
