#!/usr/bin/env python3
"""Choose long runs and official test cases using validation only."""
import json
import pathlib
import statistics
import sys
from collections import defaultdict

phase, directory = sys.argv[1:]
directory = pathlib.Path(directory)
prefix = "screen-" if phase == "short" else "long-"
records = []
for artifact in sorted(directory.iterdir()):
    if not artifact.is_dir() or not artifact.name.startswith(prefix):
        continue
    paths = list(artifact.rglob("summary.json"))
    assert len(paths) == 1, (artifact, paths)
    d = json.loads(paths[0].read_text())
    c = d["config"]
    g = d["evolvedGraph"]
    assert g["test"] is None, "No official-test metrics may enter selection"
    assert d["status"] in ("complete-validation-only", "paused-time-limit"), d["status"]
    if phase == "short":
        assert d["completedGenerations"] == 10000 and d["status"] == "complete-validation-only"
    else:
        assert d["completedGenerations"] >= 10000 if c["trainCount"] == 6000 else d["completedGenerations"] > 0
    mode = {"DeskewHog": "deskew-hog"}.get(c.get("features"), c.get("features", "Raw").lower())
    records.append(dict(source=artifact.name, mode=mode, res=c["resolution"], seed=c["seed"],
                        data="full" if c["trainCount"] == 50000 else "small",
                        generations=d["completedGenerations"], wall=d["runWallSeconds"],
                        f1=g["validation"]["macroF1"], accuracy=g["validation"]["accuracy"],
                        loss=g["validation"]["loss"], nodes=g["activeNeurons"], links=g["activeLinks"]))
groups = defaultdict(list)
for r in records:
    groups[(r["data"],r["mode"],r["res"])].append(r)
def score(k):
    return statistics.mean(r["f1"] for r in groups[k])

if phase == "short":
    assert len(records) == 14 and len(groups) == 7
    assert all(len(rr) == 2 and {r["seed"] for r in rr} == {45678,98765} for rr in groups.values())
    ranked = sorted(groups, key=lambda k: (-score(k), statistics.mean(r["links"] for r in groups[k]), k))
    transformed = [k for k in ranked if k[1] != "raw"]
    selected = list(dict.fromkeys([("small","raw",14), *transformed[:2]]))
    cases = []
    for k in selected:
        for r in groups[k]:
            cases.append(dict(id=f'small-{r["mode"]}-{r["res"]}-{r["seed"]}',
                              mode=r["mode"],res=r["res"],seed=r["seed"],source=r["source"]))
    for _,mode,res in [("small","raw",14), transformed[0]]:
        cases.append(dict(id=f"full-{mode}-{res}-98765", mode=mode,res=res,seed=98765,source=""))
else:
    assert phase == "long" and len(records) == 8
    small = [k for k in groups if k[0] == "small"]
    assert len(small) == 3 and all(len(groups[k]) == 2 for k in small)
    full = [k for k in groups if k[0] == "full"]
    assert len(full) == 2 and all(len(groups[k]) == 1 for k in full)
    ranked = sorted(small,key=lambda k: (-score(k),statistics.mean(r["links"] for r in groups[k]),k))
    selected = list(dict.fromkeys([("small","raw",14),ranked[0],*full]))
    cases = [{"source":r["source"]} for k in selected for r in groups[k]]

decision = dict(phase=phase,records=records,group_means=[dict(data=k[0],mode=k[1],res=k[2],f1=score(k),
                accuracy=statistics.mean(r["accuracy"] for r in groups[k]),
                links=statistics.mean(r["links"] for r in groups[k]),nodes=statistics.mean(r["nodes"] for r in groups[k]))
                for k in sorted(groups,key=lambda k:(k[0],-score(k)))],selected=selected,cases=cases)
(directory/"selection.json").write_text(json.dumps(decision,indent=2)+"\n")
print("matrix="+json.dumps(cases,separators=(",",":")))
