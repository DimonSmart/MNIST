#!/usr/bin/env python3
"""Independent SIMD speed pilot: compare exact matched generation evidence."""
import argparse
import csv
import html
import json
import pathlib
import re
import statistics

from raw28_night import DATA_FINGERPRINT, SOURCES, check_config, sha
import zipfile


def unique(folder, name):
    paths = list(folder.rglob(name))
    assert len(paths) == 1, (folder, name, paths)
    return paths[0]


def metrics(folder, seed, mode):
    read = lambda name: json.loads(unique(folder, name).read_text(encoding="utf-8"))
    evidence, summary, fork = read("evidence.json"), read("summary.json"), read("fork.json")
    assert evidence["seed"] == seed and evidence["variant"] == "control"
    assert evidence["packedBatch"] == (mode == "packed")
    assert evidence["hour"] == 1 and 3590 <= evidence["elapsedSeconds"] <= 3690
    assert evidence["previousCheckpointSha256"] == SOURCES[seed]["sha256"]
    assert fork["forkCheckpointSha256"] == SOURCES[seed]["sha256"]
    assert summary["config"] == fork["originalConfig"] == fork["newConfig"]
    assert summary["trainFingerprint"] == DATA_FINGERPRINT and summary["evolvedGraph"]["test"] is None
    check_config(summary["config"], seed, "control")
    with zipfile.ZipFile(unique(folder, "result.zip")) as archive:
        assert sha(archive.read("checkpoint.json")) == evidence["checkpointSha256"]
    with unique(folder, "progress.csv").open(encoding="utf-8", newline="") as f:
        progress = {int(row["generation"]): row for row in csv.DictReader(f)
                    if int(row["generation"]) > SOURCES[seed]["generation"]}
    timing = unique(folder, "resources.txt").read_text(encoding="utf-8")
    def field(label):
        m = re.search(rf"{re.escape(label)}:\s*(.+)", timing)
        return m.group(1).strip() if m else ""
    cpu = unique(folder, "cpu.txt").read_text(encoding="utf-8")
    model = re.search(r"^Model name:\s*(.+)$", cpu, flags=re.M)
    return {"seed": seed, "mode": mode,
            "generationStart": evidence["previousGeneration"], "generationEnd": evidence["generation"],
            "generations": evidence["generation"] - evidence["previousGeneration"],
            "seconds": evidence["elapsedSeconds"],
            "generationsPerHour": (evidence["generation"] - evidence["previousGeneration"]) * 3600 / evidence["elapsedSeconds"],
            "validation": evidence["validation"], "loss": evidence["loss"],
            "workers": summary["workers"], "logicalProcessors": summary["logicalProcessors"],
            "cpuModel": model.group(1).strip() if model else "unknown",
            "peakRssKiB": field("Maximum resident set size (kbytes)"),
            "userCpuSeconds": field("User time (seconds)"), "systemCpuSeconds": field("System time (seconds)"),
            "cpuUtilization": field("Percent of CPU this job got")}, progress


def plot(rows, path):
    w, h = 780, 480
    hi = max(r["generationsPerHour"] for r in rows) * 1.12
    a = ['<svg xmlns="http://www.w3.org/2000/svg" width="780" height="480">',
         '<rect width="780" height="480" fill="white"/>',
         '<text x="390" y="30" text-anchor="middle" font-family="sans-serif" font-size="22">Exact raw28 SIMD pilot: throughput</text>']
    for i in range(6):
        val = hi*i/5; y = 390-320*val/hi
        a.append(f'<line x1="90" x2="740" y1="{y}" y2="{y}" stroke="#ddd"/><text x="80" y="{y+4}" text-anchor="end" font-family="sans-serif" font-size="12">{val:.0f}</text>')
    x = 135
    for r in rows:
        height = 320*r["generationsPerHour"]/hi; color = "#64748b" if r["mode"]=="scalar" else "#2563eb"
        a.append(f'<rect x="{x}" y="{390-height}" width="90" height="{height}" fill="{color}"/>'
                 f'<text x="{x+45}" y="{380-height}" text-anchor="middle" font-family="sans-serif" font-size="13">{r["generationsPerHour"]:.0f}</text>'
                 f'<text x="{x+45}" y="411" text-anchor="middle" font-family="sans-serif" font-size="13">{r["mode"]}</text>'
                 f'<text x="{x+45}" y="429" text-anchor="middle" font-family="sans-serif" font-size="12">seed {r["seed"]}</text>')
        x += 145
    a += ['<text transform="translate(22,230) rotate(-90)" text-anchor="middle" font-family="sans-serif">Generations per hour</text>', '</svg>']
    path.write_text("\n".join(a), encoding="utf-8")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=pathlib.Path, required=True)
    p.add_argument("--output", type=pathlib.Path, required=True)
    a=p.parse_args();a.output.mkdir(parents=True, exist_ok=True)
    rows=[]; trajectories={}
    for seed in SOURCES:
        for mode in ("scalar","packed"):
            folder=a.source/f"raw28-simd-{mode}-s{seed}"
            if folder.exists():
                meta, progress=metrics(folder,seed,mode)
                rows.append(meta);trajectories[(seed,mode)]=progress
    assert rows, "No completed pilot artifacts"
    with (a.output/"paired-speed.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    compare=[]
    # Timing is the only allowed difference at equal generation. Every other
    # reported metric/structure field is compared exactly, not to a tolerance.
    skip={"seconds","evolution_elapsed_seconds","run_wall_elapsed_seconds"}
    for seed in SOURCES:
        s=next((r for r in rows if r["seed"]==seed and r["mode"]=="scalar"),None)
        v=next((r for r in rows if r["seed"]==seed and r["mode"]=="packed"),None)
        if not s or not v:
            compare.append({"seed":seed,"status":"incomplete pair"});continue
        scalar, packed = trajectories[(seed,"scalar")],trajectories[(seed,"packed")]
        common=sorted(scalar.keys() & packed.keys())
        mismatch=[]
        for g in common:
            x={k:w for k,w in scalar[g].items() if k not in skip}
            y={k:w for k,w in packed[g].items() if k not in skip}
            if x!=y:mismatch.append(g)
        compare.append({"seed":seed,"status":"exact" if common and not mismatch else "unverified or different",
                        "overlapGenerations":common,"mismatchGenerations":mismatch,
                        "speedup":v["generationsPerHour"]/s["generationsPerHour"],
                        "sameCpuModel":v["cpuModel"]==s["cpuModel"],
                        "scalarValidation":s["validation"],"packedValidation":v["validation"]})
    (a.output/"paired-comparisons.json").write_text(json.dumps(compare,indent=2)+"\n")
    plot(rows,a.output/"throughput.svg")
    print("SIMD_PAIRED " + json.dumps(compare),flush=True)
    assert all(r["status"]=="exact" for r in compare), "Not all matched trajectories confirmed exact"


if __name__=="__main__":main()
