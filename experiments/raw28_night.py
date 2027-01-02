#!/usr/bin/env python3
"""Matched January 1 raw-pixel research; restore and verify exact hourly state."""
import argparse
import copy
import csv
import hashlib
import html
import json
import os
import pathlib
import re
import subprocess
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
CLI = ROOT / "src/Mnist.Cli/bin/Release/net10.0/Mnist.Cli.dll"
DATA_FINGERPRINT = "205fff3558bcb18026e1fd98e3ee17a94675ae873e7c6523dcc1c256a0e42ea8:023fd3d4a12cce252fdf1b809238f8db96cef6fcb576f138783be003bd386b7d"
SOURCES = {
    45678: {"run": 52875116247, "id": 18301379272,
            "name": "raw28-long-batch-extend-batch6000-s45678-h13",
            "sha256": "502842dff19916e49fef3c75d93bf5deeca361abe326bda306badbde8c6990e9",
            "generation": 151031, "accuracy": 0.9388, "radius": 0},
    98765: {"run": 52894696130, "id": 18306068524,
            "name": "raw28-locality-batch-extend-batch6000-s98765-h14",
            "sha256": "8fb41eac9811e46fa194ccd0fe585b7c8ac063400fccd937345dd916fa70bc3d",
            "generation": 165366, "accuracy": 0.9384, "radius": 1},
}
VARIANTS = {
    "control": {},
    "hard25": {"hardExampleFraction": 0.25},
    "adaptive": {"adaptiveMutation": True},
    "accuracy-first": {"accuracyFirstChampion": True},
}
ARTIFACT_PREFIX = "raw28-jan1"
HOURS = 10
FILES = ("checkpoint.json", "best.json", "baseline.json", "progress.csv", "summary.json")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def extract(source, folder):
    folder.mkdir(parents=True, exist_ok=True)
    assert not any(folder.iterdir()), f"Refusing nonempty restoration directory {folder}"
    with zipfile.ZipFile(source) as archive:
        for name in FILES:
            (folder / name).write_bytes(archive.read(name))
    # Keep exact input archive for the hour-zero snapshot.
    (folder / "result.zip").write_bytes(source.read_bytes())


def result_zip(root):
    if root.is_file():
        return root
    matches = list(root.rglob("result.zip"))
    assert len(matches) == 1, (str(root), matches)
    return matches[0]


def check_config(config, seed, variant):
    expected = SOURCES[seed]
    assert config["seed"] == seed and config["resolution"] == 28 and config.get("features", "Raw") == "Raw"
    assert config["trainCount"] == 50000 and config["validationCount"] == 10000
    assert config["population"] == 96 and config["batchSize"] == VARIANTS[variant].get("batchSize", 6000) and config["eliteFraction"] == 0.2
    assert config["linkPenalty"] == VARIANTS[variant].get("linkPenalty", 1e-5) and config.get("accuracyWeight", 0) == 0
    assert config.get("trainingShiftPixels", 0) == 0
    assert config["limits"] == {"initialFanIn": 32, "maxHidden": 512, "maxLinks": 8192, "maxFanIn": 128}
    mutation = config["mutation"]
    assert mutation["weightStep"] == 0.08 and mutation["largeWeightStep"] == 0.28
    assert mutation["weightEditDivisor"] == 128 and mutation["structureRate"] == 0.65
    assert mutation["hiddenActivation"] == "Sigmoid" and mutation.get("hiddenAggregation", "Sum") == "Sum"
    assert mutation.get("localRadius", 0) == expected["radius"]
    for option, default in (("hardExampleFraction", 0), ("adaptiveMutation", False), ("accuracyFirstChampion", False)):
        assert config.get(option, default) == VARIANTS[variant].get(option, default), (option, config)


def validate_state(folder, seed, variant, *, allow_test=False):
    state, summary = read(folder / "checkpoint.json"), read(folder / "summary.json")
    check_config(state["config"], seed, variant)
    assert state["schemaVersion"] == 1 and len(state["population"]) == 96
    assert state["baseline"], "Existing baseline must be restored; never retrain it"
    assert state["trainFingerprint"] == DATA_FINGERPRINT
    assert all(g["inputCount"] == 784 for g in state["population"])
    assert state["champion"]["genome"]["inputCount"] == 784
    assert summary["trainFingerprint"] == state["trainFingerprint"]
    assert summary["completedGenerations"] == state["nextGeneration"]
    assert summary["config"] == state["config"]
    assert summary["evolvedGraph"]["validation"] == state["champion"]["validation"]
    assert summary["evolvedGraph"]["validation"]["samples"] == 10000
    if not allow_test:
        assert summary["evolvedGraph"]["test"] is None
    return state, summary


def fork(args):
    source = SOURCES[args.seed]
    extract(result_zip(args.source), args.output)
    checkpoint = args.output / "checkpoint.json"
    raw = checkpoint.read_bytes()
    assert sha(raw) == source["sha256"], "Source checkpoint SHA256 differs"
    state, summary = validate_state(args.output, args.seed, "control")
    assert state["nextGeneration"] == source["generation"]
    assert state["champion"]["validation"]["accuracy"] == source["accuracy"]
    assert summary["status"] == "paused-time-limit"
    original = copy.deepcopy(state)
    state["config"].update(VARIANTS[args.variant])
    check_config(state["config"], args.seed, args.variant)
    different = {k: v for k, v in state["config"].items() if original["config"].get(k) != v}
    if different:
        # Exactly one persisted research parameter may change per fork.
        assert len(different) == 1 and all(VARIANTS[args.variant].get(k) == v for k, v in different.items())
        old_config = state["config"]
        state["config"] = original["config"]
        assert state == original
        state["config"] = old_config
        checkpoint.write_text(json.dumps(state, separators=(",", ":")), encoding="utf-8")
    else:
        assert raw == checkpoint.read_bytes()
    meta = {"source": source, "seed": args.seed, "variant": args.variant,
            "sourceGeneration": original["nextGeneration"], "sourceWallSeconds": original["runWallSeconds"],
            "sourceCheckpointSha256": sha(raw), "forkCheckpointSha256": sha(checkpoint.read_bytes()),
            "originalConfig": original["config"], "newConfig": state["config"]}
    write(args.output / "fork.json", meta)
    # Hour-zero only belongs to control (its checkpoint/summary stay exact).
    print("NIGHT_FORK " + json.dumps(meta), flush=True)


def archive_check(folder, state):
    with zipfile.ZipFile(folder / "result.zip") as z:
        assert z.read("checkpoint.json") == (folder / "checkpoint.json").read_bytes()
        assert json.loads(z.read("best.json")) == state["champion"]
        assert json.loads(z.read("summary.json")) == read(folder / "summary.json")


def restore(args):
    extract(result_zip(args.source), args.output)
    evidence_files = list(args.source.rglob("evidence.json"))
    fork_files = list(args.source.rglob("fork.json"))
    assert len(evidence_files) == len(fork_files) == 1
    evidence, meta = read(evidence_files[0]), read(fork_files[0])
    assert (evidence["seed"], evidence["variant"], evidence["hour"]) == (args.seed, args.variant, args.hour)
    assert evidence["checkpointSha256"] == sha((args.output / "checkpoint.json").read_bytes())
    assert meta["seed"] == args.seed and meta["variant"] == args.variant
    (args.output / "fork.json").write_bytes(fork_files[0].read_bytes())
    state, _ = validate_state(args.output, args.seed, args.variant)
    assert evidence["generation"] == state["nextGeneration"]
    archive_check(args.output, state)
    print("NIGHT_EXACT_RESUME " + json.dumps(evidence), flush=True)


def hour(args):
    folder = args.output
    before_raw = (folder / "checkpoint.json").read_bytes()
    before = json.loads(before_raw)
    meta = read(folder / "fork.json")
    assert meta["seed"] == args.seed and meta["variant"] == args.variant
    check_config(before["config"], args.seed, args.variant)
    if args.hour == 1:
        assert sha(before_raw) == meta["forkCheckpointSha256"]
    start = before["nextGeneration"]
    # An optional small generation count is only for the local exact-state smoke.
    budget = ["--generations", str(start + args.smoke_generations)] if args.smoke_generations else ["--hours", "1"]
    subprocess.run(["dotnet", str(CLI), "resume", "--output", str(folder), *budget,
                    "--workers", str(args.workers), "--report-every", "1000",
                    "--checkpoint-every", "10000", "--checkpoint-seconds", "120",
                    "--visualize-best", "--validation-only", *(["--packed-batch"] if args.packed_batch else [])], check=True, cwd=ROOT)
    state, summary = validate_state(folder, args.seed, args.variant)
    assert state["config"] == before["config"] and state["baseline"] == before["baseline"]
    assert state["nextGeneration"] > start
    elapsed = state["runWallSeconds"] - before["runWallSeconds"]
    if not args.smoke_generations:
        assert 3590 <= elapsed <= 3690, elapsed
        assert summary["status"] == "paused-time-limit"
    else:
        assert state["nextGeneration"] == start + args.smoke_generations
        assert summary["status"] == "complete-validation-only"
    archive_check(folder, state)
    if state["config"].get("accuracyFirstChampion", False):
        assert state["champion"]["validation"]["correct"] >= before["champion"]["validation"]["correct"]
    evidence = {"seed": args.seed, "variant": args.variant, "hour": args.hour,
                "previousCheckpointSha256": sha(before_raw),
                "checkpointSha256": sha((folder / "checkpoint.json").read_bytes()),
                "generation": state["nextGeneration"], "previousGeneration": start,
                "elapsedSeconds": elapsed, "validation": state["champion"]["validation"]["accuracy"],
                "loss": state["champion"]["validation"]["loss"],
                "nodes": state["champion"]["activeNeurons"], "links": state["champion"]["activeLinks"],
                "packedBatch": args.packed_batch}
    write(folder / "evidence.json", evidence)
    print("NIGHT_HOUR " + json.dumps(evidence), flush=True)


def svg_plot(rows, output, key, title, ylabel, multiplier=1):
    """Small dependency-free English-labelled line chart, with missing points visible."""
    width, height = 1050, 600
    x0, y0, x1, y1 = 90, 65, 780, 530
    values = [float(r[key]) * multiplier for r in rows]
    lo, hi = min(values), max(values)
    span = max(hi - lo, 0.001 if key == "validation" else 1)
    lo -= span * 0.08; hi += span * 0.08
    def xy(h, v):
        return x0 + h / HOURS * (x1 - x0), y1 - (v - lo) / (hi - lo) * (y1 - y0)
    elements = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                f'<rect width="{width}" height="{height}" fill="white"/>',
                f'<text x="{width / 2}" y="30" text-anchor="middle" font-size="21" font-family="sans-serif">{html.escape(title)}</text>']
    for i in range(6):
        val = lo + (hi - lo) * i / 5
        _, y = xy(0, val)
        elements.append(f'<line x1="{x0}" y1="{y}" x2="{x1}" y2="{y}" stroke="#ddd"/>'
                        f'<text x="{x0-9}" y="{y+4}" text-anchor="end" font-size="12" font-family="sans-serif">{val:.2f}</text>')
    for h in range(HOURS + 1):
        x, _ = xy(h, lo)
        elements.append(f'<text x="{x}" y="{y1+25}" text-anchor="middle" font-family="sans-serif" font-size="12">{h}</text>')
    elements += [f'<line x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}" stroke="#555"/>',
                 f'<text x="{(x0+x1)/2}" y="{y1+49}" text-anchor="middle" font-family="sans-serif">Additional training hours</text>',
                 f'<text transform="translate(24,{(y0+y1)/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif">{html.escape(ylabel)}</text>']
    colors = dict(zip(VARIANTS, ("#555555", "#2563eb", "#049669", "#b45309")))
    legend = 0
    for seed in SOURCES:
        for variant in VARIANTS:
            series = sorted([r for r in rows if r["seed"] == seed and r["variant"] == variant], key=lambda r: r["hour"])
            if not series:
                continue
            c = colors[variant]
            dash = ' stroke-dasharray="6 4"' if seed == 98765 else ''
            points = [xy(r["hour"], float(r[key])*multiplier) for r in series]
            # Segment only contiguous observed hours, not interpolated gaps.
            for i in range(1, len(series)):
                if series[i]["hour"] == series[i-1]["hour"] + 1:
                    (a,b),(x,y)=points[i-1],points[i]
                    elements.append(f'<line x1="{a}" y1="{b}" x2="{x}" y2="{y}" stroke="{c}" stroke-width="2"{dash}/>')
            for x,y in points:
                elements.append(f'<circle cx="{x}" cy="{y}" r="3" fill="{c}"/>')
            y = 85 + legend * 32
            elements.append(f'<line x1="810" y1="{y}" x2="838" y2="{y}" stroke="{c}" stroke-width="2"{dash}/>'
                            f'<text x="846" y="{y+4}" font-size="13" font-family="sans-serif">{variant} / {seed}</text>')
            legend += 1
    elements.append("</svg>")
    output.write_text("\n".join(elements), encoding="utf-8")


def select(args):
    rows = []
    archive_by_name = {}
    for folder in sorted(args.source.iterdir()):
        variants = "|".join(re.escape(v) for v in VARIANTS)
        seeds = "|".join(str(s) for s in SOURCES)
        m = re.fullmatch(rf"{re.escape(ARTIFACT_PREFIX)}-({variants})-s({seeds})-h(\d\d)", folder.name)
        if not m:
            continue
        variant, seed, hour_ = m.group(1), int(m.group(2)), int(m.group(3))
        assert 0 <= hour_ <= HOURS
        archive = result_zip(folder)
        with zipfile.ZipFile(archive) as z:
            summary = json.loads(z.read("summary.json"))
            assert summary["trainFingerprint"] == DATA_FINGERPRINT
            assert summary["evolvedGraph"]["test"] is None
            check_config(summary["config"], seed, variant)
            checkpoint_sha = sha(z.read("checkpoint.json"))
        if hour_ == 0:
            assert variant == "control" and checkpoint_sha == SOURCES[seed]["sha256"]
        else:
            evidence_file = next(folder.rglob("evidence.json"))
            evidence = read(evidence_file)
            assert (evidence["variant"], evidence["seed"], evidence["hour"]) == (variant, seed, hour_)
            assert evidence["checkpointSha256"] == checkpoint_sha
            assert evidence["generation"] == summary["completedGenerations"]
        metric = summary["evolvedGraph"]
        row = {"artifact": folder.name, "seed": seed, "variant": variant, "hour": hour_,
               "generation": summary["completedGenerations"], "wallSeconds": summary["runWallSeconds"],
               "validation": metric["validation"]["accuracy"], "loss": metric["validation"]["loss"],
               "nodes": metric["activeNeurons"], "links": metric["activeLinks"], "checkpointSha256": checkpoint_sha}
        rows.append(row)
        archive_by_name[folder.name] = archive
    assert rows, "No trustworthy completed hourly snapshots"
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with (out / "hourly.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    # Preregistered, validation-only rank across actual uploaded endpoints.
    winner = min(rows, key=lambda r: (-r["validation"], r["loss"], r["links"], r["artifact"]))
    expected = {f"{ARTIFACT_PREFIX}-{v}-s{s}-h{h:02}" for s in SOURCES for v in VARIANTS for h in range(1, HOURS + 1)}
    observed = {r["artifact"] for r in rows}
    selection = {"winner": winner, "expectedHourly": len(expected), "observedHourly": len(observed & expected),
                 "missing": sorted(expected-observed), "method": "validation accuracy, then lower loss, then fewer links, then artifact name"}
    write(out / "selection.json", selection)
    extract(archive_by_name[winner["artifact"]], out / "winner")
    assert sha((out / "winner/checkpoint.json").read_bytes()) == winner["checkpointSha256"]
    for key, title, label, mult in [
        ("validation", "Raw MNIST validation accuracy", "Validation accuracy (%)", 100),
        ("generation", "Raw MNIST search progress", "Cumulative generations", 1),
        ("links", "Raw MNIST active graph size", "Active synapses", 1),
    ]:
        # All forks share their own seed's h0 source; plot it for each arm.
        plotted = rows[:]
        for seed in SOURCES:
            zero = next((r for r in rows if r["seed"] == seed and r["hour"] == 0), None)
            if zero:
                plotted += [dict(zero, variant=v) for v in VARIANTS if v != "control"]
        svg_plot(plotted, out / f"{key}.svg", key, title, label, mult)
    print("NIGHT_SELECTION " + json.dumps(selection), flush=True)


def freeze(args):
    out = args.output
    winner = read(out / "selection.json")["winner"]
    folder = out / "winner"
    state, _ = validate_state(folder, winner["seed"], winner["variant"])
    assert sha((folder / "checkpoint.json").read_bytes()) == winner["checkpointSha256"]
    subprocess.run(["dotnet", str(CLI), "resume", "--output", str(folder), "--generations", str(state["nextGeneration"]),
                    "--workers", str(args.workers), "--visualize-best", "--download-test"], cwd=ROOT, check=True)
    final, summary = validate_state(folder, winner["seed"], winner["variant"], allow_test=True)
    assert final["nextGeneration"] == state["nextGeneration"] and final["population"] == state["population"]
    assert final["champion"] == state["champion"] and final["baseline"] == state["baseline"]
    assert summary["evolvedGraph"]["test"]["samples"] == 10000 and summary["testFingerprint"]
    archive_check(folder, final)
    selected = read(out / "selection.json")
    test = summary["evolvedGraph"]["test"]
    lines = ["# Frozen raw 28×28 winner", "",
             f"Selected by validation: {winner['artifact']}.",
             f"Validation accuracy: {winner['validation']:.2%}.",
             f"Official test accuracy: {test['accuracy']:.2%} ({test['correct']}/{test['samples']}).",
             f"Active graph: {winner['nodes']} nodes, {winner['links']} links.",
             f"Completed hourly checkpoints: {selected['observedHourly']}/{selected['expectedHourly']}.",
             "", "Official test was evaluated after selection, with no evolutionary generations run."]
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("NIGHT_FROZEN " + json.dumps({"selection": selected, "test": test}), flush=True)


def main():
    global SOURCES, VARIANTS, ARTIFACT_PREFIX, HOURS
    plan_parser = argparse.ArgumentParser(add_help=False)
    plan_parser.add_argument("--plan", type=pathlib.Path)
    options, _ = plan_parser.parse_known_args()
    if options.plan:
        plan = read(options.plan)
        SOURCES = {int(seed): source for seed, source in plan["sources"].items()}
        VARIANTS = plan["variants"]
        ARTIFACT_PREFIX = plan["artifactPrefix"]
        HOURS = plan.get("hours", 10)
        assert isinstance(HOURS, int) and 1 <= HOURS <= 24
        assert "control" in VARIANTS and 1 <= len(VARIANTS) <= 4
    parser = argparse.ArgumentParser(description=__doc__, parents=[plan_parser])
    parser.add_argument("command", choices=["fork", "restore", "hour", "select", "freeze"])
    parser.add_argument("--seed", type=int, choices=SOURCES)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--source", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--hour", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--smoke-generations", type=int)
    parser.add_argument("--packed-batch", action="store_true")
    args = parser.parse_args()
    globals()[args.command](args)


if __name__ == "__main__":
    main()
