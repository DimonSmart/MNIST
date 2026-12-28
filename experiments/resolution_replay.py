#!/usr/bin/env python3
"""Replay prior MNIST experiments at original 28x28 resolution."""
import argparse
import json
import math
import pathlib
import subprocess
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "experiments/resolution-28-manifest.json"
CLI = ROOT / "src/Mnist.Cli/bin/Release/net10.0/Mnist.Cli.dll"

def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))

def command(spec, folder, workers, resumed=False):
    c = spec["config"]; l = c["limits"]; m = c["mutation"]
    args = ["dotnet", str(CLI), "resume" if resumed else "train",
            "--output", str(folder), "--workers", str(workers),
            "--report-every", "1000" if spec["phase"] in ("continue", "hour") else "100",
            "--checkpoint-every", "5000" if spec["phase"] in ("continue", "hour") else "1000",
            "--checkpoint-seconds", "120", "--validation-only"]
    if spec.get("generations") is not None:
        args += ["--generations", str(spec["generations"])]
    if spec.get("hours") is not None:
        args += ["--hours", str(spec["hours"])]
    if not resumed:
        activation = spec.get("activation", m.get("hiddenActivation", "extended" if m.get("extendedActivations") else "mixed")).lower()
        aggregation = spec.get("aggregation", "mixed" if m.get("evolveAggregation") else m.get("hiddenAggregation", "sum")).lower()
        options = {
            "resolution": 28, "seed": c["seed"], "train-count": c["trainCount"],
            "validation-count": c["validationCount"], "population": c["population"],
            "batch-size": c["batchSize"], "link-penalty": c["linkPenalty"],
            "baseline-hidden": c["baselineHidden"], "baseline-epochs": c["baselineEpochs"],
            "initial-fan-in": l["initialFanIn"], "max-hidden": l["maxHidden"],
            "max-links": l["maxLinks"], "weight-step": m["weightStep"],
            "large-weight-step": m["largeWeightStep"], "weight-edit-divisor": m["weightEditDivisor"],
            "structure-rate": m["structureRate"], "activation": activation, "aggregation": aggregation,
        }
        if l.get("maxFanIn") is not None:
            options["max-fan-in"] = l["maxFanIn"]
        for key, value in options.items():
            args += ["--" + key, str(value)]
    return args

def validate_config(actual, spec):
    expected = spec["config"]
    for key in ("seed", "resolution", "trainCount", "validationCount", "population", "batchSize", "linkPenalty", "baselineHidden", "baselineEpochs"):
        value = expected[key]
        if isinstance(value, float):
            assert math.isclose(actual[key], value, rel_tol=1e-6, abs_tol=1e-9), key
        else:
            assert actual[key] == value, key
    for key in ("initialFanIn", "maxHidden", "maxLinks", "maxFanIn"):
        assert actual["limits"].get(key) == expected["limits"].get(key), key
    em = expected["mutation"]; am = actual.get("mutation") or {}
    for key in ("weightStep", "largeWeightStep", "weightEditDivisor", "structureRate"):
        assert math.isclose(am[key], em[key], rel_tol=1e-6, abs_tol=1e-9), key
    activation = spec.get("activation", em.get("hiddenActivation", "extended" if em.get("extendedActivations") else "mixed")).lower()
    aggregation = spec.get("aggregation", "mixed" if em.get("evolveAggregation") else em.get("hiddenAggregation", "sum")).lower()
    actual_act = (am.get("hiddenActivation") or ("extended" if am.get("extendedActivations") else "mixed")).lower()
    actual_agg = ("mixed" if am.get("evolveAggregation") else am.get("hiddenAggregation", "sum")).lower()
    assert activation == actual_act and aggregation == actual_agg, (activation, aggregation, actual_act, actual_agg)

def restore(source, folder, spec):
    assert spec.get("source"), "--source-zip only for designated continuations"
    with zipfile.ZipFile(source) as archive:
        summary = json.loads(archive.read("summary.json"))
        assert summary["completedGenerations"] == 10000 and summary["status"] == "complete-validation-only", summary["status"]
        validate_config(summary["config"], spec)
        for name in ("checkpoint.json", "best.json", "baseline.json", "progress.csv", "summary.json"):
            (folder / name).write_bytes(archive.read(name))

def metrics(model):
    if model is None:
        return None
    def condensed(value):
        return {k:value.get(k) for k in ("accuracy", "macroPrecision", "macroRecall", "macroF1", "loss", "samples")} if value else None
    return {"validation": condensed(model.get("validation")),
            "test": condensed(model.get("test")),
            "activeNeurons":model.get("activeNeurons"), "activeLinks":model.get("activeLinks"),
            "trainingSeconds":model.get("trainingSeconds"), "inferenceMsPerImage":model.get("inferenceMsPerImage")}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--source-zip", type=pathlib.Path)
    args = parser.parse_args()
    matches = [c for c in read_json(MANIFEST) if c["id"] == args.case]
    if len(matches) != 1:
        parser.error("Unknown case")
    spec = matches[0]
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if args.source_zip is not None:
        if any(folder.iterdir()):
            parser.error("Restore into an empty output directory")
        restore(args.source_zip, folder, spec)
    resumed = (folder/"checkpoint.json").exists()
    if spec.get("source") and not resumed:
        parser.error("Continuation requires its paired 28x28 checkpoint")
    if resumed:
        validate_config(read_json(folder/"checkpoint.json")["config"], spec)
    try:
        subprocess.run(command(spec, folder, args.workers, resumed), check=True, cwd=ROOT)
        summary = read_json(folder/"summary.json")
        validate_config(summary["config"], spec)
        if spec.get("evaluate_test"):
            # Evaluate official test only after the prespecified generation/time budget.
            subprocess.run(["dotnet", str(CLI), "resume", "--output", str(folder), "--workers", str(args.workers),
                            "--generations", str(summary["completedGenerations"]), "--download-test"], check=True, cwd=ROOT)
        summary = read_json(folder/"summary.json")
        validate_config(summary["config"], spec)
        if spec.get("generations") and not spec.get("hours"):
            assert summary["completedGenerations"] == spec["generations"]
        if spec.get("evaluate_test"):
            assert summary["evolvedGraph"]["test"]["samples"] == 10000
        assert summary["status"] in ("complete", "complete-validation-only", "paused-time-limit")
    finally:
        if (folder/"summary.json").exists():
            summary = read_json(folder/"summary.json")
            print("FINAL_RESOLUTION_SUMMARY " + json.dumps({
                "id":spec["id"], "phase":spec["phase"], "family":spec["family"], "reference_case":spec["reference_case"],
                "config":summary["config"], "status":summary["status"], "generations":summary["completedGenerations"],
                "wall":summary.get("runWallSeconds"), "evolvedGraph":metrics(summary.get("evolvedGraph")),
                "denseBaseline":metrics(summary.get("denseBaseline")), "trainFingerprint":summary.get("trainFingerprint"),
                "testFingerprint":summary.get("testFingerprint")}), flush=True)

if __name__ == "__main__":
    main()
