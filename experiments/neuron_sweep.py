#!/usr/bin/env python3
"""Compare hidden-neuron formulas at identical MNIST population/data budgets."""
import argparse
import collections
import csv
import json
import pathlib
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = [(a, "sum") for a in ("mixed", "extended", "linear", "tanh", "relu", "leakyrelu", "softsign", "sigmoid")] + [
    ("mixed", a) for a in ("mean", "max", "min", "mixed")]
FIELDS = ("activation", "aggregation", "seed", "generations", "accuracy", "precision", "recall", "f1",
          "loss", "active_neurons", "active_links", "hidden_activations", "hidden_aggregations", "evolution_seconds", "wall_seconds")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dotnet", default="dotnet")
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--seeds", default="98765,45678")
    parser.add_argument("--generations", default=1000, type=int)
    parser.add_argument("--workers", default=4, type=int)
    parser.add_argument("--case", action="append", choices=[a + ":" + g for a, g in CASES])
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    cli = ROOT / "src/Mnist.Cli/bin/Release/net10.0/Mnist.Cli.dll"
    for seed in map(int, args.seeds.split(",")):
        for activation, aggregation in CASES:
            if args.case and activation + ":" + aggregation not in args.case:
                continue
            folder = args.output / f"{activation}-{aggregation}-{seed}"
            folder.mkdir(exist_ok=True)
            checkpoint = folder / "checkpoint.json"
            existing = json.loads(checkpoint.read_text()) if checkpoint.exists() else None
            if existing:
                cfg = existing["config"]
                mutation = cfg.get("mutation") or {}
                fixed = mutation.get("hiddenActivation")
                saved_activation = fixed.lower() if fixed else ("extended" if mutation.get("extendedActivations") else "mixed")
                saved_aggregation = "mixed" if mutation.get("evolveAggregation") else mutation.get("hiddenAggregation", "Sum").lower()
                expected = (seed, 14, 6000, 1000, 96, 750, 8, 128, 2048, 0.0001, 0.08, 0.28, 12, 0.65)
                limits = cfg["limits"]
                actual = (cfg["seed"], cfg["resolution"], cfg["trainCount"], cfg["validationCount"],
                          cfg["population"], cfg["batchSize"], limits["initialFanIn"], limits["maxHidden"],
                          limits["maxLinks"], cfg["linkPenalty"], mutation.get("weightStep"),
                          mutation.get("largeWeightStep"), mutation.get("weightEditDivisor"), mutation.get("structureRate"))
                if (saved_activation, saved_aggregation) != (activation, aggregation) or actual != expected:
                    raise ValueError(f"{folder}: checkpoint is not from this experiment")
                if existing["nextGeneration"] > args.generations:
                    raise ValueError(f"{folder}: target below checkpoint")
            args_cli = [args.dotnet, str(cli), "resume" if existing else "train",
                        "--output", str(folder), "--generations", str(args.generations),
                        "--workers", str(args.workers), "--validation-only",
                        "--report-every", "50", "--checkpoint-every", "1000", "--checkpoint-seconds", "60"]
            if not existing:
                args_cli += ["--seed", str(seed), "--resolution", "14", "--train-count", "6000",
                             "--validation-count", "1000", "--population", "96", "--batch-size", "750",
                             "--initial-fan-in", "8", "--max-hidden", "128", "--max-links", "2048",
                             "--link-penalty", "0.0001", "--weight-step", "0.08", "--large-weight-step", "0.28",
                             "--activation", activation, "--aggregation", aggregation]
            print(f"START {activation}:{aggregation} seed={seed}", flush=True)
            start = time.monotonic()
            if not existing or existing["nextGeneration"] < args.generations:
                with (folder / "console.log").open("a") as log:
                    subprocess.run(args_cli, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            elapsed = time.monotonic() - start
            state = json.loads(checkpoint.read_text())
            assert state["nextGeneration"] == args.generations
            champ = state["champion"]
            metrics = champ["validation"]
            # Count only active hidden genes; unused nodes are not computed.
            nodes = champ["genome"]["nodes"]
            by_id = {n["id"]: n for n in nodes}
            active = set()
            todo = [n["id"] for n in nodes[-10:]]
            while todo:
                ident = todo.pop()
                if ident in active or ident not in by_id:
                    continue
                active.add(ident)
                todo.extend(link["source"] for link in by_id[ident]["inputs"])
            hidden = [n for n in nodes[:-10] if n["id"] in active]
            acts = collections.Counter(n["activation"] for n in hidden)
            aggs = collections.Counter(n.get("aggregation", "Sum") for n in hidden)
            assert len(active) == champ["activeNeurons"]
            row = dict(zip(FIELDS, (activation, aggregation, seed, args.generations,
                metrics["accuracy"], metrics["macroPrecision"], metrics["macroRecall"], metrics["macroF1"],
                metrics["loss"], champ["activeNeurons"], champ["activeLinks"],
                json.dumps(acts, sort_keys=True), json.dumps(aggs, sort_keys=True), state["evolutionSeconds"], elapsed), strict=True))
            rows.append(row)
            target = args.output / "summary.csv"
            tmp = target.with_suffix(".tmp")
            with tmp.open("w", newline="") as f:
                out = csv.DictWriter(f, fieldnames=FIELDS); out.writeheader(); out.writerows(rows)
            tmp.replace(target)
            print(f"DONE {activation}:{aggregation} seed={seed} accuracy={row['accuracy']:.2%} F1={row['f1']:.2%} "
                  f"nodes={row['active_neurons']} links={row['active_links']} evolution={row['evolution_seconds']:.1f}s", flush=True)

if __name__ == "__main__":
    main()
