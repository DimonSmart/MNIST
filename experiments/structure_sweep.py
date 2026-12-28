#!/usr/bin/env python3
"""Paired, validation-only MNIST structure sweep; run after a Release build."""
import argparse
import csv
import json
import pathlib
import subprocess
import time

CASES = {
    # (initial fan-in per output, max hidden neurons, max allocated links)
    "linear-tight": (8, 0, 80),
    "linear-wide": (8, 0, 640),
    "small-hidden": (8, 16, 640),
    "tight-links": (8, 128, 160),
    "reference": (8, 128, 2048),
    "wide-start": (32, 128, 2048),
    "wide-linear": (32, 0, 2048),
}
# One-factor screening around the reference graph; each retains the same data/seed.
PARAMETERS = {
    "fine-step": {"weight-step": 0.08, "large-weight-step": 0.28},
    "few-edits": {"weight-edit-divisor": 48},
    "slow-structure": {"structure-rate": 0.20},
    "no-structure": {"structure-rate": 0.0},
    "free-links": {"link-penalty": 0.0},
    "big-batch": {"batch-size": 2000},
    "small-batch": {"batch-size": 250},
    "big-pop": {"population-scale": 2},
    "small-pop": {"population-scale": 0.5},
    "linear-fine": {"weight-step": 0.08, "large-weight-step": 0.28},
    # Optional joint follow-up; explicitly chosen only after one-factor screening.
    "fine-few": {"weight-step": 0.08, "large-weight-step": 0.28, "weight-edit-divisor": 48},
    "fine-few-batch": {"weight-step": 0.08, "large-weight-step": 0.28, "weight-edit-divisor": 48, "batch-size": 2000},
    "fine-few-free": {"weight-step": 0.08, "large-weight-step": 0.28, "weight-edit-divisor": 48, "link-penalty": 0},
}
for name in PARAMETERS:
    CASES[name] = CASES["linear-wide"] if name == "linear-fine" else CASES["reference"]
DEFAULT_MUTATION = dict(weightStep=0.22, largeWeightStep=0.8, weightEditDivisor=12, structureRate=0.65)
ROOT = pathlib.Path(__file__).resolve().parents[1]
FIELDS = ("case", "seed", "generations", "initial_fanin", "max_hidden", "max_links",
          "population", "batch_size", "link_penalty", "weight_step", "large_weight_step", "weight_edit_divisor", "structure_rate",
          "validation_accuracy", "validation_precision", "validation_recall", "validation_f1",
          "baseline_accuracy", "active_neurons", "active_links", "allocated_neurons", "allocated_links",
          "population_hidden_min", "population_hidden_max", "population_links_min", "population_links_max",
          "observed_hidden_max", "observed_links_max", "distinct_final_topologies",
          "mutated_children", "hidden_grew", "hidden_shrank", "links_grew", "links_shrank",
          "evolution_seconds", "invocation_wall_seconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dotnet", default="dotnet")
    parser.add_argument("--output", default=str(ROOT / "runs" / "sweep"))
    parser.add_argument("--generations", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--population", type=int, default=96)
    parser.add_argument("--seeds", default="98765,45678")
    parser.add_argument("--case", action="append", choices=CASES)
    args = parser.parse_args()
    output = pathlib.Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cli = ROOT / "src/Mnist.Cli/bin/Release/net10.0/Mnist.Cli.dll"
    if not cli.exists():
        parser.error("Build Mnist.slnx in Release first.")
    # Keep data, resolution, population budget and seed identical for each paired case.
    command = [args.dotnet, str(cli)]
    results = []
    summary = output / f"sweep-{args.generations}.csv"
    for seed in map(int, args.seeds.split(",")):
        for name in args.case or list(CASES)[:6]:
            fanin, max_hidden, max_links = CASES[name]
            run = output / f"{name}-{seed}"
            run.mkdir(exist_ok=True)
            checkpoint = run / "checkpoint.json"
            overrides = PARAMETERS.get(name, {})
            population = int(args.population * overrides.get("population-scale", 1))
            batch_size = overrides.get("batch-size", 750)
            penalty = overrides.get("link-penalty", 0.0001)
            mutation = dict(weightStep=overrides.get("weight-step", .22),
                            largeWeightStep=overrides.get("large-weight-step", .8),
                            weightEditDivisor=overrides.get("weight-edit-divisor", 12),
                            structureRate=overrides.get("structure-rate", .65))
            expected = dict(seed=seed, resolution=14, trainCount=6000, validationCount=1000,
                            population=population, batchSize=batch_size, linkPenalty=penalty,
                            baselineHidden=32, baselineEpochs=8,
                            limits=dict(initialFanIn=fanin, maxHidden=max_hidden, maxLinks=max_links), mutation=mutation)
            old = json.loads(checkpoint.read_text()) if checkpoint.exists() else None
            if old:
                saved_config = dict(old["config"])
                saved_config["mutation"] = saved_config.get("mutation") or DEFAULT_MUTATION
            if old and saved_config != expected:
                raise ValueError(f"{run}: saved config differs from this sweep")
            if old and old["nextGeneration"] > args.generations:
                raise ValueError(f"{run}: target below checkpoint generation")
            cmd = command + ["resume" if old else "train", "--output", str(run),
                             "--generations", str(args.generations), "--workers", str(args.workers),
                             "--validation-only", "--checkpoint-every", "250", "--checkpoint-seconds", "60"]
            if not old:
                cmd += ["--seed", str(seed), "--population", str(population), "--resolution", "14",
                        "--train-count", "6000", "--validation-count", "1000", "--batch-size", str(batch_size),
                        "--link-penalty", str(penalty), "--weight-step", str(mutation["weightStep"]),
                        "--large-weight-step", str(mutation["largeWeightStep"]), "--weight-edit-divisor", str(mutation["weightEditDivisor"]),
                        "--structure-rate", str(mutation["structureRate"]),
                        "--baseline-hidden", "32", "--baseline-epochs", "8",
                        "--initial-fan-in", str(fanin), "--max-hidden", str(max_hidden), "--max-links", str(max_links)]
            print(f"START {name} seed={seed} through gen={args.generations}", flush=True)
            t = time.monotonic()
            if not old or old["nextGeneration"] < args.generations:
                with (run / "console.log").open("a", encoding="utf-8") as log:
                    subprocess.run(cmd, check=True, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            elapsed = time.monotonic() - t
            saved = json.loads(checkpoint.read_text())
            assert saved["nextGeneration"] == args.generations
            champion = saved["champion"]
            metrics = champion["validation"]
            baseline = saved["baseline"]["validation"]
            pop = saved["population"]
            hidden = [len(g["nodes"]) - 10 for g in pop]
            links = [sum(len(n["inputs"]) for n in g["nodes"]) for g in pop]
            topo = {tuple((n["id"], n["activation"], tuple(sorted(l["source"] for l in n["inputs"])))
                          for n in g["nodes"]) for g in pop}
            stats = [g["structure"] for g in saved["progress"] if g.get("structure") is not None]
            assert len(stats) == args.generations, "Missing telemetry"
            # Every candidate is validated by core. Independently check observed caps.
            max_observed_hidden = max(s["hidden"]["max"] for s in stats)
            max_observed_links = max(s["allocatedLinks"]["max"] for s in stats)
            assert max(max(hidden), max_observed_hidden) <= max_hidden
            assert max(max(links), max_observed_links) <= max_links
            assert all(s["activeLinks"]["max"] <= s["allocatedLinks"]["max"] and
                       s["activeNeurons"]["max"] <= s["hidden"]["max"] + 10 for s in stats)
            counts = {k: sum(s["mutations"][k] for s in stats)
                      for k in ("mutatedChildren", "hiddenGrew", "hiddenShrank", "linksGrew", "linksShrank")}
            row = dict(zip(FIELDS, (name, seed, args.generations, fanin, max_hidden, max_links,
               population, batch_size, penalty, mutation["weightStep"], mutation["largeWeightStep"], mutation["weightEditDivisor"], mutation["structureRate"],
               metrics["accuracy"], metrics["macroPrecision"], metrics["macroRecall"], metrics["macroF1"],
               baseline["accuracy"], champion["activeNeurons"], champion["activeLinks"],
               len(champion["genome"]["nodes"]),
               sum(len(n["inputs"]) for n in champion["genome"]["nodes"]), min(hidden), max(hidden),
               min(links), max(links), max_observed_hidden, max_observed_links, len(topo),
               counts["mutatedChildren"], counts["hiddenGrew"], counts["hiddenShrank"],
               counts["linksGrew"], counts["linksShrank"], saved["evolutionSeconds"], elapsed), strict=True))
            results.append(row)
            # Update summary atomically after each finished run.
            temp = summary.with_suffix(".tmp")
            with temp.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n"); w.writeheader(); w.writerows(results)
            temp.replace(summary)
            print(f"DONE {name} seed={seed} acc={metrics['accuracy']:.2%} F1={metrics['macroF1']:.2%} "
                  f"nodes={champion['activeNeurons']} links={champion['activeLinks']} "
                  f"population hidden={min(hidden)}..{max(hidden)}, links={min(links)}..{max(links)}, "
                  f"mutated hidden +{counts['hiddenGrew']}/-{counts['hiddenShrank']} links +{counts['linksGrew']}/-{counts['linksShrank']} "
                  f"evolution={saved['evolutionSeconds']:.1f}s wall={elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
