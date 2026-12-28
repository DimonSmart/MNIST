#!/usr/bin/env python3
"""Plot timed/sampled progress with actual elapsed time and graph complexity."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.csv_file.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("No completed generations in progress.")
    cumulative = 0.0
    elapsed = []
    actual_wall = all(row.get("run_wall_elapsed_seconds") for row in rows)
    for row in rows:
        cumulative += float(row["seconds"])
        elapsed.append(float(row["run_wall_elapsed_seconds"] if actual_wall else
                             row.get("evolution_elapsed_seconds") or cumulative) / 60)
    def values(key):
        return [float(row[key]) if row.get(key) else float("nan") for row in rows]
    fig, axs = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    fig.suptitle(f"MNIST sparse evolution · {int(rows[-1]['generation']):,} generations", fontsize=17, weight="bold")
    ax = axs[0, 0]
    for key, label in [("validation_accuracy", "Accuracy"), ("validation_macro_precision", "Precision"),
                       ("validation_macro_recall", "Recall"), ("validation_macro_f1", "F1")]:
        ax.plot(elapsed, [v * 100 for v in values(key)], label=label, linewidth=1.6)
    ax.plot(elapsed, [v * 100 for v in values("baseline_validation_accuracy")], "--", color="#6b7280", label="MLP accuracy")
    ax.axhline(99.5, color="#9ca3af", linewidth=1, linestyle=":", label="Kaggle reference (different split)")
    ax.set(title="Validation quality", ylabel="Percent")
    ax.set_ylim(0, 102); ax.legend(fontsize=8, loc="lower right")
    axs[0, 1].plot(elapsed, values("validation_loss"), color="#2563eb", label="Champion validation loss")
    axs[0, 1].plot(elapsed, values("train_batch_loss"), color="#ea580c", linewidth=0.8, alpha=0.6, label="Best batch loss")
    axs[0, 1].set(title="Cross-entropy", ylabel="Loss")
    axs[0, 1].legend(fontsize=8)
    for ax, title, low, high, active, allocated in [
        (axs[1, 0], "Neurons", "pop_hidden_min", "pop_hidden_max", "active_neurons", "allocated_neurons"),
        (axs[1, 1], "Connections", "pop_links_min", "pop_links_max", "active_links", "allocated_links"),
    ]:
        ax.plot(elapsed, values(active), label="Champion active", color="#059669")
        ax.plot(elapsed, values(allocated), "--", label="Champion allocated", color="#2563eb")
        offset = 10 if title == "Neurons" else 0
        ax.fill_between(elapsed, [v + offset for v in values(low)], [v + offset for v in values(high)],
                        color="#9ca3af", alpha=0.25, label="Population allocated range")
        ax.set(title=title, ylabel="Count")
        ax.legend(fontsize=8)
    for ax in axs.flat:
        ax.set_xlabel("Run wall time (min)" if actual_wall else "Evolution compute time (min)")
        ax.grid(alpha=0.2)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(args.output, dpi=150)


if __name__ == "__main__":
    main()
