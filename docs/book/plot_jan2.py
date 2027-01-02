"""Reproduce the day and second-night plots from frozen experiment archives.

Usage: python plot_jan2.py <day archive directory> <night archive directory> <figures directory>
"""
import csv
import json
import pathlib
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

day, night, out = map(pathlib.Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.grid": True, "grid.alpha": .22,
})
colors = {"control": "#667085", "hard10": "#b45309", "hard50": "#2563eb",
          "batch12000": "#059669", "batch24000": "#059669", "accuracy-first": "#b45309"}
labels = {"control": "Control", "hard10": "10% hard examples",
          "hard50": "50% hard examples", "batch12000": "Batch 12,000",
          "batch24000": "Batch 24,000", "accuracy-first": "Accuracy-first champion"}


def read_rows(directory, hours):
    rows = list(csv.DictReader((directory / "hourly.csv").open()))
    base = {int(r["seed"]): r for r in rows if int(r["hour"]) == 0}
    assert sorted(base) == [45678, 98765] and len(rows) == 8 * hours + 2
    variants = sorted({r["variant"] for r in rows if int(r["hour"]) > 0})
    series = {}
    for variant in variants:
        series[variant] = []
        for seed in sorted(base):
            points = [base[seed]] + sorted(
                (r for r in rows if r["variant"] == variant and int(r["seed"]) == seed
                 and int(r["hour"]) > 0), key=lambda r: int(r["hour"]))
            assert [int(r["hour"]) for r in points] == list(range(hours + 1))
            series[variant].append(points)
    return series


def plot_trajectory(series, title, filename, hours):
    fig, ax = plt.subplots(figsize=(8.8, 4.7), layout="constrained")
    for variant, cases in series.items():
        ys = [[100 * float(r["validation"]) for r in points] for points in cases]
        for y in ys:
            ax.plot(range(hours + 1), y, color=colors[variant], lw=1, alpha=.24)
        ax.plot(range(hours + 1), np.mean(ys, axis=0), marker="o", ms=3.5,
                lw=2.6, color=colors[variant], label=labels[variant])
    ax.set(title=title, xlabel="Additional training hours",
           ylabel="Validation accuracy (%)", xticks=range(hours + 1))
    ax.legend(loc="lower right", fontsize=9)
    fig.savefig(out / filename, dpi=180)
    plt.close(fig)


ds, ns = read_rows(day, 10), read_rows(night, 15)
plot_trajectory(ds, "Day study: matched seeds", "38-jan1-day-learning.png", 10)
plot_trajectory(ns, "Overnight study: matched seeds", "39-jan2-night-learning.png", 15)

fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 4.4), layout="constrained")
for variant, cases in ns.items():
    added = [int(points[-1]["generation"]) - int(points[0]["generation"]) for points in cases]
    a.bar(labels[variant], np.mean(added), color=colors[variant])
    a.scatter([labels[variant]] * 2, added, c="black", s=18, zorder=3)
    b.scatter([int(points[-1]["links"]) for points in cases],
              [100 * float(points[-1]["validation"]) for points in cases],
              color=colors[variant], label=labels[variant], s=65)
a.set(title="Search progress in 15 hours", ylabel="Additional generations")
a.tick_params(axis="x", rotation=24, labelsize=8)
b.set(title="Final accuracy vs. graph size", xlabel="Active synapses",
      ylabel="Validation accuracy (%)")
b.legend(fontsize=7)
fig.savefig(out / "40-jan2-night-tradeoffs.png", dpi=180)
plt.close(fig)

day_test = json.loads((day / "winner/summary.json").read_text())["evolvedGraph"]["test"]
night_test = json.loads((night / "winner/summary.json").read_text())["evolvedGraph"]["test"]
assert day_test["samples"] == night_test["samples"] == 10_000
digits = [r["digit"] for r in night_test["perClass"]]
recall_day = [100 * r["recall"] for r in day_test["perClass"]]
recall_night = [100 * r["recall"] for r in night_test["perClass"]]
x = np.arange(len(digits))
fig, ax = plt.subplots(figsize=(8.8, 4.0), layout="constrained")
ax.bar(x - .18, recall_day, .36, color="#94a3b8",
       label=f"Day winner ({100 * day_test['accuracy']:.2f}%)")
ax.bar(x + .18, recall_night, .36, color="#2563eb",
       label=f"Night winner ({100 * night_test['accuracy']:.2f}%)")
ax.set(title="Frozen official MNIST test: recall by digit", xlabel="Digit",
       ylabel="Recall (%)", xticks=x, xticklabels=digits, ylim=(0, 106))
ax.legend(loc="lower right", fontsize=9)
fig.savefig(out / "41-jan2-official-test.png", dpi=180)
plt.close(fig)
