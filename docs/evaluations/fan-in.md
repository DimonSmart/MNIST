# Matched fan-in / topology capacity experiment

The per-neuron input cap is independent of total graph size. It applies to
both hidden cells and the ten output cells. The initial outputs each have
eight incoming links, and newly inserted hidden neurons start with one.
The mutation operator cannot add a link above the cap. Every individual and
checkpoint is validated against the cap. The default does not impose a new
cap and preserves historical configurations and checkpoints.

Run a 3×2 factorial design, two matched seeds (98765 and 45678), 10,000
generations per run:

| Maximum inputs per neuron | Maximum hidden neurons | Maximum allocated links |
|---:|---:|---:|
| 8 | 16 | 2048 |
| 8 | 512 | 2048 |
| 24 | 16 | 2048 |
| 24 | 512 | 2048 |
| 96 | 16 | 2048 |
| 96 | 512 | 2048 |

Use the short-screen winner sigmoid with weighted-sum aggregation,
resolution 14, train 6000, validation 1000, population 96, batch 750,
initial fan-in 8, penalty .0001, mutation .08/.28, structure rate .65.
The 10k run includes the original uncapped sigmoid as a common reference
under the same seed/budget. The topology caps are permitted capacities,
not fabricated achieved graph sizes. Record actual active hidden and output
fan-in, active links, active nodes, observed sampled population fan-in
maximum, validation metrics and generation/wall-time trajectories.
Compare means over paired seeds; use the cap reached by the actual population
rather than the specified cap alone.

For a local experiment (PowerShell, Bash or CLI; vary the cap, hidden limit and seed):

```sh
dotnet run -c Release --project src/Mnist.Cli -- train --output runs/fanin8-h16-s98765 --generations 10000 --workers 0 --report-every 100 --checkpoint-every 1000 --validation-only --seed 98765 --resolution 14 --train-count 6000 --validation-count 1000 --population 96 --batch-size 750 --initial-fan-in 8 --max-hidden 16 --max-links 2048 --max-fan-in 8 --weight-step 0.08 --large-weight-step 0.28 --activation sigmoid --aggregation sum
```

The reproducible matrix is in [the GitHub workflow](../../.github/workflows/fanin-experiment.yml).
The 12-job matrix completed successfully; findings follow.

## Local end-to-end preflight (seed 98765, 1000 generations, hidden cap 128)

| Max fan-in | Validation accuracy | Macro F1 | Active neurons | Active links | Maximum sampled population fan-in |
|---:|---:|---:|---:|---:|---:|
| 8 | 66.20% | 65.11% | 11 | 81 | 8 |
| 24 | 76.30% | 75.60% | 12 | 187 | 23 |
| 96 | 76.30% | 75.60% | 12 | 187 | 23 |

Caps 24 and 96 are identical on this seed and duration because the observed
maximum fan-in is 23, below either cap. The 8-input cap is binding and reduces
accuracy by 10.1 percentage points. This verifies the actual fan-in constraint
and motivates the full two-seed 10,000-generation factorial experiment.
Release build: 0 warnings, 0 errors; 35 xUnit tests passed.

## Full 10,000-generation factorial experiment

[All 12 successful jobs and artifacts](https://github.com/DimonSmart/MNIST/actions/runs/52355282845). The table shows two-seed means; each job used the same sample and mutation budgets within its seed. Metrics are validation only.

| Fan-in cap | Hidden cap | Accuracy | Macro P | Macro R | Macro F1 | Active neurons | Active links | Wall s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 16 | 77.95% | 77.55% | 77.52% | 77.38% | 17.0 | 116.0 | 94.2 |
| 8 | 512 | 78.15% | 77.74% | 77.72% | 77.55% | 18.5 | 117.5 | 91.1 |
| 24 | 16 | 88.20% | 88.21% | 88.02% | 88.04% | 16.0 | 231.0 | 107.0 |
| 24 | 512 | 88.30% | 88.20% | 88.12% | 88.13% | 14.0 | 229.0 | 131.7 |
| 96 | 16 | 88.40% | 88.39% | 88.25% | 88.26% | 11.0 | 296.5 | 173.9 |
| 96 | 512 | 88.60% | 88.57% | 88.46% | 88.47% | 10.5 | 305.5 | 178.3 |

The 24-input cap (512-hidden capacity) gives 88.30% accuracy, 88.13% F1 with 14 active neurons and 229 links. The 96-input control reaches 88.60% accuracy, 88.47% F1 with 305.5 links; 24 saves 25.04% of the links for −0.30 percentage points accuracy and −0.34 points F1. The 8-input cap is too restrictive in this setup (77.95–78.15% accuracy). Both cap-24 champions hit 24 inputs, but actual hidden nodes have mean fan-in 1.25/1.75, i.e. tight fan-in mainly limits output connectivity. The 96 cap never binds in sampled populations (maximum 41–45), and widening the hidden capacity from 16 to 512 brought ≤0.20 pp mean accuracy on this budget. Do not equate configured capacity with actual optimized graph size. At 10k generations: select sigmoid/sum and compare cap 24 with relaxed cap 96 and hidden-free control over a larger budget.

![Fan-in versus topology capacity](../book/figures/13-fanin-10000.png)

![Learning curves for both hidden limits](../book/figures/15-fanin-learning.png)

[Full precision job summaries](long-10000/summaries.json), [sampled console progress](long-10000/progress-sampled.csv), [plot script](../../experiments/plot_long_neuron_comparison.py).
