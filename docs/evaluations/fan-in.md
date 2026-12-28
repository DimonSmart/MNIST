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
The actual results will be added to this report and the illustrated book.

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
