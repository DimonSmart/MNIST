# Hidden-neuron formula screening

The old .NET Framework source included weighted integer average, min, max and their negative extrema. The modern graph now separates a signed weighted-input aggregation (sum, mean, max, min), bias, pre-activation clamp [-32,32] and activation (linear, ReLU, leaky ReLU with slope 0.1, tanh, sigmoid, softsign). Output nodes retain sum and linear scores. Each fixed case applies the chosen formula only to hidden nodes. Default mixed activation preserves the original 3-function pool and exact seed results. Extended mode exposes all six; mixed aggregation mutates the aggregation gene. Nonlinear fixed insertions are not identity-preserving, which is an inherent part of this genetic operator comparison.

## Matched screen

24 runs: 12 cases at 1000 complete generations each, seeds 98765 and 45678; 14×14 inputs, 6000 training/1000 validation, population 96, shared batch 750, initial fan-in 8, max hidden 128, max links 2048, penalty 0.0001, mutation 0.08/0.28, 1/12 edits, structure rate .65. Four CPU workers; official test excluded. Champions selected by validation cross-entropy + link penalty; table is mean over two champions, not pooled samples. Seed-specific metrics and actual activation/aggregation gene counts in the CSV.

| Activation / aggregation | Accuracy (mean) | Precision (macro) | Recall (macro) | F1 (macro) | Active neurons | Active links | Evolution time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| sigmoid / sum | 76.80% | 76.42% | 76.40% | 76.16% | 11.5 | 181.5 | 10.9 |
| softsign / sum | 75.95% | 75.95% | 75.52% | 75.26% | 20.0 | 178.5 | 11.5 |
| extended / sum | 74.25% | 74.15% | 73.78% | 73.65% | 66.0 | 228.5 | 14.4 |
| linear / sum | 73.80% | 73.88% | 73.35% | 73.11% | 70.5 | 244.0 | 13.8 |
| tanh / sum | 73.45% | 73.34% | 73.00% | 72.82% | 45.5 | 215.5 | 15.8 |
| mixed / sum | 73.00% | 72.67% | 72.60% | 72.29% | 68.0 | 231.0 | 15.1 |
| mixed / mixed | 73.30% | 72.56% | 72.72% | 71.86% | 82.5 | 243.0 | 16.0 |
| leakyrelu / sum | 72.30% | 71.87% | 71.73% | 71.29% | 64.0 | 232.5 | 15.8 |
| relu / sum | 69.90% | 69.09% | 69.40% | 68.90% | 63.5 | 221.5 | 14.8 |
| mixed / max | 67.30% | 67.50% | 66.75% | 66.02% | 65.5 | 217.5 | 15.6 |
| mixed / mean | 67.40% | 66.38% | 66.72% | 65.72% | 81.5 | 201.0 | 17.3 |
| mixed / min | 66.30% | 65.85% | 65.69% | 64.85% | 90.0 | 195.5 | 16.5 |

The two highest mean validation macro-F1 variants are **sigmoid / sum (76.16%)** and **softsign / sum (75.26%)**, versus 72.29% for the original mixed/sum control. Their mean active node/link counts are 11.5/181.5 and 20.0/178.5, versus 68.0/231.0. The chosen sigmoid graphs contain only two and one active hidden neurons respectively, so the number of exp operations is small; real target-device speed and power still need measurement. Softsign needs no transcendental function. The earlier hidden-free weighted-sum control reached 79.5% and 77.3% validation accuracy on the same seeds; therefore promising nonlinear results at 1000 generations cannot yet establish that hidden neurons improve accuracy.

This is a screening stage rather than a final experiment. The two leaders, original mixed/sum and a hidden-free weighted-sum control were subsequently compared at 10,000 generations on both seeds. Do not select on the official held-out set. Distinct seeds have distinct training/validation splits as well as mutation RNG; comparisons are paired within seed.

## Reproduction

```sh
dotnet build Mnist.slnx -c Release
dotnet test Mnist.slnx -c Release --no-build
python experiments/neuron_sweep.py --output runs/neuron-screen
python experiments/neuron_followup.py --screen runs/neuron-screen --output runs/neuron-followup --generations 10000
python experiments/plot_neuron_sweep.py runs/neuron-screen/summary.csv docs/book/figures/12-neuron-sweep.png
```

[Raw results](neuron-sweep/screen-1000.csv), [console evidence](neuron-sweep/screen-console.txt), [33 tests](neuron-sweep/tests.txt), [illustrated book](../book/mnist-neural-graph.md).

## Matched 10,000-generation confirmation

Eight jobs completed successfully on [GitHub Actions](https://github.com/DimonSmart/MNIST/actions/runs/52354709534). The data split, population, batch and mutation parameters are unchanged; means over the two distinct paired seed/split combinations. All metrics are validation only. Wall time is measured by each job; runner-to-runner variation makes it indicative rather than a controlled hardware benchmark.

| Configuration | Accuracy | Macro P | Macro R | Macro F1 | Active neurons | Active links | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sigmoid / sum | 88.60% | 88.57% | 88.46% | 88.47% | 10.5 | 305.5 | 179.6 |
| No hidden neurons | 88.65% | 88.53% | 88.50% | 88.49% | 10.0 | 355.5 | 188.2 |
| Softsign / sum | 87.30% | 87.29% | 87.20% | 87.21% | 78.0 | 356.0 | 209.2 |
| Mixed / sum | 86.55% | 86.51% | 86.37% | 86.39% | 132.0 | 451.5 | 266.5 |

Sigmoid and the hidden-free control have essentially equal mean F1 (88.47% vs 88.49%); the two seeds disagree about which wins. Sigmoid uses 14.06% fewer active links (305.5 vs 355.5) and 0–1 hidden neurons. The large mixed network uses 451.5 links, 132 active nodes and lower F1. Thus the results favor sigmoid/sum as a compact *search strategy*, not a claim that nonlinear hidden computation is necessary: one selected sigmoid graph has no hidden node at all. The no-hidden control's output score is clamped, so strictly it is a hidden-free clipped-linear control. The cap-24 experiment strengthens the compression case (see [fan-in report](fan-in.md)).

![10,000 generation curves and tradeoff](../book/figures/14-formula-10000.png)

[Full precision job summaries](long-10000/summaries.json), [sampled console progress](long-10000/progress-sampled.csv), [regenerate figures](../../experiments/plot_long_neuron_comparison.py). The CSV records each printed generation row (1, 100, ..., 10000), rounded console percentages, and **duration of that sampled generation**; it is not accumulated wall time.
