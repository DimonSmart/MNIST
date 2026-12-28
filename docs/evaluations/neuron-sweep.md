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

This is a screening stage rather than a final experiment. Extend the top two and original mixed/sum reference to **10,000 generations on both seeds**, also compare a hidden-free weighted-sum control. Compare progress versus both generations and compute seconds; decide whether to run 100,000–1,000,000 generations from the results. Do not select on the official held-out set. Distinct seeds have distinct training/validation splits as well as mutation RNG; comparisons are paired within seed.

## Reproduction

```sh
dotnet build Mnist.slnx -c Release
dotnet test Mnist.slnx -c Release --no-build
python experiments/neuron_sweep.py --output runs/neuron-screen
python experiments/neuron_followup.py --screen runs/neuron-screen --output runs/neuron-followup --generations 10000
python experiments/plot_neuron_sweep.py runs/neuron-screen/summary.csv docs/book/figures/12-neuron-sweep.png
```

[Raw results](neuron-sweep/screen-1000.csv), [console evidence](neuron-sweep/screen-console.txt), [33 tests](neuron-sweep/tests.txt), [illustrated book](../book/mnist-neural-graph.md).
