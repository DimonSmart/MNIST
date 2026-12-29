# 250,000-generation wide HOG pair completed

Both exact checkpoint continuations in [run 52402699435](https://github.com/DimonSmart/MNIST/actions/runs/52402699435) reached 250,000 generations on the original 50,000/10,000 split, using deterministic deskew-HOG descriptors, sigmoid/sum, 96 population, initial fan-in 32 and maximum 96. Both checkpoints were continued without selection by official test. The official test was already inspected at 100k, so these are repeated measurements on the same holdout, not independent confirmation.

| Seed | Validation at 100k | Validation at 250k | Official test at 100k | Official test at 250k | Macro F1 at 250k | Active nodes / links |
|---|---:|---:|---:|---:|---:|---:|
| 45678 | 98.40% | 98.83% | 97.95% | 97.96% | 97.9517% | 12 / 404 |
| 98765 | 98.77% | 99.15% | 98.17% | 98.16% | 98.1580% | 18 / 413 |
| Mean | 98.585% | 98.99% | 98.06% | 98.06% | 98.0549% | 15 / 408.5 |

Seed 98765: 9,915/10,000 validation; 9,816/10,000 test, macro precision 98.1627%, recall 98.1573%, F1 98.1580%; cumulative wall time 9,968.05 s including the source run, graph .0079204 ms/image and input pipeline .01843994 ms/image. MLP test 98.51% with 6,592 links. The 100k→250k pair gained 0.405 percentage points on validation but exactly zero on mean official test. There is no evidence that simply training longer will reach 99% test accuracy. The smaller deterministic-feature graph is still roughly 16× sparser than the MLP, excluding preprocessing. The two base long runs remain active at this check.

Exact summary and 150 sampled log points: `evidence-0020.json`, `progress-0020.csv`; other seed: `evidence-2350.json`, `progress-2350.csv`.
