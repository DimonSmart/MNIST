# Four-hour HOG experiments completed

Both jobs in [run 52388043674](https://github.com/DimonSmart/MNIST/actions/runs/52388043674) succeeded, stopping at the declared four-hour budget rather than the maximum one million generations.

| Seed | Generations | Validation | Official test | Macro F1 | Active neurons / links | Pipeline + graph ms/image |
|---|---:|---:|---:|---:|---:|---:|
| 45678 fresh | 606961 | 98.38% | 97.50% | 97.4930% | 15 / 224 | 0.019164 + 0.004055 |
| 98765 resumed from 20k | 647553 | 98.47% | 97.60% | 97.5868% | 16 / 217 | 0.019340 + 0.003901 |

The mean official accuracy is 97.55%, 220.5 active links. Same-split MLP reaches 98.59% / 98.51% with 6592 links. Wide HOG mean official accuracy at 250k is 98.06%, using 408.5 links, unchanged from 100k despite improved validation. The full official dataset is repeatedly measured; these are not independent test sets. Further evolution alone did not close the generalization gap. Exact evidence and 1234 reported samples are archived in the adjacent files. All planned overnight jobs are settled; no new run is necessary for the report.
