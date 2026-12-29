# Raw 28×28: complexity penalty (2026-12-29)

[Workflow run 52548707467](https://github.com/DimonSmart/MNIST/actions/runs/52548707467); six independent successful one-hour runs from commit e4abffce5e5d2d59018736fbc3c31b1c07b520e4. Raw 784 inputs (only pixel normalization), no learned features, train 50000 / validation 10000, batch 3000, population 96, initial fan-in 32, max 512 hidden / 8192 links / fan-in 96, sigmoid/sum, 4 workers. Link penalty differs within each paired seed. Champion selection minimizes validation loss + λ × active links. Official test is evaluated after freeze and never used for coefficient selection. Active nodes include ten outputs. Throughput differed on individual runners; compare equal elapsed time, not equal generations.

| λ | Seed | Generations | Val accuracy | Val loss | Val F1 | Test accuracy | Test P | Test R | Test F1 | Nodes / hidden | Links | Inference ms/img | Wall s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 45678 | 19857 | 89.65% | 0.37153 | 89.51% | 89.86% | 89.71% | 89.72% | 89.70% | 26 / 16 | 793 | 0.013638 | 3600.14 |
| 0 | 98765 | 31699 | 89.82% | 0.35293 | 89.69% | 90.13% | 90.00% | 89.97% | 89.96% | 54 / 44 | 766 | 0.011501 | 3600.04 |
| 0.00001 | 45678 | 31301 | 89.84% | 0.35701 | 89.71% | 90.21% | 90.09% | 90.07% | 90.06% | 28 / 18 | 736 | 0.010583 | 3600.07 |
| 0.00001 | 98765 | 24354 | 90.23% | 0.34257 | 90.09% | 90.27% | 90.13% | 90.12% | 90.12% | 34 / 24 | 727 | 0.012042 | 3600.17 |
| 0.0001 | 45678 | 30337 | 89.19% | 0.37110 | 89.05% | 89.47% | 89.33% | 89.35% | 89.32% | 16 / 6 | 414 | 0.006748 | 3600.09 |
| 0.0001 | 98765 | 33247 | 89.33% | 0.36757 | 89.19% | 89.36% | 89.22% | 89.21% | 89.21% | 18 / 8 | 362 | 0.007382 | 3600.10 |
| 0 | mean | 25778 | 89.73% | 0.36223 | 89.60% | 90.00% | 89.85% | 89.85% | 89.83% | 40 / 30 | 779.5 | 0.012570 | 3600.09 |
| 0.00001 | mean | 27827.5 | 90.03% | 0.34979 | 89.90% | 90.24% | 90.11% | 90.10% | 90.09% | 31 / 21 | 731.5 | 0.011312 | 3600.12 |
| 0.0001 | mean | 31792 | 89.26% | 0.36934 | 89.12% | 89.42% | 89.27% | 89.28% | 89.26% | 17 / 7 | 388 | 0.007065 | 3600.09 |

Dense MLP control: 42 neurons, 25,408 links; test accuracy 95.02% (seed 45678), 94.52% (seed 98765). Average 94.77%. Timing is a CPU measurement on separate runners, not a microcontroller benchmark.

**Recommendation:** λ=0.00001 for a longer experiment: better validation accuracy and loss, fewer links in both paired comparisons. λ=0.0001 substantially reduces graph size at a cost in validation accuracy. Only two seeds per coefficient; these are measured outcomes, not a universal optimum.

![Time curves](curves.svg)

![Quality versus complexity](quality-complexity.svg)

The progress-*.csv files contain measured stdout samples; elapsed seconds use the timestamp of the paused-time-limit line minus the recorded training-run wall time as their common origin. Final rows use exact frozen validation results from FINAL_RAW28_SUMMARY. Plot lines connect those observed samples; no synthetic points. summary-*.json contains the exact final result fields from those logs. Archives are available from the workflow (30-day configured retention):

- [raw28-p0-s45678-final](https://github.com/DimonSmart/MNIST/actions/runs/52548707467/artifacts/18162085059)
- [raw28-p0.0001-s98765-final](https://github.com/DimonSmart/MNIST/actions/runs/52548707467/artifacts/18161765452)
- [raw28-p0.0001-s45678-final](https://github.com/DimonSmart/MNIST/actions/runs/52548707467/artifacts/18160507549)
- [raw28-p0-s98765-final](https://github.com/DimonSmart/MNIST/actions/runs/52548707467/artifacts/18159564097)
- [raw28-p0.00001-s98765-final](https://github.com/DimonSmart/MNIST/actions/runs/52548707467/artifacts/18159519306)
- [raw28-p0.00001-s45678-final](https://github.com/DimonSmart/MNIST/actions/runs/52548707467/artifacts/18159449056)
