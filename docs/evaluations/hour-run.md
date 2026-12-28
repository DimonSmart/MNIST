# One-hour sparse DAG evolution (14×14)

[Successful GitHub Actions run 52350600329](https://github.com/DimonSmart/MNIST/actions/runs/52350600329), exact experiment commit af1468ce4d6a4e5b68fcac9b0d45913de15274e9. Linux Ubuntu 26.04, .NET 10.0.16, four logical processors/parallel workers. Seed 20261228, 14×14, train 6000, validation 1000, population 96, 750 examples/generation, initial fan-in 8, max hidden 128, max links 2048, link penalty .0001, mutation 0.08/.28, 1/12 weight edits, structure rate .65, mixed activation and sum aggregation. The hour timer stops at a completed generation. The official 10,000-image test is downloaded and scored once after the frozen champion has been selected; the hashes are verified in the summary.

## Verified one-hour outcome

84,107 completed generations, 3600.0037 seconds recorded wall clock and 3597.382 seconds evolution time. Champion generation 81,349, chosen by validation cross-entropy + link penalty. Metrics are percentages unless noted.

| Model | Split | Accuracy | Macro P | Macro R | Macro F1 | CE loss |
|---|---|---:|---:|---:|---:|---:|
| Evolved DAG | Validation | 86.30 | 86.22 | 86.16 | 86.15 | 0.42527 |
| Evolved DAG | Official test | 85.91 | 85.82 | 85.72 | 85.73 | 0.47671 |
| Dense MLP | Validation | 92.00 | 92.08 | 91.93 | 91.96 | 0.29563 |
| Dense MLP | Official test | 93.14 | 93.22 | 93.06 | 93.06 | 0.23309 |

| Model | Active neurons | Active links | Training/evolution time (s) | Measured inference ms/image |
|---|---:|---:|---:|---:|
| DAG | 135 | 477 | 3597.38 | 0.004333 |
| MLP | 42 | 6592 | 0.804 | 0.006425 |

The graph uses 13.82× fewer active connections (92.76% reduction), but **3.21× as many active neurons**, lower accuracy (7.23 percentage points on the same official test) and roughly 1.48× faster inference in this measured process. A link-count ratio is not a hardware speedup guarantee.

## Learning trajectory

| Generation | Run wall (min) | Validation accuracy | Macro F1 | CE loss | Active neurons | Links |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.26 | 76.60% | 76.04% | 0.76883 | 75 | 236 |
| 5,000 | 2.53 | 84.10% | 83.83% | 0.50985 | 134 | 416 |
| 10,000 | 5.92 | 86.00% | 85.88% | 0.46944 | 135 | 465 |
| 20,000 | 12.77 | 86.40% | 86.24% | 0.43769 | 135 | 477 |
| 50,000 | 33.89 | 86.60% | 86.46% | 0.42896 | 135 | 477 |
| 84,107 | 60.00 | 86.30% | 86.15% | 0.42527 | 135 | 477 |

Accuracy peaks at 86.9% in the sampled record (23,000 generations); the selected champion's objective continues improving, so its accuracy need not be monotonic. During the final ~47 minutes after generation 20,000, no material accuracy gain appeared, though CE decreased. The configured hidden cap was reached in the allocated champion (138 = 128 hidden + 10 outputs); more generations alone did not resolve the plateau. Do not select on official test or infer the time required to reach 93–99% from this trajectory. Compare the matched sigmoid/fan-in experiments and their independent longer continuations before choosing a 24h/168h budget.

![One-hour learning curve](../book/figures/11-hour-learning.png)

[Full summary including per-digit metrics](hour-run/summary.json), [86 sampled progress records with true cumulative wall time](hour-run/progress.csv), [console evidence](hour-run/hour-console.log). [Original result archive and chart](https://github.com/DimonSmart/MNIST/actions/runs/52350600329/artifacts/18077037892). Resume from the saved checkpoint for a 24-hour or week-long run with `resume --output <checkpoint-directory> --hours 24 --workers 0 --report-every 1000 --validation-only` (168 for a week). This adds the specified time budget; an explicit generation target is absolute.
