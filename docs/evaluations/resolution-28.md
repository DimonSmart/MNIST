# Original-resolution reproduction (28×28)

This experiment repeats the previous 14×14 work at the original 784-pixel resolution, rather than box-downsampling to 196 pixels. It keeps the same seed, number of training/validation samples, population, shared batch, mutation amplitudes/rate, and graph limits for each matched configuration. Identical seeds control sample partitions; the random graph population itself need not be identical when the available source pixels change. The graph's input dimensionality, not its allocated connection budget, quadruples.

The committed [case manifest](../../experiments/resolution-28-manifest.json) contains 82 jobs: 25 distinct original structural/tuning configurations (one duplicated reference case is run once), 24 formula screening cases, 3 fan-in smoke cases, 3 initial official-test reproductions (50, 1000, 5000 generations), 20 paired 10,000-generation cases, 1 separate fixed-hour reference with official test, and 6 continuations from the exact respective 28×28 10,000-generation checkpoints. Continuations stop at the absolute target of 100,000 or the 90-minute budget per job, recording achieved generation and retaining a resumable state. The original hour and initial test cases evaluate the official 10,000-image test only after training; all screening and topology/model-selection cases remain validation-only.

Compare each case against its own 14×14 counterpart, not against a different seed or run budget. Report quality (accuracy, macro P/R/F1, cross-entropy), active graph counts, baseline comparison, and elapsed time. Repeated validation-only sweeps are not independent held-out evidence. For timed comparisons report both achieved generations and performance at comparable generation checkpoints. Direct CPU timing comparisons across different GitHub-hosted and local runners are indicative, not a controlled benchmark.

## Reproduce locally

```sh
dotnet build Mnist.slnx -c Release
python experiments/resolution_replay.py --case long-winner-sigmoid-sum-98765 --output runs/28-sigmoid-98765
```

For a continuation, pass its source result.zip via `--source-zip` (or an existing exact matching checkpoint in the output directory). For example:

```sh
python experiments/resolution_replay.py --case continue-fanin-24-hidden-512-98765 --output runs/28-fanin24-100k --source-zip runs/28-fanin24-10k/result.zip
```

The [workflow](../../.github/workflows/resolution-28-experiment.yml) builds and tests the CLI once, performs a real 28×28 one-generation preflight, then runs the matrices with archived per-case results. It automatically resumes the six long trials from their matching 28×28 checkpoints. Results, comparison plots and recommendations will be added to this report and the illustrated Russian book when verified.

## Matched fixed-generation results (75 verified jobs)

All 55 short and 20 10,000-generation reproductions completed successfully in [run 52359968650](https://github.com/DimonSmart/MNIST/actions/runs/52359968650). Each record in [full-precision summaries](resolution-28-results/summaries.json) includes the job ID, actual configuration, validation / official test metrics where appropriate, baseline and fingerprint. [Paired comparisons](resolution-28-results/paired-comparisons.csv) joins the exact corresponding 14×14 trial; the three historical fan-in smoke values are rounded in the original source. [Sampled logs](resolution-28-results/progress-sampled.csv) include rounded printed metrics and per-sampled-generation duration, not cumulative wall time. [Plot program](../../experiments/compare_resolution.py).

| Family | Paired cases | Mean accuracy 14×14 | Mean accuracy 28×28 | Delta pp | 28×28 worse / equal / better |
|---|---:|---:|---:|---:|---:|
| Structure/tuning, 1k | 25 | 69.30% | 64.04% | -5.26 | 24 / 1 / 0 |
| Activation/aggregation, 1k | 24 | 71.98% | 67.95% | -4.03 | 22 / 0 / 2 |
| Fan-in smoke, 1k | 3 | 72.93% | 70.97% | -1.97 | descriptive, one seed |
| Formula, 10k | 8 | 87.78% | 85.86% | -1.91 | 8 / 0 / 0 |
| Fan-in, 10k | 12 | 84.93% | 81.36% | -3.58 | 12 / 0 / 0 |

Means are descriptive over the indicated case sets; no random-sample independence is claimed. The 25 structure cases deliberately include multiple one-factor configurations. Test-only runs are reported separately because the training budgets differ.

![Paired resolution effects](../book/figures/16-resolution-paired.png)

### Two-seed 10,000-generation means

| Case | Acc 14 | Acc 28 | F1 14 | F1 28 | Links 14 | Links 28 |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 86.55% | 83.75% | 86.39% | 83.60% | 451.5 | 516 |
| No hidden | 88.65% | 87.40% | 88.49% | 87.28% | 355.5 | 439.5 |
| Sigmoid | 88.60% | 86.15% | 88.47% | 86.03% | 305.5 | 297.5 |
| Softsign | 87.30% | 86.15% | 87.21% | 86.00% | 356 | 356 |
| Fan-in 8 / H16 | 77.95% | 71.50% | 77.38% | 70.70% | 116 | 92.5 |
| Fan-in 8 / H512 | 78.15% | 71.50% | 77.55% | 70.70% | 117.5 | 92.5 |
| Fan-in 24 / H16 | 88.20% | 86.30% | 88.04% | 86.09% | 231 | 264.5 |
| Fan-in 24 / H512 | 88.30% | 86.55% | 88.13% | 86.36% | 229 | 264.5 |
| Fan-in 96 / H16 | 88.40% | 86.15% | 88.26% | 86.03% | 296.5 | 297.5 |
| Fan-in 96 / H512 | 88.60% | 86.15% | 88.47% | 86.03% | 305.5 | 297.5 |

![Paired 10,000-generation comparison](../book/figures/17-resolution-10000.png)

![Learning trajectories](../book/figures/18-resolution-learning.png)

The compact cap-24/H512 winner remains useful at full resolution: 86.55% vs 86.15% for cap96/H512, with 11.1% fewer links, but it does not outperform its matched downsampled trial. The no-hidden control has a 0.85-point higher mean accuracy than cap24/H512, with substantially more connections. At 1,000 generations on 28×28, sigmoid/sum still leads the formula screen (73.35% mean F1), followed by tanh/sum (72.15%), then softsign/sum (71.26%).

### Prespecified held-out test reproductions

| Generations / seed | DAG test accuracy 14 | DAG test accuracy 28 | DAG links 14 | DAG links 28 | MLP test accuracy 14 | MLP test accuracy 28 |
|---|---:|---:|---:|---:|---:|---:|
| 50 / 12345 | 25.18% | 32.39% | 78 | 75 | 90.38% | 89.53% |
| 1000 / 98765 | 71.02% | 67.92% | 206 | 196 | 93.20% | 91.89% |
| 5000 / 45678 | 72.16% | 72.16% | 218 | 299 | 94.43% | 92.00% |

For the matched 10k trials the dense baseline has 25,408 connections at 28×28 vs 6,592 at 14×14; with the same eight SGD epochs the 28×28 validation baseline is 92.3%/91.7% (seeds 98765/45678) vs 93.9%/94.9%. This is a fixed-budget result, not a proof that high-resolution images contain less signal or that a trained CNN should downsample. The fourfold larger input candidate space and unchanged graph budget are plausible reasons for the evolutionary search disadvantage. Increasing initial connectivity or changing search/feature strategy would test that explanation separately.

The 28×28 hour result and six 100k continuations remain pending. A recovery workflow restores the exact source checkpoint even when the multi-file artifact is nested under a directory. No fixed-generation result was discarded or rerun; the 100k jobs are a separate continuation from the 20 completed trials.
