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
