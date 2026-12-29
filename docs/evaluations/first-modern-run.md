# Initial modern MNIST evaluation

## Protocol

Linux cloud CPU, .NET SDK 10.0.403/runtime 10.0.14, 9 logical processors available; 4 workers for evolution. Raw pixels from the bundled MNIST training IDX (60,000 images); deterministic box downsampling to 14×14. Disjoint seeded train and validation selections from train; official, hash-verified 10,000-image t10k test **only after completing each prespecified run**. Each batch shared by all genomes in a generation. Validation cross-entropy + link penalty selects the champion; no test access in the evolution core. Pure mutation/selection over signed weights, biases and structure; no gradient training of evolved graphs. The local baseline is an ordinary 32-hidden-node ReLU MLP, trained by SGD and selected by validation loss.

Different seeds and sample counts are separate exploratory runs, not controlled evidence that one budget is better. The reported accuracy is not a target guarantee.

## Matched model results on official test

All numbers below are percentages except complexity and times. P/R/F1 are macro-averaged over digits 0–9; per-digit results and run configuration are in the JSON summaries.

| Run | Model | Accuracy | Precision | Recall | F1 | Active neurons | Active links | Evolution/training (s) | Inference ms/image |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 generations, seed 12345 | DAG | 25.18 | 21.89 | 24.86 | 20.25 | 11 | 78 | 1.20 | 0.002263 |
| Same | MLP | 90.38 | 90.55 | 90.22 | 90.26 | 42 | 6592 | 0.31 | 0.004717 |
| 1000 generations, seed 98765 | DAG | 71.02 | 70.70 | 70.63 | 70.47 | 63 | 206 | 13.70 | 0.000382 |
| Same | MLP | 93.20 | 93.29 | 93.07 | 93.10 | 42 | 6592 | 0.75 | 0.005021 |
| 5000 generations, seed 45678 | DAG | 72.16 | 71.57 | 71.86 | 71.50 | 73 | 218 | 81.91 | 0.000560 |
| Same | MLP | 94.43 | 94.39 | 94.39 | 94.37 | 42 | 6592 | 0.78 | 0.005095 |

The 50-generation run used 3,000 training, 500 validation, population 64, batch 500, five MLP epochs. The longer runs used 6,000 training, 1,000 validation, population 96, batch 750, eight MLP epochs; initial fan-in 8, max hidden 128, max links 2,048, per-link penalty 0.0001. Graph evaluation accounted for 72 million candidate/image pairs in the 1000-generation run and 360 million in the 5000-generation run, plus validation. The baseline uses a different optimization method and budget; those costs are reported instead of pretending budgets are equal. Timings are wall clock for in-memory evaluation/optimization, excluding data preparation, archive writes, dataset download and the final inference benchmark. Short timing figures are approximate and JIT/cache dependent.

In the 5000-generation run, final champion has **30.2× fewer active connections** than the ordinary MLP, and measured inference was about 9.1× faster, but has **more active neurons** and much worse accuracy. The proposed research question is not yet resolved. Pure random weight mutation/topology search is much less effective than SGD so far; investigate keeping graph topology evolution and optionally learning weights using gradient descent as a separate matched experiment. Do not silently substitute that hybrid for the pure evolutionary control. More seeds and budgets are needed before concluding anything about comparable trained models.

External orientation: [Kaggle notebook author's claimed public score 99.50%](https://www.kaggle.com/competitions/digit-recognizer/discussion/523227); [Kaggle has 28,000 test examples and scores categorization accuracy](https://www.kaggle.com/competitions/digit-recognizer/data). Different data partition; P/R/F1 were not published there. This is not a verified leaderboard rank. The local same-split baseline is the relevant comparator.

## Verification

- Release build of modern solution: 0 warnings, 0 errors; 16 xUnit tests passed. Includes graph correctness with 50-deep dependency chain, invalid graph rejection, 2,000 mutations preserving parent and invariants, cached fitness elimination, stable cross-entropy, precision/recall/F1, IDX parsing and stratified split, dense baseline learning, deterministic rankings, full checkpoint serialization and cancellation.
- Actual warmed benchmark, population 128 × 2000 real MNIST images, 1 vs 4 workers: 65.16/26.49 ms, 60.17/22.14 ms, 60.85/19.88 ms; median 2.72×, identical scores and ranking. No expected linear scaling.
- Actual CLI process interrupted by SIGINT after observing saved generation 5 (exit 130). Saved state `paused` and ZIP verified. Resume to generation 25 on 4 workers matched an uninterrupted 25 generations on 1 worker exactly (population, champion, scores and metrics, excluding wall time); first part used 2 workers.
- Actual `dotnet run` commands: train 3 generations, validation-only; resume to 5 using a new directory for the official test downloads. Both official SHA-256 files verified and all 10,000 test images evaluated. ZIP integrity verified.
- Official test hashes: images `8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6`, labels `f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6`.

User's original project is preserved under legacy; the modern independent implementation replaces the broken path, rather than modifying the old legacy tests in place. The older source remains available for archaeology. Windows/Linux CI configured; native Windows/macOS hardware has not been run locally by this experiment. IDD 2.0.120 installed; existing evaluation owner extended for user-approved metrics and resumable experiment outputs.

Evidence: [50 generation summary](first-modern-run/smoke-run-summary.json), [1000 generation summary](first-modern-run/long-run-summary.json), [5000 generation summary](first-modern-run/run-5000-summary.json), [sampled 5000 generation trajectory](first-modern-run/run-5000-trajectory.csv), [benchmark](first-modern-run/benchmark2.txt), [resume evidence](first-modern-run/resume-real.txt), [final build](first-modern-run/final-build2.txt), [final tests](first-modern-run/final-test2.txt), [CLI final](first-modern-run/cli-final.txt). Full local checkpoints and result archives are not committed.
