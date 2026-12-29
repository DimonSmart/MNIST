# MNIST structure and mutation screen

**Validation only:** no official test was used to select the hour-run parameters. The 14×14 data, 6,000 train / 1,000 validation images, population 96, 750 examples per generation, link penalty 0.0001, and 4 workers were held fixed unless the case explicitly varies one factor. Paired seeds 98765 and 45678 use identical partitions and random streams within each seed. All runs used the modern pure evolutionary graph implementation. CPU timings from one 9-logical-core Linux environment, executed sequentially.

## Stage 1 – 12 runs, 1000 generations each

| Structure | Hidden cap | Link cap | Initial fan-in | Val acc seed 98765 | Val acc seed 45678 | Mean accuracy | Mean F1 | Mean active links |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| linear-tight | 0 | 80 | 8 | 64.8% | 66.0% | 65.40% | 64.51% | 80 |
| linear-wide | 0 | 640 | 8 | 74.3% | 73.4% | 73.85% | 73.25% | 165.5 |
| small-hidden | 16 | 640 | 8 | 70.7% | 70.0% | 70.35% | 69.54% | 155.5 |
| tight-links | 128 | 160 | 8 | 71.1% | 67.9% | 69.50% | 68.70% | 156.5 |
| reference | 128 | 2048 | 8 | 71.6% | 69.8% | 70.70% | 69.71% | 190.5 |
| wide-start | 128 | 2048 | 32 | 68.3% | 72.3% | 70.30% | 69.42% | 378.5 |

Removing the strict 80-link cap in the graph without hidden nodes increased validation accuracy ~8.45 points on average. A graph with hidden nodes did not yet outperform the sparse linear classifier in this short budget. Starting with four times as many incoming edges did not reliably improve quality; the larger search space cost more elapsed time. The 16-hidden and 160-link limits actually bind during search; the reference caps are not yet binding at 1000 generations. Thus a much larger upper limit cannot be presumed to help.

All observed populations and offspring respected the requested caps. For the reference seed 98765, actual mutated-child comparisons recorded 10,632 hidden-count increases, 10,098 decreases, 21,273 link-count increases, and 16,805 decreases. Initial hidden nodes were zero; final population ranged 0–64 hidden and 80–219 allocated connections. Mutations with unchanged counts may still alter weights/activation; stats count net size changes, not edit operations. All graphs were validated before scoring.

## Stage 2 – one-factor tuning on seed 98765

| Case | Val accuracy | Macro F1 | Evolution seconds | Notes |
|---|---:|---:|---:|---|
| reference | 71.6% | 70.92% | 13.9 | 0.22/0.8 weight steps, 1/12 edits, structure rate .65 |
| fine-step | **75.0%** | **74.34%** | 14.5 | .08/.28 weight steps |
| few-edits | 71.4% | 70.78% | 13.5 | 1/48 rather than 1/12 |
| slow-structure | 60.2% | 58.72% | 10.0 | structure rate .20 |
| no-structure | 39.9% | 37.08% | 7.9 | structure rate 0; fixed random topology control |
| free-links | 70.5% | 69.69% | 13.1 | no link penalty |
| big-batch | 68.8% | 68.03% | 29.5 | 2000 rather than 750 examples per gen |
| small-batch | 68.5% | 67.40% | 6.6 | 250 rather than 750 examples per gen |
| big-pop | 71.3% | 70.25% | 23.5 | 192 rather than 96 genomes |
| small-pop | 62.5% | 60.69% | 7.9 | 48 rather than 96 |
| linear-fine | **79.5%** | **78.90%** | 10.8 | best linear structure, .08/.28 steps |
| wide-linear | 76.4% | 76.01% | 15.1 | no hidden, 32 initial fan-in |

Replication on seed 45678: fine-step 71.0% / F1 70.23%, compared with reference 69.8% / F1 68.49%; linear-fine 77.3% / F1 76.67% compared with linear-wide 73.4% / F1 72.77%. Fine weight steps improved both seeds; topology must keep changing. The best observed short-budget model was the purely linear fine-step control, but the main research hypothesis requires hidden neurons to be evolvable. Choose the **fine-step graph with hidden nodes permitted** for the one-hour experiment, since it is a reproducible gain without restricting the hypothesis to a linear model. Do not select solely on accuracy from one seed. Population 96, batch 750, initial fan-in 8, max hidden 128, max links 2048, penalty 0.0001, weight steps 0.08 and 0.28, 1/12 edit divisor, structure rate 0.65.

## Duration and wall time

Accuracy vs generation is not linear: the reference 5000-gen trace previously moved from ~70% at 1000 to ~74% at 5000. It is not possible to extrapolate defensibly to MLP or Kaggle levels from this plateau. The hour run fixes the above configuration on a fresh seed 20261228, records sampled metrics and actual wall time, stops at a completed generation boundary, and evaluates the official test only after the duration. Its long-run quality and saturation are an empirical question.

Long runs use bounded-rate reporting: sample every 1000 generations while retaining the latest completed state; save full population and archive every 5000 generations or 120 seconds. Continue by wall-time budget, including 24/168 hours on local hardware. Older schema-v1 checkpoints without new telemetry/timing fields remain readable.

## Verification and evidence

Release build 0 warnings/errors, 19 xUnit tests including graph limits, genuine mutation-count telemetry, deterministic default mutation, optional rate zero, older checkpoint compatibility, sparse report history and deterministic search. Actual CLI time-limit smoke stopped after 149 generations at 0.902s, retained 30 sampled records plus latest, verified paused-time-limit status and valid ZIP.

Raw machine summaries: [12 structural runs](structure-sweep/structure-1000.csv), [12 tuning cases](structure-sweep/tuning-1000.csv), [paired fine-step replication](structure-sweep/replication-1000.csv), [console evidence](structure-sweep/structure-console.txt), [tuning evidence](structure-sweep/tuning-console.txt), [build](structure-sweep/build.txt), [tests](structure-sweep/tests.txt). Script is under experiments/structure_sweep.py. The experiment workflow and hour-plot script are in this change.
