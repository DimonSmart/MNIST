# Tiny 14×14 learned encoders: direct training versus distillation

The earlier learned-feature track demonstrated a high-accuracy conventional CNN and compact genetic readout, but the encoder dominates cost. This independent follow-up fixes a smaller grid **before** its held-out evaluations. Do not select or claim a final architecture by the official test; report every configuration. All tiny encoders remain gradient-trained, including the distilled variants, so this is not pure evolutionary discovery. Only the two random genetic heads are gradient-free.

## Prespecified designs

Every configuration uses 14×14 box-averaged input, three 3×3 convolution layers with batch normalization and ReLU, two max pools, and a dense ReLU embedding. The following counts are expected for the **deployed dense-head model**, excluding non-trainable BN buffers and non-MAC activations/pooling. The script measures actual layer totals at runtime. Floating-point weight storage is a lower bound before buffers, graph data and activation scratch; the study does not claim microcontroller measurements.

| Design | Channels | Embedding | Total dense params | Theoretical dense MAC/image |
|---|---:|---:|---:|---:|
| tiny5 | 6 / 10 / 12 | 24 | 4,596 | 49,596 |
| tiny10 | 8 / 16 / 24 | 24 | 10,234 | 107,088 |
| tiny20 | 12 / 24 / 32 | 32 | 19,326 | 219,920 |

All three encoder sizes are tested in both training modes (six CPU jobs, at most two running at once). For each frozen encoder, compare the same five heads from the original feature study: dense trained end-to-end, gradient-pruned k8/k16, and scratch genetic k8/k16 with exactly 80/160 active edge slots plus ten output biases. The head-specific total counts include the entire encoder. Standardization folds into readout weights and biases. The reference Python implementation still evaluates zero-masked weights densely, so theoretical sparse MAC counts are not measured sparse latency.

## Controlled comparison

- Identical exhaustive stratified 50,000 train / 10,000 validation split, seed 98765, training-file SHA checks and split-index fingerprint. Same student seed, initialization, train augmentation, 48 epochs/batch 128/AdamW + cosine schedule within the direct/distilled pair.
- Distillation uses the already frozen validation-selected wide-14 teacher checkpoint from [run 52365566600](https://github.com/DimonSmart/MNIST/actions/runs/52365566600), artifact name learned-feature-downsample14-wide-seed98765, artifact id 18079627952. Only encoder-best.pt is loaded; teacher checkpoint SHA, seed, resolution, architecture, split fingerprint, epoch budget and train/validation counts are verified and recorded before student training. No teacher test results are used during distillation. Teacher is evaluation/frozen-gradient mode; creating it does not consume student random state.
- Direct training objective is hard-label CE. Distillation objective is 0.5*CE + 0.5*T²*KL, with temperature T=3; soft teacher/student logits use the same augmented **training** image. Validation selects highest accuracy then lowest CE for CNN, CE for genetic readouts. Teacher forward time costs training only; teacher is never included in the deployed student and never accessed at test time.
- Eight thousand genetic head generations, 64 candidates, same selection process as the original learned-feature study; pruned heads fine-tuned 18 epochs on cached features. All five heads frozen before downloading/loading the hash-verified official test data. Report test for all five; no test-based selecting or retuning.
- Student checkpoint includes optimizer, scheduler, RNG, split and teacher SHA if applicable. To resume, use the same architecture/seed/epoch/generation/teacher config and output, add --resume. Head checkpoint includes population and masks/RNG. Artifacts archive all metrics, confusion matrices, state, split, histories and English-labeled plots.

## Reproduce

Install CPU dependencies as documented in learned-feature-study.md. Train direct tiny5:

    python experiments/learned_features.py --resolution 14 --architecture tiny5 --seed 98765 --epochs 48 --batch 128 --gen 8000 --threads 4 --out runs/tiny5-direct

Download the original learned-feature-downsample14-wide-seed98765 artifact and pass its encoder-best.pt path (the workflow automatically finds the unique nested file):

    python experiments/learned_features.py --resolution 14 --architecture tiny5 --seed 98765 --epochs 48 --batch 128 --gen 8000 --threads 4 --teacher /path/to/encoder-best.pt --out runs/tiny5-distill

Use tiny10/tiny20 for the other sizes. No claimed accuracy until the official-test artifacts exist. The workflow .github/workflows/tiny-feature-experiment.yml first performs real 2,400/600 subset smoke checks, including a same-split temporary teacher (these smokes never access the test set).
