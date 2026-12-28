# Learned features: high-accuracy reference and sparse readouts

This research track asks whether a **separately trained conventional CNN feature encoder** permits a sparse evolutionary readout to recognize digits near the 99% target. The end-to-end encoder is gradient trained, so the resulting hybrid is **not** the original purely evolved DAG and must not be reported as if it were. The original C# code and evolutionary comparisons remain unchanged.

## Prespecified protocol

- Canonical training IDX: 60,000 original 28×28 samples, SHA-256 verified against the repository. An exhaustive stratified 50,000 train / 10,000 validation split is generated from a fixed seed; split indices and fingerprint are archived. This is separate from previous 6,000/1,000 experiments; comparing the absolute values does not isolate a single change.
- Four CPU cases, max two concurrent jobs: wide CNN on 28×28 and box-averaged 14×14 at seed 98765, compact CNN on 28×28 at seed 98765, and wide 28×28 repeat at seed 45678. Wide channels 24/48/64 with 64-dimensional embedding; compact 12/24/32 with 32-dimensional embedding. Two pooling stages, four convolutions, one dense embedding layer and a 10-output classifier. Report full encoder + readout parameters and theoretical convolution/linear MAC counts.
- 32 epochs, AdamW (initial learning rate .002, cosine to .00008), batch 128, independent training-only affine augmentation (±15° rotation, mild shifts and scale), best validation accuracy then cross-entropy selects a frozen encoder/head checkpoint. No test-based early stopping or model selection. Encoder checkpoints contain optimizer, scheduler and random state; resume the same case/epoch target with the same split and output path.
- After freezing the exact encoder, compare five readouts on **identical cached embeddings**: original dense end-to-end head; gradient fine-tuning of pruned 8- and 16-input-per-output masks (initialized from the learned classifier); and two randomly initialized **gradient-free genetic linear readouts** with exact fan-in 8 and 16. The masks use 80 or 160 edge slots respectively, plus ten biases. Genetic readout uses common train batches, 64 candidates, 8,000 completed generations, elite 10%, global validation champion, 5% immigrants, tournament size two from top half, weight mutation and optional edge rewiring. Validation CE selects the checkpoint. Learned features are standardized from training only, then affine standardization is folded into head weights and biases; it incurs no additional feature normalization at inference.
- Once all **five prespecified readouts are frozen**, load and SHA-256-verify the 10,000 canonical test images and labels, compute one complete accuracy/macro precision/recall/F1/confusion report per readout. All reported models are shown, not a held-out-test winner selected afterward.
- The reported theoretical sparse MAC count excludes non-MAC activations, pooling, BN and memory traffic. The Python readout uses dense multiplication with zero weights; no sparse runtime speedup claimed. Encoder complexity is charged to every hybrid variant. Actual edge slots and parameter counts are explicit; learned encoder costs cannot be hidden behind a small readout alone.
- The 14×14/28×28 pair has the same seed, data split, training schedule and convolution channel counts; projection widths change with spatial resolution. This is a practical resolution/complexity comparison, not exactly equal total parameterization.

## Local reproduction

Install Python 3.11+, CPU PyTorch and pinned study dependencies:

    python -m pip install numpy==2.2.6 matplotlib==3.10.3
    python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu

Verify head loss/vectorization/sparsity/determinism on synthetic data and exercise the full pipeline on a real MNIST subset without reading official test:

    python experiments/learned_head.py
    python experiments/learned_features.py --resolution 28 --architecture wide --smoke --out runs/feature-smoke

Run a full prespecified case (CPU):

    python experiments/learned_features.py --resolution 28 --architecture wide --seed 98765 --epochs 32 --batch 128 --gen 8000 --threads 4 --out runs/feature28-wide

Resume interrupted same-config encoder/genetic head work:

    python experiments/learned_features.py --resolution 28 --architecture wide --seed 98765 --epochs 32 --batch 128 --gen 8000 --threads 4 --out runs/feature28-wide --resume

Gradient-pruned readouts and feature extraction are rerun from the frozen checkpoint on resume; genetic population checkpoint includes RNG, exact masks/weights/biases and validation champion, and resumes same generation target. The artifacts include complete metrics, split indices, per-epoch/generation histories, model and head checkpoints and English-labeled comparison charts. No 99% result is claimed until the full official-test job succeeds.

Workflow: .github/workflows/learned-feature-experiment.yml.
