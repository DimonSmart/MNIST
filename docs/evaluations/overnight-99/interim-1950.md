# MNIST overnight — 19:50 UTC interim checkpoint

Verified completed GitHub Actions jobs as of 2026-12-28. Further runs remain active. Test accuracy is the official 10,000-image split; screening/continuations below are validation-only unless marked otherwise.

## Main findings

- Pure raw-pixel 14×14: all six 100,000-generation continuations finished; best validation 91.90% (410 links), paired cap24 89.80% and 91.90%.
- 28×28 fixed one hour: 61,289 generations, 84.76% official test (622 links, 132 neurons), heldout MLP 92.05% (25,408 links).
- Pure evolution with deterministic deskew+HOG: 95.40% and 96.20% validation, 200/189 links after 10k generations; raw same seed 87.90%/88.70%. Feature extraction costs are separate. Long and full data runs ongoing.
- Native DAG with gradient optimization: expanded wide 98.46%/98.41% official test, 79,372/79,365 links. Validation-selected wide model magnitude pruning/retraining to 39,514 links attained 98.66%, vs 98.41% unpruned retrain; 25% 98.22% at 18,766 links. No 99% pure raw graph yet.
- Learned feature CNN: full28 wide dense 99.61%/99.63% (277,298 total parameters); genetic k16 head 99.47%/99.56% (276,818 total). Full28 compact dense 99.51% (69,758 total), genetic k8 99.46% (69,518). Learned encoder is gradient trained, not pure evolution.
- Tiny distilled 14×14 CNN gradient-pruned k16: 99.19% test, 19,166 total parameters and 219,760 MAC/image. All six tiny models and both hybrid workflows completed.

## Tiny dense controls

| Configuration | Validation | Official test | Total parameters | MAC/image |
|---|---:|---:|---:|---:|
| tiny5-direct | 97.93% | 97.94% | 4596 | 49596 |
| tiny10-direct | 98.69% | 98.76% | 10234 | 107088 |
| tiny20-direct | 99.09% | 99.07% | 19326 | 219920 |
| tiny20-distill | 99.08% | 99.13% | 19326 | 219920 |
| tiny5-distill | 98.12% | 98.07% | 4596 | 49596 |
| tiny10-distill | 98.91% | 98.96% | 10234 | 107088 |

## Evidence

JSON snapshots store exact final log numbers, with per-class arrays omitted to keep the checkpoint compact; full logs and artifacts remain linked in the [research plan](../overnight-99.md). Preprocess screening records exact logged summary lines. No official-test-based promotion. Further 28×28 continuations, full-data, genetic-selection and preprocessing runs remain active.
