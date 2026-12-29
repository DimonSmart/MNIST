# MNIST overnight — 21:20 UTC checkpoint

All 8 proportional 28×28 screening jobs finished (two seeds each, 10k). Original 14×14 fan-in 24/H512 mean 88.30%, 229 links. Original 28×28 mean 86.55%, 264.5 links.

| New 28×28 condition | Mean validation accuracy | Mean active links | Mean active neurons |
|---|---:|---:|---:|
| Larger caps only | 86.55% | 264.5 | 20 |
| Scaled start/fan-in | 87.90% | 373 | 13 |
| Scaled start + 1/4 penalty | 87.05% | 497.5 | 18 |
| Scaled linear | 86.70% | 476.5 | 10 |

The capacity-only results exactly reproduced original 28×28 control, so caps were not binding. Enlarging starting fan-in and per-neuron cap improves mean by 1.35pp, not enough to beat same-size 14×14 control; observed links still 1.63× the 14×14 control rather than 4×. Lowering penalty raises actual links but reduces accuracy. Best by mean validation F1 is scaled-start; two 100k continuations active.

All deterministic preprocessing jobs complete; true **full data deskew-HOG 97.41% official test, P97.3918 R97.3999 F1 97.3926, 16 nodes/208 links after 20k** (50k training, 10k validation). Matched full-data raw 88.72%, 13 nodes/241 links, 20k; same training seed. Two small split deskew-HOG 100k official tests 96.56%/97.04% (200/204 links). Matched raw seed45678 88.48%,252 links. The 97.41% model's preprocessing time 0.013504 ms/image plus graph inference 0.002775 ms/image on CPU; preprocessing not free. Dense MLP with same full-data features scored98.51%. All 38 genetic algorithm screens success and selection done; selected wide-output and exploit 14, anneal28, six exact resumes underway. Full-data selected overall raw-pixel pair still running.

New long HOG workflow 52388043674, source SHA 9e0a43c802fb0850c03c8e864d6049e9417f8b85. Two 50k-data deterministic HOG runs target 1M or four hours (98%-oriented), exact 20k validation checkpoint for seed98765 and fresh seed45678. Two wider/low-penalty 100k or 90-minute cases. No new test-based selection; final test after fixed budget. Source report [hog-long.md](https://github.com/DimonSmart/MNIST/blob/9e0a43c802fb0850c03c8e864d6049e9417f8b85/docs/evaluations/hog-long.md).
