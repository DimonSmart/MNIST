# Proportional resolution/graph-capacity comparison

The original 14×14 versus 28×28 design holds connectivity capacity fixed. That tests a fixed budget for inference; it does not test whether higher-resolution input is useful at equal relative capacity.

Four paired seed conditions on 28×28 (seeds 98765,45678), 6,000 train / 1,000 validation, 96 population, 750 batch, 10,000 generations. All base settings match the original fan-in 24/hidden 512 case, except:

| Variant | Max hidden | Max links | Initial fan-in | Max fan-in | Link penalty |
|---|---:|---:|---:|---:|---:|
| Original 14/28 control | 512 | 2048 | 8 | 24 | 0.0001 |
| Capacity only | 2048 | 8192 | 8 | 24 | 0.0001 |
| Scaled start and fan-in | 2048 | 8192 | 32 | 96 | 0.0001 |
| Scaled start, normalized penalty | 2048 | 8192 | 32 | 96 | 0.000025 |
| Scaled linear control | 0 | 8192 | 32 | default | 0.0001 |

Linear control matches the previous no-hidden baseline except link cap and starting fan-in. Lower penalty separately tests whether per-edge penalty discourages a proportional graph. Caps are NOT actual sizes: compare *measured* active neurons, active edges, validation F1, training time and (only at official test) inference time. The unchanged mutation algorithm can still produce smaller graphs. Do not select by official test. Top variant by paired mean validation macro F1 (tie-break: mean active edges), then exact 100k or 90-minute resume for both seeds, with final official test evaluated once. Test timing, compute and memory costs are part of the comparison. Reference prior data in docs/evaluations/long-10000 and resolution-28-results. No merge.
