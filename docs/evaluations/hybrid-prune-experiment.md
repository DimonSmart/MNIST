# One-shot pruning and retraining of expanded hybrid DAGs

This is a distinct, gradient-trained DAG compression experiment. Start from the
exact validation-selected, trained expanded graph (not a CNN), and its matching
immutable 10,000-generation evolution checkpoint. The expanded source checkpoint
stores the SHA-256 of that original checkpoint. The CLI verifies SHA, seed,
resolution, train/validation counts, augmentation, and reproduces the expanded
model's validation loss and correct count before pruning. This ensures source
and retraining use the exact same 50k training / fresh 10k validation split,
reserved outside the 7k images originally used to select the evolutionary graph.

## Prespecified comparison

Four expanded-small sources: 14×14 and 28×28, seeds 98765 and 45678, each 128
added ReLU cells and 64 raw-pixel inputs per added cell. Use the best validation
checkpoint from the earlier hybrid job. The original source artifacts are
untouched. Each condition starts independently from that same graph:

- 100% retained, no topology edits. Reset Adam moments and continue training
  for 30 epochs as a matched control for extra training.
- 50%, 25%, and 10% of the original active connection count requested by global
  magnitude pruning (rank by absolute original weight).
- 25% random-pruning control, deterministic RNG and same requested link budget.

Protect at least one incoming edge per originally reachable neuron, then choose
remaining links globally. Drop any hidden neuron newly unreachable from the
outputs. Node IDs, activation, retained weights, bias and output order remain
unchanged. Actual active links can be below the floor of original active links
times retention fraction because some cells become unreachable. Report actual
links, neurons and requested budget; do not pretend allocated links are all used.

All conditions reset Adam moments (including the no-prune control), retrain
with the same 30-epoch maximum, batch 128, learning rate .003, shift 1 pixel for
14×14 / 2 pixels for 28×28, same held-out split and 0.4h time cap. Select lowest
validation CE including the pruned pre-retraining epoch zero. Report validation
and once-per-prespecified-condition official test after selection. No test
result is used to choose pruning budget or source. Checkpoint each complete
epoch; incomplete epochs are discarded if time expires.

The wide 28×28 expansion follow-up waits for both 384 extra-hidden/196-input
source jobs. The one frozen source is chosen by minimum fresh validation
cross-entropy (smaller seed as deterministic tie break); the script never reads
official test scores for that selection. Report wide-source follow-up as
exploratory because these are distinct validation splits rather than paired
replications. Run the same five conditions plus 2.5% retained, to compare
roughly two thousand links with the original 79k-link graph. Results include
the source-selection.json evidence and exact checkpoint SHA.

The small-source jobs are paired across both resolutions and seeds; matrix
max-parallel 2, then one wide follow-up. Every per-condition artifact contains
summary.json, progress.csv, hybrid-checkpoint.json with Adam state, and
best-genome.json readable by GraphEvaluator. A real 50k/10k validation-only
preflight checks source reproduction (96.84% on 9,696 links) and one retraining
epoch within a 969-link target before enabling the matrix.

## Reproduce locally

Extract the original evolution result.zip and the matching expanded hybrid
artifact. Then:

```sh
dotnet build Mnist.slnx -c Release
dotnet run -c Release --project src/Mnist.Cli -- hybrid --source checkpoint.json \
  --mode pruned --prune-from hybrid-checkpoint.json --prune-fraction .25 \
  --prune-method magnitude --output runs/prune-quarter --train-count 50000 \
  --validation-count 10000 --shift 1 --epochs 30 --hours .4 --learning-rate .003 \
  --batch-size 128 --download-test
```

For 28×28 sources use shift 2. For continued optimization use exactly the same
source and configuration, increase the absolute epoch target, and leave
official test off until the next prespecified final evaluation.

99% is an experimental goal, not a claimed outcome. Do not equate CNN quality
with the quality of this graph or infer success from validation alone.
