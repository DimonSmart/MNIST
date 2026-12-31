# Raw 28×28 overnight experiment evidence

This is the measured artifact-level dataset for the 29–31 December research.
It records individual runs, not interpolated chart points. All rows use direct
784-pixel input and the disjoint 50,000 training / 10,000 validation split;
the official 10,000-image test is evaluated only on frozen checkpoints.

- `artifacts.json`: GitHub run ID, artifact ID, and original artifact name.
- `hourly-results.csv`: one record per verified hourly or frozen-final artifact.
  Accuracy, precision, recall and F1 are fractions (multiply by 100 for percent).
  Empty test or shift metrics mean not measured, not zero. Each final row may
  repeat the corresponding validation-only hour; do not count as additional
  training. `hours` is rounded from cumulative wall time; exact seconds are retained.
- `test-per-digit.csv`: per-digit precision, recall, F1 and confusion counts from
  frozen official test runs; join by artifact ID.

A shifted result is the mean accuracy in the four axial directions at the
specified pixel distance; exposed pixels are zero-padded. Model size counts
reachable active neurons and links, not allocated population storage. Training
and checkpoint generations include exact ancestry; a fork is not a fresh run.
Historical artifacts can expire, so the CSVs preserve the actual summary
metrics independently of GitHub artifact retention.

Retrieve a raw artifact at
`https://github.com/DimonSmart/MNIST/actions/runs/<run_id>/artifacts/<id>`.
The inner `result.zip` contains the complete checkpoint for continuation.
