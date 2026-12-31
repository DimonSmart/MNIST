# MNIST — evolving sparse neural graphs

An experiment in evolving the **structure** of a digit recognizer: individually connected neurons, arbitrary upstream connections and variable fan-in, not predefined hidden layers. Genetic search changes weights, biases, activation functions, links and hidden neurons. The graph has ten classifier outputs and grows from minimal topology.

The goal is to investigate accuracy **versus active computation**, not assume that evolutionary search is better than gradient descent. The runner trains an ordinary dense ReLU MLP baseline on the same split and compares it with the evolved graph. The prior .NET Framework 4.5.2 project, including its dataset and TSM example, is preserved under `legacy/`.

## Run locally

Requires the .NET 10 SDK. Windows, Linux and macOS: from the repository root,

```bash
dotnet run -c Release --project src/Mnist.Cli -- train --output runs/first --generations 1000 --workers 0 --download-test
```

The train images and labels already exist in `legacy/Mnist/`. The optional explicit download fetches the canonical 10,000-image MNIST test set from the Google mirror and checks SHA-256. It is not used by evolution or model selection. No test metrics are claimed without those exact files. Download can be done at the end of training, so an offline machine can complete training and validation. If needed, put the two unmodified official gzip files in `data/test` or use `--test-dir PATH`. No GPU is required.

The console shows every generation: batch training accuracy, champion validation accuracy, macro-precision, macro-recall, macro-F1, adjacent MLP baseline validation metrics, active nodes/links, and generation time. Each digit has its own precision/recall/F1 in the checkpoint and final test report. Every generation also records actual population min/mean/max hidden neurons, allocated and active connections, and counts of mutated offspring that increased/decreased hidden-node or link counts relative to their parents. Classes with zero predicted/actual support use zero for undefined precision/recall. The macro average gives every digit equal importance; overall accuracy is reported separately.

### Pause, continue, and share results

Press **Ctrl+C**: the runner discards any incomplete generation and saves the last completed state. Every 100 completed generations or 60 elapsed seconds (whichever is reached first at a generation boundary), and on normal exit/cancellation, it atomically replaces the checkpoint and results archive.

```bash
dotnet run -c Release --project src/Mnist.Cli -- resume --output runs/first --generations 5000 --workers 0 --download-test
```

For a day-long run use a wall-clock budget and sampled progress, rather than a guessed generation count:

```bash
dotnet run -c Release --project src/Mnist.Cli -- train --output runs/day --hours 24 --workers 0 --report-every 1000 --checkpoint-every 10000 --checkpoint-seconds 300 --weight-step 0.08 --large-weight-step 0.28 --validation-only
```

`--hours 168` is a seven-day budget. Time is checked at completed generation boundaries; a time-limited run saves a paused checkpoint without evaluating the official test. Resume with another time budget or the completed generation as the target and `--download-test` to finalize. `--report-every` samples the retained trajectory while always keeping the latest completed generation; it can change on resume. This keeps checkpoints manageable across millions of generations.

The target generation is absolute, not additional. Resume reads the saved training settings and checksum; worker count, save intervals and final target can change. If the original files were moved, supply `--data-dir PATH` again; a changed dataset is rejected. Re-selecting parameters after looking at official test results invalidates an unbiased comparison; use `--validation-only` for interim runs and report test only after fixing your final protocol.

Send **`runs/first/result.zip`** for analysis, even during a long run after a checkpoint. It contains:
- `checkpoint.json`: the complete next population, selected graph, baseline, settings, per-generation seed basis, metrics and progress. Sufficient to resume.
- `best.json`: champion and validation metrics.
- `baseline.json`: trained dense baseline, selected using validation.
- `progress.csv`: trajectory including macro P/R/F1, size, baseline and time.
- `summary.json`: machine-readable config, data hashes, runtime and quality/complexity/timing; official test metrics and per-class data only when verified.

### Full original-resolution initial experiment (raw 28×28)

Start from a fresh population with all 784 original pixel inputs available.
There is no image centering, deskew, pooling, HOG, CNN or other feature
engineering. The only representation change is scaling intensity bytes to
floating-point values in [0,1]. Each neuron evolves its own sparse links
from the input pixels and preceding hidden neurons. The initial population
uses 32 randomly selected pixel inputs per output (4× the 14×14 fan-in),
with no initial hidden neurons; hidden topology grows by mutation.
50,000 training and 10,000 validation images are disjoint; each generation
uses a deterministic fresh batch of 750 or 3000 training images and validates the
best candidates on all 10,000 validation images. The separate conventional
baseline is a comparison, never a feature extractor for the evolved graph.

Fresh three-hour run with a batch of 3000, using all logical CPU cores (one line in PowerShell,
bash or CMD):
```bash
dotnet run -c Release --project src/Mnist.Cli -- train --output runs/raw28 --hours 3 --features raw --resolution 28 --train-count 50000 --validation-count 10000 --seed 98765 --population 96 --batch-size 3000 --initial-fan-in 32 --max-hidden 512 --max-links 8192 --max-fan-in 96 --activation sigmoid --aggregation sum --weight-step 0.08 --large-weight-step 0.28 --link-penalty 0.0001 --workers 0 --report-every 1000 --checkpoint-every 10000 --checkpoint-seconds 120 --visualize-best --validation-only
```

Continue the **same experiment** for another three hours, even after
Ctrl+C or restarting the computer:
```bash
dotnet run -c Release --project src/Mnist.Cli -- resume --output runs/raw28 --hours 3 --workers 0 --report-every 1000 --checkpoint-every 10000 --checkpoint-seconds 120 --visualize-best --validation-only
```
All genotype/search settings and the exact population are read from
`checkpoint.json`; no new seed, topology or training data is selected.
Use a new folder for a new experiment, not `train` over the existing run.
When you have chosen a final stopping generation N, run
`resume --output runs/raw28 --generations N --workers 0 --visualize-best --download-test`
to evaluate the frozen champion once on the held-out official test.

The [raw28 workflow](.github/workflows/raw-28-initial.yml) runs a paired
comparison of batches 750 and 3000 in parallel, three sequential one-hour
segments per case with exact resumption. It uploads a recoverable ZIP after
each hour and only then evaluates each frozen champion. All other settings
are the same, including seed, split and time budget. Use a separate output
folder and change only `--batch-size 750` to reproduce the comparison locally.
Uploads are available for 30 days. See [dataset identity and measured
coverage](docs/evaluations/raw28-dataset-verification.md).

### Watch the best network while training

The run maintains a live `best.json`: the first improvement starts a 60-second
window, subsequent improvements replace the pending candidate, and the latest
best is atomically saved when the window expires at a generation boundary.
Unchanged or worse models do not rewrite it. Completion, Ctrl+C and a time
limit flush immediately. The selected model follows the existing validation
loss + link penalty; official test data does not affect the selection.

Add `--visualize-best` to `train` or `resume` to also refresh
`best-network.svg` alongside every saved live champion. It is a standalone
SVG, with used inputs on the left, reachable hidden neurons in the middle and
digit outputs on the right. Positive weights are blue, negative weights are
red/dashed, line width encodes magnitude, and exact values are available on
hover. The input labels distinguish pixel positions and HOG cell/orientation.
The layout columns are only for display, not network layers. See the [real 16-neuron example](docs/evaluations/best-network-visualization.md).

```bash
dotnet run -c Release --project src/Mnist.Cli -- train --output runs/hog-visual --features deskew-hog --resolution 14 --hours 1 --workers 0 --visualize-best --validation-only
dotnet run -c Release --project src/Mnist.Cli -- visualize --output runs/hog-visual
```

The second command reads the last saved `best.json` and creates
`best-network-view.svg` without loading MNIST or stopping the trainer.
Add `--hide-direct` to that command to create `best-network-hidden-paths.svg`:
a display-only view retaining all hidden-neuron paths and all ten digit
outputs while omitting direct input-to-output edges and now unused inputs.
Gray output cards indicate no hidden input; green cards have nonlinear paths.
The full graph and trained model remain unchanged. The
separate name avoids overwriting the continuously refreshed SVG. On resume,
the best model on disk is never downgraded by an older checkpoint. The live
snapshot can therefore be ahead of or briefly behind the checkpoint; the
archive's `best.json` always matches the archive's checkpoint. At graceful
exit with `--visualize-best`, the result archive also includes the matching
`best-network.svg`.

The ZIP and checkpoint are atomically replaced in the output directory. In case of power loss, the most recent complete checkpoint is authoritative. A lock prevents two processes from modifying the same run. Baseline training is done once; if interrupted before its initial checkpoint, resume repeats it deterministically. No external service or cloud is necessary for inference and training.

### Experiment controls

- `--seed 12345 --resolution 14 --train-count 10000 --validation-count 2000`: reproducible disjoint stratified partition. Use `--resolution 28 --train-count 55000 --validation-count 5000` for full-resolution, full training/validation.
- `--population 128 --batch-size 1000 --initial-fan-in 8 --max-hidden 128 --max-links 2048 --link-penalty 0.0001`: pure evolutionary search. All candidates share the same batch per generation; selection uses evolving training cross-entropy, retained champion is chosen by validation cross-entropy + link cost, not by test accuracy.
- `--weight-step 0.22 --large-weight-step 0.8 --weight-edit-divisor 12 --structure-rate 0.65`: tune the normal/occasional weight perturbation, number of edits per child (links divided by divisor), and probability of a structural mutation.
- `--max-fan-in N`: optional upper bound on the number of inputs per neuron (including outputs), independent of hidden-neuron and total-link caps; recorded population fan-in telemetry when enabled.
- `--activation mixed|extended|linear|tanh|relu|leakyrelu|softsign|sigmoid`: choose a fixed hidden activation or let evolution select among the original three (mixed) or all six (extended).
- `--aggregation sum|mean|max|min|mixed`: choose how hidden neurons combine signed weighted inputs; mixed lets evolution change the aggregation per hidden node. Outputs always use sum and linear activation. The default retains the original behavior.

- `--baseline-hidden 32 --baseline-epochs 8`: conventional gradient-trained MLP, or zero hidden for softmax logistic classifier.
- `--workers 0` uses available logical CPU cores; 1 is sequential. Try 4 or 8 and compare. `--checkpoint-every 100 --checkpoint-seconds 60` control periodic snapshots.

Seed streams are deterministic per generation, fitness workers evaluate isolated state without random draws, and the same population/data produces identical scores and ranking across worker counts. Changing resolution or search settings requires a new run directory. The experiment is pure evolutionary optimization of graph topology **and weights**; hybrid weight learning is a separately testable idea, not silently used in the evolved model.

## External reference

[Kaggle Digit Recognizer](https://www.kaggle.com/competitions/digit-recognizer/data) uses a separate 28,000-image test set and accuracy as its competition metric. A [published notebook author's report](https://www.kaggle.com/competitions/digit-recognizer/discussion/523227) gives **99.50%** public accuracy for a CNN. We display this as an external orientation only, not a verified leaderboard rank or a directly comparable test result; precision, recall and F1 were not published there. The adjacent local MLP uses the same split/resolution as the evolved graph, so all four metrics are directly comparable. Published and local training budgets are not equal.

## Development

```bash
dotnet build Mnist.slnx -c Release
dotnet test Mnist.slnx -c Release --no-build
dotnet run -c Release --project src/Mnist.Cli -- benchmark --population 128 --train-count 3000 --validation-count 500 --batch-size 2000 --workers 4
```

Source: `src/Mnist.Core` graph, genetic search, data, metrics, baseline, checkpoints; `src/Mnist.Cli` command line and results; `tests/Mnist.Tests` correctness/reproducibility. IDD project intent: `.idd/intent/`. Existing code in `legacy/` remains available for archaeology, not used by the new solution.

## Structure sweep

To compare initial fan-in, hidden-node caps and connection caps using paired seeds on the same train/validation partitions:

```bash
dotnet build Mnist.slnx -c Release
python experiments/structure_sweep.py --generations 1000 --workers 4
```

The Python 3 helper runs the actual CLI, records the complete per-run checkpoint/trajectory and writes a CSV with quality, complexity, timings and mutation counts. It keeps official test data out of model selection. Use `--case wide-start --generations 5000` to extend selected cases using their saved checkpoints; each budget has a separate summary CSV. See [structure sweep results](docs/evaluations/structure-sweep.md) and [initial experiments](docs/evaluations/first-modern-run.md) for actual measured results and limitations.

## Illustrated essay

[Нейросеть без этажей (Russian, with English figures)](docs/book/mnist-neural-graph.md) explains the idea, measurements and microcontroller hypothesis. See [PDF rendering instructions](docs/book/README.md).

### Reproduce the raw28 research continuations

The current CLI understands checkpoints from the December raw28 experiments.
The following settings remain explicit so an experiment can be reproduced without
changing the defaults of earlier experiments:

- `--elite-fraction 0.20`: keep the highest-ranked 20% each generation.
- `--neuron-birth split|parallel`: split-link or parallel hidden-neuron birth.
- `--local-radius 1`: bias new direct pixel links toward neighboring pixels,
  while retaining global proposals. Zero disables locality without consuming
  additional random numbers.
- `--training-shift-pixels 1`: translate approximately half of each training
  batch by a random nonzero offset in the specified square. Validation remains
  unmodified. Zero disables augmentation.
- `--accuracy-weight 0`: optional additional fitness term for classification
  error; the default retains validation loss plus active-link penalty.
- `--aggregation sum|mean|max|min|absdiff|product|mixed|extended`: the
  chosen input aggregation, independently of the activation function.

A GitHub Actions artifact is an outer ZIP that may contain another
`result.zip`. After downloading, extract the inner archive into the output
folder so `checkpoint.json` is directly inside it (not in a nested folder).
Then run:

```bash
dotnet run -c Release --project src/Mnist.Cli -- resume --output runs/restored --hours 1 --workers 0 --report-every 1000 --checkpoint-every 10000 --checkpoint-seconds 120 --visualize-best --validation-only
```

Evaluate shift sensitivity of an already selected raw28 champion without
training or changing its checkpoint:

```bash
dotnet run -c Release --project src/Mnist.Cli -- shift-test --output runs/restored --download-test
```

The output `shift-test.json` includes the clean official result and four
horizontal/vertical translations at each distance of one, two and three
pixels, with zeros filling the exposed edge. Report these separately from
validation and clean test accuracy.
