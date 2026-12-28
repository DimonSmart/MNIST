# Hybrid sparse DAG: train topology by evolution, weights by Adam

This is a distinct research track, not a pure genetic result. The source
is the exact champion saved after 10,000 evolutionary generations. Native C#
SparseAdam differentiates the reachable ordered DAG and updates only its
numerical weights and biases with mini-batch Adam. The original model and its
checkpoint are not altered. The trained graph can be exported as a regular
Genome and evaluated by GraphEvaluator without an optimizer.

- Forward calculation follows the production evaluator, including the
  pre-activation clamp, sum/mean/max/min aggregation and all six activations.
  For tied extrema choose the first incoming edge as a valid deterministic
  subgradient. The clamp derivative is zero at and beyond its saturated
  boundaries. Parameters remain in the native graph's permitted [-8, 8] range.
- Each exact topology gets an evolved-weight start and a random-weight start.
  The latter isolates whether the topology alone is useful; do not compare a
  dense network masquerading as the same graph.
- Small split: exact original 6k/1k split and original champion validation
  reproduced before training. Full split: 50k training and 10k **new**
  validation, reserved from examples outside BOTH historical topology train
  and validation sets. All prior topology examples belong to training, no
  search information is allowed to leak into the fresh full validation.
- Best checkpoint selected by validation cross-entropy, not official test.
  The official test is evaluated once per predeclared completed or time-bounded
  configuration after selection. Never choose topology or hyperparameters by
  official test results. Report each seed separately and paired averages.
- Expanded graph is explicitly a different topology: original edges retained,
  extra ReLU nodes with random raw-pixel inputs, added edges to each output,
  translated training images (zero-padded whole-pixel translation). This tests
  whether the original compact capacity rather than the optimizer is the
  bottleneck. Report actual active and allocated nodes/links; do not call
  the expanded network a pure evolved graph or imply it is smaller than the MLP.
- Every completed epoch atomically retains current graph, best graph, Adam
  moments and step, configuration and source checkpoint SHA, RNG epoch stream,
  and English-column progress.csv. Time limits or cancellation discard the
  incomplete epoch. Repeating the exact command resumes from the checkpoint.

The workflow contains six fixed topology jobs (compact sigmoid fan-in 24 on
both resolutions/seeds and one no-hidden control per resolution). Each runs
four matched cases for small/full train and original/random weights. Six
expanded jobs compare 128 extra hidden/64 inputs (14×14 and 28×28, two seeds)
and a wider 384/196 variant (28×28, two seeds). All matrix jobs are limited
to two runners in parallel; fixed conditions stop at 60 small or 40 full
epochs or 0.45h each, expansion at 60 epochs or 1.3h. The CLI smoke validates
real training and exact epoch-boundary resume before the matrix begins.

## Reproduce

Build the solution. Download the matching source artifact from the 10k Actions
run (14×14: 52355282845 or 52354709534; 28×28: 52359968650), extract its
result.zip, then:

```sh
dotnet run -c Release --project src/Mnist.Cli -- hybrid --source checkpoint.json --output runs/hybrid-small --mode evolved --epochs 60 --hours .45 --batch-size 128 --learning-rate .01 --download-test
dotnet run -c Release --project src/Mnist.Cli -- hybrid --source checkpoint.json --output runs/hybrid-full --mode evolved --train-count 50000 --validation-count 10000 --epochs 40 --hours .45 --learning-rate .01 --download-test
dotnet run -c Release --project src/Mnist.Cli -- hybrid --source checkpoint.json --output runs/hybrid-expanded --mode expanded --extra-hidden 128 --extra-fan-in 64 --shift 1 --train-count 50000 --validation-count 10000 --epochs 60 --hours 1.3 --learning-rate .003 --download-test
```

Change `--mode random` for the same-topology weight-init control. Use distinct
output directories for distinct configurations. For expanded 28×28 set
`--shift 2`. For continued training keep the same source and config, raise
the absolute epoch target and set an additional time budget; omit
`--download-test` until the prespecified final comparison.

The target of 99% is aspirational. No quality result is claimed until the
workflow produces the actual validation and official test measurements.

## Prespecified unchanged-source official controls

The separate `MNIST unchanged source champion held-out controls` workflow evaluates six exact source checkpoints (same cases as the six fixed-topology hybrid jobs) at their already-completed 10,000 generations on official test. It asserts the genome and population did not change. This gives a held-out pure evolutionary control for each fixed gradient condition without any new selection on the test. The original source archives remain immutable.
