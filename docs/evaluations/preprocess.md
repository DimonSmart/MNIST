# Deterministic image features: pure evolutionary DAG

The `--features` argument is fixed in a checkpoint. Default raw processing is unchanged. All new transforms use just one image's intensities, not labels, learned filters, or dataset statistics. Each graph still uses variable fan-in and purely evolutionary weight/structure mutation. The dense MLP baseline, if shown, receives the same features and is a distinct SGD comparator.

- `center`: normalize original 28×28 pixels, translate the center of mass to the image center (bilinear interpolation, zero outside image), then average-pool to resolution 14 or 28.
- `deskew`: additionally shear horizontally using cross moment / y variance, with the shear bounded to [-1,1].
- `hog`: compact unsigned gradient histogram, 7×7 disjoint 4×4 pixel cells × four angle bins = 196 inputs, linear interpolation between orientation bins and L2 cell normalization. Flat cells stay zero. Requires resolution 14 (the synthetic feature vector is **not** a 14×14 image).
- `deskew-hog`: moment correction before computing the same HOG descriptor.

Feature computation runs once per image during data loading; each final held-out evaluation reports input-pipeline milliseconds per image (including normalization, feature creation and allocation) separately from the graph evaluator. For embedded inference sum the two as an approximate measured pipeline latency; wall CPU timings and JIT/cache effects matter. HOG uses 784 gradient locations, 49 local histogram normalizations, 196 output floats, plus temporary normalized pixels; deskew adds moment computation and 784 bilinear samples. These costs are not encoded in the graph's active link/neurons; no learned features or weights are hidden outside the model.

Workflow matrix: raw/center/deskew/HOG/deskew-HOG at 196 inputs, and raw/deskew at 784 inputs, two paired seeds, 10,000 generations on same 6000/1000 split with fixed sigmoid/sum, max fan-in24, max hidden512, max links2048 and same mutation params (.08/.28). Validation macro F1 selects the two leading transformed feature/resolution pairs plus raw14 control to resume to 100,000 or time limit of 90 minutes per continuation. Additional full-data 50k/10k matched pair (best transformed and raw14, seed 98765) uses 20k budget or 90 minutes. All held-out official test results are evaluated only after selection: best small-data validation configuration and raw14 control, plus both full-data prespecified cases. Training set and official test files remain disjoint. No official test metrics are read by the selection scripts. Report actual completed generations if time cap stops before target. Two jobs parallel per phase, checkpoints and artifacts retained.

```sh
dotnet build Mnist.slnx -c Release
dotnet run --project src/Mnist.Cli -c Release --no-build -- train --features deskew-hog --resolution 14 --output runs/deskew-hog --seed 98765 --train-count 6000 --validation-count 1000 --population 96 --batch-size 750 --max-hidden 512 --max-links 2048 --max-fan-in 24 --activation sigmoid --aggregation sum --weight-step 0.08 --large-weight-step 0.28 --generations 10000 --validation-only
```

Validation-only screen and exact replay are separate from the learned convolution feature/gradient optimization experiments. Result summaries and progress are on the workflow artifacts; no claim of 99% or stronger architecture before actual held-out metrics.
