# Original MNIST data verification and batch coverage

Checked on 2026-12-29 against the canonical CVDF mirror
(`https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz`
and `train-labels-idx1-ubyte.gz`). The legacy repository gzip containers were
recompressed, so their compressed hashes differ. **The complete decompressed
IDX byte streams are byte-for-byte identical** to the downloaded canonical
files, including the headers, every pixel and every label.

| IDX file | Decompressed size | SHA-256 |
| --- | ---: | --- |
| Images | 47,040,016 bytes | ba891046e6505d7aadcbbe25680a0738ad16aec93bde7f9b65e87a2fc25776db |
| Labels | 60,008 bytes | 65a50cbbf4e906d70832878ad85ccda5333a97f0f4c3dd2ef09a8a9eef7101c5 |

The actual `MnistDataset.Load` and `Split(50000, 10000, 28, 98765, Raw)`
read 60,000 images of 28×28 and labels, allocate disjoint 50,000 training
and 10,000 validation samples, each with 784 input values. Test data
(10,000 different images) is separate and verified before final evaluation.

The following is measured by invoking the actual `Evolution.Batch` on
the actual 50,000-sample training split using seed 98765, and counting
distinct sample references across each generation. It is not a theoretical
sampling curve.

| Generations | Distinct images seen (batch=750) | Coverage |
| ---: | ---: | ---: |
| 1 | 750 | 1.500% |
| 10 | 7,022 | 14.044% |
| 50 | 26,462 | 52.924% |
| 100 | 38,950 | 77.900% |
| 200 | 47,561 | 95.122% |
| 300 | 49,457 | 98.914% |
| 500 | 49,982 | 99.964% |
| 700 | 49,999 | 99.998% |
| 1000 | 50,000 | 100.000% |

Coverage means that the search has evaluated each example at least once
across generations, not that every candidate sees every example. Each
generation ranks all candidates on its current batch and measures the top
three on the entire 10,000-image validation set, so a larger batch may
reduce ranking noise but does more work per generation.

## Earlier comparison (separate configuration)

From [full-data study run 52364959730](https://github.com/DimonSmart/MNIST/actions/runs/52364959730),
28×28 raw pixels, fan-in limit 24, initial fan-in 8, max-links 2048,
both seeds at the same 10,000-generation budget:

| Batch | Seed | Validation accuracy | Wall seconds |
| ---: | ---: | ---: | ---: |
| 750 | 45678 | 86.09% | 253.20 |
| 750 | 98765 | 85.91% | 394.44 |
| 3000 | 45678 | 86.23% | 778.60 |
| 3000 | 98765 | 86.78% | 1143.75 |

Means: 86.00% vs 86.505%, but the larger batch costs about three times as
much at fixed generations. That result does not determine the winner at
equal elapsed time with the new wider starting topology. The fresh
three-hour runs hold the seed, limits and all other settings constant and
vary only batch size. Test data does not influence comparison or selection.
