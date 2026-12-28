# MNIST overnight — 20:20 UTC checkpoint

All 12 exact 100k continuations (6 per resolution) are complete. 28×28 validation: cap24 87.7/89.9%; cap96 87.3/90.8%; no hidden 88.8/89.1%. All 12 full-data 10k screens also completed. Validation-select chose 14×14 fan-in 24, 3000 sample batches (88.85/89.69% validation). Both 100k full-data extensions are running.

Genetic selection screens: 28/38 success, 2 in progress, 8 queued. Preprocessing: all 14 paired screens, selection and both raw-pixel 100k controls completed; both deskew-HOG 100k continuations are running. Four more long jobs remain queued. Each is validation-only until the prespecified final test.

Tiny10 distilled gradient-pruned k16 achieves **99.01% official-test accuracy with 10,154 total parameters**, including encoder, and 107,008 theoretical MAC/image. Tiny20 distilled genetic k16 classifier gives 99.11% at 19,166 total parameters; gradient-pruned k16 99.19% with identical total. See exact existing evidence-1950-52367795819.json.

The illustrated book now has figures 19–23 produced by `docs/book/plot_overnight.py` from exact archived data. 27 pages, 25 illustrations, A4. Interim edition prepared; final experiment findings to follow. No merge.
