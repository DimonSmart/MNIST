# Live best model and graph

The [SVG example](best-network-example.svg) is generated through the actual
`visualize` CLI command from a saved full-data deskew-HOG champion, not an
illustrative topology. Its source is Actions run
[52388043674](https://github.com/DimonSmart/MNIST/actions/runs/52388043674),
artifact `hog-long-base-resume-98765` (18104895306). The saved champion was
selected at generation 646,116 (the run finished at 647,553 generations).

- Validation accuracy **98.47%**, macro F1 **98.46%**.
- Held-out official test accuracy **97.60%** (from the matching final result).
- **6 hidden computation nodes + 10 digit outputs**, **217 active links**.
- 101 of the 196 HOG input features participate in the reachable graph.

The SVG draws the active calculation only. For the HOG feature numbering,
coordinates are zero-based cell (x,y) in the 7×7 grid and orientation is one
of 0°, 45°, 90°, 135°. Visual ranks are not a layer architecture. Direct
input-to-output connections are visible, as are the links through hidden
neurons. Hover over each edge to see the exact signed weight.
