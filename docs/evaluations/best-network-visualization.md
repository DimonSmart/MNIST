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


## Hidden paths only

The [filtered graph](best-network-hidden-paths.svg) displays the exact same
genome with 198 direct input-to-output connections omitted. Of the original
217 links, 19 remain visible: 12 input-to-hidden, one hidden-to-hidden and six
hidden-to-output. Only 11 unique HOG features feed the hidden path. Outputs
0, 2, 4, 7 and 9 have no hidden input; outputs 1, 3, 5, 6 and 8 combine
direct linear input weights with nonlinear hidden paths. N356 feeds N232,
which contributes to digits 3 and 8. This is a visualization filter, not an
ablation or a new training result.

To regenerate: `dotnet run -c Release --project src/Mnist.Cli -- visualize --output runs/hog-one-hour --hide-direct`.
