# Cross-language parity

## File exchange before release

Run `make test-workflow-parity` with the [installed clients](../tests/parity/workflows/README.md).
The [exchange](../conformance/archives/exchange.py) uses the recipes and inputs of
the shared scenarios. Each writer fits once. A fresh process for each reader
opens a copy in a different folder. A missing client, a skipped observation,
a changed value or an unexpected refusal fails the run.

Python, R, Octave and JavaScript in Node each write the following seven cases.
All four read every file, including their own.

| Scenario | What the reader must recover |
| --- | --- |
| `native.y_processing.pls_two_targets` | Both targets in order and in their original units |
| `native.classification.text_classes` | Labels and class probabilities |
| `native.stack.new_rows.mean` | Stack predictions for new rows |
| `native.sources.named` | Predictions after matching named sources and rows |
| `native.multimodal.ragged` | Predictions from the saved multimodal JSON model |
| `native.workspace.shared` | Stored out-of-fold predictions and scores |
| `native.model.folder` | Scores and predictions from the experiment's model |

The first four models are exported as `.n4a`. The workspace and experiment
are folders. Model predictions are compared with the writer's answers,
including sample and target names, with absolute tolerance `1e-12` for numbers.

Python also exports a scikit-learn classifier as `.n4a`. Python must reproduce
its labels. R, Octave and Node must inspect the file and explain that predicting
needs a Python host. A general failure to load the file fails the test.

This gives **116 reads** (7 × 4 × 4 + 4), including 87 between different
languages. Three of the 87 must refuse prediction. The JSON report records
the case, reader, package versions and differences for every read.

## Other checks

- The [shared scenarios](../conformance/README.md) check fits, splits, scores,
  refits and refusals against independent answers. The [node battery](../conformance/batteries/README.md)
  compares individual Methods operations, their use in recipes and their replay.
  Host declarations record the limits of each runtime.
- The [installed check](../tests/parity/workflows/README.md) also exchanges ONNX
  linear models between Python and Node and runs the [CLI controls](../tests/parity/catalog/README.md).
  The four-language exchange uses CPU execution in Node. Browser and MATLAB
  coverage must be measured separately.
- [Release files](../conformance/README.md#files-of-earlier-releases) start with
  SDK 1.11. The generator records the installed release's answers for future
  readers. The live exchange needs no stored archive.
