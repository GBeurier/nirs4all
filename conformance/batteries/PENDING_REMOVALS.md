# Entries to remove with new binaries

These entries describe the binaries of the current candidate environment (Methods
ABI 2.31, and DAG-ML and Core builds older than the commits below). The sources
already contain the fix. Remove an entry in the same step as you install the
new binary. "Fails" says whether a test reports a forgotten entry.

| Needs | Entry | Remove | Fails |
| --- | --- | --- | --- |
| DAG-ML 94eb37f5 | `nirs4all/tests/batteries/third_party.json`, `scikit-learn.classifier.nodes.GaussianNB` | the entry (two cases: binary and three classes) | yes |
| DAG-ML c6caa6e3 and Core 7b66294 | `nirs4all/tests/integration/api/test_structural_hpo_classification.py`, `test_native_archive_returns_class_probabilities_on_new_rows` | the `xfail` mark | yes |
| Methods 4b797b6a9 (ABI 2.32) | `nirs4all/nirs4all/operators/augmentation/native.py`, `_BATCH_DEPENDENT` | the constant and the `or` that reads it | no |

The R and Octave authors have already taken out the entries that Core a27f176,
7c0a74e and 2c58379 closed; these edits of `hosts/r.json` and
`hosts/octave.json` were not committed when this list was written. Copy
`hosts/r.json` to `nirs4all-r/tests/fixtures/node_battery_r.json` with them.

## To regenerate, not to remove

With Methods ABI 2.32, `generate_nodes.py --check` fails until you run `--write`
and copy `nodes.v0.json` to `nirs4all/tests/batteries/pack/`. I compared the
result with the current file. It changes the ABI number and library hash, adds
the capability `batch_dependent` to `mixup`, `local_mixup` and
`spline_y_perturbations`, and adds two optional parameters, `scale_x` and
`scale_y`, to `sparse_simpls`. The 297 cases and the fixtures are identical.
It also writes the 45 `options` cases of the table `OPTION_VALUES`, which no host
has run yet. A host that refuses one needs its entry in `hosts/<host>.json`.

## Entries that stay

| Entry | Reason |
| --- | --- |
| `pls_cox` in `python.json`, `r.json`, `node.json` | needs a survival target contract |
| `on_pls ...@sources` in `python.json` | needs a Core binding for a block transformer over several sources |
| `spline_y_perturbations ...@batch` in `python.json` | needs Core support for augmented tables that differ by fold |
| `mixup`, `local_mixup`, `componentwise_boosting ...multitarget` in `python.json` | scope |
| `archive_refusals` in `node.json` | scope of the older `.n4a` route. An uncommitted Core changelog entry says that this route now accepts classifiers, augmenters, filters, splitters and fit inputs: run the Node battery again when it is committed |
| tolerances in `python.json` and `octave.json` | order of rows in a sum |

The `pending` gaps of the shared scenarios are listed in the scenario files.
