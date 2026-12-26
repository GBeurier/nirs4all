# Tests

`nirs4all` is the Python binding of nirs4all Core, with controllers and operators for Python libraries. Its tests
check what this repository owns: the public functions, the hosts of the Python libraries, the operators and the
documentation. The folds, scores, ranking, files and workspace belong to Core, DAG-ML, IO and Methods, and their
rules are tested there.

| Folder | What it checks |
| --- | --- |
| `unit/` | The modules of the package, one folder for each |
| `integration/api/`, `integration/pipeline/` | A recipe through `nirs4all.run`, `predict`, `explain` and `retrain`, compared with a direct calculation |
| `integration/parity/` | Recipes with the values measured with nirs4all 1.10, or with scikit-learn where 1.10 was wrong |
| `integration/io/`, `integration/data/`, `integration/augmentation/`, `integration/explainability/` | Reading a dataset, sample augmentation and explanations |
| `integration/examples/` | The recipes of `examples/` and of the documentation |
| `batteries/` | Each node of Methods and of the other Python libraries, with the values of its package |
| `conformance/`, `parity/` | The runners that the scenarios of Core and the campaign of Methods start for this SDK |
| `regression/` | Defects that came back once |
| `e2e/` | Files exchanged with the other languages |
| `fixtures/` | Shared data |

```bash
python -m pytest tests/unit
python -m pytest -n 4 tests/integration/pipeline
```

A test calls a public function and compares its result with a number that does not come from this package. A recipe
that Core refuses gives `UnsupportedRecipe` or a `ValueError`: test the refusal only if its message helps the user.
Do not copy a rule of an owner here to test it again.

The hosted runs use the CPU (`-m "not gpu"`) with `requirements-test.txt`. `CI.yaml` runs them for each
change without the folders `integration/api`, `integration/pipeline`, `integration/parity` and `e2e`, and `tests-full.yml` runs all of `tests/` in shards each night.
