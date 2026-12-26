# Coding agent instructions for nirs4all

## Locate the change

Start with [Contributing](CONTRIBUTING.md) and the [architecture](docs/source/developer/architecture.md).
Preserve existing edits and work on a topic branch from the requested base.
[run.py](nirs4all/api/run.py) receives the recipe and the dataset, and
[core_run.py](nirs4all/api/core_run.py) writes the recipe for Core. nirs4all-io reads the dataset and writes
its record: a rule about rows, names, targets or groups belongs there. Core runs the folds, the
search and the selection, and calls [the hosts](nirs4all/hosts) to fit the operators of
Python libraries. A change of a fold, a score or a file belongs to its owner, and not
to this repository.

`nirs4all.run([KFold(3), Ridge()], (X, y))` returns a `RunResult` with one validation row
for each fold. A recipe that Core does not run raises `UnsupportedRecipe`, which names
what to change. Nothing else may run it.

## Implement and verify

Fit each operator on the training rows of its fold only. Compare the values with the
library itself, for example with scikit-learn on the same rows, and check that a `.n4a`
file predicts the same values. Preserve the origins and the licenses of the fixtures.
Follow [development](docs/development.md) and the [test guide](tests/README.md). With
Python 3.11 or later and the compatible owner packages installed in a virtual
environment, run

```sh
python -m pip install -e ".[dev]"
python -m pip install -r requirements-test.txt
ruff check .
mypy nirs4all
python -m pytest tests/regression
python -m pytest tests/unit tests/integration
(cd examples && ./run.sh)
```

For a change of an `n4m` operator in a recipe, run the
[Core comparison](https://github.com/GBeurier/nirs4all-core/blob/main/tests/parity/catalog/README.md)
with [the Python runner](tests/parity/catalog_runner.py) and the matching library.

## Prepare and open the PR

Review the complete diff, run `git diff --check` and prepare a focused
English commit. Record the issue, behavior, migration impact, checks,
versions, fixtures and skips in the [PR template](.github/PULL_REQUEST_TEMPLATE.md).
For an authorized PR, specify the remote, base and head. Keep credentials,
build products and generated workspaces out of Git. Documentation alone
does not authorize a tag or release.
