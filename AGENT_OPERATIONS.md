# Coding agent instructions for nirs4all

## Locate the change

Start with [Contributing](CONTRIBUTING.md) and the [architecture](docs/source/developer/architecture.md).
Preserve existing edits and work on a topic branch from the requested base.
[run.py](nirs4all/api/run.py) receives the recipe and the dataset, and
[core_run.py](nirs4all/api/core_run.py) writes the recipe for Core. nirs4all-io reads the dataset and writes
its record: a rule about rows, names, targets or groups belongs there. Core runs the folds, the
search and the selection, and calls [the hosts](nirs4all/hosts) to fit the operators of
Python libraries. Route a change of a fold, a score or a file to its owner.

`nirs4all.run([KFold(3), Ridge()], (X, y))` returns a `RunResult` with one validation row
for each fold. A recipe that Core does not run raises `UnsupportedRecipe`, which names
what to change. Nothing else may run it.

### Core and bindings

Read [Contributing](core/CONTRIBUTING.md), [Architecture](core/docs/ARCHITECTURE.md)
and [Compatibility](core/docs/COMPATIBILITY.md). Check remotes and local changes.
Preserve existing edits and work on a topic branch from the requested base.

- Trace Python calls from `nirs4all` through `bindings/python-native` and
  Rust `nirs4all::methods` into [the owner](core/bindings/rust/nirs4all/src/methods).
  The JS `nirs4all/methods/` adapters use `bindings/wasm-native`. R and Octave
  call `nirs4all-core-archive` for native workflows.
- Core admits Methods recipes, binds controllers and checks native state
  and replay evidence. Methods supplies numerical kernels. DAG-ML schedules
  folds, selection and generic replay. IO supplies aligned data. Core owns
  container storage and inventory. Reading a container does not authorize
  execution.
- Reproduce a projection with the synthetic
  [estimator pipeline](core/bindings/rust/nirs4all/tests/fixtures/methods/estimator_pipeline.json).
  A signed regressor projects successfully. Re-signing the same artifact
  with a classifier role must fail at both projection and pipeline load.

### R package

Read [Contributing](r/CONTRIBUTING.md) and the [guide](r/docs/README.md). Preserve existing edits and use a topic
branch from the requested base. Each function writes a request, calls the program of
[Core](core/README.md) through `.nirs4all_call()` in
[R/command.R](r/R/command.R), and gives its answer the types of R. Follow
`nirs4all_run()` in [R/run.R](r/R/run.R) to see one.

- A recipe, a fold, a score, a file or a chart is wrong: the owner is Core, DAG-ML or Methods. Fix it there.
- An R value arrives wrong in Core: [R/dataset.R](r/R/dataset.R) or [R/recipe.R](r/R/recipe.R).
- A model of an R package is wrong or absent: [R/operators.R](r/R/operators.R).

A representative input is `nirs4all_run(list(list(model = nirs4all_operator("stats::lm"))), list(X = X, y = y))`:
its predictions are those of `lm()` on the rows of each fold. A model with one band less in the
new rows is refused, and the message names the band.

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
[catalogue comparison of nirs4all-methods](https://github.com/GBeurier/nirs4all-methods/blob/main/benchmarks/campaign/README.md)
in Python with the matching library.

### Core and bindings

Run these commands in `core/`.

For a catalog change, follow the [catalog test guide](core/tests/parity/catalog/README.md).
Start with the weighted PLS case in `operands.json`. Reorder the keyed weights
and expect unchanged predictions. Remove a training weight and expect refusal.
Exercise the linked runtime with role-state export and cold replay. The
path-opening portable N4MM session requires the dynamic build.

```sh
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo test --locked -p nirs4all --no-default-features --features methods-linked
```

Keep shared [native contracts](core/bindings/rust/nirs4all/src/methods/contracts)
usable from WASM. Match sample, target and origin identities. Check train-only
fit scopes and validation-only selection before comparing predictions.
Preserve fixture provenance and test invalid inputs as well as successful
replay. Follow [Methods runtime setup](core/docs/METHODS_RUNTIME.md) and
[parity guidance](core/docs/PARITY.md) for the selected ABI and library.

From the `core/` directory, use a matching Rust toolchain, Python 3.11 or later
with build and pytest installed in a virtual environment, and Node 22 with
wasm-pack and the wasm32-unknown-unknown target for JS changes.

```sh
cargo fmt --all --check
cargo test --locked -p nirs4all --test methods_descriptor_admission
cargo test --locked -p nirs4all --no-default-features --features methods-dynamic
cargo build --locked -p nirs4all --bin nirs4all-core-archive
export NIRS4ALL_CORE_CLI="$PWD/target/debug/nirs4all-core-archive"
python -m pip install "./bindings/python[all]"
python -m pytest -q bindings/python/tests
npm ci --prefix bindings/wasm
npm test --prefix bindings/wasm
```

For native parity, set `NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1`,
`NIRS4ALL_METHODS_LIB` and `N4M_LIBRARY_PATH` to select the verified
library and `N4M_EXPECTED_LIBRARY_SHA256` to its expected digest. Set
`NIRS4ALL_METHODS_JS_DIST` to the matching staged JS distribution.

### R package

Run these commands in `r/`.

Install the program of Core and the library of Methods as in the [README](r/README.md#install), and set
`NIRS4ALL_CORE_CLI` and `N4M_LIBRARY_PATH`. Run from `r/`. R operators run in a new process
with the installed package, so install it again after each change.

```sh
Rscript -e 'roxygen2::roxygenise(".", load_code = "source")'   # after a change of a comment
R CMD INSTALL .
NIRS4ALL_CONFORMANCE="$(cd ../core/conformance && pwd)" NIRS4ALL_REQUIRE_CORE=1 Rscript -e 'testthat::test_dir("tests/testthat", package = "nirs4all", load_package = "installed")'
tests/conformance/run.sh
R CMD build .
_R_CHECK_FORCE_SUGGESTS_=false R CMD check --no-manual nirs4all_*.tar.gz
```

A test of a controller compares it with its library called alone: numbers, classes, weights, several targets,
and the model read in another process. A test of a rule of the recipe is a shared scenario of Core.
Tests never start Python. Record the optional packages that are absent and the skipped tests.

## Prepare and open the PR

Review the complete diff, run `git diff --check` and prepare a focused
English commit. Record the issue, behavior, migration impact, checks,
versions, fixtures and skips in the [PR template](.github/PULL_REQUEST_TEMPLATE.md).
For an authorized PR, specify the remote, base and head. Keep credentials,
build products and generated workspaces out of Git. Documentation alone
does not authorize a tag or release.
