# Coding agent instructions for nirs4all-core

## Locate the change

Read [Contributing](CONTRIBUTING.md), [Architecture](docs/ARCHITECTURE.md)
and [Compatibility](docs/COMPATIBILITY.md). Check remotes and local changes.
Preserve existing edits and work on a topic branch from the requested base.

- Trace Python calls from `nirs4all` through `bindings/python-native` and
  Rust `nirs4all::methods` into [the owner](bindings/rust/nirs4all/src/methods).
  The JS `nirs4all/methods/` adapters use `bindings/wasm-native`. R and Octave
  call `nirs4all-core-archive` for native workflows.
- Core admits Methods recipes, binds controllers and checks native state
  and replay evidence. Methods supplies numerical kernels. DAG-ML schedules
  folds, selection and generic replay. IO supplies aligned data. Core owns
  container storage and inventory. Reading a container does not authorize
  execution.
- Reproduce a projection with the synthetic
  [estimator pipeline](bindings/rust/nirs4all/tests/fixtures/methods/estimator_pipeline.json).
  A signed regressor projects successfully. Re-signing the same artifact
  with a classifier role must fail at both projection and pipeline load.

## Implement and verify

For a catalog change, follow the [five-host procedure](tests/parity/catalog/README.md).
Start with the weighted PLS case in `operands.json`. Reorder the keyed weights
and expect unchanged predictions. Remove a training weight and expect refusal.
Exercise the linked runtime with role-state export and cold replay. The
path-opening portable N4MM session requires the dynamic build.

```sh
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace
cargo test --locked -p nirs4all --no-default-features --features methods-linked
```

Keep shared [native contracts](bindings/rust/nirs4all/src/methods/contracts)
usable from WASM. Match sample, target and origin identities. Check train-only
fit scopes and validation-only selection before comparing predictions.
Preserve fixture provenance and test invalid inputs as well as successful
replay. Follow [Methods runtime setup](docs/METHODS_RUNTIME.md) and
[parity guidance](docs/PARITY.md) for the selected ABI and library.

From the checkout root, use a matching Rust toolchain, Python 3.11 or later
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

## Prepare and open the PR

Review the complete diff and record exact checks, failures and skips by
profile. Explain changes to fixtures, licenses, ABI, schemas and fingerprints.
Prepare a focused English commit. For an authorized PR, follow the repository
template and identify the remote, base and head. Keep publication separate.
