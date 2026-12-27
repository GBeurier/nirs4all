# Catalog runner protocol v1

From the Core checkout, select the same Methods library as for native
qualification via `NIRS4ALL_METHODS_LIB` and `N4M_EXPECTED_LIBRARY_SHA256`.
Use Cargo source patches for unpublished owner crates as in the other Rust tests.

```sh
python ../nirs4all-methods/catalog/scripts/render_profile_crosswalk.py --output "$TMPDIR/profiles.json"
cargo build -p nirs4all --example catalog_runner --bin nirs4all-core-archive
runner="${CARGO_TARGET_DIR:-target}/debug/examples/catalog_runner"
export NIRS4ALL_CORE_CLI="${CARGO_TARGET_DIR:-target}/debug/nirs4all-core-archive"
python tests/parity/catalog/run.py "$TMPDIR/profiles.json" "$runner" "$TMPDIR/catalog" --generic
python tests/parity/catalog/run.py "$TMPDIR/profiles.json" "$runner" "$TMPDIR/baseline" --baseline
python tests/parity/catalog/operations.py
python tests/parity/catalog/guards.py "$runner"
```

The owner crosswalk reads the YAML and generated manifest specifications.
The runner's `--manifest` returns the loaded manifest and build identity.
The driver checks ABI, IDs and roles, joins the remaining dedicated and
composed entries, and records a row per method and role. A dual-role method
counts once in the ID denominator and twice in the role denominator.

Each process reads one JSON object with `schema_version: 1`, a `fixture`
ID, the public `request` and a `direct` array of independent native fits.
For learned methods the array contains the authorized refit, odd-indexed
training rows with even-indexed probes, then even-indexed training rows with
odd-indexed probes. Splitters read the PLAN universe once. Each analytical
procedure gets three separate runs over the full fixture and two restricted
populations. Its caller supplies indexed native arguments separately from
the shuffled named chart inputs.

The runner returns the same version and ID with `cli` (direct Rust binding)
and `n4a` (public Core workflow) cells. Each cell has `status`, `elapsed_ns`
and either typed output or a failure reason. Compare exact ordered identities,
values, masks, selected features, fold assignments, generated parentage and
typed procedure entries. Prediction checks include cold application of fitted
state. Classifiers with probability support also compare ordered classes and
probabilities on validation and after importing the refit. Each locality check
changes excluded data and compares the unaffected probes or training outputs.

`inventory.tsv` is the current Rust snapshot. The driver writes a fresh copy,
`index.json`, `records.jsonl`, an additional EPO case in `conditional.json` and
a paired transfer case in `paired.json` for the generic suite. Records include
the build, defaults, required parameters, inputs and outputs. A pending case
contributes no passes. The generic gate requires every manifest role. The
baseline gate runs the earlier explicitly configured and composed fixtures.
Omitting both flags requires coverage of the entire catalog, including dedicated
and recipe-level entries.

`presets.jsonl` records additional comparisons outside the default matrix.
Each host compares the public and direct results of named HDBSCAN, ECR,
diPLS, icoshift and airPLS profiles, including two restricted populations.
Methods 1.10 keeps their implementation choices internal. For HDBSCAN the
Prim edge permutation is a recorded draw scoped to each population.
The PlantCV preset must match explicit clipping. Additional cases exercise
batch draws, PCA and distance controls, k-means bins, trust omission,
piecewise detrending, degree-zero EMSC, db2 reflection, IKPLS and filter
diagnostics through the same parameter contract.

## Running fixed operations

`pipeline_workflow::run_pipeline_typed` returns a `NativePipelineRun`.
The JSON API and `pipeline-run` retain the predictor envelope for scored
training. A fixed operation takes one empty candidate map and returns
`nirs4all.native-operation.v1` with its materialized split and ordered blocks.

- Put a splitter first. A single holdout refits only on its training rows.
  PLAN and FIT_CV require target-bound IO identities. A target-free data
  operation uses REFIT on the authorized training rows.
- A transformer or selector returns matrices with sample and available
  feature identities. A filter also returns its training mask.
- Augmenters require an explicit `augmentation_policy`. Set `sample_scope`
  to `train_only` and `feature_scope` to `none` to append samples. Reverse
  those settings for training-only perturbation. Mixed targets need append
  mode. Validation and cold prediction do not apply either policy.
- For a model whose output does not correspond to a measured response,
  supply top-level `prediction_names`. This requests unscored predictions
  and a Methods refit state with no candidate selection.
- A terminal `procedure` reads the REFIT data and returns ordered typed
  entries. For raw charts, `procedure-charts-run` accepts a binary64
  little-endian matrix and either the existing DSL and training envelope
  or a single `operation` in the input JSON. Recorded draws belong to the
  invocation. `operations.py` shows the exact PERMANOVA and PERMDISP
  requests and checks both forms of the data against each other.

## Declaring inputs for a native step

`operands.json` contains executable examples. Keep numerical `params` separate
from `fit_inputs`. On the public request, put provider data in `operands` alongside
`dataset` and `pipeline`. For example, the following step selects the response
and reads a measured weight from `operands.metadata.weight` by sample identity.

```json
{
  "method_id": "models.regularized.weighted_pls",
  "role": "regressor",
  "fit_inputs": {
    "y": {"target": "response"},
    "sample_weight": {"metadata": "weight"}
  }
}
```

- Use `{"target":"response"}` for a named response or classification label.
  Required supervised fits exclude masked rows before gathering operands.
- Weights, external measurements, groups and internal fold IDs can reference
  a metadata column or a `values` map keyed by sample ID. Groups also accept
  `{"relations":true}` and weights accept `{"influence":true}`.
- Internal folds accept `{"folds":{"7":["a","b"],"9":["c","d"]}}` when the
  restricted partition is valid, or a DAG `inner_cv` specification to generate
  folds inside the effective training view.
- Use `{"source":true}` for feature groups, blocks or the source axis. Axis
  references can require a unit. Explicit axis coordinates are keyed by
  feature ID with a unit. Blocks and groups also accept a `features` map or
  the existing ordered array form.
- `target_domain` (alias `X_target`) names an entry in `operands.domains`.
  Each domain has `mode` (`paired` or `independent`), ordered `feature_ids`,
  ID-keyed `rows` and optional `origins`. Independent identities must be
  disjoint from the complete population, including retained rows.
- `draws` is a list of recorded scopes. Each has a node ID, phase, fold ID,
  explicit candidate parameters, ordered sample IDs and call records. See
  `materialize` in `run.py` for the precise JSON spelling and fold order.
- A step retaining training rows requires explicit
  `"allow_training_rows_in_artifact": true`. The recipe refuses permission
  flags in numerical parameters or candidate overrides.

## Structured procedures and stacks

Full qualification requires a Methods build with both `N4M_WITH_RFR=ON`
and `N4M_WITH_MIXEFF=ON`. The catalog gate includes these backends.

```sh
python tests/parity/catalog/run.py "$TMPDIR/profiles.json" "$runner" "$TMPDIR/full"
```

Use `procedure_charts::run_numerical_procedure` or the CLI command
`numerical-procedure-run --methods-library LIB --input REQUEST --output RESULT`
for the operations in `numerical_procedure::NumericalOperation`. For example,
the following request explains two spectra in the specified order.

```json
{
  "source": {"sample_ids": ["b", "a"], "cols": 2, "x": [2, 1, 3, 5]},
  "sample_ids": ["a", "b"],
  "operation": {
    "method_id": "diagnostics.explain.linear_shap",
    "model": {"kind": "affine", "coefficients": [2, -3], "intercept": [1], "reference": [0, 0]}
  }
}
```

The two predictions are -8 and 2. A pipeline explanation uses a fitted
`N4mRolePipeline` JSON envelope and background rows. The model-agnostic
session sends native perturbation batches through that fitted pipeline.
Tree nodes carry covers and local child indices. Mixed-effects group columns
and responses are keyed by identity. Supply only authorized validation or
OOF scores to fit fANOVA. A separate evaluation set must use disjoint IDs.
Undefined floating-point statistics retain their positions as JSON nulls.
A missing backend, unknown sample or incompatible shape fails the operation.

Use `pipeline-run` with `dataset`, optional `operands` and a `stack` object.
See `stack_case` for executable examples of both recipes. Set `inner_folds`
for DAG stacking, `ridge_lambda` for the final Ridge and `bases` to an ordered
list of regressor steps. Each AOM chain sweep needs its own fit-scoped
`fold_ids` operand. These folds select base parameters within a training
scope. DAG rebuilds that scope for each inner split, outer split and refit.
The group fixture generates the innermost assignments with `inner_cv`.

The direct Rust witness reconstructs the inner matrices by fitting each base
without its held-out rows. It compares all memberships, the base and meta
validation predictions, the meta-model's predictions on its training OOF
matrix and the cold predictions of the full refits. It selects DAG outputs
by producer and sample ID. The first OOF block can belong to a base.
`pipeline-predict` uses the full fitted graph. `stack-export-affine` takes the
trained envelope and returns N4MM bytes for eligible scalar affine stacks.
Only this optional compression check uses an error budget of
`1e-12 * (1 + abs(graph_prediction))` because flattening affine maps changes
the order of operations. The comparisons with the uncompressed graph are exact.

## Installed Octave

Build Octave's `+n4m` against the same full Methods image and add both Octave namespaces
to the search path. The R SDK runs the shared node battery of `conformance/` instead: it
sends the recipe to Core and has no numerical path of its own. With the CLI, runner and crosswalk above, run

```sh
export N4M_LIBRARY_PATH="$NIRS4ALL_METHODS_LIB"
export OCTAVE_PATH="$PWD/bindings/matlab:$PWD/../nirs4all-methods/bindings/matlab"
python tests/parity/catalog/run.py "$TMPDIR/profiles.json" "$runner" "$TMPDIR/octave" \
  --sdk octave --entry tests/parity/catalog/catalog_octave.m
```

Each worker calls its own public SDK and direct binding. The common driver
preserves the original JSON tokens for SDK requests and supplies Octave
with binary64 arrays for the independent direct inputs and replay probes.
This avoids rounding differences from Octave's decimal decoder. The Rust
runner supplies the live manifest, derives generated IDs using DAG and
projects nested stack results by producer and identity. The host bindings
perform the independent fits. Each output directory contains records.jsonl,
inventory.tsv and index.json. A missing host operation fails the gate.

## Chromium with the Core and Methods WASM modules

Use the native runner and CLI from the commands above. Build Core's
`bindings/wasm/native` with `npm run build:native` in `bindings/wasm`.
Install the package dependencies including the IO peer and the built
`@nirs4all/methods` peer with its staged `dist/n4m.wasm`. Install Python
Playwright and its Chromium browser in the test environment.

```sh
python tests/parity/catalog/run.py "$TMPDIR/profiles.json" "$runner" "$TMPDIR/wasm" \
  --sdk wasm --entry tests/parity/catalog/catalog_wasm.mjs
python tests/parity/catalog/exchange_wasm.py
```

Playwright serves local modules by import map in an isolated page. Both
paths use the same loaded Methods module. The direct path creates fresh
estimators for each explicitly ordered fit. The SDK path consumes the
shuffled keyed inputs, returns actual DAG results and reloads the fitted
package for cold prediction. The Rust helper's `--project` mode only
projects DAG memberships and generated identities. The exchange test loads
native and browser states in both runtimes and compares predictions for five
new, target-free rows with an absolute tolerance of 1e-12.

## Complete four-host comparison

Start with the same Methods commit for the native library, Python wheels,
Octave binding, Rust crate and browser build. Use the same Core CLI,
projection helper and fixtures for the entire run. Install the Python SDK
with Core's native extension. The R package is needed for the exchange test only. Put both Octave packages
on the search path and stage the browser peers as above.

```sh
out="$TMPDIR/catalog-cohort"
mkdir -p "$out"
python ../nirs4all-methods/catalog/scripts/render_profile_crosswalk.py --output "$out/crosswalk.json"
"$runner" --manifest > "$out/manifest.json"
driver=tests/parity/catalog
python "$driver/run.py" "$out/crosswalk.json" "$runner" "$out/rust"
python "$driver/run.py" "$out/crosswalk.json" "$runner" "$out/python" --sdk python --entry ../nirs4all/tests/parity/catalog_runner.py
python "$driver/run.py" "$out/crosswalk.json" "$runner" "$out/octave" --sdk octave --entry "$driver/catalog_octave.m"
python "$driver/run.py" "$out/crosswalk.json" "$runner" "$out/wasm" --sdk wasm --entry "$driver/catalog_wasm.mjs"
python "$driver/aggregate.py" "$out"
python "$driver/exchange_native.py" r
python "$driver/exchange_native.py" octave
python "$driver/exchange_wasm.py"
```

The Python entry is imported in process. Run only trusted qualification
scripts. The Python runner blocks historical runner construction and
Python operator callbacks during pure native execution.

The aggregate checks the live method-role inventory, fixture identities,
direct inputs, requests, native digest, source revisions and additional
EPO and paired-transfer checks. Its `index.json` links each row to a
one-based line in a host's `records.jsonl`. A splitter exercises PLAN only.
Other rows require a passing scope check. A direct same-host match measures
transport and execution agreement. Independent numerical references remain
a separate qualification.

### Methods source identity

The aggregate preserves the reported build fields in each host record.
The Linux x86-64 Methods 1.10.0 wheel reports an empty native revision.
For this exact binary, [the frozen wheel record](methods-wheel.json)
links the extracted library digest to the published wheel and its source
revision. The aggregate records this as `methods_source.source =
attested_wheel`. An unknown library with an empty revision fails. A
nonempty native revision must match the browser build directly.

To reproduce the pin, download the named wheel and its provenance from
PyPI. Verify the publisher and compare both digests with the record.

```sh
wheel=nirs4all_methods-1.10.0-py3-none-manylinux_2_28_x86_64.whl
pypi-attestations verify pypi --repository https://github.com/GBeurier/nirs4all-methods \
  --provenance-file provenance.json "$wheel"
sha256sum "$wheel"
unzip -p "$wheel" n4m/lib/libn4m.so | sha256sum
```

Check the source digest and tag in the verified GitHub certificate against
the release commit and the WASM revision. Keep the original host reports
unchanged. The wheel digest alone does not identify a loaded shared library.

The exchange scripts transfer fitted packages in both directions between
Python and R, Rust and Octave, and native Rust and Chromium. Standard scaling
precedes Ridge, WVC selection and PLS regression, or PLS-LDA classification.
Each receiver predicts on five new observations without refitting. Training
filters and augmentation have no application step on the prediction cohort.
