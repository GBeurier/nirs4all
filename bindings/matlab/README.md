# MATLAB/Octave Binding

Namespace: `+nirs4all`

The canonical source repository is `nirs4all-core`; the shipped MATLAB/Octave
surface keeps the bare `nirs4all` namespace and is attached to releases as
`nirs4all-matlab-octave-<version>.zip`.

The MATLAB/Octave binding exposes the top-level `nirs4all` aggregate namespace.
It reads the same portable JSON/YAML pipelines as the other bindings. The
`nirs4all-core-archive` executable runs them with the Methods library.

`dag_ml` and `methods` have MATLAB/Octave runtime candidates (`+dagml` and
`+n4m`). The other upstream domains are kept in `nirs4all.upstreams()` as
aggregate metadata and do not advertise npm/WASM package names or
MATLAB/Octave execution support.

New here? [A first model](https://github.com/GBeurier/nirs4all-core/blob/main/docs/getting_started.md#a-first-model-in-r-javascript-octave-rust-or-the-command-line)
reads a CSV file, trains a PLS model with cross-validation, saves it as `.n4a` and predicts.
The other languages can open the same file.

## Surface

- `nirs4all.loadPipelineDefinition(source)` accepts JSON/YAML text, a
  JSON/YAML path, a direct step list, `pipeline`, or `steps`.
- `nirs4all.portableClassNames(definition)` returns the operator classes in the
  definition.
- `nirs4all.runPortablePipeline(source, dataset)` executes the portable
  Kennard-Stone/SNV/Savitzky-Golay/PLS subset through the Core executable.
- `nirs4all.executionProfiles()` and `nirs4all.capabilityManifest()` publish
  the six execution profiles with per-operation supported/unsupported entries
  (see `docs/EXECUTION_PROFILES.md`).
- `nirs4all.upstreams()` and `nirs4all.requireUpstream(key)` expose the
  aggregate upstream registry.
- `nirs4all.localImplementationRegistry()` delegates to the upstream DAG-ML
  registry for process-local MATLAB/Octave loss and metric functions.
- `nirs4all.dataset()` normalizes an aligned raw dataset through native IO.
- `nirs4all.run()`, `predict()`, `retrain()`, `export()` and `load()` expose the
  shared dense regression CV/OOF/refit archive profile.
- `nirs4all.tune()` and `resumeTuning()` run and resume native OOF search;
  `exportTuning()` and `loadTuning()` preserve the native study identity.
- `nirs4all.calibrate()`, `predictCalibrated()`, `conformalMetrics()` and
  `robustness()` expose held-out calibration and frozen native audits.
- `nirs4all.calibratePredictions()` and `applyCalibration()` give intervals or class sets
  for the predictions of any model, with repeated scans, plots and groups.

The installed workflow gate targets `nirs4all-core-archive` 0.11 and
Methods 1.11.0 (ABI 2.32.0). The retained Core 0.4.7 qualification
used Methods 1.3.13 (ABI 2.20) and does not qualify this new cohort. Current
release evidence records the checks actually executed and their limits. Supply the
Core executable through `cli` or
`NIRS4ALL_CORE_CLI`, and the numerical library through `methodsLibrary` or
`N4M_LIBRARY_PATH`. Workflow, tuning and calibrated objects retain the supplied
CLI for subsequent operations; exports contain portable model metadata, and
the receiving host supplies its runtime when loading.

The MATLAB source facade is shared with Octave. The release gate executes
Octave; it does not establish a licensed MATLAB runtime qualification.

`dataset` is a struct with `X`, `y`, and optionally `rows`/`cols` when `X` is
flat. JSON-decoded numeric matrices and nested numeric cells are accepted so the
same oracle fixtures work in MATLAB and Octave.

For portable Kennard-Stone splits use `test_size`. Core rejects an explicit
`n_train` in JSON or YAML, including an empty array. Pass the original text
or file to preserve its meaning. Execution uses the native Core decoder.
The local display returned by `loadPipelineDefinition` covers a YAML subset.
`runPortablePipeline` runs the original document of a loaded definition. An edit of
the display is not used and gives a warning.

A struct supplied directly, including one created by `jsondecode`, is a
local input. In its Kennard-Stone parameters an empty numeric array or an
empty character vector means the optional count was omitted. Zero and
false remain explicit values and are refused.

An omitted Savitzky-Golay value takes the default of Methods for an owner ID such as
`n4m.SavitzkyGolay` (window 5, order 2, `mirror`), and the default of the Python SDK for its class path
`nirs4all.operators.transforms.SavitzkyGolay` (11, 3, `interp`).
Core preserves explicit methods-backed modes (`mirror`, `constant`, `nearest`,
`wrap`, `interp`) plus `cval`.

### Reading results

- Functions that call the Core CLI return a decoded struct, and usually the exact
  JSON text as a second output (`nativeJson`). The struct follows the rules of
  `jsondecode`: `null` in a numeric array is `NaN`, an array of one element
  is a scalar, and integers above `2^53` are rounded. Read the text when this
  matters.
- Decode JSON with `nirs4all.fromNativeJSON(text)`. The `jsondecode` of Octave
  returns many doubles one or two units in the last place off. In the same way,
  `nirs4all.nativeJSON(value)` writes doubles exactly and `jsonencode` does not.
- Pass an IO record as JSON text or as `nirs4all.dataset(text)`. A record that
  was decoded to a struct has lost its `null` and one-element arrays.
- `split.trainIndices`, `split.testIndices` and `sample_indices` count from
  zero. Join results to your rows by sample ID.
- `y_true` is 0 where `y_true_mask` is false. That zero is not a measurement.

## Canonical `.n4a` V1 container

These functions drive the canonical V1 `.n4a` container (manifest schema
`nirs4all.n4a.container.v1`) through the `n4a-inspect`, `n4a-produce`,
`n4a-predict` and `n4a-retrain` commands of `nirs4all-core-archive`. They are
separate from the native package workflow functions above (`run`, `predict`,
`retrain`, `export`, `load`), whose archives are also physical Core N4a V1
containers (container `schema_version` 1) carrying a native-methods-package
root; the Package schema (2 predictor, 3 refit) is the separate
`package_schema_version`. Pre-V1 ZIP archives are refused by Core with no
fallback or converter here.

- `nirs4all.n4aInspect(archive, 'cli', cli)` reads the container and returns a
  reference (`archive`, `archiveSha256`, `readability`). Readability is not
  executability: no Methods runtime is loaded and `executability` is always
  `'not_evaluated'`.
- `nirs4all.n4aProduce(recordPath, recipe, archive, ...)` trains once through the
  Core owner and writes the sealed owner bytes. `recipe` is a file, JSON text or a
  struct with `steps` and `candidates`. Everything the fit reads is in the
  record or in the recipe; see [Fit inputs](#fit-inputs).
  For a survival model, `'predictionNames', {'risk'}` names its output: the
  archive then holds one model without a score.
- `nirs4all.n4aPredict(model, 'record', path, 'partition', 'predict', ...)`
  predicts without refit. `values` follow the physical row order of the record,
  aligned once by the owner-provided sample IDs; a missing, repeated or extra ID
  is refused. `targetNames`, `targetUnits`, `sourceId` and `partition` are
  returned, and `replay` and `receipt` are the unchanged owner objects
  (`nativeJson` is the exact text). Without `'record'` the training record
  embedded by `'embedTrainingRecord', true` is predicted in-sample.
- `nirs4all.n4aRetrain(model, recordPath, archive, ...)` calls the Core owner
  `retrain_n4a_native` on the container: the owner obtains the source ID and the
  validated stored recipe from the package, so neither is an argument, and it
  performs one production. Nothing is retrained in MATLAB/Octave, the source
  container is left untouched, and owner errors are raised unchanged as
  `nirs4all:N4aRefusal`. With `'mode', 'transfer'` the fitted transformers and
  selectors are kept and only the model is fitted on the new rows, without folds
  or a score. `'newModel', struct('method_id', ..., 'role', ..., 'params', ...)`
  fits another model.

Scope and requirements:

- Records are passed as JSON **file paths** so the owner sees the exact bytes;
  structs and `PublicDataset` objects are refused on this route.
- The CLI must provide the `n4a-*` commands (`cli` or `NIRS4ALL_CORE_CLI`). An
  older CLI raises `nirs4all:N4aUnavailable`.
- Produce, predict and retrain need the real Methods library and its
  independently attested SHA-256: `methodsLibrary` / `N4M_LIBRARY_PATH` and
  `methodsLibrarySha256` / `N4M_EXPECTED_LIBRARY_SHA256`. There is no default
  hash and no fallback runtime.
- Which methods, targets and profiles work is decided by the Core, DAG and
  Methods owners, not by this binding. The profile exercised by the test is
  `standard_scale` + `ridge` with two ordered targets; it is not a claim of
  universal support. Refusals are raised as `nirs4all:N4aRefusal` with the native
  message.
- Linux/Octave only is exercised; this does not qualify MATLAB or Windows.

### Optional allocation budget

Every `n4a*` transport (`n4aInspect`, `n4aProduce`, `n4aPredict`, `n4aRetrain`,
`n4aWrite`, `n4aRead`) accepts `'memoryBudgetBytes', value`. It is forwarded to the
CLI as the exact decimal text of `--memory-budget-bytes <u64>`; the native Core
decides admission and refusal. Omitted or empty (`[]`, `''`) sends no flag, and
this binding adds no cap, default or memory detection.

- Accepted: a nonnegative integer-valued double up to `2^53 - 1`
  (9007199254740991), a nonnegative integer-class scalar (`uint64` keeps every
  bit, e.g. `intmax('uint64')`), or decimal digits (no sign or spaces; leading zeros
  are valid and forwarded as given) with a value up to `18446744073709551615`.
- Anything else raises `nirs4all:N4aArgument` before any CLI is resolved: a
  fractional, negative, non-finite, logical, complex, non-scalar or larger double
  is refused rather than rounded. Pass budgets above `2^53 - 1` as text or `uint64`.
- `nativeJson` is the exact report text. `jsondecode` stores numbers as doubles,
  so report integers above `2^53` are exact only in `nativeJson`.
- The budget is not a guarantee about the machine. Nothing here was run against
  the real CLI yet; the flag is source-only until the shared campaign runs.

### Owner-neutral exchange

`nirs4all.n4aWrite` and `nirs4all.n4aRead` store and return arbitrary members of
a canonical container through the `n4a-write` and `n4a-read` commands: data,
recipes, results, scores and opaque host models. They contain no model logic,
no Methods call and no numerical code, and they need neither a Methods library
nor an admission.

- `nirs4all.n4aWrite(manifestPath, membersPath, destination)` seals a container
  from an exact manifest JSON file and a member list file, a JSON array of
  `{path, file}` objects whose `file` holds the exact member bytes. Nothing is
  encoded or parsed in MATLAB/Octave, so bytes (including NUL and 0xFF) and array
  shapes reach Core unchanged. `destination` is never overwritten.
- `nirs4all.n4aWrite(..., 'base', base, 'baseSha256', sha)` updates an
  immutable base: it is verified against the independently known SHA-256, never
  modified, and the result is a new container. Members the list omits come from
  the base.
- `nirs4all.n4aRead(archive, directory, 'expectedSha256', sha, 'member', p)`
  extracts into a new directory `member-000000.bin`, `member-000001.bin`, ...
  and the exact `manifest.json` (`'artifact', id` extracts one artifact's
  members). Paths inside the container are never operating-system paths; the
  owner report maps each numbered file to its archive path.
- Relative `file` entries of the member list resolve against the directory that
  contains the list file.
- Both return the owner `report` as decoded by `jsondecode` and `nativeJson`,
  its exact text. The wrappers rely on no report key; use `nativeJson` when exact
  shapes matter.
- Readable is not executable. Writing, updating and reading verify bytes only;
  an opaque host model stays a byte member that is never loaded or run here.
  Whether any operation can execute a container is decided by its owner.
- Inputs are file paths; structs are refused. Refusals keep the native message
  as `nirs4all:N4aRefusal`; an older CLI raises `nirs4all:N4aUnavailable`.

## Requirements

Add this binding to the path. `/path/to` is the folder of your checkout; in the
release ZIP, add the folder `nirs4all`. Then set `NIRS4ALL_CORE_CLI` and
`N4M_LIBRARY_PATH`.

```matlab
addpath('/path/to/nirs4all-core/bindings/matlab')
```

Octave then warns that `load.m` "shadows a built-in function". This has no effect:
`load` is still the function of Octave, and the package has `nirs4all.load`. To hide
the message, run `warning('off', 'Octave:shadowed-function')` before `addpath`.

Two parts need another package on the path: `nirs4all.MultimodalPredictor`
needs the compiled `+n4m` of `nirs4all-methods`, and
`nirs4all.localImplementationRegistry()` needs the `+dagml` of `dag-ml`.

```matlab
addpath('/path/to/nirs4all-methods/bindings/matlab')
addpath('/path/to/dag-ml/bindings/matlab')
```

## Checks

All tests that need only the CLI and the Methods library. They write their own
inputs, and `NIRS4ALL_METHODS_MATLAB` (the folder that holds a compiled `+n4m`)
adds the four-source predictor:

```bash
NIRS4ALL_CORE_CLI=... N4M_LIBRARY_PATH=... N4M_EXPECTED_LIBRARY_SHA256=... \
octave --quiet --eval "run('bindings/matlab/tests/native_suite.m')"
```

Every Methods node, called directly, in a pipeline and from a saved model
(needs a compiled `+n4m`; about 300 cases):

```bash
octave --quiet --eval "addpath('bindings/matlab', 'bindings/matlab/tests', getenv('NIRS4ALL_METHODS_MATLAB')); node_battery()"
```

The examples of this README and of the `docs/` pages:

```bash
octave --quiet --eval "addpath('bindings/matlab/tests'); page_examples()"
```

Parser smoke:

```bash
octave --quiet --eval "run('bindings/matlab/tests/smoke.m')"
```

Canonical `.n4a` V1 operations (needs the real CLI, Methods library and the
fixtures written by the Rust test `n4a_cli` with `N4A_CLI_WRITE_FIXTURES=<dir>`;
without them the script prints an explicit `SKIP` line, and
`NIRS4ALL_REQUIRE_CORE_N4A=1` turns that into a failure):

```bash
NIRS4ALL_CORE_CLI=... N4M_LIBRARY_PATH=... N4M_EXPECTED_LIBRARY_SHA256=... \
NIRS4ALL_N4A_FIXTURE_DIR=<dir> NIRS4ALL_REQUIRE_CORE_N4A=1 \
octave --quiet --eval "run('bindings/matlab/tests/n4a_canonical.m')"
```

Owner-neutral exchange (needs the real CLI and the Core fixture directory
`tests/parity/fixtures/n4a_host_opaque_v1`; no Methods library; Octave only).
Qualification run, with no optional skip:

```bash
NIRS4ALL_REQUIRE_CORE_N4A=1 NIRS4ALL_CORE_CLI=/path/to/nirs4all-core-archive \
NIRS4ALL_N4A_HOST_FIXTURE_DIR=/path/to/n4a_host_opaque_v1 \
octave --quiet --eval "run('bindings/matlab/tests/n4a_exchange.m')"
```

Without `NIRS4ALL_REQUIRE_CORE_N4A=1` a missing prerequisite prints an explicit
`NOT RUN` line and nothing native is asserted. The conda Octave also needs
`OCTAVE_HOME` set to its environment prefix.

Strict execution parity against the full Python `nirs4all` oracle:

```bash
NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1 make test-matlab-parity
```

## Core catalog execution

Set `NIRS4ALL_CORE_CLI` and `N4M_LIBRARY_PATH` to matching native builds.
`nirs4all.runPipeline(dataset, recipe, 'operands', operands)` accepts a
Core step list with candidates or a stack with bases. Supply a struct or
exact JSON. Use cells for singleton arrays, nested cells for a one-column
matrix, and integer types for exact integer tokens. For names that cannot
be represented as struct fields, pass exact JSON. The returned model
retains the original transport bytes for independent prediction and export.
Use `model.retrain(dataset, 'operands', freshOperands)` for a new campaign.
`model.exportAffine()` returns N4MM bytes for eligible scalar stacks.
A terminal operation returns a struct with result blocks.

### Fit inputs

A step names the extra inputs of its fit in `fit_inputs`:

| Input | In the recipe |
| --- | --- |
| Wavelengths of the record | `axis: {source: true, unit: 'nm'}` |
| Groups of the record | `groups: {relations: true}` |
| Sample weights | `sample_weight: {values: {<sample ID>: <weight>}}` |
| Groups of columns | `feature_groups: {features: {<feature name>: <number>}}` |
| Sizes of consecutive blocks | `blocks: [3, 4]` |
| Paired reference spectra | `target_source: 1` |

`target_source` is the position, 0 or 1, of the second source of the record: the
same samples measured on the reference instrument. Rows are joined by sample ID.
Only the fit reads this source: predict with a record that holds the feature
source alone, and retrain with a record that holds both. These forms work with
`runPipeline` and with `n4aProduce`. `runPipeline` also accepts `'operands'`, for
values that stay outside the recipe, such as `sample_weight: {metadata: 'weight'}`
with `operands.metadata.weight`. Use a `containers.Map` when a sample ID is not
a valid field name.

`nirs4all.roleOperation('fit', request)` fits one training view. The request may
be a struct with matrices in `x`, `y` and `target_domain.values`.
`nirs4all.roleOperation('apply', request)` returns the `recipe` of the fitted
model. Use it to train again, not the text in the model: for a model saved up to
release 1.10 it names the former defaults that the model was trained with.

Set `NIRS4ALL_CORE_CLI` to read a closed experiment from a live native
workspace. The reader needs no Methods library or fitted state.

```matlab
catalog = nirs4all.nativeWorkspace('fruit', 'list', struct(), 'readOnly', true);
[experiment, raw] = nirs4all.openWorkspaceExperiment('fruit', 'batch.1', ...
    'expectedRevision', catalog.revision);
reports = nirs4all.resultCompare(experiment);
predictions = nirs4all.resultPredictions(experiment);
```

`experiment.view` holds the results that Core read, and a stale revision raises
Core's `revision_conflict`. Keep `raw` when you need the exact receipt or
integer precision beyond MATLAB or Octave's decoded numeric range.

Use `nirs4all.openWorkspace(path)` for a verified handle pinned to a native
Core project's identity and catalog revision. `workspace.runs()` lists
native run IDs and `workspace.predictions(runId)` reads native prediction
blocks with their sample IDs. Reopen after a writer changes the catalog.

For a linked native experiment, `workspace.scoreSummaries(runId)` reads the
Core score summary entries for each variant and producer at the same pin.
Each entry supplies `variant_id`, `producer_node`, `producer_port` (nullable),
`metric`, `task_type`, `cv_basis`, `cv_fold_count`, `cv_scores` and
`final_scores`. The binding returns the decoded Core values directly.
Experiments without linked score reports are refused by Core. See
[`tests/workspace_score_summaries.m`](tests/workspace_score_summaries.m)
for an example with linked reports.

`workspace.record(profile, recordId)` reads one Core-verified host record and
returns `[]` when the key is absent. `workspace.records(profile, offset, limit)`
reads the same records in descending revision order. Omit the offset to start
at zero and omit the limit (or pass `[]`) to read the remaining records.
`payload_json` preserves the original UTF-8 JSON text, including integer
spellings beyond the host's numeric precision. The profile owner interprets
and validates the payload.

For a run with fitted Methods state, set `N4M_LIBRARY_PATH` to the matching
library, capture `session = workspace.session(runId)`, and call
`session.predict(X, sampleIds)` on a numeric matrix with explicit sample IDs
in row order. Close the workspace to
close its child sessions. `workspace.export(archivePath)` packs the pinned
project and `nirs4all.importWorkspace(archivePath, newPath)` unpacks the
Core archive into a new project directory. An optional final argument to
`openWorkspace` and `importWorkspace` selects the Core CLI executable.

For a typed chart, set `N4M_EXPECTED_LIBRARY_SHA256` and call
`nirs4all.runProcedureCharts([], [], X, ids, 'operation', op)`.
The operation can carry keyed targets, paired data, independent references
and recorded draws. An explicit draw scope must match the ordered fit IDs.
Use `nirs4all.runNumericalProcedure(request)` for dedicated analyses.
Both functions return the exact JSON as a second output. A list of one value is
written as a cell: `struct('intercept', {{1}})`. See `tests/catalog_native.m` (charts)
and `tests/numerical_procedure.m` for executable examples.
