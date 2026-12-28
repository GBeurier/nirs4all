# Binding Contract

## Shared requirements

Every binding must:

- publish the shared upstream-domain registry from the top-level package;
- expose runtime loaders only where a real upstream binding exists for that
  host language;
- translate host-native objects to upstream contracts for gated execution paths;
- parse the shared `nirs4all` JSON/YAML pipeline definition envelope before
  handing execution to upstream runtimes;
- preserve ownership and lifetime rules across FFI boundaries;
- report unavailable upstream components explicitly;
- report full-Python tuning, conformal and robustness artifacts as
  metadata-only until binding-specific APIs and parity fixtures exist;
- expose external operators through host-language idioms only when the upstream
  execution path can actually plan or call them;
- participate in parity checks before release.

The retained MATLAB/Octave portable Savitzky-Golay runner preserves the
methods-backed SciPy boundary-mode contract: `mirror=0`, `constant=1`,
`nearest=2`, `wrap=3`, and `interp=4`. The default remains `interp` to match
the full Python nirs4all operator; explicit `mode` and `cval` values must be
preserved in the execution plan and forwarded to the upstream binding.

Rust, JavaScript/WASM, and MATLAB/Octave publish as `nirs4all` from this core.
The R package `nirs4all` is maintained in `nirs4all-r`. That shared
name is only the package/namespace identity. The full six-domain aggregate is
metadata plus re-export/load hooks. The hosts do not have runtime bindings for every
`formats` / `io` / `datasets` domain row.
The canonical source repository for core-owned bindings is `nirs4all-core`.
Python publishes as `nirs4all-core`; its core-owned non-Python targets publish
as `nirs4all`.

## Train and use a recipe

Use `run` in Python and Rust, `nirs4all_run` in R and `run` in
MATLAB/Octave and JavaScript. Put preprocessing, model choices and `tuning`
in the [recipe](native_pipeline_contract.md). A trial scores each fold and
takes the mean. Use the same storage file with `resume` to continue a search.

The program runs the recipe with `run` and replays it with
`predict`. Use `calibrate` with separate labelled rows to
calibrate the model. The resulting `.n4a` includes `conformal/calibration.json`.
Use the same command on the calibrated file to get intervals or class sets.
`robustness` includes `sample_ids`, `point_predictions` and `intervals`
in the reference and each scenario. For predictions supplied by the caller,
use `calibrate_predictions` and `robustness_report`.

The [execution profiles](EXECUTION_PROFILES.md) also describe the readers
for DAG-ML Packages V2 and V3 in a Core container.

## Python

Install and import `nirs4all` in Python. Its dependencies include the compiled wheel `nirs4all-core`.

Use `nirs4all.run(pipeline, dataset)` with arrays, data frames or a dataset.
A scikit-learn estimator can be a step of the pipeline. Use `nirs4all.predict` with
the result or its exported model. Only load models from a trusted source.

Use `nirs4all.inspect_n4a(path)` to read the inventory without loading the model.
To extract a member into a new directory, call
`nirs4all.command("n4a-read", {"archive": path, "directory": "parts", "member": name})`.
The answer lists the original path and the file written for each member.

## Rust

- Crate name: `nirs4all`.
- Use `Result`-returning APIs and typed wrappers around upstream crates.
- Future external operator adapters should use traits and typed builder APIs,
  with capabilities declared at compile time or through explicit runtime feature
  checks.
- With the public DAG-ML local-registry surface,
  `local_implementation_registry::<T>()` is a thin typed facade over the
  upstream DAG-ML `LocalImplementationRegistry<T>`. Rust callers own the
  concrete callback type `T`; DAG-ML owns the loss/metric descriptors,
  validation, exact resolution and attestation semantics.
- Keep FFI handles explicit; never hide ownership transfers.
- One exclusive Cargo feature selects how the build reaches libn4m:
  `methods-dynamic` (default; Core attests a file and loads a private snapshot) or
  `methods-linked` (the loader maps libn4m; Core opens and copies no file and
  accepts only the mapped image). Both expose the same root `N4mRolePipeline`.
  See [Methods runtime](METHODS_RUNTIME.md) for commands, refused contexts and
  limits.
- Historical portable KS/SNV/Savitzky-Golay/PLS references use a caller-supplied
  `libn4m` path and the retained shared full-Python `nirs4all` oracle.
- `predict_methods_archive_v2_matrix_conformal_presentation_v2(...)`
  exposes validated named multi-target presentations.
  Core supplies archive and predictor identity but does not recalibrate.

Owner-neutral storage (`n4a-container@1`): `parse_n4a_manifest`,
`write_n4a_bytes`, `write_n4a_update`, `OwnedN4a::{member, artifact_members,
manifest_bytes, archive_bytes}` and `n4a_owner_portable::n4a_container_view`.
File-backed routes are `n4a_file::{open_n4a_file, write_n4a_file, write_n4a_to}`,
and `n4a_physical` exposes the sans-IO scanner and write plan for hosts that bring
their own byte source. Each takes an optional `N4aMemoryBudget`; `.n4a` V1 content
has no intrinsic cap. The archive command adds `n4a-write` and `n4a-read`; read
writes numbered `member-000000.bin` files plus the exact `manifest.json` and a
report that maps each archive path to its file, so archive paths are never OS
paths. Every `n4a-*` command accepts `--memory-budget-bytes <decimal u64>`.

## JavaScript/WASM

- npm package name: `nirs4all`.
- Expose typed ESM APIs and browser-safe WASM loaders.
- In Node.js a recipe names a module export. See [controllers and ml.js classes](../bindings/wasm/README.md)
  for models, transformations, row filters and folds. A web page cannot start a host program.
- The JS portable runner, its coefficient DTOs and execution exports are retired.
  Original source/tests remain non-executable historical references under
  `tests/parity/reference/core-js-runner/`; no compatibility replay is provided.
- `run`, `load_model`, `predict` and the functions around them are the functions of Core: its
  WebAssembly module on a page, its program in Node.js. `command` calls any other command of Core,
  such as `portable-pipeline-run`, which gives the evidence of each candidate and the decision.
- `load_pipeline_definition` retains JSON/YAML text and array / `pipeline` / `steps`
  envelopes, augmentation parsing and manifest-resolved `n4m:<method id>` roles.
  Legacy class aliases are refused. `portable_class_names` extracts supplied names,
  not supported capabilities.
- `capability_manifest()` is the authoritative custom-host signal for the
  supported native profiles; retirement changes none of those declarations.
- `nirs4all-web` consumes this package; UI code does not live here.
- Current upstream package candidates prefer the target scoped names
  `@nirs4all/formats-wasm`, `@nirs4all/io-wasm`,
  `@nirs4all/datasets-wasm`, and `@nirs4all/methods`.
  `dag-ml-wasm` and `dag-ml-data-wasm` remain unscoped package candidates.

## R

- Package name: `nirs4all`.
- Source repository: `GBeurier/nirs4all-r`, not this core repository.
- The R package sends the recipe to Core, which runs the operators of Methods.
- R runs package functions, including formula models, mlr3 learners and parsnip models,
  and user functions through `nirs4all_controller()`. See the [R guide](https://github.com/GBeurier/nirs4all-r/blob/main/docs/README.md).
- Keep native handles opaque and expose provenance in returned objects.
- Current R package candidates include `nirs4allformats`, `nirs4allio`,
  `nirs4alldatasets`, `dagmldata`, `dagml`, and `n4m` / `pls4all` for methods.
  Its DAG-ML integration uses the upstream `dagml` contracts.

## MATLAB/Octave

Run a raw-input procedure chart with
`nirs4all.command('procedure-charts-run', files, request)`.
`files` names the recipe, the training envelope and the matrix, a file of little-endian binary64
numbers, row after row. `request` holds one sample ID per row, the number of columns and the
name of the package. Core executes
the Rust `run_procedure_charts` entry point. The result includes the typed
procedure record, the runtime identity and the input and recipe digests.
Set `NIRS4ALL_CORE_CLI`, `N4M_LIBRARY_PATH` and
`N4M_EXPECTED_LIBRARY_SHA256` to select the native runtime.

- Namespace: `+nirs4all`.
- Every function sends its request to the program of Core and shapes the answer. Prefer matrices/tables and explicit options structs.
- [Octave controllers](../bindings/matlab/README.md) run models, transformations, filters and splitters.
  A recipe can also name a function of a matrix or a class with a `controller()` method.
- Keep Octave compatibility in the public subset unless a function is marked
  MATLAB-only.
- The KS/SNV/Savitzky-Golay/PLS subset of the portable runner is
  `nirs4all.command('portable-pipeline-run', ...)`.
