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

Use `run_pipeline` in Python Core and Rust, `nirs4all_run` in R and `run` in
MATLAB/Octave and JavaScript. Put preprocessing, model choices and `tuning`
in the [recipe](native_pipeline_contract.md). A trial scores each fold and
takes the mean. Use the same storage file with `resume` to continue a search.

The program runs the recipe with `pipeline-run` and replays it with
`pipeline-predict`. Use `conformal-pipeline` with separate labelled rows to
calibrate the model. The resulting `.n4a` includes `conformal/calibration.json`.
Use the same command on the calibrated file to get intervals or class sets.
`robustness-pipeline` includes `sample_ids`, `point_predictions` and `intervals`
in the reference and each scenario. For predictions supplied by the caller,
use `conformal-predictions` and `robustness-predictions`.

The [execution profiles](EXECUTION_PROFILES.md) also describe the readers
for DAG-ML Packages V2 and V3 in a Core container.

## Python

- Distribution name: `nirs4all-core`.
- Import name: `nirs4all_core`.
- Additive import facade (LOCK-GOV, see [naming](NAMING.md)): `n4a` is the
  full brand-aligned aggregate facade (`import n4a`) over `nirs4all_core`.
  `nirs4all_core.__all__` advertises the complete aggregate contract, including
  execution helpers that delegate to upstream projects.
- `open_native_package(source).view()` gives the selected package version, its
  entry point and its archive identity. Keep the handle to reuse the verified package.
- `read_portable_predictor_package_v2(source)` accepts a path, an `N4aFile` or
  a `NativePackage`, validates the selected native closure of the Core V1
  container in Rust and returns exact DAG-ML Package V2 bytes. It is not a Python ZIP parser, package
  decoder, artifact executor, or prediction API.
- `inspect_methods_archive_v2_predictors(...)` content-attests libn4m, derives
  `NativePredictorDescriptorV1` from each complete N4MM member through the
  Core Methods inspection contract, and returns typed descriptor data only.
  Historical V2 packages without an embedded descriptor stay readable; an
  embedded descriptor must exactly match the native inspection.
- `replay_methods_archive_v2(...)` and `replay_methods_archive_v3(...)` validate
  the archive in Rust. DAG-ML validates requests and envelopes. Core supplies
  a fresh Methods runtime for the native payload. This profile accepts only
  numeric Methods inputs and excludes callbacks, joblib sidecars and
  supplemental Python controllers.
- Archive V2 accepts raw PLS N4MM format 1 and the exact embedded format 2
  `SNV(ddof=0) -> Savitzky-Golay(mode=interp) -> PLS` profile. Format 2
  requires the typed ABI 2.5 pipeline descriptor; Python preprocessing is not
  a fallback for a missing or contradictory descriptor.
- `predict_methods_archive_v2_matrix(...)` is the closed X-only product path.
  Core derives the replay contracts, requires one finalized output binding and
  one external data requirement, validates sample/target order, and loads only
  a private snapshot of the caller's SHA-256-attested libn4m after ABI 2.5
  preflight. It exposes no fit/refit, callback or fallback control.
- Native Methods references carry `abi_major` plus `abi_min_minor`. Core 0.3.26
  refuses an archive requiring a newer minor before N4MM import; an absent
  minor is accepted only for immutable historical V2/V3 archives and means the
  capability floor of the old payload family (ABI 2.0 for PLS N4MM, ABI 2.2
  for N4MOPT). New writers always emit the capability-derived minimum (`3` for
  imported-linear N4MM and `5` for embedded SNV -> Savitzky-Golay N4MM v2),
  never the host runtime minor.
- Historical note (Core 0.3.26): the descriptor consumer was first qualified
  against then-unpublished local candidates DAG-ML
  `dafb8b6fb98f9d380d30559a3f4b868c91e5b5c4` and Methods
  `48ad1e5a50844f68c2b99e93b02ad6a3b491c07b`. Current releases compile against
  the published registry cohort listed in the root README.
- `replay_methods_archive_v2_conformal_presentation_v2(...)` exposes the
  additive, content-bound multi-target presentation. The scalar V1 entry point
  remains unchanged; neither path recalculates quantiles, endpoints, or joins
  in Python.
- Framework idioms: sklearn-style estimators, `fit`/`predict`/`transform`,
  NumPy arrays, pandas data frames, and clear optional extras.
- Future external operator adapters should look like normal sklearn-compatible
  transformers or estimators when they participate in Python execution.
- Do not shadow the full Python `nirs4all` package until the core replacement
  migration is intentional. The `n4a` / `nirs4all_core` facades are additive and
  intentionally do **not** define a top-level `nirs4all` Python module.
- Keep `release_topology_manifest()` green against the package metadata before
  changing distribution names, facade imports, or the core execution boundary.

Owner-neutral storage (`n4a-container@1`): `open_n4a_container` returns an
immutable `N4aContainer` (validated once; `view`, `manifest_bytes`, `member`,
`artifact_members`, `archive_bytes`) and `write_n4a_container(manifest_json,
members, base=None)` writes or updates a container from opaque `bytes`. Python
never deserializes a stored host payload; a refusal is a `ValueError`.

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
- `predict_methods_archive_v2_matrix_conformal_presentation_v2(...)` and the
  replay function `replay_methods_archive_v2_conformal_presentation_v2(...)` expose validated named multi-target presentations.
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
- `run`, `loadModel`, `predict` and the functions around them are the functions of Core: its
  WebAssembly module on a page, its program in Node.js. `command` calls any other command of Core,
  such as `portable-pipeline-run`, which gives the evidence of each candidate and the decision.
- `loadPipelineDefinition` retains JSON/YAML text and array / `pipeline` / `steps`
  envelopes, augmentation parsing and manifest-resolved `n4m:<method id>` roles.
  Legacy class aliases are refused. `portableClassNames` extracts supplied names,
  not supported capabilities.
- `capabilityManifest()` is the authoritative custom-host signal for the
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
