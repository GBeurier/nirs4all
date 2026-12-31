# nirs4all

Rust aggregate surface for `nirs4all-core`.

Published crate name: `nirs4all`

New here? [A first model](https://github.com/GBeurier/nirs4all/blob/main/core/docs/getting_started.md#a-first-model-in-r-javascript-octave-rust-or-the-command-line)
trains a PLS model with cross-validation, saves it as `.n4a` and predicts.
The other languages can open the same file.

`pipeline_workflow::run` trains a recipe. With `tuning` each trial
takes the mean of its fold scores. Use `calibrate` to calibrate
the model and `robustness` to measure the effect of changes to the
spectra. The reference and each scenario include `sample_ids`,
`point_predictions` and `intervals`.

This crate publishes the low-level nirs4all aggregate domain registry from one
package:
`dag-ml`, `dag-ml-data`, `nirs4all-formats`, `nirs4all-io`,
`nirs4all-datasets`, and `nirs4all-methods`.

The complete six-domain surface is metadata/re-export policy. This crate does
not implement parsers, dataset loaders, DAG scheduling, or numerical methods,
and it only delegates runtime work where an upstream Rust crate or dynamic
runtime exists. Those capabilities remain owned by the upstream crates and
bindings.

For DAG-ML local criteria, use
`local_implementation_registry::<T>()`. It returns the upstream typed
`dag_ml::LocalImplementationRegistry<T>` so Rust callbacks stay process-local
while DAG-ML owns loss/metric descriptors and validation.

For the shared portable parity subset, call
`run_portable_pipeline_with_library()` with a `libn4m` path. The Rust binding
loads the C ABI dynamically and compares against the same full Python
`nirs4all` oracle as the Python, R, and JavaScript/WASM bindings. The three
exported-model routes (`run_portable_pipeline_with_exported_model`,
`predict_exported_portable_model_with_library`,
`validate_exported_portable_model_with_library`) and the `PortableSession`
methods that call them open libn4m by path through Core's C-ABI table. They
exist only in a `methods-dynamic` build; a `methods-linked` build refuses them
by name.

`PortableSession::run_with_library()` saves a session with schema
`nirs4all-core.portable-session.v2` (public constant `PORTABLE_SESSION_SCHEMA`).
A stored v1 session loads with the Savitzky-Golay defaults it was trained with.
The export retains the full normalized definition string and its SHA-256,
dataset SHA-256, and selected native `N4MM` bytes. Load it with an explicit
compatible `libn4m` path through `PortableSession::load_with_library()`.
The required `preprocessing_owner` determines the content-inspected contract:
`core_external` replays every owner-admitted preprocessing parameter in Core,
with no input-domain or pipeline-fingerprint fields; `embedded_methods`
requires `input_domain: "raw"` and fingerprint fields equal to the inspected
Methods SNV/Savitzky-Golay pipeline. Contradictory ownership is refused.
The retired `nirs4all-core.portable-session-export.v1` and `.v2` tags are refused
before any native library load; re-run to export the new schema. Session/model
bytes have no intrinsic size ceiling; available host RAM bounds the operation.
This session contract covers the linear PLS export surface on Linux native.
It never falls back to Python or a host executor.

The raw export, prediction and validation APIs interpret definitions under
current owner admission, including non-default SNV flags. Unversioned
definition/N4MM pairs from earlier Core versions that ignored SNV parameters
cannot be detected and are unsupported. Use the versioned session for persisted
exchange. Methods N4MM wire formats and ABI remain unchanged.

## Generic n4m role recipes (trained envelope v8)

Pipeline definitions accept the language-neutral token `"n4m:<catalog method
id>"` (a step string, or `{"class": "n4m:<id>", "params": {...}}`) wherever
the portable subset is checked; `load_pipeline_definition_str()` resolves it
through the native n4m manifest (`n4m::roles`), and `n4m_role_capabilities()`
lists the manifest methods usable as recipe steps. `N4mRolePipeline` fits such
a recipe (sample filters, transformers and selectors, then one regressor or
classifier) in the native role pipeline (`n4m::roles::RolePipeline`, Methods
ABI 2.14) and reads/writes the `nirs4all.n4m.trained_pipeline.v8` envelope,
whose per-step N4ME states replay identically in the Python, R and JS/WASM
bindings. With feature names, a prediction given renamed or reordered columns
is refused; a state embedding training rows is written only with
`to_json(true)`. The import refuses an `n_features` that is not a positive
JSON integer equal to the native width and a `class_names` table that is not a
non-empty list of unique strings or finite numbers (`ClassLabel`) labelling
every fitted class id (index = id). The build selects the Methods runtime with
one exclusive feature: `methods-dynamic` (default; Core attests a library file
by its bytes and loads a private snapshot, through `n4m::configure_library()` or
`N4M_LIBRARY_PATH`) or `methods-linked` (the loader maps libn4m, and Core opens
and copies no file and accepts only the mapped image). Both expose this one
`N4mRolePipeline`; see `docs/METHODS_RUNTIME.md` in the repository.
This requires Methods ABI 2.32 or later in the 2.x series (`n4m` 0.8).
The example also uses the `serde_json` crate.

```rust
use nirs4all::{N4mRolePipeline, RoleTarget};

let recipe = serde_json::json!({"pipeline": [
    "n4m:preprocessing.scatter.snv",
    {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 1}}
]});
let names = ["1100", "1110", "1120"];
let x = [0.1, 0.2, 0.4, 0.2, 0.5, 0.6, 0.3, 0.3, 0.7, 0.4, 0.9, 1.1];
let y = RoleTarget::Values {
    data: vec![1.0, 2.0, 1.5, 3.0],
    cols: 1,
};
let fitted = N4mRolePipeline::fit_recipe(&recipe, &x, 4, 3, Some(&names), &y)?;
let envelope = fitted.to_json(false)?;
let replayed = N4mRolePipeline::from_json(&envelope)?;
let predictions = replayed.predict(&x[..6], 2, Some(&names))?;
```

For a recipe with named calibration inputs, build an `n4m::roles::FitInputs`
and pass it to `N4mRolePipeline::fit_recipe_with_inputs`. Methods validates
weights, axes, blocks and target-domain spectra against the recipe. A
classifier takes integer IDs on this path.

For spectra, `N4mRolePipeline::fit_spectra` takes a `Spectra` value (ordered
sample IDs, row-major values, axis and axis unit) and passes the axis to the
steps that declare it. `transform_spectra` returns `TransformedSpectra`: the
held-out sample IDs in order, the values, and the output axis and unit. Core
reads the output axis from Methods and does not compute it. A step either
keeps its input axis because its manifest declares `column_aligned` (for
example SNV, splice correction or the alignments), or its fitted state
publishes the `axis` fit result (the resampler grid, the converted axis), in
the unit `axis_unit` when it publishes one and otherwise in the input unit.
A step that takes the axis fit input, or publishes an output `axis`, must
also publish `fit_axis` and `fit_axis_columns`, and the held-out axis must
match those values at those columns. Core reads that state alone, in memory.
The same checks apply after `fit_spectra` and to a pipeline restored from an
envelope, so a cold transform verifies the fitted coordinates from Methods
state. A Methods library that does not publish `fit_axis` is refused for these
steps, whether the pipeline was just fitted or restored. `axis_steps` records
which fact gives each step its axis and whether its fit axis was verified.
Core refuses any other step by name: for example, discretizers return bin
codes, which have no axis. Spectra on another axis or unit than `fit_spectra`
recorded are refused too.

`fit_axis_columns` can name fewer columns than the step reads: under a
resampler crop they are the kept source columns only. The fitted state proves
the coordinates of those columns, not of the discarded ones, which the step
does not use. In memory, `fit_spectra` also requires the whole held-out axis.

A step that consumed the calibration axis also needs a recorded unit. When its
fitted state publishes `fit_axis_unit`, the held-out unit must match it, in
memory and after a restore. When it does not, only the unit that
`fit_spectra` keeps in memory proves the unit. The envelope stores neither
the axis nor the unit, so after a restore (or after an untyped fit) such a
step is refused rather than relabelled with the caller's unit. Methods records
`fit_axis_unit` for the unit conversion, so a restored conversion is
accepted. It does not record one for the resampler or splice correction, so
restored typed replay of those steps is refused until Methods publishes their
source unit. Their untyped transform is unchanged. Column-aligned steps that
do not take the axis fit input, such as SNV or the alignments, keep the
caller's axis and unit after a restore, without a fit-unit check.

## Procedure charts (model-free Methods procedures on raw input)

`nirs4all::procedure_charts` runs a DAG-ML recipe whose steps are all `chart`
steps declaring X-only Methods generic procedures (`n4m:<method_id>`) on the
raw input `x`. DAG-ML plans, schedules and records the run (fit-free package,
results-only record); Methods computes every output through the public n4m
typed procedure call. `run_procedure_charts`, `replay_procedure_charts`,
`seal_procedure_chart_results`, `open_procedure_chart_results` and
`reproduce_procedure_chart_results` mirror the Core JS/WASM functions. A
`methods-dynamic` process first attests its library with
`preflight_methods_archive_v2_library`; a `methods-linked` process uses the
mapped image.

For one method, `procedure-charts-run` takes the row-major little-endian binary64
matrix in `--matrix` and a JSON request with `package_id`, `cols`, optional
`sample_ids` and `axis`, and an `operation` with `method_id` and `params`.
The optional `operation.target` has `cols`, flat row-major `x` and optional
`sample_ids`. With `params.paired` true, supply both sets of names. Otherwise
Core names unnamed rows separately in each population.

`run_procedure_charts_with_roles` also routes the Methods input roles `y` (the
targets of the procedure rows, `ProcedureChartTargets`) and the row-paired
signed int64 `labels`, `groups` and `fold_ids` (`ProcedureChartPairedSource`
per role port). The caller supplies the DAG-ML inputs for the referenced
ports by requirement key through `procedure_references_json`. The host joins
row-paired values by sample ID and passes them to Methods unchanged.
DAG-ML records the input identities and refuses PREDICT replay of row-paired
values.

Use `run_procedure_charts_with_references` for a second feature matrix.
Supply the matrices and sample IDs by port in `ProcedureChartReferenceInputs`.
An independent `target_domain` requires the operator ID in `operators`
and a population disjoint from the procedure rows. Transfer Metrics uses
`paired_target_domain` and requires the same sample IDs in procedure order.
Both roles require the procedure's feature width. The controller joins by
sample ID. DAG-ML refuses a reproduction with a different input identity
even when the outputs agree.

The Rust `seal_procedure_chart_results` function currently accepts only
charts without procedure roles.

A results-only archive binds the run's effective input
(`EFFECTIVE_INPUT_PROFILE`, `n4a.procedure-chart.effective-input.v1`): the
digest of the dimensions, the training sample IDs in declared order and the
binary64 bytes of their rows as every chart sent them to Methods.
`reproduce_procedure_chart_results` refuses rows with another digest before it
runs, so identical outputs on other data are never reported as a
reproduction; the same rows in another source order reproduce.

## Native package replay and conformal presentation

Open the file with `n4a_native_package::load_native_predictor_package`.
For a JSON request, pass the verified package to `replay_methods_archive_v2_loaded_json`.

`replay_methods_archive_v2()` combines an integrity-checked Archive V2 with a
typed current-cohort request and an explicit absolute `libn4m` path. Core
supplies validated package bytes; DAG-ML owns package validation, scheduling,
N4MM hydration and prediction.

Use `predict_methods_archive_v2_matrix_conformal_presentation_v2` for validated
intervals on named outputs.

## License

`nirs4all` is dual-licensed under `CECILL-2.1 OR AGPL-3.0-or-later`, at your
option. The complete license texts shipped in this crate are
[`LICENSES/CECILL-2.1.txt`](LICENSES/CECILL-2.1.txt) and
[`LICENSES/AGPL-3.0-or-later.txt`](LICENSES/AGPL-3.0-or-later.txt).

## Owner-neutral `.n4a` exchange

`n4a::parse_n4a_manifest`, `n4a::write_n4a_bytes` and `n4a::write_n4a_update`
build a canonical container from caller manifest bytes and opaque member bytes
(an update reuses the bytes of an immutable base for every declared member that
is not replaced). `OwnedN4a::{member, artifact_members, manifest_bytes,
archive_bytes}` read it back after one validation, and
`n4a_owner_portable::n4a_container_view` reports readability while leaving
`executability` as `not_evaluated`. `n4a_file::open_n4a_file` keeps only metadata
in memory and verifies the bytes of every read, and `n4a_file::write_n4a_file`
streams known sources; `.n4a` V1 content has no intrinsic cap, only an optional
`N4aMemoryBudget` for working memory. The archive command adds `n4a-write` and
`n4a-read` (numbered `member-000000.bin` files plus the exact `manifest.json`;
archive paths are never OS paths). Core never interprets, deserializes or
executes a stored host payload.
