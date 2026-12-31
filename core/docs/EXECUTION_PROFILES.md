# Execution profiles

Core publishes one machine-readable, versioned registry of what its bindings
support: `compat/capabilities.toml`. It is a **metadata contract**. It names
operations, entrypoints and content types; it is not numerical certification, a
release gate or a statement about any deployed package.

## Supported set

The profiles below are all at version 1.

| Profile | Content type | Owner of the content type |
| --- | --- | --- |
| `native-workflow@1` | `nirs4all.native-pipeline.v1` (native pipeline JSON envelope) | `nirs4all-core` |
| `native-conformal@1` | `nirs4all.conformal.v1` (recipe calibration) | `nirs4all-core` |
| `native-methods-package@1` | `dagml.portable_predictor_package` (Package V2 root artifact `model`) and `dagml.portable_refit_package` (Package V3 root artifact `full_refit`), both carried in a Core V1 container (`nirs4all.n4a.container.v1`) that requires the `native-methods-package@1` feature | `dag-ml` (carried by `nirs4all-core`) |
| `native-n4a-canonical@1` | `nirs4all.n4a.container.v1` (raw canonical `.n4a` archive bytes) and the input IO record `nirs4all.dataset.v1` | `nirs4all-core`, `nirs4all-io` |
| `n4a-container@1` | `nirs4all.n4a.container.v1` (raw canonical `.n4a` archive bytes holding opaque owner or host members) | `nirs4all-core` |
| `onnx-linear-regression@1` | `nirs4all.onnx-linear.v1` (root descriptor of the model artifact in a Core V1 container, stored beside the admitted ONNX graph) | `nirs4all-core` |
| `onnx-neural-regression@1` | `nirs4all.onnx-neural.v1` (root descriptor of the model artifact in a Core V1 container, stored beside the admitted ONNX graph) | `nirs4all-core` |

### ONNX neural regression archive

DAG-ML admits an embedded float32 ONNX IR 8, opset 18 MLP with a shared
dynamic batch axis. Each hidden Gemm has a ReLU and the last Gemm is
unactivated. A float32 input can have embedded centering and positive scaling
before the first layer. A float64 input requires both operations in float64
followed by a single Cast to float32 before the first layer. The inspection
field `input_dtype` distinguishes the two inputs. The output is always float32.
Core binds the original bytes to ordered feature and target
labels and declared input and output representations.

Python, JavaScript/WASM and Rust expose write, inspect and predict. MATLAB/Octave
and R predict through the native CLI. Write and inspect require no ONNX runtime.
Rust uses the `onnx-linear` feature for those operations and additionally needs
`onnx-runtime` and the ONNX Runtime CPU shared library for prediction. Python
uses ONNX Runtime CPU, and JavaScript uses a caller-supplied onnxruntime-web
module with the wasm provider.

Use `nirs4all-core-archive onnx-neural-predict --input request.json` with
`archive`, `feature_names`, `sample_ids`, `input_representation` and a
two-dimensional `values` matrix. The response carries the complete output
matrix, its sample and target IDs, the output representation and archive
identity digests. The same transport exposes `onnx-neural-write` and
`onnx-neural-inspect`.

Set `ORT_DYLIB_PATH` to an absolute path to the host's trusted ONNX Runtime
shared library before starting Rust, R or MATLAB/Octave. The optional
`onnx-runtime` feature loads it dynamically. The archive cannot select a
library. The CPU and WASM exchange test uses ONNX Runtime 1.23.2.

The SDK's `export_onnx_neural` accepts a refitted PyTorch regressor with
an optional fitted StandardScaler, a module in evaluation mode or a complete
admitted graph. For a fitted StandardScaler, the SDK exports double precision
standardization to preserve narrow signal variation around a large offset.
Pass the raw measurements without rounding. Compare held-out predictions
with the training pipeline in the output units. This profile supports prediction only.

The [five-host exchange test](../conformance/archives/neural.py) supplies
the same matrix, ordered feature names and sample IDs to each reader.

| Reader | Call |
| --- | --- |
| Python | `nirs4all.predict(path, rows)` or `nirs4all_core.predict_onnx_neural(archive, X, **axes)` |
| JavaScript | `await predict(archiveBytes, rows, { ort })` |
| R | `nirs4all_predict(path, rows)` |
| MATLAB/Octave | `nirs4all.predict(path, rows)` |
| Rust | `nirs4all::n4a_onnx_neural_runtime::predict(&archive, request, values)?` |

For the high-level calls, `rows` contains `profile` set to
`onnx-neural-regression@1`, `X`, `feature_names`, `sample_ids` and
`input_representation`. The lower-level calls take the last three fields
as axes. Rust also takes the shape in its request and a row-major float64
vector. Preserve the order of columns. A mismatched representation or
feature order is refused before inference.

### Native Methods Package profile

`native-methods-package@1` transports the fixed native scientific closure of a
DAG-ML Package V2 (predictor) or Package V3 (standalone refit child). The
physical transport is the neutral Core V1 container
(`nirs4all.n4a.container.v1`, required feature `native-methods-package@1`);
Package V2/V3 are payload schemas inside it, and the Methods ABI and wire
formats are separate dimensions. It declares `import` (read), `export` (write)
and `predict`; every other operation, including `inspect`, `read`, `write` and
`update` of arbitrary members, is an explicit unsupported cell owned by
`native-n4a-canonical` or `n4a-container`.

| Action | Python | JavaScript/WASM | Rust |
| --- | --- | --- | --- |
| `import` | unsupported | `read_portable_archive_v2` | `read_native_package` |
| `export` | unsupported | unsupported | `write_native_package_file` |
| `predict` | `predict_methods_archive_v2_matrix` | `replay_methods_archive_v2` | `predict_methods_archive_v2_matrix` |

The Python matrix entrypoint is internal to Benchmarks.
MATLAB/Octave declares no entrypoint in this profile: its generic `inspect_n4a`
lists the content of such a file.
Package V3 execution is not claimed on JavaScript/WASM (readable and storable,
execution refused). `native-n4a-canonical` stays closed and refuses this feature
explicitly. Pre-V1 physical Archive V2/V3 ZIP files are refused with a
re-export message. The Python host profile with trusted joblib stays
non-portable and is not part of this registry. This is source support only; no
published version, pin or executed qualification is claimed.

### Owner-neutral storage profile

`n4a-container@1` declares storage only: `inspect`, `read`, `write` and `update`.
`compile`, `fit`, `predict`, `import`, `export`, `produce`, `calibrate` and
`retrain` are explicit unsupported cells. It has no numerical method list and
needs no Methods library; Core validates once, returns exact bytes and derives
sizes and hashes. Readable is not executable: a stored host model (including a
pickled or joblib model) is returned unchanged and never deserialized by Core,
and unknown owners stay opaque in the inspect view.

| Action | Python | JavaScript/WASM | Rust | MATLAB/Octave |
| --- | --- | --- | --- | --- |
| `inspect` | `command('inspect_n4a', ...)` | `open_n4a_container` | `n4a_container_view` | `inspect_n4a` |
| `read` | `command('n4a-read', ...)` | `open_n4a_container` | `open_owned_n4a_bytes` | `command('n4a-read', ...)` |
| `write` | `command('n4a-write', ...)` | `write_n4a_container` | `write_n4a_bytes` | `command('n4a-write', ...)` |
| `update` | `command('n4a-write', ...)` with `archive` | `write_n4a_container` | `write_n4a_update` | `command('n4a-write', ...)` with `archive` |

Python, MATLAB/Octave and R go through the `n4a-write`, `n4a-read` and `inspect_n4a` CLI
commands. The storage actions use their own symbols, so they never alias a
canonical native action. The [installed exchange](PARITY.md) checks inspection and prediction refusals for a Python model.

### ONNX linear regression profile

`onnx-linear-regression@1` packs one fitted ONNX linear regression graph in
a Core V1 container. DAG-ML validates the graph before packing or execution.
It accepts ONNX IR 8 with one `ai.onnx.ml` opset 1 `LinearRegressor`,
optionally preceded by a `Scaler`. Both preserve row order. Input and output
are rank-two float32 tensors with the same dynamic batch dimension. The
profile requires the canonical encoding of its admitted fields. It excludes
initializers, functions, external data and alternative graph shapes.

| Action | Python | JavaScript/WASM | Rust (`onnx-linear` feature) |
| --- | --- | --- | --- |
| `write` | `export_onnx_linear` | `write_onnx_linear` | `n4a_onnx_linear::write` |
| `inspect` | unsupported | `inspect_onnx_linear` | `n4a_onnx_linear::inspect` |
| `predict` | unsupported | `predict_onnx_linear` | unsupported |

- `write` packs the graph bytes unchanged. Core owns the archive descriptor
  and binds the graph digest to ordered feature and target names and to the
  caller's input and output representations. The model fingerprint is the
  SHA-256 of `model/descriptor.json`. Its graph digest covers `model/graph.onnx`.
- `input_representation` and `output_representation` describe the actual
  training scales. A standardized response remains standardized. Only the
  exporter knows the external transformations or measurement units. The
  archive never applies a host-side inverse transformation.
- `inspect` verifies the archive and the graph and loads no execution runtime.
- `predict` returns point values for one finite dense float32 matrix.
  JavaScript requests only `wasm` from the supplied `onnxruntime-web` module.
  The JS receipt records that request. It cannot independently attest the runtime.
- Input order must match the archive. A mismatch raises `invalid_feature_order`
  or `input_representation_mismatch`. Supply one distinct sample ID per row.
  The result carries both axes, the output representation, the graph and
  container digests, the model fingerprint and the reported runtime version.
- Rust bundles no ONNX runtime. It can prepare a plan and check an output, but
  the caller owns execution, so no Rust prediction is claimed.

Every other operation is explicitly unsupported. Reading bytes through
`n4a-container@1` grants no execution. Admission under `native-n4a-canonical@1`
is independent. The Python matrix entrypoint is internal to Benchmarks.
MATLAB/Octave declares no entrypoint and R does not federate
this profile. The [cross-host example](https://github.com/GBeurier/nirs4all/blob/main/core/tests/parity/workflows/README.md#exchange-onnx-linear-models)
compares both writers and predicts from the other host's archive against sklearn.

### Canonical V1 `.n4a` profile

`native-n4a-canonical@1` declares the real canonical actions `produce`,
`inspect`, `predict`, `calibrate` and `retrain`, each with the entrypoint that
exists in the host source:

| Action | Python | JavaScript/WASM | Rust | MATLAB/Octave |
| --- | --- | --- | --- | --- |
| `produce` | `command('n4a-produce', ...)` | `produce_n4a_native` | `produce_n4a_native` | `command('n4a-produce', ...)` |
| `inspect` | `inspect_n4a` | `inspect_n4a_bytes` | `inspect_n4a_view_json` | `inspect_n4a` |
| `predict` | `command('n4a-predict', ...)` | `predict_n4a_native` | `predict_n4a_native` | `command('n4a-predict', ...)` |
| `calibrate` | unsupported | unsupported | `calibrate_n4a_native` | unsupported |
| `retrain` | `command('n4a-retrain', ...)` | `retrain_n4a_native` | `retrain_n4a_native` | `command('n4a-retrain', ...)` |

`compile`, `fit`, `import` and `export` are explicitly unsupported in this
profile: `inspect` is not `import` (it reads and reports and grants no
executable admission), `calibrate` is not `fit`, and the sealed bytes are
returned by `produce` and `retrain`. The generator allows several actions through the same command dispatcher. The workflow profile describes a pipeline run and the conformal
profile describes its calibration. R calls the same `n4a-*` commands through
`nirs4all_command`.

**Source support is not qualification.** `supported` means the entrypoint exists
in the host source. Executed evidence is so far bounded to the IO JSON record to
`.n4a` route through the Python native wheel and the Rust owner on Linux. The
portable, retrain, WASM, CLI, MATLAB/Octave and R runtime gates are pending;
JavaScript/WASM has no calibration (and that bound does not narrow the native
Rust behavior); browser, whole-Core, general-ingestion and publication claims
remain unqualified. The container schema, profile version, Methods ABI and wire
format, recipe language and package release are independent dimensions.

The `native-conformal@1` profile uses `nirs4all.conformal.v1` for both
the calibration returned by `calibrate` and the member
`conformal/calibration.json` of the calibrated model. The same command
predicts with that file. `calibrate_predictions` works with caller-supplied
predictions. DAG-ML computes the radii, intervals and scores. Core binds
the calibration to the fitted model.

Nothing else is supported: no parity-labelled, legacy or extension profile
exists. The temporary portable runner and compiler that active callers still use
are tracked as removal work in the ecosystem removal ledger (kept by the ecosystem root, starting from `_backlogs/BACKLOG_CONSOLIDE.md`), never here.

## API

These hosts return a fresh deep copy of the same payload
(`nirs4all-core.execution-profiles.v1`):

| Host | Profiles | Manifest |
| --- | --- | --- |
| JavaScript/WASM | `capability_manifest().execution_profiles` | `capability_manifest()` |
| Rust | `execution_profiles()` | `capability_manifest()` |

The manifest holds `schema`, `aggregate`, the runtime surfaces and the profiles.
Payload fields:

- `runtime_surfaces`: `python`, `javascript_wasm`, `rust`, `matlab_octave`. R is
  not one of them.
- `profiles[]`: `id`, `version`, `title`, `surfaces`, `dependencies` (upstream
  keys), `runtime_requirements` (per surface), `content_types[]`
  (`schema`, `owner`, `carried_in`), `content_routes[]` (`operation`, `surface`, `route`, `entrypoint`, `carries`, optional `schema`/`fields`/`cli_command`, and for archive transfers `mechanism`, `archive_schema_version`, `calibration_in_archive`), `operations` and `limits`.
- `operations`: for each of `compile`, `fit`, `predict`, `import`, `export`,
  `produce`, `inspect`, `calibrate`, `retrain`, `read`, `write`, `update` and each runtime surface, either `{status: "supported", entrypoints: [{symbol,
  source}]}` or `{status: "unsupported", reason}`. `unsupported` means *not
  claimed by the profile*; it is a scope statement with a reason, not proof that
  no code exists.
- `runtime_requirements` is per surface because the routes differ. JavaScript/WASM
  runs in the browser and needs matching Core, DAG-ML, Methods and IO WASM
  builds, with no native library path and no CLI. Python can run the recipe
  and calibration commands through its native extension or the Core CLI.
  MATLAB/Octave uses the CLI. Both need a Methods library. The canonical
  profile uses the Python native extension or the MATLAB/Octave `n4a-*`
  commands. The Rust library API takes the libn4m path directly and needs no CLI.
  The ONNX linear profile needs no Methods library and no CLI; only its `predict`
  needs the caller's ONNX runtime module.
- `external_federation[]`: the `r` record (`core_runtime_surface: false`,
  `status: "externally-federated"`) pointing to `nirs4all-r` contracts, evidence
  and entrypoints for the native and storage profiles and neural prediction.
  `onnx-linear-regression@1` has no R entrypoint. R levels, fixtures and
  numerics are owned and evidenced by `nirs4all-r`.

## Ownership and generation

`compat/capabilities.toml` is the only hand-written source. Run

```bash
python3.11 scripts/generate_capability_profiles.py          # regenerate
python3.11 scripts/generate_capability_profiles.py --check  # drift gate
```

to refresh the Rust registry that Python and WebAssembly query (and, with
`--include-web`, the optional external Web metadata snapshot) together. `--check` fails on any drift and reports an absent optional
checkout as `unavailable`. The Web snapshot is a metadata definition only: it
does not certify what the pinned numerical shim staged in Web exports.

`bindings/python/tests/test_capability_matrix.py` parses the TOML owner, rebuilds
the payload, and compares it structurally with the Rust registry, with the
returned manifests, and with the source files that define each claimed
entrypoint. JavaScript initializes Core at import so `capability_manifest()`
returns its answer synchronously.

## Qualification receipt

`scripts/qualify_execution_profiles.py` writes a receipt with schema
`nirs4all.execution-profile-qualification.v1`. Each step ends in one status:

- `executed`: the command ran, passed, and a non-zero number of test bodies
  ran (counts are recorded; skipped, TODO and expected-failure bodies are never
  counted as passed).
- `unavailable`: a required executable or dependency is missing, or every body
  was skipped. An environment-gated script that exits 0 without running its body
  is `unavailable`, never `executed`.
- `unsupported`: the registry declares the operation out of scope and the host
  API actually refuses it.
- `failed`: the command or an executed assertion failed (the runner exits
  non-zero).

Each step records its `evidence` kind: `test_bodies` (counted passed/skipped/TODO bodies), `validation_check` (the generator drift check and `tsc`, counted as checks, not test bodies), `in_process_assertions` or `script_sentinel`. An executed step always has exit code 0 and a non-zero passed count of its kind. Only an exactly recognized missing dependency (for example the Web vitest DAG asset mismatch) is `unavailable`; any other startup, config, source or report error is `failed`. The Quali step runs against the Methods stage resolved by Quali's own helper (recording version, ABI, hashes and delivery) with Core replaced by a boundary stub, so it is not live Core integration.

Metadata *source* assertions (this registry against the sources) are reported
separately from native *scientific replay* (which needs `libn4m`, the CLI and
installed packages). MATLAB and Octave are separate steps. The receipt records
source revisions, dirty-content digests and the hashes of the API implementation
files, the generated data and the tests. `--require-all` additionally fails on
any unavailable step or skipped body. A receipt never certifies a release.
