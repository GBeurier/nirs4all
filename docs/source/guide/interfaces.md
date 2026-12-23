# 0. Choose the tools for your language

**Your goal:** install the package that runs your examples and understand which recipe style it accepts. If you just want to begin, choose your language in {doc}`start` and follow its shared StandardScaler → Ridge exercise.

Install the **nirs4all Python library** with `pip install nirs4all` to build analyses with Python objects, including compatible scikit-learn models. Install **`nirs4all-core`** for the Python interface to the portable workflow. A recipe that refers to Python classes needs Python. A portable recipe uses method IDs such as `models.regularized.ridge` and runs in environments that support those methods.

Several languages use the package name `nirs4all`. The table shows where to get each package and how to use it.

| Language or tool | Package and source | How to use it | Runtime |
|---|---|---|---|
| Python | `nirs4all` on PyPI | `import nirs4all` | Python controllers and native DAG/Methods |
| Python (portable workflow) | `nirs4all-core` on PyPI | `import nirs4all_core` or `import n4a` | Native dispatcher included in the wheel, with a CLI option |
| R | `nirs4all` on R-universe | `library(nirs4all)` | R bindings and the Core CLI for the native workflow |
| JavaScript/TypeScript | `nirs4all` on npm | `import … from 'nirs4all'` | Core, DAG, IO and Methods compiled to WebAssembly |
| MATLAB/Octave | MATLAB/Octave package from [nirs4all-core releases](https://github.com/GBeurier/nirs4all-core/releases) | Add the directory containing `+nirs4all` to your path | Core CLI and Methods native bindings/MEX |
| Rust | `nirs4all` on crates.io | Add `nirs4all` to your Cargo dependencies | Native Rust coordination and the Methods shared library |
| Command line | Included with the `nirs4all` Python library | `nirs4all workflow …` | Command-line interface for the native workflow |

## Which function performs my task?

| Task | Python Core | R native product | JavaScript/WASM | MATLAB/Octave |
|---|---|---|---|---|
| Declare a dataset | `dataset`, `Dataset` | `nirs4all_dataset` | `dataset` | `nirs4all.dataset` |
| Evaluate, select and refit | `run` | `nirs4all_native_run` | `run` | `nirs4all.run` |
| Predict | `predict` | `nirs4all_native_predict` | `predict` | `nirs4all.predict` |
| Export and reload workflow | `export`, `load` | `nirs4all_native_export`, `nirs4all_native_load` | `exportWorkflow`, `load` | `nirs4all.export`, `nirs4all.load` |
| Retrain | `retrain` | `nirs4all_native_retrain` | `retrain` | `nirs4all.retrain` |
| Native tuning | `tune`, `resume_tuning` | `nirs4all_tune`, `nirs4all_resume_tuning` | `tune`, `tuneBrowser` | `nirs4all.tune`, `nirs4all.resumeTuning` |
| Open saved results | `open_experiment` | `nirs4all_open_experiment` | `openExperiment` | `nirs4all.resultView` |
| Calibrate and audit | `calibrate`, `robustness` | `nirs4all_calibrate`, `nirs4all_robustness` | `calibrate`, `robustness` | `nirs4all.calibrate`, `nirs4all.robustness` |
| Raw multimodal predictor | `MultimodalPredictor` | `nirs4all_multimodal_*` | `MultimodalPredictor` | `nirs4all.MultimodalPredictor` |
| Native CPU multimodal | `run_multimodal`, `NativeMultimodal` | `nirs4all_run_multimodal`, `nirs4all_native_multimodal_export/load` | Node `runMultimodal`, `NativeMultimodal` | `nirs4all.runMultimodal`, `nirs4all.NativeMultimodal` |
| Native Core project and workspace archive | `save_workspace`, `open_workspace`, `import_workspace` | `nirs4all_open_workspace`, `nirs4all_import_workspace` | Browser `openWorkspace(indexBytes, members)` reads extracted archive bytes | `nirs4all.openWorkspace`, `nirs4all.importWorkspace` |

The [table of functions by language](https://github.com/GBeurier/nirs4all-core/blob/main/docs/SDK_API_PARITY.md) covers more tasks, such as
stacking, explanation and archives, with the exact limit of each language.

R also has a distinct local `nirs4all_run(X, y, …)` workflow. Its inputs and fitted object are not interchangeable with `nirs4all_native_run(dataset, archive, …)`. JavaScript `tuneBrowser` uses a browser-native initial-full-refit package; native CPU tuning uses its own archive contract. Consult {doc}`deployment` before transporting either.

## What does “supported” mean for an example?

Four separate questions matter:

1. Can the package **load your input** with its shape, units and missing values?
2. Can its runtime **fit this recipe** with the requested nodes and splits?
3. Can it **save and reload the learned predictor**?
4. Can your intended **other language** reload that export and predict?

Answer them in order. A JSON parser accepting an image does not mean a spectral model can fit it. A Python model saved successfully does not automatically become a browser model.

### Read the available workflow profiles

A declaration describes shape and identity. Execution means an actual runtime can consume it. Qualified replay additionally verifies the persisted model, current input schema and a fresh process. Retraining performs new fitting and has its own support contract. Do not infer any of these from the mere presence of an exported symbol.

The released common dense workflow has one complete numeric source, one regression target and SNV/Savitzky–Golay/PLS selection. The raw multimodal profile has separately qualified encoders and state. For general pipelines, grouped folds, ragged inputs and partial targets, check support in the package you plan to use.

See {doc}`/reference/public_interfaces` for the nirs4all Python functions and their requirements, {doc}`/reference/multimodal_execution_matrix` for multimodal routes, and {doc}`/reference/native_capability_preflight` for execution preflight. The [Core capability matrix](https://github.com/GBeurier/nirs4all-core/blob/main/docs/CAPABILITIES.md) records the portable product surfaces. Versions and actual qualified profiles must be checked together.

(native-runtime-setup)=
## Native runtime setup

The Python SDK 1.11 series requires Core 0.11, DAG-ML 0.13, DAG-ML Data 0.3,
IO 0.7, Formats 0.5 and Methods 1.10 (at least 1.10.1). Installing `nirs4all`
brings in these Python dependencies, including `nirs4all-methods` (import
`n4m`) and `pls4all`.

| Linux CPU operation | What to configure |
|---|---|
| Query, replay or pack a native Core project | Use a Core runtime with native workspace support. For replay, provide the matching Methods library. |
| Train or predict with `nirs4all.run_multimodal` and `NativeMultimodal` | Use the same dispatcher and identify the Methods shared library. |
| Run Python and R controllers together with `MixedProcessHost` | Supply absolute paths to both executables below and prepare the approved worker installations in the {doc}`workspace guide </reference/workspace>`. |

For the shared Python CPU examples, run this in the environment where
you installed the SDK or `nirs4all-core[all]`. Repeat it when you switch
environments or reopen a predictor in a new shell.

```bash
export N4M_LIBRARY_PATH="$(python -c 'import n4m; print(n4m.library_path())')"
```

Leave `NIRS4ALL_CORE_CLI` unset to use the wheel's dispatcher. Setting it
to the absolute path of `nirs4all-core-archive` selects a separate Core
process. The SDK's `nirs4all` command and the two Rust executables are
installed independently. To build the released CLI series with Cargo,
use a current stable Rust toolchain and the matching package series.

```bash
cargo install nirs4all --version '~0.11' --locked --bin nirs4all-core-archive
cargo install dag-ml-cli --version '~0.13' --locked
```

With Cargo's bin directory on `PATH`, check `nirs4all-core-archive workspace-capabilities`
and look for `--controller-adapter` in `dag-ml-cli execute-training --help`.
The {doc}`workspace relocation exercise <interop>` requires a Core build whose
workspace capabilities include `pack`, `unpack` and `predict_matrix`. These
are native Core workspace operations exposed through Python's
`nirs4all_core.native_workspace` and the Core CLI's `workspace` command.

## Package snapshot on 8 October 2026

The following package and source releases are published as of 8 October 2026.
Distribution status is explicit where a registry build is pending. Each package
retains its own supported profiles; this inventory does not establish that every
cross-language combination has been qualified.

| Product | Public version | Runtime boundary |
|---|---|---|
| `nirs4all` for Python | 1.4.7 | Python execution with the supported native/DAG routes |
| DAG | 0.3.41 | Public Python, WASM, Rust and R bindings |
| Core | 0.4.5 | Portable host facades; its compiled Rust dependency is DAG 0.3.41 |
| IO | 0.2.6 | Dataset assembly and explicit matrix/mask projections |
| Methods | 1.3.4 | Numerical engine, ABI 2.17.0; the `pls4all` companion is also 1.3.4 |
| Formats | 0.2.11 | Reader bindings; both Python and Rust use 0.2.11 |
| R product | 0.7.2 | R native workflow and workspace facades; GitHub source and R-universe distributions published |
| UI | 0.1.15 | Shared React components |
| Cluster | 0.1.5 | Distributed orchestration and prediction evidence |
| Studio | 0.15.2 | Public desktop installers and Docker using `nirs4all` for Python 1.4.7, DAG 0.3.41 and Core 0.4.5. This supersedes the unpublished 0.15.1 |

The standalone DAG package and Core's compiled DAG dependency are separate
runtime boundaries. Both were 0.3.41 in this snapshot. Installing another standalone DAG
version does not replace Core 0.4.5's compiled implementation. Record both
versions when describing a runtime cohort.

## Versions used by the shared native examples

The historical shared-example qualification uses Core 0.4.4 and R 0.7.1 with IO 0.2.6,
DAG 0.3.39 and Methods 1.3.4. These recorded results retain their original cohort.
Their qualification covers the explicit profiles described here;
other operator combinations require their own checks. See {doc}`interop` for
input and runtime requirements.

The native pipeline facade is Python `run_pipeline` / `NativePipeline`, R
`nirs4all_run_pipeline`, Node `runPipeline` / `NativePipeline`, and
MATLAB/Octave `nirs4all.runPipeline` / `nirs4all.NativePipeline`. Browser
`runBrowserPipeline` / `BrowserNativePipeline` has its own WASM consumer, with
`loadBrowserPipeline` and `predictBrowserPipeline` for persisted replay. These routes use upstream
Methods operators and DAG fitting, scoring and replay. Independently compared
finite regression profiles include StandardScaler → Ridge and raw PLS. They
do not establish numerical parity for the whole Methods catalog.

IO's explicit masked matrix projection accepts multiple int64 classification
target columns, with one model and observed mask per target. False cells become
zero before float32 conversion; observed labels must be exactly representable
in float32. The complete matrix API retains its single-vector classification
contract. Ragged sources require an explicit native projection before matrix
execution; an IO record alone does not execute an encoder.

Multimodal SHAP, licensed MATLAB qualification and Windows ARM64 remain deferred.
Octave qualification is distinct from running licensed MATLAB.


(when-the-full-python-sdk-asks-for-an-engine)=
## Choose an execution engine in Python

An **engine** is the runtime executing a Python recipe. General `run` selects a supported native or DAG route before fitting. An explicit engine request is strict and can reject unsupported recipes:

- `native` runs its supported portable model/data combinations.
- `dag-ml` schedules broader graph workflows, including the advanced Python examples in this guide.
- `legacy` runs the direct Python controller workflow when explicitly requested.

For the first portable recipe, use the default settings. For an advanced Python example, use its documented engine so you reproduce its behavior.


Explanation: general `run` chooses a supported native or DAG path before
execution. An explicit selector is strict. The direct Python legacy path is
requested explicitly; a runtime failure does not authorize silently changing
engines and continuing with different semantics.

| Question | Portable workflow | Workflow using the nirs4all Python library |
|---|---|---|
| What is a step? | A method ID, role and typed parameter map in a supported recipe | An operator object or supported configuration keyword |
| Where is it fitted? | Methods, with DAG phase scheduling | The selected native/DAG controller or explicit legacy host controller |
| What can reload? | The declared native state profile and signed recipe | The artifact's compatible native or host runtime |
| Can any Python object cross languages? | No; its portable method/state must exist | Host serialization usually needs its original libraries |
| Is every source executable? | Only accepted representations and projections | Runtime/controller support is checked separately from data parsing |

Start with the common workflow when it matches your task. Use the finite
`run_pipeline` recipe when you need individually fitted catalog-native nodes.
Use a multimodal task for typed encoders/fusion, and the nirs4all library for broader
Python workflows. The choice should follow required operators, masks, folds,
artifact consumer and scientific evaluation protocol.

## Operator, controller, node, role and phase

An **operator** is the computation, such as SNV, standardization or Ridge.
A **controller** adapts that operation to execution: accepted representations,
fit/predict calls, serialization and resource ownership. A **node** is one
configured operation in a graph; two nodes may use the same operator with
different parameters or source bindings. A **role** declares its task:
transformer/selector before a regressor/classifier, for the finite recipe.
A **phase** says why it runs: fold fitting, validation prediction, selection,
full refit or new-data replay.

Consequently, `roles.SNV` being present in a method catalog does not establish that a
specific controller can apply it to an image tensor. A transform with no learned
parameters still needs a schema-preserving replay path. A model accepting
multiple targets must have a declared target ordering and per-target mask
policy. These distinctions explain many preflight errors before any fitting
starts; consult {doc}`pipelines` and {doc}`/reference/native_capability_preflight`.

## Recognize the returned object

| Operation | What you inspect | What you persist |
|---|---|---|
| Common workflow `run` | Candidate outcomes and selected predictor | Workflow export plus its native model contract |
| Finite native `run_pipeline` | `outcome`, effective plan and per-node refit artifacts | `NativePipeline.export` package JSON |
| Browser `runBrowserPipeline` | Training outcome, native role artifacts and replay lineage | Exact `model.export()` text |
| Python `nirs4all.run` | `RunResult`, ranked predictions and selected models | Model exports and saved sessions from the Python library |
| Native workspace query | Run metadata and native prediction blocks with ordered identities and shape fields | Native project directory or a packed revision in a `.n4w` archive |

Do not infer a reader from a filename extension. `ridge.native.json` is a
pipeline package, `model.n4a` is a model archive and `snapshot.n4w` is a
packed Core project revision. See {doc}`deployment` for the model lifecycle
and {doc}`interop` for the workspace host calls.
