# Octave models in a Python multimodal workflow

The nirs4all Python library can schedule native DAG training and host HPO while
Methods models execute in an Octave process. The shipped example uses the
existing twelve-sample numeric NIR, image, series and metadata fixture, three
recorded parameter proposals, and a meta-model trained on out-of-fold branch
predictions. It captures all four source Ridge models and the meta Ridge in one
portable `.n4a` archive. The selected fixture recipe uses `alpha=0.05`.

This workflow requires Octave 7.1 or newer with built-in `jsonencode` and
`jsondecode`, plus compiled Methods MEX bindings. Missing runtime prerequisites
are failures in the canonical example runner. The inputs are numeric
projections; raw N-D encoders and licensed MATLAB are separate profiles.

## Prepare the runtime

Use Python SDK 1.10, DAG-ML `>=0.12.1,<0.13`, Core 0.10 and Methods 1.10 (ABI 2.31).
The installed Linux CPU test used Node 22 and GNU Octave 10.3. You need
the Methods 1.10 headers and generated export header for your platform.
Build the two MEX files against the same library used at runtime.

```bash
export N4M_INCLUDE_DIR=/absolute/path/to/methods-1.10/cpp/include
export N4M_GENERATED_DIR=/absolute/path/to/methods-1.10/build/dev-release/generated
export N4M_LIB_DIR=/absolute/path/to/public-methods-1.10/lib
export DAG_ML_OCTAVE_METHODS_PATH=/absolute/path/to/methods-1.10/bindings/matlab
export DAG_ML_OCTAVE_MEX_PATH="$DAG_ML_OCTAVE_METHODS_PATH"
export LD_LIBRARY_PATH="$N4M_LIB_DIR:${LD_LIBRARY_PATH:-}"
(cd "$DAG_ML_OCTAVE_METHODS_PATH" && octave --no-gui --no-history --eval \
  "build_mex({'n4m_role_pipeline_mex','n4m_version_mex'})")
```

DAG-ML 0.12 no longer ships the Methods example adapter. From the Python
SDK checkout, provide a local DAG-ML Git repository containing commit
`efc6d07389c161321d07d378f54f2c05a8003cf3` and a trusted Node installation
with `dag-ml-wasm` 0.12, `@nirs4all/methods` 1.10 and `nirs4all` 0.10.
The preparation command reads the fixed drivers, adapter and fixtures from
that commit. It uses the installed DAG-ML WASM binding and Core controllers
to generate a new reference and check archive replay in a second Node process.
It leaves the checkout and npm packages unchanged.

```bash
export U15="$(mktemp -d)"
python scripts/prepare_u15_capture.py \
  --dag-repo /absolute/path/to/dag-ml \
  --node-modules /absolute/path/to/node_modules \
  --output "$U15/adapter"
```

## Train and save all five models

Use the staged directory as `--dag-ml-root`. Run the following commands
with the Python interpreter containing the installed wheels.

```bash
python -I examples/user/02_data_handling/U15_octave_multimodal_archive.py \
  --dag-ml-root "$U15/adapter" \
  --octave "$(command -v octave)" \
  --workdir "$U15/train" \
  train --node-capture "$U15/adapter/node-capture.json"
```

The example calls `nirs4all.run_host_hpo_search(...)` for all three proposals
and `nirs4all.execute_training(...)` for native CV, SELECT and REFIT. DAG-ML
owns the folds, scores and selection, and Octave uses the public native
`n4m.RolePipeline` binding for the models. The example exports the captured
portable package with `nirs4all.write_portable_predictor_archive_v2(...)`.
Outputs include `five-octave-models.n4a` and `heldout-replay.json`, which contains
only current heldout sources and signed prediction contracts.

The archive is a Core V1 container with a DAG-ML Package V2 root. Container and
package versions are independent. Core's `read_archive_v2_payloads` API returns
the validated V1 manifest, selected physical members, exact package/outcome
bytes and native view. Fitted-state members follow the selected model's declared
facet paths; they are not an old physical Archive V2 inventory.

## Predict in a new process

Start a separate installed Python process. The prediction command opens a new
Octave worker with fitting disabled and supplies no targets:

```bash
python -I examples/user/02_data_handling/U15_octave_multimodal_archive.py \
  --dag-ml-root "$U15/adapter" \
  --octave "$(command -v octave)" \
  --workdir "$U15/predict" \
  predict \
  --archive "$U15/train/five-octave-models.n4a" \
  --replay-inputs "$U15/train/heldout-replay.json"
```

`nirs4all.read_portable_predictor_archive_v2(...)` validates the archive before
loading states. `nirs4all.replay_portable_predictor_archive_v2(...)` checks the
signed current cohort and independently trusted current controller manifest,
hydrates the five models, predicts and releases their native states. The output
`predictions.json` retains sample IDs, target names, predictions and lifecycle
counts. The training data and an attached training session are unnecessary for
this step.

For the canonical example runner, provide the same real runtime and fresh Node
capture explicitly:

```bash
export NIRS4ALL_CI_U15_DAG_ROOT="$U15/adapter"
export NIRS4ALL_CI_U15_OCTAVE="$(command -v octave)"
export NIRS4ALL_CI_U15_NODE_CAPTURE="$U15/adapter/node-capture.json"
cd examples
bash ./run.sh
```

The runner performs both U15 commands in separate Python interpreters and new
output directories. It fails if the inputs are absent or either operation fails.

(use-the-same-sdk-entry-points-with-another-controller)=
## Use the same Python functions with another controller

Both training functions pass the public DAG-ML contracts and callbacks through
unchanged, including candidate-local controller factories, progress callbacks
and durable HPO checkpoints. R controllers can use the same nirs4all Python functions.
`execute_training` returns the native `TrainingResult` with typed outcome and
portable export; close its attached lifetime with `detach()` after capture.
The higher-level `run(pipeline, dataset)` retains its normal `RunResult` API.

See {doc}`/reference/public_interfaces` for the portable archive callbacks and
{doc}`multimodal` for the general Python multimodal workflow.
