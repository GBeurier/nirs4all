# Public Interfaces and Runtime

NIRS4ALL has one portable workflow contract and several user surfaces around it.

The portable contract is:

```text
dataset.yaml or dataset.json
pipeline.yaml or pipeline.json
```

The public Python API runs the supported pipeline/dataset contracts. The command line starts the commands of Nirs4all Core; it does not start `nirs4all.run`. Start with the {doc}`common interface matrix </guide/interfaces>` and {doc}`task guide </guide/tasks>` to select the correct product and profile.

## Python API

| Function/class | Purpose | Typical input | Typical output |
| --- | --- | --- | --- |
| `nirs4all.run(...)` | Train/evaluate one or many pipelines on one or many datasets | Pipeline spec + dataset spec | `RunResult` |
| `nirs4all.predict(...)` | Predict from a stored chain or exported bundle | `chain_id` or model bundle + data | `PredictResult` |
| `nirs4all.run_host_hpo_search(...)` | Run native HPO with an explicitly supplied host optimizer and controller | DSL, signed envelope, manifests, HPO request and callbacks | Native trial evidence, selection and checkpoint dictionary |
| `nirs4all.execute_training(...)` | Execute a signed native DAG request with an explicitly supplied controller | Named envelopes, relations, training influence and callbacks | Native DAG-ML `TrainingResult` DTO |
| `nirs4all.write_portable_predictor_archive_v2(...)` | Transport captured portable Package V2 artifacts into Core `.n4a` | Native training outcome, package and archive identity | Archive identity and SHA-256 |
| `nirs4all.read_portable_predictor_archive_v2(...)` | Core validates the selected native closure; DAG-ML parses the exact Package V2 root | Core native Package V2 container path | DAG-ML `PortablePredictorPackage` |
| `nirs4all.replay_portable_predictor_archive_v2(...)` | Replay a signed current cohort through explicitly trusted controller callbacks | Core archive, signed request/envelopes, trust manifests and read-only callbacks | Native DAG-ML replay outcome |
| `nirs4all.calibrate(...)` | Calibrate the prediction intervals of a model | Model + labelled rows that it never saw | Calibration record (`dict`) |
| `nirs4all.calibrate_predictions(...)` | Calibrate intervals, or sets of classes, from predictions alone | Measured values, predictions and sample names | Calibration record (`dict`) |
| `nirs4all.TUNING_ENGINES` / `TUNING_DIRECTIONS` | Discover optimizer engines and objective directions accepted by the strict native tuning contract | None | Tuples aligned with `DagMLTuningSpec` validation |
| `nirs4all.TUNING_CONTRACT_KEYS` / `TUNING_OPTIMIZER_PERSISTENCE_KEYS` / `TUNING_RUNTIME_KEYS` | Separate deterministic tuning-contract keys, optimizer persistence keys, and `run(tuning=...)` runtime wrapper keys | None | Tuples for validators, bindings, CLIs and Studio forms |
| `nirs4all.NativeTuning(..., force_params=...)` | Warm-start native HPO with an explicit first trial | Public decoded parameter values keyed by `tuning.space` paths | Deterministic contract entry that can change trial order and selected predictor |
| `nirs4all.run(..., tuning={..., "resume": True})` | Resume the supported native HPO lanes | Matching workspace result, Optuna storage, or n4m file checkpoint plus the same search-space contract | Validated completed evidence followed by only the remaining work; `n_trials` is the target total |
| `nirs4all.inspect_tuning_space(...)` | Inspect canonical ordered tuning-space patches for forms, bindings and Studio | `NativeTuning`, `DagMLTuningSpec`, or mapping tuning payload | JSON-native `nirs4all.tuning.ordered_search_space` artifact with `ParameterPatch` force params and fingerprints |
| `nirs4all.get_tuning_space_schema()` / `tuning_space_schema_json(...)` | Publish the ordered tuning-space JSON Schema | None or optional JSON indentation | Stable schema for bindings, CLI validators and Studio tuning forms |
| `TuningResult.summary_artifact()` / `save_summary(...)` | Publish a lightweight HPO summary for CI, release indexes, bindings and Studio cards | `TuningResult` | `nirs4all.tuning.summary` payload or `summary.json` path, including safe persistence flags without raw storage URIs |
| `nirs4all.CONFORMAL_TUNING_SCORE_METRICS` | Discover conformal-aware objective metrics that require `score_data.conformal_calibration` | None | Tuple aligned with `NativeTuning` payload validation |
| `nirs4all.FINETUNE_ENGINES` / `FINETUNE_ENGINE_ALIASES` | Discover registry-level model-local `finetune_params.engine` vocabulary and read-only aliases | None | Tuples |
| `nirs4all.FINETUNE_OPTUNA_SAMPLERS` / `FINETUNE_OPTUNA_PRUNERS` | Discover Optuna model-local HPO controls | None | Tuples aligned with `OptunaManager` validation |
| `nirs4all.FINETUNE_N4M_SAMPLERS` / `FINETUNE_N4M_PRUNERS` | Discover native n4m model-local HPO controls | None | Tuples aligned with `N4MFinetuneManager` validation |
| `nirs4all.FINETUNE_DAGML_DETERMINISTIC_ENGINES` / `FINETUNE_DAGML_SELECTION_METRICS` | Discover deterministic DAG-ML `finetune_params` lowering subset | None | Tuples aligned with native DAG-ML lowering validation |
| `nirs4all.predict_calibrated(...)` | Give intervals to new predictions | Calibration record or `.n4a` file, predictions and sample names | `PredictResult` |
| `nirs4all.save_workspace_predict_result(...)` | Publish a public prediction result through the workspace prediction store | Workspace path + `PredictResult` + optional `X`/`spectra` evidence | Stored prediction id, with arrays and result metadata reloadable by the workspace prediction helpers |
| `nirs4all.load_workspace_predict_result(...)` | Load a workspace prediction row through the public prediction surface | Workspace path + prediction id | `PredictResult` with arrays, sample ids, model metadata and replay provenance accessors |
| `nirs4all.load_workspace_predict_results(...)` | Load workspace prediction rows through the public prediction surface | Workspace path + optional dataset name | `list[PredictResult]` preserving arrays, sample ids, model metadata and replay provenance accessors |
| `nirs4all.conformal_metrics(...)` | Coverage and width of the intervals on measured samples | `PredictResult` with intervals, measured values | One `dict` for each coverage |
| `nirs4all.robustness(...)` | Errors of a model on changed spectra | Model + labelled rows + scenarios | Report (`dict`) |
| `nirs4all.robustness_rows(...)` | The table of a robustness report | Report | `pandas.DataFrame` |
| `nirs4all.robustness_from_workspace_prediction(...)` | The robustness report of a stored prediction | Workspace path + prediction id | Report (`dict`) |
| `nirs4all.save_workspace_robustness_report(...)` / `load_workspace_robustness_report(...)` | Store and read a robustness report | Workspace path + report, or its id | Id, or report |
| `nirs4all.tune_single_estimator(...)` | Run the native single-estimator/linear tuning lane | Estimator or linear pipeline + explicit score data | `RunResult` or `TunedSingleEstimatorConformalResult` |
| `nirs4all.get_keyword_registry()` | Return the words that a recipe can hold | None | List of `name`, `place`, `status`, `text` |
| `nirs4all.get_tuning_summary_schema()` | Return the JSON Schema for `TuningResult.summary_artifact()` | None | JSON Schema dict |
| `nirs4all.tuning_summary_schema_json(...)` | Serialize the tuning summary JSON Schema deterministically | Optional JSON indentation | Schema JSON text |
| `nirs4all.get_tuning_space_schema()` | Return the JSON Schema for `inspect_tuning_space(...)` artifacts | None | JSON Schema dict |
| `nirs4all.tuning_space_schema_json(...)` | Serialize the ordered tuning-space JSON Schema deterministically | Optional JSON indentation | Schema JSON text |
| `nirs4all.explain(...)` | Generate SHAP explanations | Model/bundle + data | `ExplainResult` |
| `nirs4all.retrain(...)` | Retrain from an existing result or bundle | Source + new data | `RunResult` |
| `nirs4all.session(...)` | Reuse a selected execution session and workspace across calls | Optional pipeline and execution kwargs | `Session` |
| `nirs4all.load_session(...)` | Load an exported `.n4a` bundle for prediction | Bundle path | `Session` |
| `result.export(...)` | Export a trained pipeline bundle | Output path | `.n4a` path |
| `nirs4all.export_onnx_linear(...)` | Export a fitted scikit-learn regressor to the Core ONNX profile | Estimator, ordered axes and training scales | `.n4a` bytes |

## Exchange a fitted linear model with JavaScript

Install `nirs4all[onnx]` for the Python example. The L5 profile
`onnx-linear-regression@1` accepts a fitted `Ridge` or `LinearRegression`,
optionally preceded by a fitted `StandardScaler` in a two-step pipeline.
The model carries its feature order and response scale. Declare both scales
as used in training. A model fitted to standardized targets returns
standardized predictions. Core never applies an implicit inverse transform.

```python
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
import nirs4all_core as core

features = ["1100 nm", "1150 nm"]
x = np.array([[0.3, 0.4], [0.2, 0.6], [0.5, 0.7], [0.4, 0.5]], dtype=np.float32)
model = make_pipeline(StandardScaler(), Ridge()).fit(x[:3], [8.4, 8.6, 9.1])
archive = nirs4all.export_onnx_linear(
    model, feature_names=features, target_names=["moisture_pct"],
    input_representation="absorbance", output_representation="original",
)
Path("moisture.n4a").write_bytes(archive)
print(core.inspect_onnx_linear(archive)["target_names"])
prediction = core.predict_onnx_linear(
    archive, x[3:], feature_names=features, sample_ids=["lot-4"],
    input_representation="absorbance", ort=ort,
)
np.testing.assert_allclose(prediction["values"][:, 0], model.predict(x[3:]), atol=1e-5)
print(prediction["sample_ids"], prediction["values"])
```

In Node, install `nirs4all` and `onnxruntime-web` and save this example as
an ES module alongside the file produced above. Core can inspect the archive
before the runtime is imported.

```javascript
import { readFile } from "node:fs/promises";
import { inspectOnnxLinear, predictOnnxLinear } from "nirs4all";

const bytes = await readFile("moisture.n4a");
console.log(await inspectOnnxLinear(bytes));
const ort = await import("onnxruntime-web");
ort.env.wasm.numThreads = 1;
const prediction = await predictOnnxLinear(bytes, {
  values: Float32Array.of(0.4, 0.5),
  shape: [1, 2],
  featureNames: ["1100 nm", "1150 nm"],
  sampleIds: ["lot-4"],
  inputRepresentation: "absorbance",
}, { ort });
console.log(prediction.sample_ids, prediction.values);
```

The Python adapter uses the CPU execution provider. JavaScript requests the
WASM provider. A changed feature order raises `invalid_feature_order` and a
different input scale raises `input_representation_mismatch`. The conversion
uses float32, including coefficients from a float64 fit. Check held-out
predictions against a tolerance justified in the response units for your
application. This profile supports inspection and point prediction only.
Keep the training recipe and data separately for retraining or replay.

## Explicit portable RolePipeline archive transport

The three portable archive functions preserve the complete captured Package V2,
including a four-source numeric projection graph with five RAW
`methods_role_pipeline` artifacts: four branches and the OOF-trained meta-model.
The storage profile is `dagml_methods_role_pipeline_raw_sha256`; payloads remain
at their relative `artifacts/<sha256>.json` paths. Core validates the bounded
archive container and exact member inventory. DAG-ML validates package/outcome
links, controller contracts, artifact fingerprints and the complete union of
RAW payloads. The nirs4all Python library delegates both layers and supplies no ZIP reader, model
deserializer or numerical implementation.

Use the captured native outcome and package produced by DAG-ML CV/SELECT/REFIT:

```python
import nirs4all

reference = nirs4all.write_portable_predictor_archive_v2(
    "five_models.n4a",
    archive_id="archive:five-models",
    outcome=captured_outcome,
    package=captured_package,
)
package = nirs4all.read_portable_predictor_archive_v2("five_models.n4a")
replayed = nirs4all.replay_portable_predictor_archive_v2(
    "five_models.n4a",
    signed_predict_request,
    current_source_envelopes,
    trusted_controller_manifests,
    controller.predict_callback,
    outcome_id="outcome:heldout",
    run_id="run:heldout",
    artifact_callback=controller.artifact_callback,
)
```

`signed_predict_request` and `current_source_envelopes` are the native DAG-ML
contracts for the new, explicitly identified, target-free cohort. The trusted
manifests are supplied by the caller, independently of archive contents.
DAG-ML verifies them before callbacks. A read-only Methods controller hydrates
the saved RolePipeline N4ME states, predicts from the named numeric source rows
and releases every state, including when prediction fails. Before calling
Methods prediction, the controller must compare the saved feature names and
their order with features independently resolved from current sources and
upstream prediction inputs. Replay does not fit or request targets. Matching
Core and DAG-ML wheels providing the portable payload reader/validator and
trusted callback replay are required.

This is an explicit callback profile. Existing `nirs4all.predict`,
`load_session` and native N4MM APIs keep their separately qualified closed
PLS/Ridge contracts; RolePipeline bytes are not converted to N4MM or silently
routed into that lane. The numeric projection transport does not establish
the canonical U07 N-D encoders, its interlanguage controllers or other HPO
profiles. The deterministic five-model test capture and its provenance live
under `tests/fixtures/portable_role_pipeline/`.

The public `run_host_hpo_search` and `execute_training` entry points also expose
the native scheduling path for caller-supplied Python, R and Octave controllers.
They lazily load DAG-ML and preserve its arguments, advanced callbacks, native
errors and result objects. HPO executes FIT_CV trials and does not REFIT;
`execute_training` runs the signed request's CV, SELECT and optional REFIT.
Capture a portable package while the native `TrainingResult` is attached, then
call `detach()` after export. These functions do not lower a high-level pipeline
or implement numerical models. The runnable
{doc}`/user_guide/data/octave_multimodal` example calls both nirs4all Python functions before
capturing all five models and replaying the archive in a fresh Octave process.

## Train from Config Files

::::{tab-set}

:::{tab-item} Python
```python
import nirs4all

result = nirs4all.run(
    pipeline="pipeline.yaml",
    dataset="dataset.yaml",
    name="run_from_files",
    random_state=42,
)

print(result.best_score)
result.export("exports/model.n4a")
```
:::

:::{tab-item} R
```r
library(reticulate)
nirs4all <- import("nirs4all")

result <- nirs4all$run(
  pipeline = "pipeline.yaml",
  dataset = "dataset.yaml",
  name = "run_from_files",
  random_state = 42L
)

result$export("exports/model.n4a")
```
:::

:::{tab-item} Julia
```julia
using PythonCall
nirs4all = pyimport("nirs4all")

result = nirs4all.run(
    pipeline="pipeline.yaml",
    dataset="dataset.yaml",
    name="run_from_files",
    random_state=42,
)

result.export("exports/model.n4a")
```
:::

:::{tab-item} JavaScript
```javascript
import { spawnSync } from "node:child_process";

const code = `
import nirs4all
r = nirs4all.run("pipeline.yaml", "dataset.yaml", name="run_from_files", random_state=42)
print(r.best_score)
r.export("exports/model.n4a")
`;

const run = spawnSync("python", ["-c", code], { stdio: "inherit" });
if (run.status !== 0) process.exit(run.status);
```
:::

::::

## Predict from an Exported Bundle

::::{tab-set}

:::{tab-item} Python
```python
import nirs4all

pred = nirs4all.predict(
    model="exports/model.n4a",
    data="new_dataset.yaml",
)

df = pred.to_dataframe()
print(df.head())
```
:::

:::{tab-item} R
```r
library(reticulate)
nirs4all <- import("nirs4all")

pred <- nirs4all$predict(
  model = "exports/model.n4a",
  data = "new_dataset.yaml"
)

print(pred$to_dataframe())
```
:::

:::{tab-item} Julia
```julia
using PythonCall
nirs4all = pyimport("nirs4all")

pred = nirs4all.predict(
    model="exports/model.n4a",
    data="new_dataset.yaml",
)

println(pred.to_dataframe())
```
:::

:::{tab-item} JavaScript
```javascript
import { spawnSync } from "node:child_process";

const code = `
import nirs4all
pred = nirs4all.predict(model="exports/model.n4a", data="new_dataset.yaml")
print(pred.to_dataframe())
`;

const run = spawnSync("python", ["-c", code], { stdio: "inherit" });
if (run.status !== 0) process.exit(run.status);
```
:::

::::

## Runtime Engine

`nirs4all.run()` accepts an `engine` selector:

| Engine | Meaning |
| --- | --- |
| `None` | Respect `N4A_ENGINE` when set. Otherwise choose a profile from the input contract before training. |
| `"dag-ml"` | Run a general pipeline with native or Python host controllers. |
| `"native"` | Run a Core catalog recipe with an IO package, or request a supported portable training profile. |

Explicit and environment-selected `legacy` and `dual` requests raise
`ExecutionProfileError`. The same applies to `allow_fallback=True`.
Missing bindings and operator errors propagate to the caller.

For `engine="dag-ml"`, a concrete scikit-learn classifier or regressor determines
its pipeline's task. The same continuous dataset can therefore feed separate
regression and classification pipelines. A classifier after ordinal target
discretization uses the fitted transform's class IDs for native score references,
predictions and exported archive replay. It does not map class predictions back
to representative continuous bin centers. The original dataset targets remain
unchanged. Public successive model checkpoints resolve their tasks separately;
a single native graph mixing regression and classification is refused.

Cross-validation supports explicitly fixed `roles.RangeDiscretizer(edges=[...])` cut
points as the sole target-processing step. Each fold fits its target transform
only on its training rows, and native classification scores share one declared
class domain. Uniform and quantile ordinal
`roles.IntegerKBinsDiscretizer` transforms also support learned
boundaries with DAG-ML target-domain schema v1. This bounded
profile requires KFold, one complete target, one terminal classifier, and one
full-training refit. Native validation scores are averaged across folds for model
selection (`fold_id="macro"`); each train/validation/test score uses that fold's
own fitted bin map. No pooled OOF predictions, weighted ensembles or votes mix
different maps. Score metadata and captured archives retain recipe, exact fitted
boundaries, encoder versions, hashes and training sample IDs. PREDICT reuses the
captured refit domain without fitting on the inference cohort.
For scoring newly observed targets, `prediction.scoring_targets(y_observed,
validity_mask=None)` applies the captured target map and the original nirs4all Python numeric
conversion. Its versioned result carries `values`, `validity_mask`, the canonical
`binary_classification`/`multiclass_classification` task for `eval_multi`, and the
target-domain provenance. Missing, nonfinite and unseen input labels stay masked.
The method preserves the original observations and returns `None` for prediction
paths without this categorical projection. Its fitted context stays private to
the live prediction result; serialized metadata alone cannot recreate the map.
Combined results refuse a global `best` across pooled OOF and macrofold protocols,
or across different target recipes/partitions. Inspect individual `result.runs`
when comparing distinct target contexts.

Learned bins remain supported with one full-training fit without CV. Such a run
has no independent model-selection holdout when test also supplies validation;
the existing no-split warning applies. Branch-local binning, repeated target
processing, continuous transforms after binning, and learned CV with composed
target transforms, repetition groups, collapsed bins, host finetuning or multiple
refits, or Python-expanded candidate comparisons are outside the bounded profile
and fail explicitly. A native extension without the declared target-domain
capability refuses learned CV before fitting. DAG-ML 0.3.42 was the minimum
version when this profile was introduced.

Use `engine` to select the execution route in `nirs4all.run(...)`. An explicit
`native_profile` requires a standalone run with `engine="native"`.

The SDK 1.11 base installation includes the strict Archive V2 path. Its native
dependencies are `dag-ml>=0.13,<0.14`, `dag-ml-data>=0.4,<0.5`,
`nirs4all-io>=0.8,<0.9`, `nirs4all-formats>=0.6,<0.7`,
`nirs4all-core>=0.11,<0.12`, `nirs4all-methods>=1.11,<1.12` and
`pls4all>=1.11,<1.12`. The `nirs4all[native]` compatibility extra repeats
the Core, Methods and pls4all requirements for existing deployment commands.

Historical SDK 1.0.1 qualification used `dag-ml==0.3.25`,
`dag-ml-data==0.2.11`, `nirs4all-io==0.1.18`, `nirs4all-core==0.3.30`
and `nirs4all-methods==1.0.18`. Use these pins only to reproduce that release.

The native archive training compiler accepts only KFold followed by either a
terminal `PLSRegression` or the exact
`roles.SNV -> roles.SavitzkyGolay -> PLSRegression` sequence. SNV is
row-wise with `ddof=0`; Savitzky-Golay is smoothing-only (`deriv=0`,
`delta=1.0`) with `mode="interp"` written in the recipe; PLS keeps `scale=True` and its other public defaults. Raw PLS is
serialized as N4MM format 3 by Methods 1.3.7 and later, including component
resolution state; legacy raw format 1 and embedded format 2 remain readable. Both scalar
and multi-target regression are supported when target names are explicit.
Anything outside this profile is refused before execution, with no legacy,
pickle, plugin, or Python preprocessing fallback.

### Methods 1.7 recipe parameters

The `n4m.GroupSparsePLS` recipe takes one `group_assignment` ID per feature.
`keep_groups` accepts a count or a list of counts by component, with zero
retaining all groups. The defaults are `n_components=2`, `keep_groups=0`,
`mode="regression"`, `scale=True`, `max_iter=500`, and `tol=1e-6`.

The `n4m.SPA` recipe takes `m_min=1`, `m_max=0`, `autoscaling=False`, and
`elimination=True` by default. A zero maximum lets Methods choose the upper
bound from the fit data. For exactly five features, use `m_min=5`, `m_max=5`,
and `elimination=False`.

`n4m.ContinuumRegression` takes `alpha` in `[0, 1)`. Zero gives OLS, the
default of 0.5 gives PLS, and values approaching one approach PCR.
The portable affine envelope uses `root_stop="roundoff"`. Other stopping
profiles resolve through the Methods role.

Use the exact Methods IDs `n4m:preprocessing.scatter.vsn` and
`n4m:preprocessing.scatter.correlation_weighted_snv` for the two scatter
transforms. The `n4m.VSN` alias selects the correlation-weighted role when
given `eps`, and the Rabatel VSN role when given `compat`.

For generic selectors, use a catalog role such as
`{"class": "n4m:selection.random_frog", "params": {"top_k": 5, "seed": 7}}`.
The portable `n4m.Selector` envelope also requires a catalog ID in its
`method` field, for example `selection.spa`. Historical selector names
such as `spa_select` and `random_frog_select` are refused. Methods validates
the envelope's `n_components` and applies it only to roles that accept it.
An explicit component count in `method_params` takes precedence.

### Methods fit inputs in Python controllers

The Python transformer and model controllers read declared Methods fit inputs
from the current fit rows. They use numeric feature headers for `axis`, source
widths for `blocks`, and dataset group IDs for `groups`. `sample_weight` comes
from a metadata column that the step declares, as described below. Without this
declaration every row has weight 1. Source blocks require contiguous columns after
flattening. Axis conversions propagate the fitted output coordinates and units.
Cross-validation fits selectors, scalers, transfers and exclusion filters on
each fold's training rows, including transforms inside feature augmentation.
This also applies to steps that learn without targets. A Methods role with
only input width as state or a scikit-learn transformer with
`requires_fit=False` can run once. An explicit `fit_on_all=True` applies
during full training. Each CV fit still uses its training rows. A step that
learns from targets ignores `fit_on_all` and fits on the training rows only.
A class of your own counts as such when its `fit` reads `y`, also to check it or
to pass it on.
Learned exclusion filters keep every validation row in the out-of-fold predictions.
Only the training rows flagged by that fold's filter are removed from its fit.

Prediction replays each fold's transforms before flattening features for
scikit-learn. A separation branch that depends on tags or metadata needs
those routing inputs. Its fold-specific assignment cannot be recovered
from a raw feature matrix alone.

Estimators including POPPLS retain their own internal CV by default. To
require the pipeline split, set `{"fit_inputs": {"fold_ids": "pipeline"}}`
on the model or preprocessing step. For `AOMPLSRegressor` of
`n4m.model_selection.aom_search`, set `train_params.use_pipeline_folds_for_aom`
to `"required"` for the same guarantee, `"auto"` for optional forwarding, or
`False` to disable forwarding. The AOM nodes of `n4m.roles` make their own folds.
Full-training refits can reuse the original folds.

Each fit slice numbers surviving folds from zero. Roles declaring
`validation_fold` keep the original numbers so the selected validation
fold retains its identity. Each row must belong to exactly one validation
fold and each training set must be the complement of validation. If the
split cannot be represented, a required request raises an error and optional
forwarding leaves the estimator's own CV in effect.

Optuna and n4m trials resolve fit inputs on their own training rows, and give
every row weight 1. `finetune_params` on a model that declares `fit_inputs` is
refused: give the values to try as choices instead, for example
`"n_components": {"_range_": [1, 10]}` beside `model`.
A missing required input stops the study. A single holdout groups
observations by the dataset's repetition column, falling back to
`physical_sample_id` and then augmentation origin. All repetitions stay
together. Only children of training observations join the training set,
and only originals contribute to validation.

A step can declare `fit_inputs` beside `model` or `preprocessing`. For example,
`{"fit_inputs": {"external_parameter": "temperature"}}` reads that metadata
column in fit-row order. A `groups` declaration can name a different metadata
column. Use `{"fit_inputs": {"feature_groups": [0, 0, 1, 1]}}` for a static
feature partition. A feature-group column can also hold the same list on every
fit row. `{"model": roles.WeightedPLS(n_components=5), "fit_inputs":
{"sample_weight": "w"}}` weights each training row with the column `w`.

A run reads `fit_inputs` in a single chain of `n4m` and other steps, which can
join features with `{"merge": "features"}`, and in branches without a merge. A
stack, a merge of predictions or rows by metadata, `by_source` branches, a
`MetaModel` and a scikit-learn step refuse them before the training. `retrain`
reads them from the new data with `mode="full"` from an `.n4a` file. The transfer
mode, and the full mode from `result.best`, refuse a model that declares them.

With two aligned sources the controller can provide the other source as
`X_target`. This source is a fit input only: the model does not receive its
columns, and a new prediction takes the primary source alone. Set `target_source` to select a reference source by zero-based index
or `target_partition` to select an independent reference partition. Independent
references must be physically disjoint from all fitting and evaluation samples,
including held-out repetitions. The names
`train`, `val`, `validation`, `test` and `all` cannot designate a reference.
An unavailable required input raises an error before fitting.

### Methods controllers and catalog recipes

The general DAG profile resolves each operator separately. Core handles
`n4m.roles` estimators and serialized `n4m:<method_id>` references. A mixed
chain can put a scikit-learn scaler between a Methods transformer and a
Methods selector, then train a PyTorch model. All four nodes share one DAG
schedule. Each learned operator fits on the training identities for its
fold. The validation and retained test rows stay outside the fit.

`result.execution_lane` reports `"native_methods"` for a callback-free
Methods graph, `"host_callback"` for Python operators and `"mixed"` for
a combination. Exported mixed predictors retain Python host dependencies.
An unsupported operation raises an error before a different implementation
could be selected. For instance, an adaptive host search cannot reuse an
outer-fold Methods projection as its inner-fold training input.

To run a Core catalog recipe, pass the IO dataset package returned by
`Dataset.to_dict()`. This example uses a source called `spectra` and returns
Core's operation blocks, including the sample identities.

```python
import nirs4all

recipe = {
    "steps": [{"method_id": "preprocessing.scatter.snv", "role": "transformer"}],
    "candidates": [{}],
}
result = nirs4all.run(recipe, package, engine="native")
blocks = result.record["blocks"]
```

Use `with nirs4all.session(pipeline=recipe, engine="native") as session`
to keep the recipe and call `session.run(package)`. A fitted predictor
accepts `session.predict(X, sample_ids=ids)`. Supply fresh row-bound
operands to `session.retrain(new_package, operands=operands)`.
For a typed analytical procedure, use
`from nirs4all.api.catalog import analyze` and call
`analyze(source, operation)` with the Core chart source and operation.

For structured analyses, supply an ordered subset of the source identities.
The following example returns predictions in the order `a`, `b`, with values
-8 and 2. A missing sample fails before evaluation.

```python
from nirs4all.api.catalog import analyze_numerical

result = analyze_numerical(
    {"sample_ids": ["b", "a"], "cols": 2, "x": [2, 1, 3, 5]},
    {"method_id": "diagnostics.explain.linear_shap",
     "model": {"kind": "affine", "coefficients": [2, -3],
               "intercept": [1], "reference": [0, 0]}},
    sample_ids=["a", "b"],
)
```

For a [Core stack recipe](https://github.com/GBeurier/nirs4all-core/blob/main/tests/parity/catalog/README.md#structured-procedures-and-stacks),
pass `pipeline={"stack": stack}` and `operands=operands` to the native run.
Inner training folds produce held-out features for the final learner.
The fitted package can predict using only the feature matrix and sample IDs.
The two AOM campaign regressors use ordinary native regressor steps.

A general DAG request can also load a serialized pipeline.

```python
result = nirs4all.run(
    pipeline="pipeline.yaml",
    dataset="dataset.yaml",
    engine="dag-ml",
    random_state=42,
)
```

## Python-host `.n4a` storage

In nirs4all, Python-host bundles use Core V1 schema `nirs4all.n4a.container.v1`,
required feature `nirs4all-python-host@1` and owner `nirs4all.python-host`.
Root `manifest.json` is the Core inventory; `host/bundle_manifest.json` contains
the Python bundle metadata. Storage uses uncompressed `zip-stored.v1` and has no
public `compress` option. This describes the unpublished local source cohort,
not a published release or a cross-language execution guarantee.

Core validates storage inventory and integrity. The Python library’s semantic and sidecar checks
and full verified extraction into a private file precede trusted joblib loading.
These Python/joblib artifacts remain nonportable and require a trusted producer;
checksums do not make pickle safe or establish native executability. Old nirs4all Python ZIP
inputs refuse explicitly with current re-export advice and no reader shim.
The explicit native Package V2/V3 lanes remain separately qualified and are distinct from old nirs4all Python ZIPs.
Package V2 (predictor) and Package V3 (standalone full-refit child) exports are Core V1
containers that require the `native-methods-package@1` feature; the package schema versions 2
and 3, the container version and the Methods ABI/wire versions are independent. The nirs4all Python library opens the
container once through Core (`open_native_package` over the same handle), routes on the native
view's `package_schema_version` and passes that retained proof to every read and replay of the
call; it selects no root or entrypoint and validates no closure itself. Core never replaces an
existing file, so Package V2 exports stage a new path and replace atomically while Package V3
exports refuse an existing destination. Pre-V1 physical Archive V2/V3 ZIP files are refused with
re-export advice; there is no reader or converter. A Session that loaded a native Package V2 keeps
its Core handle, so replacing the path afterwards cannot change the bytes it validated.

`open_n4a_source` supplies a shared `N4aSource`. Readers such as
`BundleLoader(path, source=source)` borrow a supplied source; its caller keeps it
open for lazy reads and closes it afterward. A standalone `BundleLoader` owns
and closes its own opening; use its context manager. Core-validated
owner/feature/profile declarations determine routing. The V1 schema alone and
the filename suffix do not distinguish Python-host from canonical native execution.

The V1 host transport has no intrinsic `.n4a` content-size cap. Models and JSON
still materialize within the host allocator's capacity. Optional host-authorized
`memory_budget_bytes` on low-level Core/host storage APIs bounds Core's working
allocations only. This is neither a high-level `predict`/Session option nor a total
process-RAM guarantee. Structural, schema and integrity checks remain.

## Canonical Core `.n4a` profile

`nirs4all.run(..., engine="native", native_profile="nirs4all.n4a.container.v1")`
produces a canonical Core container through Core's single native fit
(`nirs4all_core.produce_n4a_native`). It is explicit and opt-in; it never falls back to
the explicit native Package V2/V3 lanes or Python-host execution, despite the shared V1 storage
schema. The profile is contingent on a
`nirs4all-core` that provides the producer, inspector and replay functions; without them
the call raises `CanonicalN4aDependencyError`.

| Item | Contract |
| --- | --- |
| Pipeline | A native recipe (`steps`, `candidates`) as a mapping or a JSON/YAML path. Step lists are refused; a classifier final step is refused (regression scores only). |
| Dataset | `dataset=<IO record path, bytes or nirs4all_io.Dataset>` plus `source_id=<id>`. Path and bytes records are passed to Core unchanged; an IO `Dataset` is passed as its complete compact JSON record (`Dataset.to_dict()`). |
| Result | `CanonicalN4aRunResult`: scores projected from Core's training outcome, `selection` (the owner's single OOF SELECT decision: variant, metric, objective, level, score), `native_archive_reference` (`container_id`, `archive_sha256`) and `canonical_view` (manifest, receipt, training, limits). |
| Scores | The winner comes only from the outcome's `selected_variant_id`, `selection_output_id` and `execution_bundle.selections`; a missing, ambiguous, non-OOF or inconsistent decision is refused. `best_score` (and the shortcut matching the selection metric) is Core's selected OOF score, never a retained-test value or a report-order winner. A shortcut for a metric that was not selected is unavailable: `best_mae` is `None`, and the others (`best_rmse`, `best_r2`, `best_accuracy`) are NaN. The train-only Core producer admits no held-out test rows, so this profile has no retained-test scores (`best["test_score"]` and `final_score` are `None`). |
| Export | `result.export("m.n4a")` writes the already sealed bytes atomically. It never trains, replays or re-inspects; selectors and non-`n4a` formats are refused. |
| Predict | `nirs4all.predict("m.n4a", {"record": <IO record>, "partition": <partition>}, engine="native")` reuses one opened Core V1 source, reads its readability receipt and `training_view`, and passes the same Core file handle to `nirs4all_core.predict_n4a_native(..., record=..., entrypoint="predict-external", ...)`. Core refusals propagate. |
| Retrain | `nirs4all.retrain("m.n4a", <new IO record path or bytes, or {"record": ...}>, engine="native")` (the source may also be the `CanonicalN4aRunResult`) makes Core read the recipe and source id stored in the validated container and run fresh cross-validation, selection and refit on the new record (`nirs4all_core.retrain_n4a_native`). It is always a fresh full retrain: you supply no recipe or source id, and `transfer`/`finetune`, `new_model`, `epochs` and sessions are refused. The only accepted option is `methods_library_path`. It returns a new `CanonicalN4aRunResult` (same score projection and `export()` as `run`); the source file and result are unchanged. Routing uses Core-validated owner/feature/profile declarations, and a canonical native archive without `engine="native"` is refused instead of reaching the bundle, V3 or legacy lanes. An installed `nirs4all-core` without `retrain_n4a_native` refuses retrain only (`CanonicalN4aDependencyError`); produce, inspect and predict are unaffected. The shared real-Core gate passed for the tested native profile (`tests/integration/canonical_n4a_retrain_gate.py`). |
| Inspect | `nirs4all.inspect_n4a(path)` returns Core's validated view. |
| Routing | Core V1 schema is shared by canonical native and Python-host storage. Core-validated owner/feature/profile declarations select the route; old nirs4all Python ZIP inputs refuse with current re-export advice. |

Explicitly refused rather than ignored: `random_state` (Core's producer exposes no seed),
`tuning`, `calibration`, `terminal_predict`, sessions (`load_session` of a canonical file
raises `NotImplementedError`), `workspace_path` and other host options, `refit=False`,
`cache`/`project`/`results_path` and charts. The cross-validation, selection and refit
configuration is whatever the recipe and Core's producer define. The profile covers native
linear single-source regression only and makes no claim for host (Python) models.

## Native lifecycle

`engine="native"` is a fail-closed portable Methods lane, distinct from the
general `engine="dag-ml"` host runtime.

The native lifecycle covers portable training, identity-bound prediction,
Archive V2/V3 replay and explicit native sessions. Nested PLS-to-Ridge stacking
requires partitioned outer CV so every sample has exactly one outer OOF row.
Unsupported transfer, finetune, explanation, generation, archive, or workspace
forms fail before execution without a fallback.

### Live Methods execution observation

`native_execution_claim` and `native_execution_is_live` expose an audit-only,
process-local observation of the exact strict Methods call while its owner is
open. It is not a portable attestation: `result.close()` or `result.detach()`,
and `NativeMethodsSession.close()`, invalidate the live observation. The signed
outcome and portable package remain authoritative, so
`result.export("model.n4a")` may still write the Core Archive V2 after the live
façade has been released.

### Supported strict terminal form

`run(..., terminal_predict={"X", "sample_ids"}, engine="native")` is the
supported callback-free DAG-ML CV→REFIT→terminal-PREDICT facade. It requires
finite prediction arrays and explicit stable identities. The opaque frozen
receipt is process-local; Archive V2 never archives, reloads, or forges that
terminal receipt. Unsupported shapes fail before native data execution without a retry.

## Environment switches

| Variable | Effect |
| --- | --- |
| `N4A_ENGINE=native` or `dag-ml` | Select a native engine for calls that do not pass `engine=` explicitly. The package default is `native`; ambient `legacy` and `dual` are refused. |

See {doc}`native_capability_preflight` for the limitation-to-preflight matrix.
| `N4A_NATIVE_RESULTS=/path/to/results` | For dag-ml runs, request native result output. |

## CLI Commands

The {doc}`command line <cli>` checks recipes and datasets, reads workspaces and starts the other
commands of Nirs4all Core. `nirs4all help` lists them.

## Result Objects

`RunResult` exposes:

| Accessor | Purpose |
| --- | --- |
| `best`, `final`, `cv_best` | Best/final prediction entries. |
| `best_score`, `best_rmse`, `best_r2`, `best_accuracy` | Convenience score fields. |
| `top(n=...)` | Top prediction rows. |
| `filter(...)` | Filter prediction rows. |
| `models` | Per-model refit result handles when available. |
| `export(path, format="n4a")` | Export the selected model bundle. |

See also {doc}`api/session`, {doc}`predictions_api`, and {doc}`/api/module_api`.

## Prediction intervals and robustness reports

Both records are plain dictionaries that JSON can hold, and that Nirs4all Core writes: `nirs4all.conformal.v1` and
`nirs4all.robustness.report.v1`. {doc}`/user_guide/models/calibration_and_robustness` explains the functions and their options. A robustness report never changes a
calibration.

## Standalone predictions

`nirs4all.save_workspace_predict_result(path, result, X=..., spectra=..., result_metadata=...)` writes a
`partition="prediction"` record. It refuses evaluation partitions and caller-supplied `pipeline_id` or `chain_id` before
creating a project. To keep a link to a trained run, call `nirs4all.predict(..., save_to_workspace=True)` with its
selected model or chain in the same workspace. `load_workspace_predict_result` reads one prediction, and
`load_workspace_predict_results` reads all of them. See the
[storage reference](storage.md#publish-and-load-standalone-predictions).

The Python host can preserve a dense input matrix or named IO sources with
`nirs4all.run(..., workspace_path=project, retain_inputs=True)`. Retention defaults to off. Read the stored rows by
physical ID with `WorkspaceStore.iter_prediction_records(include_inputs=True)`. See
[input retention and trusted replay](workspace.md#retain-inputs-for-inspection-and-replay).

(read-only-sdk-host-json-inspection)=
## Inspect JSON in a Python host bundle without modifying it

`inspect_n4a(path, *, source: N4aSource | None = None, include_host_json=False)` keeps
its existing default Core view. Host JSON mode preserves the original JSON bytes from the Python bundle,
complete decoded values and member/artifact/content-type/inventory identity, without
loading joblib/pickle or extracting fitted objects. The Python bundle’s roles distinguish the raw
bundle manifest, cosmetic prediction config, original training declaration, chain,
trace, fold weights, relation replay manifest and source training capture. Additional
declared host JSON has role `host_json`; fitted/blob artifacts have descriptors only.
Absent original training declarations or score context are not reconstructed.

The result contains `profile`, `operation`, `view` (Core report),
`bundle_manifest_bytes` (or `None`), `documents`, `opaque_artifacts` and `validation`.
Documents contain `role`, `member`, `artifact_id`, `content_type`,
`inventory_sha256`, `byte_length`, `bytes` and `json`. Existing `BundleLoader`
pre-model checks run when a bundle exists; bundle-less inspection reports they did
not run. This does not evaluate scientific scoring or executability.

For a retained Core file use the single borrowing seam
`open_n4a_source(path, *, memory_budget_bytes=None, core_file=None)` in the Python library’s host
container module, then pass the returned source to `inspect_n4a`. The borrowed file is
never reopened or closed by the Python library. The source releases only its local references.
The outer Core context owns its lifetime. Path is caller context; actual receipt
identity binds the retained bytes. Owned source calls still open/close normally.
No fallback to historical physical ZIP, serializer execution or native refit occurs.
