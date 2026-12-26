# Workspaces

The SDK publishes supported runs to a native Core project directory.
`nirs4all.run(..., workspace_path=path)` creates a project at a fresh path
or appends to an existing project. To initialize one explicitly, use
`nirs4all workspace-create --workspace PATH` or Core's `native_workspace(path, "create",
project_id=...)`.

Use the workspace ID, revision and run ID together when reading a
specific snapshot. A Core or SDK read-only handle reads the revision that
was current when it was opened. Other processes can write at the same time.
Open a fresh handle to see their runs. Reads fail with `revision_conflict`
only after a run has been removed. Use Core's `backup` operation to take a
consistent directory snapshot.

Several processes can train in one workspace at the same time. Each run is
stored after the last commit of the others. Create the workspace first, or
let the first run create it. A workspace and an `.n4a` file can be on a disk
without hard links, such as an exFAT USB key.

Previous SDK SQLite, DuckDB and filesystem workspace formats require the
software that wrote them. The current SDK provides no conversion. Keep old
workspaces intact and use a separate path for a new project.

## Native project training

Create a project once with Core. For a four-source early-fusion Ridge
campaign, use the pipeline and IO cohort from
`examples/user/02_data_handling/U07_multimodal.py`. The example's
`GroupKFold(3)` and optional model grid are supported. Run the following
after defining `make_pipeline` and `make_cohort` from that example.

```python
import nirs4all
from nirs4all_core import native_workspace
from nirs4all.pipeline.dagml.native_workspace_projection import NativeWorkspacePublicationError

project = "trial"
native_workspace(project, "create", project_id="trial")
try:
    result = nirs4all.run(make_pipeline(backend="methods"), make_cohort(),
                          engine="dag-ml", workspace_path=project, random_state=17)
except NativeWorkspacePublicationError as error:
    error.result.export("recovered.n4a")  # Optional local export without another fit
    raise
metadata, = result.per_dataset.values()
run_id = metadata["run_id"]
observations = native_workspace(project, "query_observations", read_only=True,
                                run_id=run_id, expected_revision=metadata["workspace_revision"])
native_workspace(project, "backup", destination="trial-backup", read_only=True)
```

For this Methods campaign, use `save_artifacts=True` and enable the
full refit. The example qualifies individual regression campaigns.
Global `tuning=` is outside this Methods profile.

Each campaign gets a fresh DAG run ID. Use the training request fingerprint
to distinguish signed inputs. The request and plan labels can repeat.
Core stores the request, outcome, predictor package, scores and selected
aggregate observations in one append. No SDK store or second archive is
written automatically. Keep projects and backups private.

The SDK measures the runtime inventory before the training and stores this
one. If a measured file changes during the training, a warning names it. Use a
Core build that accepts `workspace_id` on `import_training`. Core verifies
the original project identity on the same catalog connection used for
publication. A different project gives `workspace_identity_mismatch` even
at the same revision. Keep the directory stable during the operation. A
commit by another process during the training does not stop the
publication, whatever the size of the model. A run in a group
fails when the group was closed during the training, or with
`revision_conflict` when other writers commit at each of 50 attempts.
The exception then keeps the completed result, which you can export.

To check the recorded files on a trusted host, supply the same component
IDs and their local paths. The inventory includes Python, the Core and SDK
controllers, the loaded Methods library and the DAG-ML native extension.
It does not cover every Python dependency or recreate the environment.

```python
import sys
import n4m
from dag_ml import _dag_ml
from nirs4all_core.methods import multimodal
from nirs4all.pipeline.dagml import methods_multimodal

installation = {
    "runtime": "python", "executable": sys.executable,
    "components": [
        {"id": "controller", "path": multimodal.__file__},
        {"id": "n4m", "path": n4m.library_path()},
        {"id": "sdk-controller", "path": methods_multimodal.__file__},
        {"id": "dag-ml", "path": _dag_ml.__file__},
    ],
}
checked = native_workspace(project, "verify_installations", read_only=True,
                           run_id=run_id, installations=[installation])
```

To predict from a backup in a compatible, trusted environment, export
the retained pair to a new directory and use the SDK Archive V2 route.
Here `run_id` is the earlier ID, also available through Core's `list`.

```python
import dag_ml
from nirs4all.api.portable_archive import write_portable_predictor_archive_v2

native_workspace("trial-backup", "export_training", read_only=True,
                 run_id=run_id, destination="retained")
write_portable_predictor_archive_v2(
    "winner.n4a", archive_id="archive:trial",
    outcome=dag_ml.TrainingOutcome.from_path("retained/outcome.json"),
    package=dag_ml.PortablePredictorPackage.from_path("retained/package.json"),
)
predictions = nirs4all.predict("winner.n4a", make_cohort(29, prediction=True))
```

## Retained Python host fits

A supported Python campaign with `save_artifacts=True` can publish the
validation evidence and the fitted closure used for prediction in one
Core transaction. Use `save_artifacts=False` for report-only publication
where supported. Read-only inspection does not load fitted model state.
On a compatible Python host, replay can reuse a matching live REFIT within
the open result. Reopening stored state requires `trust_host_state=True`.
Supply it only for projects from a trusted source because loading Python
state can execute code. Replay verifies the archive and measured runtime
before loading state. It uses the saved fit.

Any pipeline that trains on this host can keep its fitted model, including
your own transforms, filters, estimators and Torch modules. Core records the
files that define the Python components. After an update of Python or a
package, the model still opens, with one warning that gives the old and the new
version of each changed package. When the source file of your own component has
changed or is missing, the replay is refused with the name of its module. The
files are measured as follows:

- scikit-learn, Methods and the SDK are measured for every run;
- supported optional packages, such as LightGBM, XGBoost, Torch on CPU and
  the SDK factories, are measured by wheel and native library;
- every other component is measured by the source file of the module that
  defines it, or by the version metadata of its wheel.

A class defined in a notebook has no source file. The run keeps the model and
lists the module under `python_unmeasured_modules` in its provenance. The
class must exist in the process that reopens the model. Publisher trust and
the rest of the Python environment remain the caller's responsibility.

A pipeline without a single replayable REFIT keeps its scores and predictions.
The run then warns that the workspace has no fitted model for it.

### Retain inputs for inspection and replay

Set `retain_inputs=True` to store the physical inputs alongside a Python
host experiment. This is opt-in. The data are part of the workspace and
its exported `.n4w` snapshots. Treat those files as copies of your data.
The option works independently of `save_artifacts`. A report-only run
can keep inputs for inspection without saving a fitted model.

The following example uses a temporary project and a measured test split.
Only the last call needs permission to deserialize the fit. Use it with
a project you trust.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.workspace.store import WorkspaceStore

x = np.random.default_rng(108).normal(size=(48, 12)).astype("float32")
y = x[:, 0] + x[:, 5] - x[:, 8]
data = {"train_x": x[:36], "train_y": y[:36], "test_x": x[36:], "test_y": y[36:]}
with TemporaryDirectory() as directory:
    project = Path(directory) / "project"
    with nirs4all.run(
        [KFold(3), StandardScaler(), Ridge(alpha=2.5)],
        dataset=data, workspace_path=project, retain_inputs=True,
        save_artifacts=True, save_charts=False, verbose=0,
    ) as run:
        with WorkspaceStore.open_readonly(project) as store:
            receipts = store.retained_input_evidence(run.predictions)
            assert any(r["status"] == "ready_for_spectral_replay" for r in receipts)

    with WorkspaceStore.open_readonly(project) as store:
        final, = (
            row for row in store.iter_prediction_records(include_inputs=True)
            if row["partition"] == "test" and row["fold_id"] == "final"
        )
        np.testing.assert_array_equal(final["X"], x[36:])

    audit = nirs4all.robustness_from_workspace_prediction(
        project, final["prediction_id"], trust_host_state=True,
        scenarios=[{"kind": "spectral_offset", "severity": 0.125}],
    )
    assert audit["reference"]["trained_samples"] == 0
```

Rows are matched by observation ID in prediction order. For a dense
`SpectroDataset`, the supported input is one complete finite matrix with
one processing, exposed as `row["X"]`. For a supported Python host run
over an IO `MultimodalDataset`, `row["input_dataset"]` is an IO `Dataset`
containing the named sources, axes, units, partitions and presence masks.
It contains no targets. These rows remain separate sources and require
a matching multimodal consumer. They do not qualify for the dense
spectral replay above. Generated and reshaped rows are refused. With
`sample_augmentation`, the inputs of the original rows are kept. A training
prediction that holds augmented rows has no `X`.

Read-only queries never load fitted Python state. Spectral replay requires
the selected final regression output, measured targets, retained spectral
inputs and the corresponding saved REFIT. The replay checks the original
predictions before applying perturbations. A CV row cannot borrow the REFIT.

### Read scores and partially observed targets

Inspect `native_workspace(path, "query", run_id=run_id, read_only=True)
["result"]` or use `open_workspace(path)` from Core. Follow
`predictions[*].score_links` to the corresponding `score_set.reports`.
Match producer node, producer port, variant, partition, fold and level,
including null fields. Use the linked report for the measured score and
its selection or reporting scope. For example, a final row's test link
identifies the held-out measurement, while a validation link can refer to
out-of-fold evidence. Earlier supported native results can lack links.

For supported partial regression targets, the native
`dag-ml.score-links.v2` profile retains a per-cell `y_true_mask`, target
order and physical sample IDs with the prediction row. The serialized
truth has a zero placeholder where the mask is false. Use the mask and
shape on raw Core reads. SDK array readers expose those cells as `NaN`
and preserve observed zeros and measured scores. Replay points remain
aligned with the original sample IDs and target columns.

### Read scores by independent experimental unit

The `dag-ml.score-links.v3` profile distinguishes a physical sample, such
as one scan, from its independent experimental unit, such as the leaf
scanned several times. Declare that relationship with
`independent_unit_ids`. Splitter groups are a separate input. For example,
a batch can keep several leaves together in a fold while each leaf still
contributes one observation to the independent-unit score.

Physical train and test rows retain their sample IDs, predictions and
truth. Where an independent-unit measurement is available, the same row
also has `independent_units.predictions` and `independent_units.y_true`
blocks with explicit unit IDs and target names. Read the full
`score_set.reports` through Core's `query` operation or
`workspace.experiment(run_id).view`. Use the report's producer node,
producer port, variant, partition, fold and level as its key. Validation
`avg` and `w_avg` reports can have null variant and prediction IDs. Match
their native keys, including the nulls. The averages of the fold models on the
train and test rows have both levels too. `query_predictions` gives the stored
rows, whose `val_score` and `test_score` count each sample. The rows of
`nirs4all.run` and of the results of a workspace show the scores by unit.

A physical row's primary score link names its Sample report. For a row
with independent-unit points, use the same key with level `group` to
find the Group report. Read the native partition and fold from the
link. For example, the display row `val` in fold `0` can link to
`validation` in `fold0`, and the final `train` row can link to
`final` with a null fold. Other reports,
such as `train_pool` diagnostics, can be present without a projected
row. `query_score_summaries` returns the recorded validation selection
score with `selection_level="group"` when applicable.

For partially observed labels, use `y_true_mask` on the physical row
and `validity_masks` on the independent-unit truth block when present.
False cells are unobserved, even when the serialized value is zero.

Use the run ID from an existing linked-v3 project. This single-target
regression example uses producer `model:compat.0`, port `oof` and target
`a`. Use the producer identifiers and metric names from your report.
`rmse` is the aggregate metric and `rmse:a` is the metric for target
`a` when the report provides it.

```python
from nirs4all_core import open_workspace

def report_key(report, *, level):
    return (
        report["producer_node"], report.get("producer_port"), report.get("variant_id"),
        report["partition"], report.get("fold_id"), level,
    )

with open_workspace(project) as workspace:
    view = workspace.experiment(run_id).view
    group_reports = {
        report_key(report, level="group"): report
        for report in view["score_set"]["reports"]
        if report["level"] == "group"
    }
    key = ("model:compat.0", "oof", None, "validation", "avg", "group")
    print(group_reports[key]["metrics"]["rmse:a"])

    for row in view["predictions"]:
        if units := row.get("independent_units"):
            physical_report = row["score_links"][row["partition"]]["report"]
            report = group_reports[report_key(physical_report, level="group")]
            print(report["partition"], report.get("fold_id"), units["predictions"]["unit_ids"], report["metrics"])
```

### Branches without a merge

A recipe that ends with named branches is one run. `list_runs` shows it once,
with the whole recipe, and `delete_run` removes all its branches. Each branch
has its own pipeline and chain in that run, so you can predict with any of them
by its `chain_id`. If a branch fails, the workspace stores none of them.

### Select an independent source output

A `by_source` branch with a fitted model per source followed by
`{"merge": "auto"}` can retain independent outputs under one run. Source
branches that concatenate features before a single model produce a
single fused output. Use `WorkspaceStore.query_chain_summaries` to inspect
the actual output bindings for a retained run. In a supported ranked
run the additional fit might have a binding such as
`output:source_0:rank:2` when the run retained rank 2.
For this profile, the first source's out-of-fold metric ranks the joint
variants. The second rank of another source therefore refers to that
source's fit under the second joint variant. Its own validation score
remains available separately.

A selected measurement row can replay its own output while its result
is live. For a reopened run containing multiple independent outputs,
supply `output=` with the exact binding, or select its retained chain by
its chain ID. An absent, unknown or conflicting output is refused for an
ambiguous selection before loading state. Prediction returns the chosen
output and requested sample identities. Saving a prediction to the
workspace preserves the source run ID, experiment digest and output
binding under `metadata["native_prediction"]["source_run"]` when it is
read back. Run this example in a fresh directory.

```python
from pathlib import Path

import numpy as np
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import nirs4all

rng = np.random.default_rng(42)
x = rng.normal(size=(42, 3))
ids = [f"sample-{i:02}" for i in range(len(x))]
sensors = {"nir": x, "metadata": x + rng.normal(scale=0.2, size=x.shape)}
cohort = MultimodalDataset(
    {name: TensorSource(values, ids, representation_id="tabular_numeric")
     for name, values in sensors.items()},
    sample_ids=ids, y=x[:, 0] - x[:, 1], target_names=["y"],
    task_type="regression", partitions=["train"] * 36 + ["test"] * 6,
    groups=[f"batch-{i // 6}" for i in range(len(x))],
)
project = Path("sensor-project")
pipeline = [
    GroupKFold(3),
    {"branch": {"by_source": True, "steps": {
        name: [StandardScaler(), Ridge(alpha=0.4)] for name in sensors
    }}},
    {"merge": "auto"},
]
with nirs4all.run(pipeline, cohort, workspace_path=project, save_artifacts=True) as fit:
    (receipt,) = fit.per_dataset.values()
    run_id = receipt["run_id"]

order = [41, 36, 39]
requested = [ids[i] for i in order]
request = {
    "sample_ids": requested,
    "sources": {name: {"sample_ids": requested, "values": values[order]}
                for name, values in sensors.items()},
}
prediction = nirs4all.predict(
    data=request, chain_id=run_id, workspace_path=project,
    output="output:source_0", trust_host_state=True, save_to_workspace=True,
)
restored = nirs4all.load_workspace_predict_result(
    project, prediction.metadata["workspace_prediction_id"]
)
assert list(restored.sample_ids) == requested
assert restored.metadata["native_prediction"]["source_run"]["output_binding_id"] == "output:source_0"
```

## Read SDK prediction history

`Predictions.from_workspace(path)` loads the requested native project
snapshot and returns a detached in-memory result. Pass
`load_arrays=False` to omit arrays from that result. The reader may still
load blocks while projecting the metadata. To keep several queries
on the same revision, use a read-only workspace handle.

Successive model checkpoints keep the one-based `step_idx` of the
original recipe, even if they reuse one set of folds. Use the run,
pipeline and prediction IDs to distinguish variants at the same step.
Run creation and completion times are UTC datetimes. If the run contains
no recorded completion time, the reader leaves that value empty.

For repeated observations, the live Python result can group a chart by
another complete, repeated scalar metadata column such as a lot or site.
The workspace retains the declared `repetition` and `aggregate` columns.
For example, set `repetition="sample_id"` and `aggregate="lot_id"` to
keep each sample in one fold and report by lot after reopening. Reporting
by lot does not constrain the split by lot. The option `aggregate=True`
groups the report by observed target value. These views do not change the
selection metric or the independent units declared to DAG-ML.

```python
from nirs4all.workspace import open_workspace

with open_workspace("sensor-project") as workspace:
    runs = workspace.find_runs()
    scores = workspace.score_summaries(run_id)
```

`nirs4all workspace-inspect --workspace PATH` reports the workspace ID, the
revision and the number of runs, predictions and records. `workspace-records`
lists the saved tuning, conformal and robustness results, and
`workspace-record` shows one of them.

```bash
nirs4all workspace-records --workspace ./trial --profile nirs4all.python.tuning-result.v1
nirs4all workspace-record --workspace ./trial --profile nirs4all.python.conformal-result.v1 --record-id RESULT_ID --output ./calibration.json
```

These reads use stored results without training or tuning.

### Recover original class labels

The workspace retains each prediction ID.
For a native classifier the stored points are numeric IDs. The recorded
class axis preserves the original strings or signed 64-bit integers,
including integers outside the exact range of a double. Read decisions
on the fitted vocabulary and observations on their own declared axis.

```python
from nirs4all.data import Predictions

with Predictions.from_workspace("classifier-project") as table:
    for row in table.filter_predictions(partition="test", fold_id="final", task_type="classification"):
        observed = table.classification_labels(row, "y_true")
        decisions = table.classification_labels(row)
        axis = row["result_metadata"]["dagml_projection"]["classification_axis"]
        print(row["id"], observed, decisions)
        if row.get("y_proba") is not None:
            print("Fitted probability columns", axis["label_names"])
```

A class first observed on held-out data never adds a probability column.
The label reader refuses missing arrays, fractional points and IDs outside
the recorded vocabulary.

With `ClassifierChain(LogisticRegression())` or
`MultiOutputClassifier(LogisticRegression())`, complete binary columns
retain their sample-by-target shape and ordered names. The hard decisions
use a common numeric alphabet of zero and one. The SDK selects the DAG
`classification_report.binary_targets.v1` profile. Balanced accuracy is
the mean of the scores of the targets, as in scikit-learn target by
target. The native report also retains the score of each target. The
`avg` row counts hard votes per cell and `w_avg` weights the votes by
the validation score.
A tie selects zero.
This profile provides no probability columns, so `y_proba` is empty and
`auc` and `log_loss` are not available. `nirs4all.run` says so in a warning if
the classifier has `predict_proba`. The profile refuses recoded, missing
or nonbinary target values, including unexpected classes on held-out rows.

## Check an older Python multimodal archive

Before upgrading an environment, retain its approved wheel inventory and
interpreter alongside the original archives. To compare a DAG-ML Python
multimodal host archive with the current installation, read its declaration:

```python
from pathlib import Path

from nirs4all.pipeline.dagml.host_container import open_n4a_source
from nirs4all.pipeline.dagml.multimodal_contracts import dependency_report

with open_n4a_source(Path("model.n4a")) as source:
    report = dependency_report(source.require_host().bundle_manifest)
```

The report lists the recorded and installed Python versions, compares
their major and minor numbers and checks each declared package version
exactly. A missing distribution has no installed version. Unsupported
archive profiles are refused. This reads host metadata without
deserializing the estimator, installing packages or running prediction.

The declaration covers selected dependencies. It cannot authenticate the
producer, identify a wheel build or establish replay compatibility on its
own. A prediction accepts packages that are newer than at export, and refuses
an older or missing package or another Python minor version. For a refused
archive, restore the original
approved environment separately and run `nirs4all.predict` there on a
trusted archive. Use the same feature and source schema and check the
returned sample order. Never install packages solely on the authority
of archive metadata.

## Run a mixed regression DAG in a native project

`MixedProcessHost` is an experimental Linux CPU client for Python SDK 1.11,
R SDK 0.12, Core 0.11, IO 0.8 and DAG-ML 0.13. Start with a **separate native project**.
Inspection is inert. Calling `train` or `predict` starts trusted local processes.
Only use tools, controller modules, package digests and immutable installations
you approve independently. The launchers isolate package paths and working
directories. They do not sandbox code.

Use `prepare_mixed_regression` with an unfitted Methods
`MultimodalRegressor` and an IO cohort. The fixed profile has four complete
sources in order (NIR, RGB, series and mixed metadata), one complete numeric
target called `y`, three grouped outer folds and a portable refit on one CPU
thread. The R Ridge uses `nir` with unique wavelengths in nm and standardizes
features on each training population. Its RAW state binds the exact
wavelength order. The Python model uses early fusion.
The helper compiles and signs the declaration without launching workers,
fitting a reference model or selecting parameters.

Use {ref}`native-runtime-setup` to install the executables. Set `core_cli`
and `dagml_cli` to the absolute paths of `nirs4all-core-archive` and
`dag-ml-cli`. Prepare each installation with `nirs4all_core` before training.

1. Give `resolve_python_runtime` a `nirs4all.python-requirements.v1`
   request with package constraints, import probes and the SHA-256 digests
   of the approved Python and `uv` executables. Supply those executables and
   a local wheelhouse containing the SDK and its dependencies.
   Review the resulting lock and pass it to `prepare_python_runtime`.
2. Give `resolve_r_runtime` a `nirs4all.r-requirements.v1` request with R
   and package version ranges and the SHA-256 digest of the bundle inventory.
   Supply the trusted Linux bundle containing
   `R/bin/Rscript`, a private `packages/` library with the R SDK and its
   dependencies, and `lib/libn4m.so.2`. Review the lock and use
   `prepare_r_runtime` with the same bundle.

Use an existing private cache directory as the preparation destination.
Resolution and preparation can execute local code. Keep paths private.
Here `python` and `r` are the preparation responses. The approved node IDs must match
the signed request. Use the same R digest for the R base and meta nodes when
stacking. Supply each distinct installation only once.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

from nirs4all_core import native_workspace
from nirs4all.pipeline.dagml.mixed_process import MixedProcessHost, prepare_mixed_regression

# Use the model declaration from U07, with fixed parameters and no grid.
request = prepare_mixed_regression(model, training_cohort, r_alpha=0.41)
python_node, r_node = [node["id"] for node in request["graph"]["nodes"]]
project = Path("mixed-project").resolve()
created = native_workspace(project, "create", project_id="trial", cli=core_cli)
requirements = [
    dict(node=python_node, runtime="python", lock_sha256=python["inventory"]["lock_sha256"]),
    dict(node=r_node, runtime="r", lock_sha256=r["inventory"]["lock_sha256"]),
]
host = MixedProcessHost(
    Path(core_cli).resolve(), Path(dagml_cli).resolve(),
    [python["installation"], r["installation"]], requirements,
)
with TemporaryDirectory() as scratch:
    saved = host.train(
        project, expected_revision=created["revision"],
        workdir=Path(scratch).resolve() / "fit", name="first",
        request=request, cohort=training_cohort,
    )
entry = saved["result"]
with TemporaryDirectory() as scratch:
    predictions = host.predict(
        project, expected_revision=saved["revision"],
        workdir=Path(scratch).resolve() / "predict",
        run_id=entry["run_id"], package_sha256=entry["sha256"],
        cohort=unlabelled_cohort,
    )
```

The default `transport="inline"` serializes each source. To share the NIR
matrix during prediction on little-endian Linux, add
`transport="sealed_memfd_v1"` to the `host.predict` call above. The matrix must
be a complete, aligned, C-contiguous float64 array with sample and wavelength
axes, in cohort order and in nm. Approve access to the **whole prediction
cohort** for every participating Python and R installation, including
discovery probes. Use only the built-in regression controllers. Slices,
column selection, missing rows, training targets and extra installed
controllers are refused in this mode.

The host copies the signal once to a sealed file in memory. Python maps
it read-only. The R worker passes the descriptor to Core, which borrows
the signal for Methods. A permutation in a DAG request moves only the
scalar predictions back into the requested order. Other sources, metadata
and inter-model predictions still travel through the ordinary channels.
Inspect `transport.json` in the work directory before removing it. It records
the published bytes and signal fingerprint. Each reader records the same
fingerprint and its input copy count in its lifecycle log. These counters
exclude algorithm workspaces and output arrays. A descriptor is local to
one invocation and never becomes part of the saved predictor.

For a nested stack, set `meta_alpha` and approve `model:meta` on the same
R installation. DAG-ML aligns the two OOF streams with two grouped inner
folds and selects the meta output. For an independent installed Python
regressor, supply the parsed `controller.json` as `packaged` and a dictionary
of fixed `packaged_params`. Approve `model:packaged` and map its controller ID
to its installed module in the host's `modules` argument. These two options
are mutually exclusive. Neither option allows a recipe to select a local
interpreter, path or module.

To run two R versions in the same graph, prepare a second R distribution
and add a named Ridge to the request. For example, start from the two
requirements above and use the lock for `r_other` only on the new node.

```python
request = prepare_mixed_regression(
    model, training_cohort, r_alpha=0.41, additional_r_alphas={"reference": 1.1},
)
requirements.append(dict(
    node="model:r:reference", runtime="r",
    lock_sha256=r_other["inventory"]["lock_sha256"],
))
host = MixedProcessHost(
    Path(core_cli).resolve(), Path(dagml_cli).resolve(),
    [python["installation"], r["installation"], r_other["installation"]],
    requirements,
)
```

Each name must match `[a-z][a-z0-9_]*` in full. It gives the model a
distinct controller and an independent output such as `output:r:reference`.
The lock determines which R installation runs it. Check the versions in
the two inventories if different versions are required. The Python fusion
output remains the selection objective. You can combine the named models
with an installed Python regressor on another Python version. Nested
stacking accepts only the original two base models.

Choose fresh private paths without colons for the working directories.
They contain data, states and lifecycle logs. The caller owns cleanup.
While the DAG CLI is running, a cooperative SDK cancellation or
`KeyboardInterrupt` stops its private process group, including Python
and R workers. The host checks cancellation again before importing
the result. This cannot roll back an import already in progress.
If the host itself is forcibly terminated, inspect the workspace
revision before retrying and check for surviving workers.

Core measures every installation before dispatch and checks the signed
request, outcome, predictor and binding together before publication.
For offline restoration pass `resolutions` to `train`, keyed by each approved
inventory digest with values `{"sha256": provider["resolution_sha256"],
"spec": approved_lock}`. Preserve the source wheels or R distribution
separately. A later host can use Core's `restore_runtimes` with independent
approvals and pass the new installation records in any order.

For replay, retain the approved package digest and node requirements
outside the project. The caller supplies unseen target-free data. DAG-ML
hydrates fitted states in fresh workers. To retrain explicitly, export the
run with Core's `export_training`, review the retained
`training_request.json` and call `train` with that request, the original
cohort and a new name. The host reconstructs the inputs from the signed
folds and checks training identities and the external test fingerprint,
including labels and groups. Prepare a new request to change the cohort.
Older low-level requests have no signed external test marker. They require
their original `envelopes`, `relations` and `influence` arguments.
The workspace revision is a precondition
on publication. A competing writer can cause publication to fail after fitting.

The installed test in `tests/integration/api/test_managed_process.py`
exercises backup, removal of the original project, refusal of missing
installations and wrong digests, and loaded predictions. Set
`NIRS4ALL_CORE_CLI` and `N4A_DAGML_CLI` to the matching installed executables and
`NIRS4ALL_MIXED_RUNTIMES` to a trusted local JSON file mapping `python`,
`r` and `model` to Core provider responses. The second Python installation
includes the wheel from `examples/developer/packaged_regressor`.

## Read an individual validation prediction without workers

Core can retain selected out-of-fold and test aggregates separately from
trained state when it imports a training pair. Reopen the project or a
backup with the Core CLI. No model package, Python controller or R runtime
is needed for this read. Keep the saved revision and run ID with the result.

The following example continues the complete, single-target regression
above. Supply a sample ID from the training population and the Python
node ID from the signed graph. A unit selector matches **whole blocks**.
Select the row by identity within the returned block.

```python
from nirs4all_core import native_workspace

unit = {"level": "sample", "id": sample_id}
view = native_workspace(
    project, "query_observations", cli=core_cli, read_only=True,
    expected_revision=saved["revision"], run_id=entry["run_id"],
    producer_node=python_node, producer_port="oof",
    partition="validation", fold_id="avg", target_name="y", unit=unit,
)["result"]
if not view["blocks"]:
    raise LookupError("No matching validation prediction")
block, = view["blocks"]
predicted = block["predictions"]
row = predicted["unit_ids"].index(unit)
column = predicted["target_names"].index("y")
print(predicted["values"][row][column])
```

Use the `query` operation with the same revision and run ID for the
`score_set`. Keep validation and test partitions separate. A missing
observation member on an older project requires a new import from the
original training pair. Inspection never regenerates predictions or starts
training. A dense result query refuses partially observed truth arrays.
Read the retained blocks with their masks for those targets.

## See Also

- [Workspace API](./storage.md) - The methods of an open workspace
- [Pipeline Syntax](/reference/pipeline_syntax) - Pipeline configuration
- [CLI Reference](/reference/cli) - Command-line interface
