# Workspace Architecture

**Version**: 5.0
**Status**: Implemented

The SDK v5 store uses SQLite and Parquet. To publish a supported Methods
campaign directly to a shared Core project, see [Native project training](#native-project-training).

## Design Principles

| Principle | Description |
|-----------|-------------|
| **Hybrid storage** | Structured metadata in SQLite (`store.sqlite`), dense arrays in Parquet sidecar files (`arrays/`) |
| **Flat artifacts** | Binary artifacts in content-addressed flat directory |
| **Export on demand** | Human-readable files produced only by explicit export operations |
| **Chain as first-class entity** | The preprocessing-to-model chain is stored, not reconstructed |
| **No folder hierarchy** | No nested `runs/` directories, no YAML manifests, no `pipeline.json` files |

---

## Directory Structure

```
workspace/
├── store.sqlite                        # Structured metadata (SQLite database)
│                                        #   Tables: runs, pipelines, chains,
│                                        #   predictions, artifacts, logs, projects
│
├── arrays/                              # Prediction arrays (Parquet sidecar files)
│   ├── wheat.parquet                    # All arrays for dataset "wheat"
│   ├── corn.parquet                     # All arrays for dataset "corn"
│   └── _tombstones.json                # Pending deletes (applied during compact)
│
├── artifacts/                           # Flat content-addressed binary storage
│   ├── ab/                              # 2-char shard prefix
│   │   └── abc123def456.joblib          # Fitted model/transformer
│   ├── cd/
│   │   └── cde789012345.joblib
│   └── ...
│
└── exports/                             # User-triggered exports (on demand)
    ├── model.n4a                        # Exported bundle
    ├── predictions.parquet              # Exported predictions
    └── run_summary.yaml                 # Exported run metadata
```

---

## SQLite Schema (7 tables)

| Table | Purpose | Key Columns |
|-------|---------|-------------|
| `runs` | Experiment sessions | `run_id`, `name`, `status`, `config`, `datasets` |
| `pipelines` | Expanded pipeline configs | `pipeline_id`, `run_id`, `expanded_config`, `dataset_name` |
| `chains` | Preprocessing-to-model chains | `chain_id`, `pipeline_id`, `steps`, `fold_artifacts`, `shared_artifacts` |
| `predictions` | Scalar prediction scores | `prediction_id`, `pipeline_id`, `chain_id`, `val_score`, `test_score` |
| `artifacts` | Artifact metadata & ref counts | `artifact_id`, `artifact_path`, `content_hash`, `ref_count` |
| `logs` | Structured execution logs | `log_id`, `pipeline_id`, `step_idx`, `event`, `duration_ms` |
| `projects` | Project grouping for runs | `project_id`, `name`, `description`, `color` |

## Parquet Array Storage

Dense prediction arrays (`y_true`, `y_pred`, `y_proba`, optional spectral replay `X`/`spectra`, `sample_indices`, `weights`, `sample_metadata` and `result_metadata`) are stored in per-dataset Parquet files under `arrays/`, managed by `ArrayStore`. This separation provides:

- **Efficient I/O**: Zstd-compressed columnar storage for large numerical arrays
- **Per-dataset files**: One Parquet file per dataset for fast batch queries
- **Crash-safe writes**: Atomic writes via temp file + rename
- **Lazy deletion**: Tombstone-based deletes with periodic compaction
- **Self-describing**: Each Parquet file embeds metadata columns (model_name, fold_id, partition, metric, val_score, task_type)

Legacy workspaces are detected read-only. A former `store.duckdb`, or a SQLite
store that still contains `prediction_arrays`, raises `ConversionRequired`
instead of being opened or changed. Convert explicitly with the separately
installed, currently unpublished candidate Tools wheel:

```bash
nirs4all-tools workspace inspect /data/workspace
nirs4all-tools workspace convert /data/workspace \
  --output /data/workspace-r2 --verify
```

Codes `0`, `10`, and `20` respectively mean clean conversion, best-effort
conversion with opaque-preserved content, and unsupported/refused input. The
source remains intact; no rename or `.bak` copy is performed. Keep it for R1
rollback and retain the new R2-native output separately.

---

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

An existing native project can also be the active workspace. A new
directory passed directly to `run` still uses SDK v5. Keep
`save_artifacts=True` and full refit enabled. The native route refuses SDK
project tags, chart steps and separate result directories. Use this route
for individual DAG regression campaigns. Classification and global
`tuning=` are outside this profile.

Each campaign gets a fresh DAG run ID. Use the training request fingerprint
to distinguish signed inputs. The request and plan labels can repeat.
Core stores the request, outcome, predictor package, scores and selected
aggregate observations in one append. No SDK store or second archive is
written automatically. Keep projects and backups private.

The SDK rechecks the runtime inventory immediately before import. Use a
Core build that accepts `workspace_id` on `import_training`. Core verifies
the original project identity on the same catalog connection used for
publication. A different project gives `workspace_identity_mismatch` even
at the same revision. Keep the directory and measured files stable during
the operation. Core checks the original revision in the write transaction. A competing
commit causes `revision_conflict`. Inspect the catalog before retrying.
The exception retains the completed result for explicit export.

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

## Keep a Python fit and its validation results together

With a Core build advertising `import_host_experiment`, a native project
can also retain a fixed scikit-learn regressor or classifier. Use one dense source, one
splitter and a single final refit in the current Python process. The
following example uses 24 calibration samples and five retained test samples.

```python
import numpy as np
from n4m.roles import SPXY
from nirs4all_core import native_workspace
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
import nirs4all

x = np.random.default_rng(42).standard_normal((29, 7))
y = x[:, 0] + x[:, 3] ** 2
project = "calibration"
native_workspace(project, "create", project_id="calibration")
steps = [StandardScaler(), SPXY(test_size=0.3), PLSRegression(2)]
with nirs4all.run(steps, (x, y, {"train": 24}), workspace_path=project) as fit:
    metadata, = fit.per_dataset.values()
    run_id = metadata["run_id"]

view = native_workspace(project, "query", run_id=run_id, read_only=True)["result"]
native_workspace(project, "backup", destination="saved-calibration", read_only=True)
prediction = nirs4all.predict(
    chain_id=run_id, workspace_path="saved-calibration",
    data=x[24:], trust_host_state=True,
)
```

SPXY uses both X and y to select validation samples within the calibration
population. Moving SPXY before the scaler uses raw distances. Placing it
between two transforms uses only the first for the distances. The model's
scaler is fitted separately on the training rows of each fold. The final
fit uses all 24 calibration rows. The five retained samples take no part
in designing the split or fitting the model.

For classification, use one numeric target and a classification-compatible
splitter, for example `[KFold(3), StandardScaler(), LogisticRegression()]`.
The project stores labels and the original DAG scores. It does not expose
class probability vectors. The final model retains its fitted class order.

The SDK records `dag-ml.score-links.v1` in the experiment manifest.
In `view["predictions"]`, follow each row's `score_links` by role to
`view["score_set"]["reports"]`. Match all six fields of `report`,
including null variant and fold IDs. For example, a final test row's
`test` link describes its held-out measurement. Its `val` link describes
out-of-fold selection evidence. A weighted test row can also display an
unweighted validation score. Use the linked report's scope for this label.
Earlier experiments without links remain readable.

Core commits the prediction table, DAG scores and opaque fitted archive
in one revision. Other hosts can inspect the results and copy the project.
Keep backups private. Only pass `trust_host_state=True` for a project from
a trusted source since loading Python state can execute code. Replay checks
the SDK version, archive identity and a runtime inventory including the
interpreter, selected controller files, native libraries and distribution
metadata for scikit-learn, NumPy, SciPy and joblib. These checks cover
specific files. They cannot establish publisher trust or reconstruct an
arbitrary Python environment. Replay never fits the model.

## Read prediction history and upgrade an older SQLite store

`Predictions.from_workspace(path)` reads the existing SDK v5 database
and closes its SQLite snapshot after loading the requested rows.
`load_arrays=False` skips the prediction arrays. Detached `store_stats()`
opens a new snapshot, so its counts can reflect later commits. The
`workspace robustness evidence` command and `Predictions.merge_stores`
also read existing sources without running maintenance. A merge writes
to its target. Check `report.errors` for any source that could not be opened.

A missing database raises `FileNotFoundError` on direct lookup. Use
`nirs4all workspace init` to create a new store. SQLite can maintain
coordination files while readers are active. Its snapshot covers metadata.
Pause array compaction when reading an entire history with Parquet arrays.

For an SDK SQLite store with schema 2 through 4, close all writers and
checkpoint outstanding writes before upgrading a trusted copy. Choose a
new destination outside the original directory. Keep the original for
rollback and verify the upgraded history before using it.

```python
from nirs4all.data.predictions import Predictions
from nirs4all.workspace.upgrade import upgrade_workspace_copy

receipt = upgrade_workspace_copy("old-workspace", "upgraded-workspace")
history = Predictions.from_workspace("upgraded-workspace")
print(receipt["target_schema_version"], history.num_predictions)
```

This operation preserves the SDK layout. DuckDB and older filesystem
workspaces require offline conversion with `nirs4all-tools`.

## Keep a private comparison copy of a v5 workspace

The experimental `workspace copy-v5` command uses the native workspace
support in the Core 0.10 wheel installed with SDK 1.10. The wheel's dispatcher
can copy and inspect a project without a separate CLI. Stop all writers first,
including processes updating arrays. Choose a trusted local store and a
new destination outside it. Keep the source for rollback.

```bash
nirs4all workspace copy-v5 ./workspace --project-id trial --output ./comparison
nirs4all workspace inspect ./comparison
```

Inspection asks Core for the native project ID, workspace ID and revision
without reading run payloads or launching controllers. Use a matching Core
build with the `identity` operation. The SDK refuses to create or open a
`WorkspaceStore` in a native project. If an earlier client created both
stores in one directory, preserve both histories for reconciliation.

The SDK checks every SQLite prediction against its named Parquet dataset.
It requires a prediction array and checks the sample count of that array
and any stored truth, probabilities, weights, sample indices, features and
spectra. For each live ID it checks the last stored row, including declared
array shapes and the structure of sample and result metadata. A missing
row aborts the copy unless the producer explicitly identified it with
`--metadata-only-id ID`. Repeat this option for each intentional absence.
Core retains those declarations with the copy. A store with no array
files requires an explicit declaration for every prediction.
An unknown ID or a sample count mismatch still fails. The check reads one
dataset at a time and uses temporary space for the database and WAL.

For DAG-ML projections the SDK also compares each supplied validity mask
with the shape and missing cells of the stored target array. A mismatch
aborts the copy. Older multi-target projections can contain zeros in place
of unobserved values. When no mask was recorded, the receipt lists these
prediction IDs under `dagml_multitarget_ids_without_masks`. Absence of a
mask does not establish whether any labels were missing. The copy preserves
the original values. Use the retained DAG-ML scores. Recomputing a metric
from these arrays requires the original observation mask aligned by sample
and target.

Core checks SQLite and recognized refit artifacts, then retains the database
and supported sidecar trees (`arrays`, `artifacts`, `native_results`) in a
new project. Unrecognized top-level entries and links are refused. The
JSON receipt includes the number of predictions checked against arrays.
Use an installed Core build to restore a separate SDK directory.

```python
from nirs4all_core import native_workspace

native_workspace("comparison", "verify_sdk_v5", source="workspace", read_only=True)
native_workspace("comparison", "restore_sdk_v5", destination="restored", read_only=True)
native_workspace("comparison", "verify_sdk_v5", source="restored", read_only=True)
```

Verify both directories before resuming writes. Core compares the exact
checkpointed SQLite bytes and all retained files. Rewriting the database
can invalidate this comparison even when rows are unchanged.

The copy can contain private paths, results and executable host states.
No estimator is loaded during the copy. Compare prediction values, sample
identities and run memberships in the restored SDK before any cutover.
Host replay requires separate trust in the producer and runtime. The SDK
continues to use its original store unless you explicitly change paths.

## API Classes

### WorkspaceStore

Central class for all workspace persistence. Replaces the legacy ManifestManager, SimulationSaver, PipelineWriter, PredictionStorage, and ArrayRegistry.

```python
from nirs4all.pipeline.storage import WorkspaceStore

store = WorkspaceStore(workspace_path)

# Run lifecycle
run_id = store.begin_run(name="experiment_1", config={...}, datasets=[...])
pipeline_id = store.begin_pipeline(run_id, name="0001_pls", ...)
chain_id = store.save_chain(pipeline_id, steps=[...], ...)
pred_id = store.save_prediction(pipeline_id, chain_id, ...)
store.complete_pipeline(pipeline_id, best_val=0.12, ...)
store.complete_run(run_id, summary={...})

# Queries
top = store.top_predictions(n=5, metric="val_score")
runs = store.list_runs(status="completed")
preds = store.query_predictions(dataset_name="wheat", partition="val")

# Chain replay (in-workspace prediction)
y_pred = store.replay_chain(chain_id="abc123", X=X_new)

# Export on demand
store.export_chain("abc123", Path("model.n4a"))
store.export_predictions_parquet(Path("results.parquet"), dataset_name="wheat")
store.export_run(run_id, Path("run_summary.yaml"))

# Cleanup
store.delete_run(run_id, delete_artifacts=True)
store.gc_artifacts()
store.vacuum()
```

### PipelineLibrary

Manage reusable pipeline templates with category support.

```python
from nirs4all.pipeline.storage.library import PipelineLibrary

library = PipelineLibrary(workspace_path)

# Save with category and tags
library.save_template(
    pipeline_config,
    name="optimized_pls",
    category="regression",
    tags=["nirs", "pls", "optimized"],
    metrics={"rmse": 0.42}
)

# Search templates
templates = library.list_templates(category="regression", tags=["pls"])
config = library.load_template("optimized_pls")
```

---

## Common Workflows

### 1. Training Session

```python
import nirs4all

result = nirs4all.run(
    pipeline=[MinMaxScaler(), PLSRegression(10)],
    dataset="sample_data/regression",
    verbose=1,
)
# Metadata in store.sqlite, arrays in arrays/*.parquet, binaries in artifacts/
```

### 2. Export Best Model

```python
# Export best model as a portable bundle
result.export("model.n4a")

# Or export specific prediction's model
result.export("model.n4a", prediction_id="abc123")
```

### 3. Predict from Bundle

```python
import nirs4all

# Predict from exported bundle (no workspace needed)
preds = nirs4all.predict("model.n4a", new_data)
```

### 4. Query Predictions Across Runs

```python
from nirs4all.pipeline.storage import WorkspaceStore

store = WorkspaceStore(workspace_path)

# Top models across all datasets
top = store.top_predictions(20, metric="val_score", group_by="model_class")

# Filter by dataset and partition
wheat_preds = store.query_predictions(dataset_name="wheat", partition="test")

# Export filtered predictions
store.export_predictions_parquet(Path("wheat_results.parquet"), dataset_name="wheat")
```

### 5. Delete Old Runs

```python
from nirs4all.pipeline.storage import WorkspaceStore

store = WorkspaceStore(workspace_path)

# Delete a run and cascade to all related data
store.delete_run(run_id, delete_artifacts=True)

# Reclaim disk space
store.vacuum()
```

---

## Check an older Python multimodal archive

Before upgrading an environment, retain its approved wheel inventory and
interpreter alongside the original archives. To compare a DAG-ML Python
multimodal host archive with the current installation, run

```sh
nirs4all artifacts requirements model.n4a
```

The JSON report lists the recorded and installed Python versions, compares
their major and minor numbers and checks each declared package version
exactly. A missing distribution has a null installed version. A successful
inspection can report `declared_versions_match` as false. Unsupported
archive profiles fail explicitly. The command reads host metadata without
deserializing the estimator, installing packages or running prediction.

The declaration covers selected dependencies. It cannot authenticate the
producer, identify a wheel build or establish replay compatibility on its
own. For example, a model saved with IO 0.5.0 requires that exact version
even after the main environment moves to IO 0.6.0. Restore the original
approved environment separately and run `nirs4all.predict` there on a
trusted archive. Use the same feature and source schema and check the
returned sample order. Never install packages solely on the authority
of archive metadata.

## Run a mixed regression DAG in a native project

`MixedProcessHost` is an experimental Linux CPU client for Python SDK 1.11,
R SDK 0.12, Core 0.11, IO 0.7 and DAG-ML 0.13. Start with a **separate native project**.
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

Core 0.10 retains selected out-of-fold and test aggregates separately from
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

- [Storage API](./storage.md) - WorkspaceStore API reference
- [Pipeline Syntax](/reference/pipeline_syntax) - Pipeline configuration
- [CLI Reference](/reference/cli) - Command-line interface
