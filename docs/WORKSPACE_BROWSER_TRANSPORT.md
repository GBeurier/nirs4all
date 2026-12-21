# Workspace and browser transport

## Whole-project archives

A `.n4w` archive is a stored ZIP of one committed native Core workspace
revision. It contains `workspace.json`, the closed `catalog.sqlite`, and the
content-addressed `objects/<sha256>` members referenced by the catalog. The
index uses schema `nirs4all.native-snapshot.v1` and records the workspace ID,
project ID, revision, catalog projection and exact member digests. The ZIP
can carry project metadata, experiment results and retained fitted objects.
Keep it private when those objects include sensitive data or model state.

Core `pack` pins the source read and copies the referenced bytes. Core
`unpack` verifies the archive inventory, digests and catalog projection,
then publishes the workspace at an absent destination. A restored directory
retains the original workspace ID and revision. Keep one writable copy
per identity. Revisions track local directory state and offer no
reconciliation of divergent copies. The archive excludes SQLite journals,
unreferenced objects and local runtime installations. See
[workspace clients](workspace-session-bridge.md) for Python, R and Octave
examples.

## Inspect a snapshot in the browser

The host extracts `workspace.json` and passes its original UTF-8 bytes and
the remaining ZIP members as a map from archive path to `Uint8Array`.

```js
import { openWorkspace } from 'nirs4all';

const snapshot = await openWorkspace(indexBytes, members);
try {
  const { workspaceId, projectId, revision, catalog } = snapshot;
  for (const { runId } of snapshot.runs()) {
    const experiment = snapshot.resolve(runId);
    const scores = experiment.read('results/score_set.json');
    console.log(experiment.sha256, experiment.modelRetained, scores.byteLength);
  }
} finally {
  snapshot.close();
}
```

The browser copies the index and member bytes before asynchronous checks.
It validates their exact hash inventory and checks supported native
experiment closures and their links to the catalog projection. The
validation level is `hashed_native_snapshot_and_native_experiments`.
The browser reads the catalog projection from the index. It treats SQLite
as opaque bytes and leaves catalog database validation to Core.

`compare(runId, query)` and `predictions(runId, query)` select the validated
experiment's results. For an admitted pair with identical results, the
reader resolves the single retained model regardless of import order.
It refuses divergent pairs and leaves unsupported profiles visible in `catalog`.
Host-fitted experiments expose their verified prediction rows and score reports
without running a controller. The snapshot verifies the host state as opaque
bytes and checks its descriptor against the declared native manifest.
`resolve(runId)` exposes member lengths and digests.
`read(name)` copies a verified member's bytes. `modelRetained` includes
opaque host state and `portableModelRetained` identifies an admitted native
model. Explicit reads of `host_state` return opaque bytes. `export()` copies
the retained index and member bytes. An explicit `predictMethods` call can
replay admitted portable fitted models with the Methods runtime. It refuses
host-fitted experiments with `host_runtime_required`. For calibrated state,
`conformalPresentation.interval_block.intervals` retains numeric coverage
and finite or unbounded cells. The corresponding `conformalPresentationJson`
preserves the native presentation.

Use `record(profile, recordId)` to read a verified host record or receive
`null` if it is absent. Use `records(profile, { offset, limit })` for a page
of verified records from that profile, newest first. The offset defaults to
zero and omitting the limit returns all remaining records. A page may be
empty. Each `payload_json` preserves exact text. Choose a parser that
preserves the number range required by the record's owner.

## Browser tuning packages on CPU

Load a browser-produced tuning package on CPU:

```python
from nirs4all_core import load_browser_tuning

model = load_browser_tuning(browser_export)
replay = model.predict(prediction_dataset)
```

The package is the existing DAG `initial-full-refit.v1` contract. DAG validates
and schedules the frozen replay and releases hydrated model handles. Methods
imports the exact N4ME states and predicts; no FIT route exists. A source-schema
change, package tampering, selected-control mismatch or target-bearing prediction
is refused. The CPU consumer preserves the browser study/checkpoint export but
currently does not resume the browser optimizer on CPU. CPU Archive V2 remains a
distinct HPO archive contract.

JavaScript `calibrate(cpuArchiveBytes, labelledDataset, options)` now accepts the
published dense CPU N4MM workflow profile. Methods executes the frozen N4MM; DAG
replays identity-bound predictions and derives calibration lineage, residuals,
quantiles and signed state. The resulting Archive V2 can be reopened on CPU with
`load_calibrated` and in WASM with `loadCalibrated`. Independent physical samples,
a complete numeric source, one finite target and valid truth masks are required;
overlap with training influence is refused. This extends the existing calibration
API without changing its native archive schema or ABI.

CPU loading of a browser tuning study also verifies the complete DAG checkpoint
against its original prepared execution plan, envelope, request and native
selection, and checks the Methods N4MOPT configuration and terminal history.
`dag_ml.validate_host_hpo_snapshot(plan, envelope, request, checkpoint)` is the
native validation entry point; it accepts only a complete terminal budget and
cannot ask, tell or execute an operator. This validation requires the matching
DAG Python binding; no optimizer continuation on CPU is promised.
