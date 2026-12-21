# Move a native model or a complete experiment

**Your goal:** use a model in another supported CPU host, or relocate a full workspace without losing the data needed to explain your result. These are two different exercises.

Start with {doc}`languages` for one recipe and {doc}`deployment` for cold prediction. This chapter adds the packaging and workspace details you need when handing the work to a colleague.

## Exercise A · Predict from another CPU language

1. Fit the StandardScaler → Ridge recipe in {doc}`start` in Python Core, R or Octave.
2. Keep the original `ridge.native.json` and `predict.json` files.
3. Close the producer. Move the files to the colleague's machine or directory.
4. Run the colleague's language reload tab in {doc}`languages`.
5. Compare the complete predicted matrix numerically and sample/target IDs exactly.

The CPU pipeline facade uses the same supported package across these hosts. Node's `NativePipeline.load` takes exact text rather than a path or parsed object. A browser pipeline has its own browser loader and package; use the direction-specific supported archive route for CPU/browser transport.

```{figure} /assets/guide/deployment.svg
:alt: Learned transformations and model state move together to a fresh consumer, which predicts raw observations without refitting.

**The handoff contains learned state.** Sharing only a recipe would ask the recipient to train again. The saved predictor carries the transformations and model needed for the same computation.
```

| Compare exactly | Compare with a stated numerical tolerance |
|---|---|
| Requested sample IDs and order | Every predicted target value |
| Target names and order | The whole matrix, not just the first cell |
| Output dimensions | Any profile-specific numerical reference |
| Prediction-only replay phase | Producer versus consumer replay |

Use matching installed Core, IO, DAG and Methods versions, and configure the Methods library path as in {doc}`start`. Current Python Core wheels execute through their embedded dispatcher; R, Octave and Node CPU need the matching external CLI. A browser loads WASM modules instead of these CPU files.

## Exercise B · Relocate the scientific workspace

Use an existing native Core project named `workspace-source` with a closed
experiment that retains a fitted Methods predictor. If you have the experiment
directory instead, create the project with
`nirs4all_core.save_workspace(["experiment"], "workspace-source")`.
Supply `predict.json` with an `x` matrix in the trained feature order and one
`sample_ids` entry for each row.

Choose fresh destinations for `snapshot.n4w` and `workspace-relocated`.
Use a Core runtime with the native `pack`, `unpack` and `predict_matrix`
operations. R and MATLAB/Octave call the Core CLI directly. Set
`N4M_LIBRARY_PATH` to the matching Methods library for prediction.

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

The recipe format describes training. Use a host tab to pack and reopen the saved native project.

:::

:::{tab-item} YAML
:sync: yaml

The recipe format describes training. Use a host tab to pack and reopen the saved native project.

:::

:::{tab-item} Python
:sync: python

```python
import json
from pathlib import Path
from nirs4all_core import open_workspace, import_workspace

fresh = json.loads(Path("predict.json").read_text())
with open_workspace("workspace-source") as source:
    run_id = source.runs()[0]["run_id"]
    rows = source.query_predictions(run_id)
    snapshot = source.export("snapshot.n4w")
with import_workspace(snapshot, "workspace-relocated") as relocated:
    assert relocated.query_predictions(run_id) == rows
    session = relocated.session(run_id)
    try:
        prediction = session.predict(fresh["x"], sample_ids=fresh["sample_ids"])
        assert prediction["sample_ids"] == fresh["sample_ids"]
        print(prediction["y_pred"])
    finally:
        session.close()
```

:::

:::{tab-item} R
:sync: r

```r
library(nirs4all)
fresh <- jsonlite::fromJSON("predict.json")
source <- nirs4all_open_workspace("workspace-source")
run_id <- nirs4all_workspace_runs(source)[[1]]$run_id
rows <- nirs4all_workspace_predictions(source, run_id)
snapshot <- nirs4all_workspace_export(source, "snapshot.n4w")
nirs4all_workspace_close(source)
relocated <- nirs4all_import_workspace(snapshot, "workspace-relocated")
session <- nirs4all_workspace_session(relocated, run_id)
tryCatch({
  stopifnot(identical(nirs4all_workspace_predictions(relocated, run_id), rows))
  prediction <- nirs4all_workspace_predict(session, fresh$x, fresh$sample_ids)
  print(prediction$y_pred)
}, finally = {
  nirs4all_workspace_close(session)
  nirs4all_workspace_close(relocated)
})
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

```matlab
fresh = jsondecode(fileread('predict.json'));
source = nirs4all.openWorkspace('workspace-source');
runs = source.runs(); run_id = runs(1).run_id;
rows = source.predictions(run_id);
snapshot = source.export('snapshot.n4w');
source.close();
relocated = nirs4all.importWorkspace(snapshot, 'workspace-relocated');
cleanup = onCleanup(@() relocated.close());
assert(isequaln(relocated.predictions(run_id), rows));
session = relocated.session(run_id);
output = session.predict(fresh.x, fresh.sample_ids);
disp(output.y_pred);
session.close();
```

:::

:::{tab-item} WASM / JavaScript
:sync: javascript

Extract the native `.n4w` archive. Pass the exact `workspace.json` bytes
as `indexBytes` and the remaining member bytes keyed by archive path to
`openWorkspace(indexBytes, members)`. It checks the inventory and hashes
and opens supported native experiment closures for inspection. The browser
treats the SQLite catalog as opaque bytes.

:::

::::

**Expected result:** the relocated project returns the same native prediction
blocks, including their sample IDs, target names, array values and declared
shapes. The session returns predictions for the requested sample IDs using the
retained fitted model.

An open host workspace pins both its identity and catalog revision. Each
subsequent read, including prediction and export, checks those preconditions.
Reopen the workspace after a catalog update. Closing a parent workspace also
closes its child sessions.

## Choose the loader by what you saved

| Producer | Saved artifact | Consumer |
|---|---|---|
| Finite native `run_pipeline` | Exact native package JSON | CPU `NativePipeline.load` and corresponding host facade |
| Browser `runBrowserPipeline` | Browser native pipeline package | `loadBrowserPipeline` |
| Supported native training/archive | Archive V2 `.n4a` | Its documented archive/workflow consumer |
| Core workspace export | Native workspace archive `.n4w` | Host workspace import or browser inspection of extracted bytes |
| Browser tuning | `browser-tuning.v1` study plus predictor package | Its supported browser/CPU transport API |

**Prediction support, retraining support and optimizer resume are separate capabilities.** Loading browser tuning state on CPU can reuse the predictor without continuing the browser optimizer there. Read the precise directions in {doc}`deployment`.

## Do not lose identity while adapting arrays

Keep rows as observations and columns as the trained feature sequence. Keep one-row inputs as matrices in R (`drop = FALSE`). Keep source order, feature names, physical coordinates and units. For multiple sources, join by sample IDs; a correct-looking row count is not enough.

A live runtime handle points to memory in its process. A saved fitted artifact preserves scientific state for another process. Export the artifact rather than persisting a handle or object address.

```{dropdown} Advanced: masked targets and workspace validation

Native masked regression projections explicitly preserve target names and observation masks. Classification labels have separate dtype/exact-representation requirements. Missing labels do not become invented target zeros; false mask cells are placeholders excluded from fitting/scoring. Read {doc}`/reference/multimodal_execution_matrix` before mixing partial targets with a model profile.

Core verifies the catalog and referenced objects when it opens or packs a native project. Unpack checks the native snapshot inventory before publishing the destination. Browser inspection checks the supplied inventory hashes and validates each supported experiment closure.
```

**Checkpoint:** identify whether your colleague needs only prediction or the full experiment record. Hand over the corresponding artifact and verify the actual consumer.
