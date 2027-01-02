# Workspace and browser transport

## Whole-project archives

A `.n4w` archive is a stored ZIP of one committed native Core workspace
revision. It contains `workspace.json`, the closed `catalog.sqlite`, and the
content-addressed `objects/<sha256>` members referenced by the catalog. The
index uses schema `nirs4all.native-snapshot.v1` and records the workspace ID,
project ID, revision, catalog projection and exact member digests. The ZIP
can carry project metadata, results and retained fitted objects.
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

## Read results in a browser

A page has no folder, so it cannot open a workspace. Save the results that you want to show in one file, in any language:

```python
with nirs4all.open_workspace("project") as project:
    project.results(run=run_id).save("wheat.zip")
```

The page opens its bytes:

```js
import { open_results } from 'nirs4all';

const result = await open_results(new Uint8Array(await file.arrayBuffer())); // the file that the user chose
console.log(await result.best.score('cv.rmse'));
const rows = await result.models.top(5).table();
const prediction = await result.best.predict(X);
```

`open_results` checks the hash of each member. It refuses a file with a member that is missing or changed. The file holds
the predictions with the names and measured values of the samples: send it only to people who may read them.
