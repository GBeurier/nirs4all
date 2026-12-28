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

## Read an experiment in the browser

A page cannot open a workspace, because it has no folder. It opens one experiment. The operation `export_run` writes
its files in a folder. Give the page the bytes of `experiment.json`, the three files under `results/` and
`model.n4a` when the index names it. Use each file's path relative to the folder as its key in `files`.

```js
import { open_experiment, results, predict } from 'nirs4all';

const experiment = await open_experiment(files); // { 'results/manifest.json': Uint8Array, ... }
const { final, cv } = await results(experiment, 'best');
const rows = await results(experiment, 'top', { n: 5 });
const prediction = await predict(experiment.model, X); // when the files have model.n4a
```

`open_experiment` checks the hash of each file. It refuses an experiment with a file that is missing or changed.
