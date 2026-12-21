# Historical DuckDB and SQLite workspaces

The current SDK cannot open a workspace with `store.duckdb` or a SQLite
workspace that stores prediction arrays in the historical
`prediction_arrays` table. Older SQLite schema versions and legacy
filesystem workspaces are also unsupported as active workspaces.

Use the SDK's read-only format inspection command when identifying a
workspace directory:

```bash
nirs4all workspace inspect /data/workspace
```

A recognized workspace format still needs a compatible schema version
to open. Keep the original workspace intact and use the software version
that wrote it to access its history. Workspace migration is unavailable.

For a new experiment, choose a separate directory. See the [workspace
reference](../reference/workspace.md) for SDK store initialization, explicit
Core project creation and saved history inspection.

Application maintainers can follow the [workspace format handling
guide](storage_migration_webapp.md).
