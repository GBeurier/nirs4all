# Historical DuckDB and SQLite workspaces

The current SDK cannot open a workspace with `store.duckdb` or a SQLite
workspace that stores prediction arrays in the historical
`prediction_arrays` table. From version 1.11, it does not open any
`store.sqlite` workspace, including those of version 1.10. Legacy filesystem
workspaces are unsupported too.

Use the SDK's read-only format inspection command when identifying a
workspace directory:

```bash
nirs4all workspace inspect /data/workspace
```

The command names the format and says whether it is supported. Keep the original workspace intact and use the software version
that wrote it to access its history. Workspace migration is unavailable.

For a new experiment, choose a separate directory. See the [workspace
reference](../reference/workspace.md) for Core project creation and saved
history inspection. The [guide from 1.10 to 1.11](python_1_11.md#old-workspaces)
shows what to do with an old directory.

Application maintainers can follow the [workspace format handling
guide](storage_migration_webapp.md).
