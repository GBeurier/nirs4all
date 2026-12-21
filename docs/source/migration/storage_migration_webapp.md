# Workspace format handling for web applications

The SDK runtime identifies legacy DuckDB and filesystem workspaces and
SQLite stores with embedded prediction arrays through read-only inspection.
The application should display the unsupported format and its source path
when an open operation refuses the workspace. Older SQLite schema versions
can also be refused when opening a store.

## Operator action

Ask the operator to retain the original workspace and open it with the
software version that wrote it. Workspace migration is unavailable. Use
a separate directory for new work.

## New projects

Choose the store that the application workflow supports. Use the Core
native workspace API to create a Core project explicitly. For supported
SDK and Core workflows, see the [workspace reference](../reference/workspace.md).

Keep any original workspace separate from the new project. Treat a workspace
format diagnosis as inspection evidence. Opening workspace history requires
a supported storage format and schema. Archive replay follows the fitted
archive's own compatibility contract.
