# Canonical two-target native regression records

These four synthetic JSON files are the exact bytes emitted by
`n4a_cli::write_shared_fixtures` with `N4A_CLI_WRITE_FIXTURES` set.
The [Rust fixture writer](../../../../bindings/rust/nirs4all/tests/n4a_cli.rs)
remains the source of the recipe and observations. The installed archive CLI
does not expose this fixture writer. The snapshots let the installed exchange
run without compiling the Rust test target or reimplementing its fixture.
Only the four inputs used by the installed exchange are included. No
trained state or expected predictions are stored here.

```text
32ead8608f6ca492683f1f1752012b8b221cf83211efd6aa3191e0de27c3fff3  train.json
f08f4a9e7ae6210ceb1a5758348984dca080877937cd8035ebd489d225a09377  recipe.json
d9b35f5755a7f35db468c6a40a0e397f77eec1a2bac8d52871dd48cbace4fd97  future.json
3612a83e1dad8c7b5b1e9def36646b49f9989515ac8f697edbfee25e2a1081c8  future-permuted.json
```
