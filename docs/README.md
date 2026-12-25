# R workflow guide

- [Installation and tested versions](../README.md)
- [Coding agent instructions](../AGENT_OPERATIONS.md)
- [Portable runner profiles](PORTABLE_RUNNER_PROFILES.md)
- [Trained pipeline envelopes](PORTABLE_TRAINED_PIPELINES.md)
- [Package an mlr3 learner, test its folds and reopen it in a fresh R process](examples/packaged-learner/README.md)

## Find Core and inspect a project

R package 0.12 targets Core 0.11 and DAG-ML 0.13. Install the separate
`nirs4all-core-archive` executable for native workflows. On a host with
Rust and the published Core crate, the installation command is

```sh
cargo install nirs4all --version '~0.11' --locked --bin nirs4all-core-archive
```

Put its directory on `PATH` or set `NIRS4ALL_CORE_CLI` to the executable's
absolute path. To override that choice for one workspace call, pass
`cli =` with the path. Discovery reads the installed command list without
opening a project or starting a worker. It needs neither Python nor a
Methods shared library.

```r
library(nirs4all)
cap <- nirs4all_native_workspace_capabilities()
names(cap$operations)
stopifnot(isTRUE(cap$operations$list$read_only))
```

If discovery fails, check `Sys.getenv("NIRS4ALL_CORE_CLI")` and
`Sys.which("nirs4all-core-archive")`. An explicit path takes precedence
over `PATH`. Check that the selected build provides `workspace-capabilities`.
See `?nirs4all_native_workspace` for a temporary project and backup example.

## Pack and reopen a native project

Use a native Core project and fresh archive and project destinations.
A build with `pack`, `unpack` and `predict_matrix` supports the complete
workspace relocation and Methods replay workflow.

```r
library(nirs4all)
source <- nirs4all_open_workspace("workspace-source")
archive <- nirs4all_workspace_export(source, "snapshot.n4w")
nirs4all_workspace_close(source)

restored <- nirs4all_import_workspace(archive, "workspace-restored")
nirs4all_workspace_runs(restored)
nirs4all_workspace_close(restored)
```

For queries or prediction, open a native Core workspace with
`nirs4all_open_workspace()`. Opening verifies retained objects and pins the
workspace identity and catalog revision. Reopen after a catalog update.
Use `nirs4all_workspace_runs()` to list run IDs and
`nirs4all_workspace_predictions()` to read native prediction blocks. To
predict, open a run with `nirs4all_workspace_session()` and set
`N4M_LIBRARY_PATH` to the compatible Methods library. Prediction uses the
retained fitted model and explicit sample IDs. The Core archive CLI is
selected through `NIRS4ALL_CORE_CLI`. See `?nirs4all_open_workspace` for the
`.n4w` export/import and close operations.

## Prepare a mixed R role

On POSIX, use `?nirs4all_prepare_mixed_role` for one numeric source from
a trusted DAG host. The R session needs the installed `nirs4all` and
`n4m` packages. Preparation checks the manifests and creates a local
launcher. The worker needs access to Core for fitting and prediction.
Pass `NIRS4ALL_CORE_CLI` and, for dynamic builds, `N4M_LIBRARY_PATH` to
the worker environment. Use new private directories for training and
replay, keep the same wavelength order and omit targets on replay.

For managed R installations on Linux, start with an approved local
bundle and `?nirs4all_resolve_r_runtime`. Review the lock before calling
`nirs4all_prepare_r_runtime()`. Check all training nodes against the signed
request with `nirs4all_bind_training_runtimes()`. For a retained run, see
`?nirs4all_restore_runtimes`. The host supplies trusted paths and controls
dispatch. A project receipt alone gives no authority to run code.

## Catalog workflows

Set `NIRS4ALL_CORE_CLI` to the Core 0.11 executable and `N4M_LIBRARY_PATH`
to a Methods 1.11 library. For chart requests supply its SHA-256 in
`N4M_EXPECTED_LIBRARY_SHA256`. Full catalog builds enable RFR and MIXEFF.
With an IO dataset record in the file `train.json`, run

```r
dataset <- nirs4all_dataset("train.json")
recipe <- list(
  steps = list(list(method_id = "models.regularized.ridge",
                    role = "regressor", params = list(alpha = 0.1))),
  candidates = list(list())
)
model <- nirs4all_run_pipeline(dataset, recipe)
nirs4all_pipeline_export(model, "ridge.json")
restored <- nirs4all_pipeline_load("ridge.json")
predictions <- nirs4all_pipeline_predict(restored, new_x, sample_ids = new_ids)
```

Branches, merges, choices and ranges use the DSL of DAG-ML in the same function:

```r
recipe <- list(
  schema = "dag-ml.pipeline-dsl.v1",
  dsl = list(
    list(branch = list(
      scatter = list(list(class = "n4m:preprocessing.scatter.snv")),
      scale = list(list(class = "n4m:preprocessing.scaling.standard_scale")))),
    list(merge = "features"),
    list(model = list(class = "n4m:models.regularized.ridge",
                      params = list(alpha = list(`_or_` = list(0.1, 1)))))
  )
)
```

Pass sample-keyed operands separately. Use lists for singleton arrays and
exact JSON when a numeric ID exceeds R's exact integer range. The full
recipe retains training-only filters and augmentation for retraining.
A split, mask or analytical result has no predictor. Use
`nirs4all_run_procedure_charts()` for charts and
`nirs4all_run_numerical_procedure()` for structured analyses.
See executable requests for [charts](../tests/catalog-native.R) and for
[analyses](../tests/testthat/test-numerical-procedure.R).

For a fixed-length SPA fit use
`nirs4all_spa(profile = "auswahl_0_9", top_k = 5L, n_components = 2L)`.
Use `profile = "authors"` for the author's bounded procedure. The two
profiles accept different parameters. Trained V3 and V5 retain selected
indices. V4 carries generic selector parameters in `method_params`.
R presents one-based indices and preserves the zero-based wire values.
Prediction projects the saved features. Retraining fits a new selector.
