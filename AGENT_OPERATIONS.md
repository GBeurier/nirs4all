# Coding agent instructions for nirs4all-r

## Locate the change

Read [Contributing](CONTRIBUTING.md), the [tested series](README.md#version-constraints)
and [profile guide](docs/README.md). Preserve existing edits and use a topic
branch from the requested base. Trace `nirs4all_run_pipeline()` through
[R/native_pipeline.R](R/native_pipeline.R). R converts host objects, Core
binds named operands, DAG-ML schedules folds and Methods owns the fit.

In [the catalog example](tests/catalog-native.R) reverse the keyed weights
for weighted PLS. Predictions should be unchanged. Removing a training
weight should fail. Check the user-facing recipe before changing any adapter.

## Implement and verify

Install the owner versions in [DESCRIPTION](DESCRIPTION) and configure the
Core CLI and shared library. Set `NIRS4ALL_WORKFLOW_DATASET` to the path of
Core's `bindings/matlab/tests/fixtures/workflow_dense.json`. The R tests never
start Python: compare results with base R (`tests/helpers/reference_models.R`),
an R package, or a stored value with its origin. Run from the package root.

```sh
R CMD INSTALL .
Rscript tests/catalog-native.R
Rscript tests/page-examples.R  # runs the examples of README, docs and man
Rscript tests/native-cross-language.R
Rscript tests/testthat.R
Rscript tests/trained-spa-cross-language.R
Rscript tests/trained-n4m-selectors.R
Rscript tests/trained-affine-v5.R
R CMD build .
_R_CHECK_FORCE_SUGGESTS_=false R CMD check --no-manual nirs4all_0.12.0.tar.gz
```

Check training IDs, factor order, singleton arrays, exact integer transport
and held-out predictions. Test cold load and fresh retraining separately.
Keep fixture licenses and provenance. Record optional packages and skipped
tests. For catalog changes run the [Core comparison](https://github.com/GBeurier/nirs4all-core/blob/main/tests/parity/catalog/README.md).

## Prepare and open the PR

Review the complete diff, run `git diff --check` and prepare a focused
English commit. For an authorized PR, follow the repository template when
available. Specify the remote, base, head, issue, behavior, checks, skips and
compatibility impact. Keep binary artifacts, data and credentials out of Git.
A documentation change does not authorize a release or tag.
