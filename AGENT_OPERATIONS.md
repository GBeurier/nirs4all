# Coding agent instructions for nirs4all-r

## Locate the change

Read [Contributing](CONTRIBUTING.md) and the [guide](docs/README.md). Preserve existing edits and use a topic
branch from the requested base. Each function writes a request, calls the program of
[nirs4all-core](https://github.com/GBeurier/nirs4all-core) through `.nirs4all_call()` in
[R/command.R](R/command.R), and gives its answer the types of R. Follow
`nirs4all_run()` in [R/run.R](R/run.R) to see one.

- A recipe, a fold, a score, a file or a chart is wrong: the owner is Core, DAG-ML or Methods. Fix it there.
- An R value arrives wrong in Core: [R/dataset.R](R/dataset.R) or [R/recipe.R](R/recipe.R).
- A model of an R package is wrong or absent: [R/operators.R](R/operators.R).

A representative input is `nirs4all_run(list(list(model = nirs4all_operator("stats::lm"))), list(X = X, y = y))`:
its predictions are those of `lm()` on the rows of each fold. A model with one band less in the
new rows is refused, and the message names the band.

## Implement and verify

Install the program of Core and the library of Methods as in the [README](README.md#install), and set
`NIRS4ALL_CORE_CLI` and `N4M_LIBRARY_PATH`. Run from the root of the package. R operators run in a new process
with the installed package, so install it again after each change.

```sh
Rscript -e 'roxygen2::roxygenise(".", load_code = "source")'   # after a change of a comment
R CMD INSTALL .
NIRS4ALL_REQUIRE_CORE=1 Rscript -e 'testthat::test_dir("tests/testthat", package = "nirs4all", load_package = "installed")'
NIRS4ALL_CONFORMANCE=../nirs4all-core/conformance tests/conformance/run.sh
R CMD build .
_R_CHECK_FORCE_SUGGESTS_=false R CMD check --no-manual nirs4all_0.12.0.tar.gz
```

A test of a controller compares it with its library called alone: numbers, classes, weights, several targets,
and the model read in another process. A test of a rule of the recipe is a shared scenario of Core.
Tests never start Python. Record the optional packages that are absent and the skipped tests.

## Prepare and open the PR

Review the complete diff, run `git diff --check` and prepare a focused
English commit. For an authorized PR, follow the repository template when
available. Specify the remote, base, head, issue, behavior, checks, skips and
compatibility impact. Keep binary artifacts, data and credentials out of Git.
A documentation change does not authorize a release or tag.
