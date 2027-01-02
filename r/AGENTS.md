# R product contributor instructions

## Host and owner boundaries

- This directory contains the end-user R package `nirs4all` (CeCILL-2.1 | AGPL >=3). Preserve license/provenance; retired Core R bindings are not its canonical home. R-universe is the release host; CRAN publication needs the maintainer.
- [Core](../core/AGENTS.md) owns recipes, folds, search, scores, files, workspaces and charts. Each function of this package is a
  thin call to its program: `R/command.R` has the one way to it. The names and defaults are those of the Python SDK, after `nirs4all_`.
- If fit/predict/export is missing, fix the owner; never write an algorithm, a rule of the recipe, a score or a file format in R.
- What this package owns: the exchange of R values (`R/dataset.R`, `R/recipe.R`), and the controllers of the R packages, which
  Core calls through `nirs4all_host()` (`R/host.R`, `R/operators.R`).
- `run.R`, `results.R`, `models.R`, `predictions.R`, `model.R`, `audit.R` and `workspace.R` hold the functions and the objects of the user.
  `objects.R` is the way from an object to Core, and `frame.R` reads and writes its tables and matrices. One name for one function: no alias, no second path.
- [Methods](../../nirs4all-methods/AGENTS.md) supplies the numerics, [Formats](../../nirs4all-formats/AGENTS.md) and
  [IO](../../nirs4all-io/AGENTS.md) read files. These sibling links are optional navigation.
- [README](README.md) is the local entrypoint.

## Commands and environment

Run these commands from `r/`.

```bash
R CMD build .
_R_CHECK_FORCE_SUGGESTS_=false R CMD check --no-manual nirs4all_*.tar.gz
Rscript -e 'testthat::test_file("tests/testthat/test-controllers.R")'
tests/conformance/run.sh
```

- Ensure `R`/`Rscript` are on PATH or supply an explicit locally configured executable; do not publish a workstation-specific absolute interpreter path. The single-test command needs the package installed.
- Tests are `tests/testthat/` files. `tests/conformance/` runs the shared scenarios of Core. Record the exact environment/evidence and unsupported/skipped paths.
- The tests need `NIRS4ALL_CORE_CLI` (the program of Core) and `N4M_LIBRARY_PATH` (`libn4m`), and skip without them unless `NIRS4ALL_REQUIRE_CORE=1`.
  R operators run in a new process with the installed package: install it again after each change of `R/`. R tests never start Python:
  their references are base R, R packages or stored values with an origin.
- Test locally; version/publish to R-universe only for a coherent large authorized batch. See [R release instructions](docs/RELEASE.md).
- Versioning: versions are `X.Y.Z`. `Z` (patch) = fixes and purely additive, backward-compatible features (existing outputs, wire formats, schemas and ABI symbols unchanged); `Y` (minor) = any compatibility break (changed/removed API signature, ABI break or ABI version change, wire/byte/schema/fixture change, renamed ids, changed numerical results of existing operations); `X` = product version. The package that bumps classifies its change. Cross-repository dependencies accept one tested series, `>=X.Y[.Z],<X.(Y+1)` (patch floor only when a fix or feature from that patch is required); for 1.x packages never npm `^1.x` or Cargo `"1.x"` (they accept the next minor): use `~1.4.1`, `">=1.4.1, <1.5"`, `>=1.4.1,<1.5`. Exact pins only in lockfiles, wheel locks and product install lists; intra-repo lockstep may stay exact. R declares a lower bound in `DESCRIPTION` and documents the tested series (README/NEWS). See the [ecosystem version constraints](https://github.com/GBeurier/nirs4all-ecosystem/blob/main/docs/contracts/release/VERSION_CONSTRAINTS.md).
- Never submit to CRAN without the maintainer.

## Working rules

- Read applicable local and deeper instructions before editing. Preserve dirty/concurrent work; make authorized owner fixes and propagate affected contracts/bindings/consumers. Do not reset another author's work.
- Use CodeGraph FIRST for implementation navigation only if this checkout's root already has `.codegraph/`; use its exact projectPath or run the CLI here. Never auto-index or silently substitute an ancestor index.
- Unindexed code and documentation use ordinary source navigation. Explicit source, tests and build tools are final authority. Owner links are navigation; this policy works without a parent workspace.
- All application/project content is English: UI text/subtitles/tooltips/errors, docs/comments/docstrings, test/fixture prose, reports/issues/PRs, commits and generated material. Preserve identifiers, quotations and historical/provenance meaning; converse with the maintainer in French.
- Do not commit credentials, private data, generated workspaces, caches or build outputs. Follow local licensing/fixture restrictions and report actual commands/exits/skips; a command reference grants no execution/publication permission.
