# CRAN

`nirs4all` and `n4m` are not on CRAN. R-universe distributes both. No submission is made without the maintainer.

Before a submission of `nirs4all`:

1. `n4m` is an optional package (`Suggests`), which `Additional_repositories` names. The [CRAN policies](https://stat.ethz.ch/CRAN/web/packages/policies.html) allow this.
2. The program `nirs4all-core-archive` and the library `libn4m` are system requirements. The tests and
   examples that need them are skipped without them. A reviewer needs a public address where each one is available.
3. `nirs4all_run()` keeps its result in memory. It writes only in the workspace that the user names, in the call or with
   `nirs4all_set_active_workspace()`, as the CRAN policies ask.
4. `R CMD check --as-cran` passes on Linux, macOS and Windows with R-devel, on the tarball that is sent.
