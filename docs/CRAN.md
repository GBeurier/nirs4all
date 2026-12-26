# CRAN

`nirs4all` and `n4m` are not on CRAN. R-universe distributes both. No submission is made without the maintainer.

Before a submission of `nirs4all`:

1. `n4m`, `nirs4allformats` and `nirs4allio` are optional packages (`Suggests`), which
   `Additional_repositories` names. The [CRAN policies](https://stat.ethz.ch/CRAN/web/packages/policies.html) allow this.
2. The program `nirs4all-core-archive` and the library `libn4m` are system requirements. The tests and
   examples that need them are skipped without them. A reviewer needs a public address where each one is available.
3. `nirs4all_run()` writes in `./workspace` by default, as in the other languages. The CRAN policies refuse a package that writes in the
   working directory by default: this default needs a decision of the maintainer.
4. `R CMD check --as-cran` passes on Linux, macOS and Windows with R-devel, on the tarball that is sent.
