# CRAN readiness of the R package `nirs4all`

`nirs4all` 0.12.0 is **not ready for submission** to CRAN, and neither `nirs4all`
nor `n4m` is on CRAN. R-universe distributes both packages. The source of the R
product is `GBeurier/nirs4all-r`. The draft texts of the submission forms are in
[CRAN_FORM_DRAFT.md](CRAN_FORM_DRAFT.md); their evidence fields must be filled in
before any submission.

## Policy blocker and order of submission

`n4m (>= 1.11.0)` is in `Imports`, but it is not on CRAN or in the Bioconductor
software repository. The [CRAN policy on dependencies](https://stat.ethz.ch/CRAN/web/packages/policies.html)
requires strong dependencies (`Depends`, `Imports`, `LinkingTo`) to be available
from one of these. `Additional_repositories` covers the packages of
`Suggests`/`Enhances`, not this strong dependency. So `n4m` must be qualified and
submitted **before** `nirs4all`, or the dependency must be redesigned without
losing the native n4m execution. Two tarballs in one ZIP archive do not remove
this blocker.

Before a submission of `nirs4all`:

1. finish and qualify the portability levels 1 and 2 that the product announces;
2. have a stable version of `n4m` accepted on CRAN;
3. check the final tarball with R-devel on Linux, Windows and macOS, with all
   dependencies installed and without a significant warning;
4. prepare a separate **working** archive with the pinned source tarballs, their
   SHA-256, the notices and licenses, the check logs and the texts of the forms.
   Only the clean package tarball goes into the CRAN form.

The [CRAN submission policy](https://stat.ethz.ch/CRAN/web/packages/policies.html)
asks for `R CMD check --as-cran` on the tarball to send and, in principle, no
warning and no significant note. A check of an earlier version, or of a tarball
built before a later change, does not count.
