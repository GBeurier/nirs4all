# Release the R package

The R package is built from `r/` in the nirs4all repository. Its version comes from
[`DESCRIPTION`](../DESCRIPTION) and its release notes are in [`NEWS.md`](../NEWS.md).
R releases use tags of the form `r-vX.Y.Z`. The R version and release tag are independent
of the Core and Python release versions and tags.

1. Update the R version and release notes. Document the compatible Core and Methods series.
2. Run [R CMD check](../../.github/workflows/r-cmd-check.yml) and [R shared conformance](../../.github/workflows/r-conformance.yml)
   for the release commit. From the repository root, build the source archive with `R CMD build r`.
   Confirm that the archive passes the documented checks and that the released Core CLI and
   Methods series work with it.
3. For an authorized release, create and push the matching R tag on that commit. The tag
   workflow runs both checks, validates the tag against the R version and attaches the
   source archive to the matching GitHub Release. In the external GBeurier R-universe
   registry, replace the existing `nirs4all` entry after the new GitHub release is ready.
   This entry selects version 0.12.1.

   ```json
   {
     "package": "nirs4all",
     "url": "https://github.com/GBeurier/nirs4all",
     "branch": "r-v0.12.1",
     "subdir": "r"
   }
   ```

4. Verify the served version and source commit on R-universe, install the package from
   the registry into a clean library, and run the [native example](../README.md#a-first-model).
   For 0.12.1, also run the [neural prediction example](../README.md#predict-with-a-shared-neural-pipeline)
   with a fitted test archive and the released ONNX-capable Core CLI. Set
   `NIRS4ALL_R_NEURAL_EXAMPLE_ARCHIVE` to the absolute path of an archive that takes features
   `a` through `e` in order with the raw input representation to exercise the
   example during `R CMD check`.

Registry pinning and CRAN submission are separate actions requiring release authorization.
See the [R-universe registry documentation](https://docs.r-universe.dev/publish/set-up.html).
