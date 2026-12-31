# Release one distribution

All five languages share one Git history in [GBeurier/nirs4all](https://github.com/GBeurier/nirs4all).
Each package has its own version and release trigger. Users keep their existing package names.
The Python SDK depends on the compiled wheel, so a change to Python controllers can ship
without a native build. R and Octave call the Core CLI. A browser embeds its own WASM build.

| Distribution | Version source | Tag | Delivery |
| --- | --- | --- | --- |
| Python SDK | [Python module](nirs4all/__init__.py) | `X.Y.Z` | [PyPI nirs4all](.github/workflows/publish.yml) |
| Python native binding | [pyproject](core/bindings/python/pyproject.toml) | `core-python-vX.Y.Z` | [PyPI nirs4all-core](.github/workflows/release-python.yml) |
| Rust library and CLI | [Cargo manifest](core/bindings/rust/nirs4all/Cargo.toml) | `core-vX.Y.Z` | [crates.io](.github/workflows/release-crates.yml) and [Core source, checksums and SBOM](.github/workflows/release-source.yml) |
| JavaScript and WASM | [package.json](core/bindings/wasm/package.json) | `npm-vX.Y.Z` | [npm nirs4all](.github/workflows/release-npm.yml) |
| MATLAB and Octave | [VERSION](core/bindings/matlab/VERSION) | `matlab-vX.Y.Z` | [GitHub ZIP](.github/workflows/release-matlab.yml) |
| R | [DESCRIPTION](r/DESCRIPTION) | `r-vX.Y.Z` | [GitHub source](.github/workflows/r-cmd-check.yml), then [R-universe](r/docs/RELEASE.md) |

## Select the affected packages

- For an SDK-only change, run the SDK checks and build the wheel and sdist from the root.
  Keep the existing SDK artifact qualification and numeric tag procedure. Docker has its own workflow.
- For a binding-only change, test that binding with its declared runtime and the
  [shared scenarios](core/conformance/README.md). Check the installed package in a clean environment.
- For a change to shared Rust code, identify all native and WASM consumers. Run Core CI,
  the five-host conformance workflow and [installed parity](core/tests/parity/workflows/README.md).
  Release each affected compiled distribution. Update a host's dependency floor if the host needs
  the new implementation. An existing R or Octave wrapper may only need the new CLI.
- For shared contracts or changed scientific results, apply the [compatibility rules](core/docs/RELEASE.md#cross-repository-version-constraints)
  to each affected distribution. Test the combination of released and candidate packages in dependency order.

## Prepare a patch

For example, from the repository root, an npm-only patch uses the following commands
(replace the example version with the next npm patch).

```sh
core/scripts/bump_version.sh --target npm --bump 0.11.3
core/scripts/bump_version.sh --check --history
npm ci --prefix core/bindings/wasm
npm test --prefix core/bindings/wasm
npm pack ./core/bindings/wasm --dry-run
git diff --check
```

Other Core targets are `rust`, `python` (the native wheel) and `matlab`.
An unqualified `--bump` changes all four Core versions together. Use it only for a coordinated release.
The private WASM crate follows Rust. The private PyO3 crate follows the Python wheel.
The SDK and R versions are always managed separately.

Review the diff, update the affected release notes and run the relevant checks on the final commit.
The five `release-*.yml` workflows support manual builds without registry publication.
After authorization, push only the selected tag on the tested commit. Verify the served version,
provenance and installation before advancing a dependent package. For R, update the external
registry pin after the tagged archive passes its checks. CRAN submission is separate.

[Core publishing](core/docs/PUBLISHING.md) covers registry identities and credentials.
Previously released files and tags remain at [Core](https://github.com/GBeurier/nirs4all-core/releases)
and [R](https://github.com/GBeurier/nirs4all-r/releases). Do not recreate those tags here.
