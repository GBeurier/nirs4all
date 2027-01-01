# Release Plan

Release artifacts should be built from the same upstream lock:

- Rust crate: `nirs4all`
- Python wheel/sdist: `nirs4all-core`
- npm package: `nirs4all`
- R source package: `nirs4all`, released separately from `r/`
- MATLAB/Octave archive: `nirs4all-matlab-octave`
- WASM bundle consumed by `nirs4all-web`

The Rust, JavaScript/WASM, and MATLAB/Octave artifacts published as
`nirs4all` are target-language releases of this `nirs4all-core` aggregate, not
separate host-language reimplementations. They stay delegating consumers of the
shared upstream packages and `nirs4all-methods`.
The R consumer uses the same upstream cohort and is maintained and published
from the `r/` directory.

Before release:

1. Pin upstream versions or SHAs in `compat/upstreams.toml`.
2. Build each affected binding from the same lock.
3. Run upstream binding parity gates.
4. Run aggregate cross-language parity gates.
5. Run equivalent-pipeline checks against full Python `nirs4all`.
6. Verify external operator capability levels: metadata-only operators must not
   be marketed as executable, and executable operators must have parity fixtures.
7. Check that the Python wheel contains only the compiled binding and its distribution metadata. Python users install and import `nirs4all`.
8. Publish artifacts and record provenance in the release notes.

The upstream registry in `compat/upstreams.toml` lists packages, imports and roles.
Read distribution names and versions from each binding's package manifest. The
release workflows and the Makefile specify the checks for each distribution.

Local artifact commands:

```bash
make test-v1-surfaces
make test
make build-python
make build-npm
make build-matlab
cargo package -p nirs4all
```

`make test-v1-surfaces` covers the core-owned Python, WASM, Rust, and
MATLAB/Octave surfaces. R checks run in the repository’s `r/` directory.

Run the owner and affected binding/parity checks for the candidate cohort and
retain their actual commands, exits, dependency identities and limits. Native
Windows coverage must use actual Windows artifacts; a WSL ELF process is Linux
evidence. Current hosted workflows build Windows wheels and run their package
smokes. A Windows package smoke does not establish full scientific parity.
Use the [cross-language results](PARITY.md#cross-language-results-for-core-09)
to identify the directed workflows to repeat on the assembled cohort.

Publication channels enforce their package, version, source and authentication
guards and bounded platform smokes. The logs of the checks before Core 0.5.0 are
in the history of Git, under `qualification/`. Record scientific checks and any
unexecuted platform or parity checks explicitly in each release's evidence.

Run the complete Python suite with `python -m pytest bindings/python/tests`;
`unittest discover` alone omits the native workspace and CLI function tests.
Stage actual experiment/browser/native archive fixtures and the native runtime
before the suite so the affected native cases execute rather than skip.
Windows JavaScript parity can use the complete `test:js` suite against the
WASM candidate produced by GitHub; building Rust on Windows locally
is not required merely to execute that candidate.

Use the [release matrix](https://github.com/GBeurier/nirs4all/blob/main/RELEASING.md) and
[publishing checklist](PUBLISHING.md) for channel-specific tags and dry runs.

## Cross-repository version constraints

Versions are `X.Y.Z`. A **patch** (`Z`) carries fixes and purely additive,
backward-compatible features; existing outputs, wire formats, schemas and ABI
symbols stay unchanged. A **minor** (`Y`) carries any compatibility break:
changed/removed API signature, native ABI break or ABI version change,
wire/byte/persisted-schema, `.n4a` container/inventory or payload, or shared
fixture change, renamed ids, or changed numerical results of existing
operations. `X` is the product version. This repository classifies each of its
bumps.

nirs4all packages from different repositories accept every patch of one tested
series, `>=X.Y[.Z],<X.(Y+1)`: Rust `"0.4"` (1.x: `">=1.4.1, <1.5"`, never
`"1.4"`), Python `>=0.4,<0.5` (1.x: `>=1.4.1,<1.5`), npm `^0.4.0` (1.x:
`~1.4.1`, never `^1.4.0`), R a lower bound plus a documented series. A patch
floor is allowed when a fix or feature from that patch is required; moving to a
new minor is an explicit, tested consumer decision. Core's owner requirements are
declared in
`bindings/rust/nirs4all/Cargo.toml` and `bindings/wasm-native/Cargo.toml`
(`dag-ml*` `"0.13"`, `dag-ml-data*` `"0.4"`, `n4m` `"0.8"`,
`nirs4all-formats` `"0.8"`, `nirs4all-io*` `"0.9"`), the Python extras
(`dag-ml>=0.13,<0.14`, `dag-ml-data>=0.4,<0.5`,
`nirs4all-formats>=0.8,<0.9`, `nirs4all-io>=0.9,<0.10`,
`nirs4all-datasets>=0.5,<0.6`, `nirs4all-methods`/`pls4all>=1.11,<1.12`) and
the npm peers (DAG `^0.13.0`, DMD `^0.4.0`, Methods `~1.11.0`,
Formats `^0.6.0`, Datasets `^0.5.0`, IO `^0.8.0`). Native Core and the
Python extension require Rust 1.89 or later. Exact versions live in the
lockfiles and parity refs. Each distribution has an independent version.

Core 0.11.0 locks the published DAG-ML 0.13.0 and IO 0.8.0 crates.
Run `python3.11 scripts/check_upstream_locks.py --published-cargo` without
local Cargo overrides. The npm lock includes the public DAG and IO 0.8.0
tarballs with their registry integrity.

When an owner is released on crates.io before npm, mark its record
`status = "npm-pending"` in `compat/upstreams.toml`. Once the package is on
npm, run `python3.11 scripts/check_upstream_locks.py --published --resolve-npm`,
verify the tarball integrity and source, remove the pending marker and run
the `--published` check, `npm ci` and the installed package tests. Commit the
refreshed lock. Use a new npm tag for that commit after the dry run passes.

Native Methods libraries negotiate the required ABI. The Rust binding
`n4m` 0.8 needs Methods ABI 2.32 or later in the 2.x series. The full policy is
`docs/contracts/release/VERSION_CONSTRAINTS.md` in `nirs4all-ecosystem`.

Enforcement: `bindings/python/tests/test_release_topology.py` checks owner
requirements in the Rust, Python and npm manifests, including a required patch
floor inside one tested Python series and tilde ranges for 1.x npm owners;
`cargo --locked` and `npm ci` keep the exact cohort; `.n4a` container and
inventory fixtures are checked by the Rust and binding suites. A guard that
fails when a contract file changes without a minor bump is not automated yet.
