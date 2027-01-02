<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/horizontal-dark.svg">
    <img alt="nirs4all-core" src="assets/brand/horizontal.svg" width="440">
  </picture>
</p>

# nirs4all-core

[Contributing](CONTRIBUTING.md) · [Coding agent instructions](../AGENT_OPERATIONS.md)

`nirs4all-core` is the portable aggregate publication of the low-level
nirs4all stack. It aggregates:

- `dag-ml`
- `dag-ml-data`
- `nirs4all-formats`
- `nirs4all-io`
- `nirs4all-datasets`
- `nirs4all-methods`

Two packages work beside it, and it does not depend on them: `nirs4all-recipes` gives recipes that Core
runs, and `nirs4all-providers` gives clients of services.

It must not add independent numerical, parsing, or pipeline logic. The upstream
projects stay the source of truth; this repository provides the canonical
aggregate package surface, native bindings, release glue, and parity checks.
The core-owned non-Python package names stay `nirs4all`; the R product is now
maintained in [r/](../r/). All bindings consume shared
upstream packages rather than duplicating parsers, IO, orchestration, or kernels.

## Package names

| Target | External name | Import/module name |
| --- | --- | --- |
| Python | `nirs4all` | `nirs4all` |
| Rust | `nirs4all` | `nirs4all` |
| JavaScript/WASM | `nirs4all` | `nirs4all` |
| R | `nirs4all` | `library(nirs4all)` from [r/](../r/) |
| MATLAB/Octave | `nirs4all` | `+nirs4all` namespace |

Install and import `nirs4all` in Python. Its dependencies include the compiled wheel `nirs4all-core`.

The Rust crate, npm package, and MATLAB/Octave namespace named `nirs4all`
remain core-owned release identities. The R product has its own lifecycle in
[r/](../r/), while sharing DAG-ML and Methods contracts.

The canonical source repository for core-owned artifacts is
[GBeurier/nirs4all](../README.md). See the [release matrix](../RELEASING.md).

That shared non-Python name is a packaging identity, not a claim that every
upstream domain has a runtime binding in every language. The full six-domain
aggregate is recorded as metadata and exposed through re-export/load hooks where
the host ecosystem has a real upstream package.

## Public surface

The aggregate registry tracks the same upstream domains everywhere:

- `formats`
- `io`
- `datasets`
- `methods`
- `dag_ml`
- `dag_ml_data`

Pipelines built by `nirs4all-core` are expected to compose those domains, not
reimplement them. For example, a binding should make it possible to reach the
formats and methods layers from the top-level `nirs4all` package when matching
upstream runtime bindings are installed. Domains without a host binding remain
metadata-only and must fail explicitly if requested as executable capabilities.

Python, R, JavaScript and MATLAB/Octave have the same functions, such as `run`,
`predict` and `results`: [`docs/SDK_API_PARITY.md`](docs/SDK_API_PARITY.md) lists
them.

External operator support must stay execution-gated. When an upstream executor
can plan or call an external operator, a binding may add an idiomatic host
adapter for that operator. Those adapters are future/gated work, not a current
availability claim. Until the execution path exists, bindings must report the
capability as unavailable instead of shipping a fake local implementation. See
[`docs/OPERATORS.md`](docs/OPERATORS.md).

## Native pipelines and workspace guides

See [native project history](docs/native_workspace.md) for the local Core
workspace catalog and CLI. The [workspace client guide](docs/workspace-session-bridge.md)
covers opening a pinned project, reading its results, replaying retained
Methods models and exchanging a complete project revision as a
`.n4w` archive.

The [browser transport guide](docs/WORKSPACE_BROWSER_TRANSPORT.md) covers
inspection of native snapshot bytes and the separate browser tuning and
calibration profiles. See also the separate contracts for
[native CPU pipelines](docs/native_pipeline_contract.md) and
[browser pipelines](docs/browser-native-pipeline.md). [Parity](docs/PARITY.md) says what is
tested between the languages.

## Pipeline definitions

The JavaScript `load_pipeline_definition` loader accepts JSON/YAML text, direct
step arrays and `pipeline` / `steps` envelopes for manifest-resolved
`n4m:<method id>` role recipes. Pass `{methods}` or first await
`load_methods_wasm()`. `portable_class_names`
only extracts names from supplied content; it does not list executable operators.
`run` trains a recipe, on a page and in Node.js.

## Repository layout

```text
bindings/
  python/      # Python distribution: nirs4all-core
  rust/        # Rust crate: nirs4all
  wasm/        # npm/WASM package: nirs4all
  matlab/      # MATLAB/Octave namespace and portable execution facade
compat/        # Upstream registry and compatibility metadata
docs/          # Architecture, binding, parity, and release contracts
tests/parity/  # Cross-runtime parity fixture plan
```

## Current status

`run` trains a recipe with the operators of Methods, or with those of the host, and DAG-ML
schedules it. A `.n4a` file keeps the trained model for the other languages. Core connects
its owners: it has no parser, no scheduler and no numerical method of its own.

## Local checks

```bash
make test
```

`make test` covers the Rust, Python, JavaScript and MATLAB/Octave packages. The R
product runs its checks in [r/](../r/).

The shared JSON and YAML recipes live in [conformance/scenarios/data](conformance/scenarios/data).

`make test-matlab` runs the tests of the MATLAB/Octave package alone.

`make build` produces core-owned language artifacts when the required toolchains
are installed. R checks and publication run in [r/](../r/).

## License

`nirs4all-core` is dual-licensed open-source — **`CECILL-2.1 OR AGPL-3.0-or-later`** (your choice) —
with an optional **commercial license** for closed-source / SaaS use. For any commercial use, contact
<nirs4all-admin@cirad.fr>. As an aggregate it re-exports sibling libraries that carry their own
licenses (the sibling crates currently use CECILL-2.1 OR AGPL-3.0-or-later).
See [`LICENSING.md`](LICENSING.md), [`LICENSES/`](LICENSES/), and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Dependency cohort

Core 0.11 targets DAG-ML 0.13, IO 0.8, DAG-ML Data 0.4.0, Formats 0.6.0 and
Methods 1.11.0 (ABI 2.32.0, Rust `n4m` 0.8) for the installed Linux cohort.
The same workflow uses Python SDK 1.11 and R SDK 0.12. The installed gate,
its requirements and the resulting evidence are described in the
[workflow guide](tests/parity/workflows/README.md#installed-linux-release-check).
The owner parity refs and intended versions are recorded in
[`compat/upstreams.toml`](compat/upstreams.toml). Train PLS by including
`n4m:models.pls.pls_regression` in a recipe. The native archive readers also
check Methods descriptors and the integrity of packaged states.
