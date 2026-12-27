<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/horizontal-dark.svg">
    <img alt="nirs4all-core" src="assets/brand/horizontal.svg" width="440">
  </picture>
</p>

# nirs4all-core

[Contributing](CONTRIBUTING.md) · [Coding agent instructions](AGENT_OPERATIONS.md)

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
maintained in the separate `nirs4all-r` repository. All bindings consume shared
upstream packages rather than duplicating parsers, IO, orchestration, or kernels.

## Package names

| Target | External name | Import/module name |
| --- | --- | --- |
| Python | `nirs4all-core` | `nirs4all_core` |
| Rust | `nirs4all` | `nirs4all` |
| JavaScript/WASM | `nirs4all` | `nirs4all` |
| R (external product) | `nirs4all` | `library(nirs4all)` from `nirs4all-r` |
| MATLAB/Octave | `nirs4all` | `+nirs4all` namespace |

The Python distribution is `nirs4all-core`; it cannot use the bare `nirs4all`
name because the full Python `nirs4all` library owns it. Other language
bindings use `nirs4all`. The canonical Python import root is
`nirs4all_core`.

The Rust crate, npm package, and MATLAB/Octave namespace named `nirs4all`
remain core-owned release identities. The R product has its own lifecycle in
`nirs4all-r`, while sharing DAG-ML and Methods contracts.

The canonical source repository for core-owned artifacts is
`GBeurier/nirs4all-core`; `GBeurier/nirs4all-r` owns the R package.

That shared non-Python name is a packaging identity, not a claim that every
upstream domain has a runtime binding in every language. The full six-domain
aggregate is recorded as metadata and exposed through re-export/load hooks where
the host ecosystem has a real upstream package.

The Python aggregate also exposes the **additive, non-shadowing** brand facade
`n4a` (`import n4a`; see [`docs/NAMING.md`](docs/NAMING.md)). It re-exports
`nirs4all_core` verbatim and adds no behavior.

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

Current runtime coverage is intentionally uneven: JavaScript/WASM records npm
peer candidates for every domain; the separate R product reaches upstream R
packages, including the `dagml` process-local loss/metric registry; MATLAB/Octave
has runtime candidates for DAG-ML local registries through `+dagml` and methods
through `+n4m`, while `dag_ml_data`, `formats`, `io`, and `datasets` remain
metadata-only.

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
`.n4w` archive. Open earlier SDK workspaces with their original software.

The [browser transport guide](docs/WORKSPACE_BROWSER_TRANSPORT.md) covers
inspection of native snapshot bytes and the separate browser tuning and
calibration profiles. See also the separate contracts for
[native CPU pipelines](docs/native_pipeline_contract.md),
[native multimodal workflows](docs/native_multimodal_contract.md) and
[browser pipelines](docs/browser-native-pipeline.md). The [capability matrix](docs/CAPABILITIES.md) and
[cross-language results](docs/PARITY.md#cross-language-results-for-core-09)
identify the operations and boundaries of each qualified path.

## Pipeline definitions

The JavaScript `loadPipelineDefinition` loader accepts JSON/YAML text, direct
step arrays and `pipeline` / `steps` envelopes for manifest-resolved
`n4m:<method id>` role recipes. Pass `{methods}` or first await
`loadMethodsWasm()`. Legacy Python class aliases are refused. `portableClassNames`
only extracts names from supplied content; it does not list executable operators.
`run` trains a recipe, on a page and in Node.js.

The Core portable runner is the command `portable-pipeline-run` of the program, which
`nirs4all.command` calls in MATLAB/Octave and in JavaScript.
Its KS/SNV/Savitzky-Golay/PLS fixtures and full-Python oracle remain unchanged,
including Savitzky-Golay boundary modes and the training-count refusal.
The retired JS runner has no execution or coefficient-replay export. Its original
source/tests are preserved as non-executable text under
[`tests/parity/reference/core-js-runner`](tests/parity/reference/core-js-runner/README.md),
separately from the active numerical and role-envelope checks.
See [`docs/PARITY.md`](docs/PARITY.md).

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

This repository is a buildable aggregate with a bounded native Archive V2
slice. Rust, Python, and JavaScript/WASM can validate and replay portable
Methods archives according to their documented binding limits: raw PLS uses
N4MM format 1, while the embedded
`SNV(ddof=0) -> Savitzky-Golay(mode=interp) -> PLS` pipeline uses format 2 and
ABI 2.5. Rust can also train one selected dense IO `DatasetPackage` source into
Archive V2 and produce a calibrated archive from a disjoint package; Rust and
Python expose the identity-bound multi-target conformal presentation V2 without
recalculating calibration in the host.

The broader aggregate surface remains intentionally uneven across Python, npm,
MATLAB/Octave, and Rust. Runtime execution is limited to upstream bindings
that actually exist in each host; numerical and parsing behavior stays
delegated to those upstream packages, and `nirs4all-core` does not vendor or
reimplement their engines.

Archive V2 also transports DAG-owned RAW multimodal and role classifier
references, with distinct closed semantic profiles and the same member hashes,
content-addressed paths and reference closure as regression pipelines. Core
treats these bytes as opaque: DAG validates the recipe, native state and class
metadata before an available host controller replays them. Storage support
does not imply classifier replay in a host without that controller.

## Local checks

```bash
make test-v1-surfaces
make test
cargo test --workspace
PYTHONPATH=bindings/python/src python -m unittest discover -s bindings/python/tests
npm test --prefix bindings/wasm
```

`make test-v1-surfaces` covers the core-owned Python, Rust, JavaScript/WASM,
and MATLAB/Octave surfaces. The R product runs its checks in `nirs4all-r`.

Historical Python-vs-full-`nirs4all` reference command (not a JS runner gate), using local
`nirs4all-methods` Python bindings and libn4m:

```bash
PYTHONPATH=bindings/python/src:/path/to/nirs4all-methods/bindings/python/src \
PLS4ALL_LIB_PATH=/path/to/libn4m.so \
NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1 \
python -m unittest bindings/python/tests/test_execution_parity.py -v
```

Historical Rust-vs-full-`nirs4all` reference command, using a local libn4m build:

```bash
NIRS4ALL_METHODS_LIB=/path/to/libn4m.so \
LD_LIBRARY_PATH=/path/to/libn4m-directory \
NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1 \
cargo test -p nirs4all rust_binding_execution_matches_full_python_nirs4all_oracle -- --nocapture
```

The historical R-vs-Python reference belongs to `nirs4all-r`; its portable
JSON/YAML fixtures remain under `tests/parity` here.

Strict MATLAB/Octave-vs-full-`nirs4all` execution parity needs
`NIRS4ALL_CORE_CLI` and `N4M_LIBRARY_PATH`:

```bash
make test-matlab-parity
```

`make build` produces core-owned language artifacts when the required toolchains
are installed. R checks and publication run in `nirs4all-r`.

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
[`compat/upstreams.toml`](compat/upstreams.toml). New PLS models
use N4MM format 3 with an explicit ABI minimum and an exact content-bound
descriptor. Embedded preprocessing remains
attested by Methods. Historical format 1/2 archives keep their wire formats and
integrity checks.

`scripts/stage_local_format3.py` stages unpublished owner sources for local
candidate work: it copies the source unchanged and records every local
override; it never rewrites dependency versions. Supply `--dag-root`,
`--methods-root`, `--formats-root` and `--io-root` explicitly. Direct worktree
commands use the same declared versions with a local `.cargo/config.toml`,
which is ignored and must never be published as a registry substitute.

The explicit `live_format_three_v2_v3_native_roundtrip_and_replay` test runs
with `--ignored`, `N4M_LIBRARY_PATH` naming a canonical non-symlink library,
and `NIRS4ALL_CORE_FORMAT3_ARTIFACTS` naming a new artifact directory. It fits
real raw/pipeline models, checks V2 and full-refit V3 replay against direct
native predictions, and preserves archives for `qualify-format3.mjs` to test
real WASM projection, unsupported ABI rejection and pre-import tamper refusal.
The separate DAG-owned current/historical reader oracles retain their exact
version identities; the immutable Core 0.4.3 oracle is never relabelled.
