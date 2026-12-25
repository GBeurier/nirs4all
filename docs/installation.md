# Installation

`nirs4all-core` ships one aggregate surface across five host languages. Each
binding installs through that language's native registry and delegates work to
upstream packages only where matching runtime bindings exist. Install only the
upstream extras you need; the Python wheel includes its native archive bridge.

The canonical source repository is `GBeurier/nirs4all-core`. Registry names are
ecosystem-specific: Python installs as `nirs4all-core`, while Rust, npm, R, and
the MATLAB/Octave namespace use `nirs4all`.

:::{note}
`nirs4all-datasets` is **external and optional everywhere**. It is never bundled
into the default aggregate; opt in explicitly per binding (see each section
below).
:::

## Python

Distribution name `nirs4all-core`, imported as `nirs4all_core`.

```bash
pip install nirs4all-core
```

The base install declares only `PyYAML` as a Python package dependency and
includes the compiled Rust archive bridge. Host-language upstream packages
are optional extras, so you choose what to bring in:

```bash
# Individual upstreams
pip install "nirs4all-core[methods]"   # nirs4all-methods + pls4all + scikit-learn
pip install "nirs4all-core[formats]"   # nirs4all-formats
pip install "nirs4all-core[io]"        # nirs4all-io
pip install "nirs4all-core[dag-ml]"    # dag-ml
pip install "nirs4all-core[dag-ml-data]"

# Bundled aggregate = methods + formats + io + dag-ml + dag-ml-data
pip install "nirs4all-core[all]"

# Datasets is excluded from [all]; opt in explicitly
pip install "nirs4all-core[datasets]"

# Everything, including the optional datasets catalog
pip install "nirs4all-core[everything]"
```

Requires Python 3.11 or newer.

## Rust

Crate name `nirs4all` (published from `bindings/rust/nirs4all`).

```bash
cargo add nirs4all
```

The crate records the aggregate domain registry and delegates execution only
where the relevant Rust crate or dynamic runtime is present. `methods`
execution loads `libn4m` at runtime; `formats`, `io`, and `datasets` are not
vendored parsers/loaders in this aggregate crate. The `nirs4all-datasets`
surface is gated behind an off-by-default Cargo feature that only un-gates the
datasets API (it pulls in no extra compiled dependency):

```toml
[dependencies]
nirs4all = { version = "0.11", features = ["datasets"] }
```

For attested native Archive V2 prediction, supply a canonical absolute regular
libn4m path and its SHA-256. Core loads a protected private snapshot of these
bytes and preserves its process identity checks. A library extracted from a
Python wheel is not a standalone runtime: the wheel may place Fortran/BLAS
dependencies in `nirs4all_methods.libs` and refer to them with `$ORIGIN`-relative
paths. Copying libn4m alone does not preserve that dependency layout.

A Rust application using such an artifact must deploy its complete native
dependency closure and make it resolvable by the platform loader before the
process starts. For the Linux Methods wheel this can mean placing the wheel's
`nirs4all_methods.libs` directory on `LD_LIBRARY_PATH`, or using the supported
application packaging layout. Record hashes and provenance for those binaries
in application release evidence. Core's libn4m hash does not attest unrelated
loader dependencies, and Core does not preload an unverified original library
or weaken the snapshot checks to work around a missing dependency.

## JavaScript / WASM

npm package name `nirs4all` (published from `bindings/wasm`).

```bash
npm install nirs4all
```

It exposes typed ESM APIs and browser-safe WASM loaders, and delegates execution
to the `nirs4all-methods` WASM artifact. `nirs4all-web` consumes this package; UI
code does not live here.

## R

Package name `nirs4all`, maintained in the separate `GBeurier/nirs4all-r`
repository. Its publication channel is R-universe:

```r
install.packages(
  "nirs4all",
  repos = c(
    "https://gbeurier.r-universe.dev",
    "https://cloud.r-project.org"
  )
)
```

It is a pure-R facade over the `n4m` R binding for methods-backed execution,
with `jsonlite` and `yaml` for portable pipeline files. Other R integrations
remain optional; see `nirs4all-r` for current dependency and controller details.

## MATLAB / Octave

The MATLAB/Octave binding ships the `+nirs4all` namespace as a zip attached to
the GitHub Release (`nirs4all-matlab-octave-<version>.zip`). Unzip it and add the
folder `nirs4all` that it holds to your path:

```matlab
addpath('/path/to/nirs4all')
```

Octave then warns that `load.m` "shadows a built-in function". This has no effect:
`load` is still the function of Octave, and the package has `nirs4all.load`. To hide
the message, run `warning('off', 'Octave:shadowed-function')` before `addpath`.

The public subset is Octave-safe. Set `NIRS4ALL_CORE_CLI` to the
`nirs4all-core-archive` executable and `N4M_LIBRARY_PATH` to the Methods library.
Only `nirs4all.MultimodalPredictor` needs the compiled `+n4m` package of
`nirs4all-methods` on the path.
Local custom losses and metrics require the DAG-ML `+dagml` package on that
path. Other upstream domains are listed as aggregate metadata only; the MATLAB/Octave
package does not advertise npm/WASM package names as runtime candidates.
