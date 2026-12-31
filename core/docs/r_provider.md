# Restore a private R library on Linux

This operation copies an approved relocatable binary distribution into
a private cache and verifies its namespaces. It starts the supplied R
runtime. Review binary provenance, native dependencies, licenses and
package code before preparing a distribution. A [workspace](native_workspace.md)
can retain the requirements without invoking R.

## Prepare distribution inputs

Use a frozen directory containing regular files and directories only.
The Linux profile uses the following layout.

| Relative path | Content |
| --- | --- |
| `R/bin/Rscript` | Executable that honors `RHOME` |
| `R/` | Private R home including its launcher, libraries, base packages and resources |
| `packages/` | Complete private library with one installed directory for each package |
| `lib/` | Private native dependencies needed in addition to the system runtime |

Rebuilds from source or renv, discovery of system libraries and downloading
archives are outside this command. Standard installations can have absolute
paths, links and native search paths referencing an old prefix. Test the
distribution under a different prefix and check actual shared library
origins before relying on relocation. Use compatible Linux, CPU and C
runtime versions. Keep the approved source tree and cache separate.

On the trusted build machine, measure the distribution with
`nirs4all-core-archive runtime-inventory --input distribution.json`.
Replace both paths below with absolute local paths.

```json
{
  "runtime": "r",
  "executable": "/private/dist/R/bin/Rscript",
  "components": [{"id": "distribution", "path": "/private/dist"}]
}
```

## Resolve version ranges against one distribution

Review the measured distribution before approving its digest. Supply the
approved `lock_sha256` as `inventory_sha256` in `requirements.json`.
This example accepts R 4.3 or 4.4 and requires a private copy of jsonlite.

```json
{
  "schema": "nirs4all.r-requirements.v1",
  "inventory_sha256": "<approved lock_sha256>",
  "version": {"min": "4.3.0", "before": "4.5.0"},
  "packages": {"jsonlite": {"min": "1.0", "before": "3.0"}}
}
```

```sh
nirs4all-core-archive resolve_r_runtime \
  --input requirements.json --bundle "$DISTRIBUTION" --output resolution.json
```

Core verifies a temporary private copy before executing its Rscript with
`--vanilla`. R checks its own version and reads the private DESCRIPTION
files. Each range includes `min` and excludes `before`. R compares versions
using `package_version`. Missing or incompatible packages fail resolution.
The result pins the whole private library, including packages outside the
request. No packages are installed or fetched. The preparation step checks
that these packages can actually load.

The same operation is available through `nirs4all_resolve_r_runtime` in R and `nirs4all.resolve_r_runtime` in Octave.
Keep the original JSON in Octave to preserve dotted package names.

Review the lock before preparation. You can also supply an exact lock
from your build records. A library containing only jsonlite could use
this resolution.

```json
{
  "schema": "nirs4all.r-library.v1",
  "inventory_sha256": "<approved lock_sha256>",
  "version": "4.4.3",
  "packages": {"jsonlite": "2.0.0"}
}
```

## Restore and verify

```sh
nirs4all-core-archive prepare_r_runtime \
  --input resolution.json --destination "$CACHE" \
  --bundle "$DISTRIBUTION" --output prepared.json
```

Use a private existing cache and a system temporary directory without spaces. Core copies the distribution to a unique
generation, checks the entire copied inventory before starting R, then
runs a probe with `--vanilla`. It checks R home, library order, the exact
package set, versions and namespace origins. Only private packages and
base R namespaces are allowed. A second measurement detects changes by
the probe before publication. A mismatch leaves the previous generation
untouched. Concurrent preparations of the same resolution share the
committed generation. A different resolution uses a separate directory.

The [Python provider](python_provider.md) describes the common response,
revision retention and restore flag. For R the inventory digest is also a
mandatory part of the resolution. Pass it as `--restore-inventory-sha256`
to rebuild a damaged installation. A matching installation is reused.
A later build for the same resolution reclaims marked incomplete copies
after interruption. Previously published generations remain available to
existing consumers. The [shared cache rules](python_provider.md#verify-and-restore)
also apply to R.

Launch a trusted consumer with a private working directory, HOME and
TMPDIR, a controlled PATH and no inherited startup or library overrides.
Let `DIST` be the returned installation's `distribution` component path.
Use the returned executable with `--vanilla` and the same library settings
as the probe.

```sh
export RHOME="$DIST/R" R_LIBS_SITE=NULL R_LIBS_USER="$DIST/packages"
export LD_LIBRARY_PATH="$DIST/R/lib:$DIST/lib"
```

Apply these settings only to the worker. Package startup code can still
access files and the network. The host authorizes code execution, controls
resources and verifies any dependencies outside the distribution. A
matching inventory alone cannot establish controller compatibility.
