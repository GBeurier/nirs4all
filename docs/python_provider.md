# Prepare a private Python installation from offline wheels

Use the native Core CLI on a trusted local POSIX host. This command runs
code. Approve the base interpreter, uv binary, wheels and import probes
before invoking it. Use a private, existing cache directory for one trust
domain and keep the approved inputs stable. Opening or inspecting a
[workspace](native_workspace.md) never invokes the provider.

## Resolve requirements offline

If you have ranges, use the separate resolution command. It runs the
approved uv and Python against a trusted local wheelhouse. It reads
wheel metadata without importing the selected packages. For example,
save the following as `requirements.json` with the actual tool digests.

```json
{
  "schema": "nirs4all.python-requirements.v1",
  "python_sha256": "<base interpreter digest>",
  "uv_sha256": "<uv executable digest>",
  "packages": {"local-probe": ">=1,<2"},
  "imports": ["local_probe"]
}
```

```sh
nirs4all-core-archive resolve_python_runtime \
  --input requirements.json --python "$PYTHON" --uv "$UV" \
  --wheelhouse "$WHEELS" --output resolution.json
```

Use normalized distribution names. Each value is an empty string or a
version constraint without whitespace. Paths, URLs, markers and extras
in the request are unsupported. uv selects compatible wheels for the
local interpreter, including transitive dependencies. Core requires
one SHA-256 per pin. Keep separate wheelhouses for incompatible builds
if the resolver returns multiple hashes. A missing dependency or
unsatisfiable range fails resolution. Review the returned exact pins
and hashes against trusted records before preparing them. Retain the
approved result for restoration, since resolving again against a changed
wheelhouse can select different versions.

## Supply an exact resolution

Choose one target interpreter and platform. Collect all required binary
wheels, including transitive dependencies, in a local directory. From
your reviewed build records create a JSON file like this one. Replace
the placeholder hashes with lowercase SHA-256 digests of the original
files. The package here is a stand-alone example.

```json
{
  "schema": "nirs4all.python-wheels.v2",
  "python_sha256": "<base interpreter digest>",
  "uv_sha256": "<uv executable digest>",
  "packages": {
    "local-probe": {
      "version": "1.0.0",
      "sha256": "<wheel digest>"
    }
  },
  "imports": ["local_probe"]
}
```

Use normalized distribution names, literal versions and one approved
wheel per package. Include at least one import from the private site.
Use modules that have a file inside that site. Preparation does not
resolve ranges, contact an index, download Python or build from source.

```sh
nirs4all-core-archive prepare_python_runtime \
  --input resolution.json --destination "$CACHE" \
  --wheelhouse "$WHEELS" --python "$PYTHON" --uv "$UV" \
  --output prepared.json
```

Core verifies the two tools, creates the virtual environment directly at
its final unique path and verifies the resulting interpreter. It asks uv
to install the pinned wheels offline with hashes and check dependencies.
An isolated Python process imports the approved probes with startup hooks
and bytecode writes disabled. The provider clears inherited environment
variables, sets a private working directory and disables CUDA visibility.
Only use trusted code. Imported modules can access host files and networks.

### Installation profiles

The resolver produces `nirs4all.python-wheels.v2`. Core asks uv to omit
installer metadata with `UV_NO_INSTALLER_METADATA=1`. With uv 0.10.4 this
prevents the source wheel's filesystem timestamp from entering
`uv_cache.json` and its hash in `RECORD`. Keep the same approved uv binary.
A host using a different build must qualify relocation independently.
The inventory still measures every file in the installed site.

The original `nirs4all.python-wheels.v1` profile retains uv's installer
metadata. Preserve the original wheel files in place. On Linux, uv 0.10.4
recorded the inode change time even after a hard link was created with
unchanged file contents and modification time. Copying, linking or
changing permissions can therefore prevent an exact v1 restore. Keep
the verified installation until a new resolution and inventory have
been explicitly qualified. Core refuses drift and never silently changes
an existing lock.

## Verify and restore

The response returns four values.

- `resolution_sha256` hashes the compact JSON input with recursively sorted
  keys. Use it to distinguish exact installation requests.
- `installation` names the local interpreter and site-packages directory.
  Keep these absolute paths private.
- `inventory` contains the path-free measured lock and `lock_sha256`.
  Use this second digest with the workspace requirement and compare it to
  your trusted record before dispatch. The measured bytes cover the Python
  executable and complete site-packages tree. The base standard library,
  libpython, launchers outside that tree and system dependencies require
  separate host controls.
- `reused` is true on a successful cache hit. Core checks both tool files
  and measures the installation again without importing any packages.

Use Python with bytecode writes disabled and keep the measured tree
unchanged. Never update an installation in place. If a file changes,
ordinary reuse fails. To rebuild after drift or restore under a new cache
root, supply the same approved inputs plus
`--restore-inventory-sha256 "$EXPECTED_LOCK_SHA256"`. Core compares the
new inventory with the saved digest before publishing the replacement.
A matching active installation is reused even with the restore flag.
If a rebuild is needed, a missing wheel or different inventory leaves
the previous generation unchanged. Use a fresh output filename on each invocation.

A SQLite writer transaction serializes preparation per resolution.
Different resolutions can prepare concurrently. A successful switch
preserves the previous directory for existing users. A writer marks its
private staging directory until publication. After a process interruption,
the next build for that resolution reclaims incomplete directories with
the matching marker while holding the writer transaction. A cache hit
does no cleanup. Unmarked directories, including stages left by older
providers or interrupted after marker removal, require manual review.
Coordinate removal of published generations with all consumers. Never
edit provider markers or share this private cache across trust domains.

## Keep the resolution with a training run

The local inventory identifies installed bytes. To preserve the inputs
required to recreate them, attach the approved resolution to the inventory
before calling `import_training`. Here `prepared` contains the response
above and `spec` contains the decoded input JSON.

```python
inventory = {
    **prepared["inventory"],
    "resolution": {"spec": spec, "sha256": prepared["resolution_sha256"]},
}
```

Include that object in the `inventories` list. Keep using
`inventory["lock_sha256"]` for the node requirement. A single run may
combine managed and attached installations. Core checks the resolution
digest, its path-free schema and the runtime family without invoking
any tools. The association between the resolution and measured bytes
is the importing host's statement. Keep wheels, tool binaries and the
trusted digest separately. Backup retains the input records only.

On a new host, inspect the run's `inventories` in the workspace list.
Review the retained spec against trusted records before preparing it.
Use the inventory digest as the restore constraint and then call
`verify_installations` with the newly returned local installation and
all other installations required by this run.
