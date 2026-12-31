# Publishing Core packages

Use the [release matrix](https://github.com/GBeurier/nirs4all/blob/main/RELEASING.md)
to select the package and tag. Run these checks in `core/` with Python 3.11 or later.

```sh
scripts/bump_version.sh --check --history
python scripts/check_upstream_locks.py --published
python -m unittest discover -s tests -p test_versions.py
PYTHONPATH=bindings/python/src python -m unittest bindings/python/tests/test_release_topology.py
```

Each workflow builds the selected distribution from `GBeurier/nirs4all`.
A manual run builds and checks the package. Registry uploads and GitHub release assets
require the exact matching final tag. Re-run a failed job against its original commit.
Never move a tag or overwrite a published version.

| Target | Build or validate locally | Publishing identity |
| --- | --- | --- |
| Python native wheel and sdist | `python -m build bindings/python --outdir dist/python`, then `python -m twine check dist/python/*` | PyPI project `nirs4all-core`, GitHub owner `GBeurier`, repository `nirs4all`, workflow `release-python.yml`, environment `pypi` |
| JavaScript and WASM | `npm ci --prefix bindings/wasm`, `npm test --prefix bindings/wasm`, `npm pack ./bindings/wasm --dry-run` | npm `nirs4all`, `NPM_TOKEN` and GitHub OIDC provenance |
| Rust and CLI | `cargo test --locked --workspace`, `cargo publish --locked -p nirs4all --dry-run` | crates.io `nirs4all`, `CARGO_REGISTRY_TOKEN` |
| MATLAB and Octave | `scripts/build-matlab-package.sh dist/matlab` | GitHub Release ZIP from `bindings/matlab` |
| Core source and SBOM | `git archive --format=tar HEAD > /tmp/nirs4all-core.tar` from `core/` | GitHub Release on the Rust tag, with checksums and build provenance |

The Python SDK uses its own PyPI project and workflow. The [R package](https://github.com/GBeurier/nirs4all/tree/main/r)
uses its own version, source archive and R-universe pin. Datasets remains an optional external dependency.
