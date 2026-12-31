# Installed Linux release check

Before release, stage the candidate packages in a clean Python environment,
R library, Octave package folder and npm client. Use the matching SDK test
launchers. The [workflow](../../../../.github/workflows/core-installed-parity.yml)
shows the installation and version checks for a repeat run on published packages. Set `core` to the Rust version. The optional
`core_python`, `npm` and `matlab` inputs default to that version when omitted.

Set these paths to absolute names.

- `PYTHON` names the interpreter with nirs4all, scikit-learn and PyYAML.
  Install the ONNX extra for the full check.
- `NIRS4ALL_SDK_SOURCE` and `NIRS4ALL_R_SOURCE` point to the matching SDK
  checkouts containing `tests/conformance/run_scenarios.*`. They default to
  the repository root and its `r/` directory.
- `NODE_CLIENT` contains `node_modules` with nirs4all and its dependencies.
  Use Node 22. `NODE`, `RSCRIPT` and `OCTAVE` can select the executables.
- `NIRS4ALL_MATLAB` contains `+nirs4all`. Set `NIRS4ALL_CORE_CLI`,
  `NIRS4ALL_DAGML_CLI`, `N4M_LIBRARY_PATH` and `N4M_EXPECTED_LIBRARY_SHA256`
  for the two programs and the Methods library.

From the Core root, build the test tool and run the [file exchange](../../../docs/PARITY.md).

```sh
cargo build --locked --release --manifest-path conformance/verifier/Cargo.toml
export N4T_VERIFY="$PWD/conformance/verifier/target/release/n4t-verify"
make -s test-workflow-parity > exchange.json
```

For installation checks, the exchange, ONNX and the CLI tests, set the version
variables and `R_LIBS_USER` as in the workflow and run
`bash tests/parity/workflows/installed.sh "$PWD/evidence"` in a clean environment.

## Exchange ONNX linear models

Run `"$PYTHON" tests/parity/workflows/onnx_linear.py` with onnxruntime-web in
the npm client. Python exports Ridge and scaled Ridge. Node must write identical
archive bytes. Node and an independent CPU session of ONNX Runtime must
predict within `3e-5` of scikit-learn. Node must refuse a changed feature
order or an incompatible input representation.
