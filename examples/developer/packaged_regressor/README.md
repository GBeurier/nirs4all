# Install a single-source Python controller

This developer example uses the provisional internal worker in this SDK checkout. Build the matching SDK wheel first. Use an existing SDK estimator adapter when it already covers the model.

The host reads `n4a_example_nir/controller.json` from an approved installation and asks DAG-ML to derive its manifest. The local launcher explicitly selects `n4a_example_nir`. A saved model supplies neither an executable nor an import name. Install only packages you trust. Process isolation does not sandbox Python code.

`NirRidge` accepts a single complete numeric `nir` spectrum per sample, target `y` and one finite positive `alpha`. Each fit receives a new instance and only the rows assigned by DAG-ML. Predictions are keyed by sample ID. Methods owns fitting and N4ME serialization. Replay checks the controller, selected parameters, source schema and codec before restoring the regressor. No training labels are available during replay.

Build from the SDK root and install both wheels into a separate CPU environment with matching dependencies. The paths below refer to an approved POSIX virtual environment.

```sh
python -m build --wheel examples/developer/packaged_regressor
"$WORKER/bin/python" -m pip install "$SDK_WHEEL" examples/developer/packaged_regressor/dist/*.whl
"$WORKER/bin/python" -I -m n4a_example_nir unused --describe
```

For the installed three-controller test, use a second Python minor version and the same CLI and R prerequisites as `tests/integration/api/test_methods_mixed_process.py`.

```sh
export NIRS4ALL_REQUIRE_PACKAGED_PROCESS=1
export NIRS4ALL_PACKAGED_PYTHON="$WORKER/bin/python"
export NIRS4ALL_PACKAGED_SITE="$("$NIRS4ALL_PACKAGED_PYTHON" -I -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
python -m pytest -q tests/integration/api/test_packaged_process.py
```
