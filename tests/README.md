# Test suite organization

Run the full Python suite with `python -m pytest tests/`. The selectors in
[suites](suites/) let contributors run the same tests by responsibility
while retaining their original files, fixtures and pytest node IDs. The
full suite remains the regression check during owner migrations.

## Choose a suite

With pytest 8.2 or newer, run a selector from the repository root.
For example, `python -m pytest @tests/suites/shared.txt` runs the Python
references for shared behaviour. Use `--collect-only` to inspect a selection.

| Selector | What it exercises |
| --- | --- |
| [shared.txt](suites/shared.txt) | Cross-language behaviour to reproduce through Core and each SDK, including split membership, fitted predictions, scoring and replay |
| [host.txt](suites/host.txt) | Python APIs, controllers, third-party integrations, documentation, packaging and language-specific behaviour |
| [owner.txt](suites/owner.txt) | References for numerical kernels, loading, data contracts and execution semantics owned upstream |
| [legacy.txt](suites/legacy.txt) | Historical engine, storage and transition checks retained during the migration |
| [duplicate.txt](suites/duplicate.txt) | Possible overlaps retained for comparison until the surviving test covers the same behaviour |
| [historical-reference.txt](suites/historical-reference.txt) | Exact IDs for the 1.10.0 runner smoke and baseline checks and the storage checks that still apply |

These categories describe the main purpose of each test. A shared reference
may still depend on Python or the historical runner. Run the corresponding
[Core examples](https://github.com/GBeurier/nirs4all-core/tree/main/tests/parity/workflows)
to check which clients actually reproduce it. In the Core checkout,
`python tests/parity/workflows/qualify.py --list-examples sdk` lists the
public Python SDK checks separately from the Core Python binding.

## Preserve the Python reference

The [1.10.0 tests](https://github.com/GBeurier/nirs4all/tree/1.10.0/tests)
preserve the pre-consolidation suite. Keep those tests available when
moving an implementation to an owner. Run the affected historical tests
against the candidate SDK and compare the public behaviour before retiring
a duplicate. Keep the existing tolerances, verify sample and target IDs,
and compare fit scope before scores. Document any scientifically necessary
difference with an independent reference. A successful refusal test only
establishes the refusal.

Run the [pipeline comparisons](integration/parity/README.md) in the current
checkout. They exercise construction and native execution against detached
observations, including documented scientific differences.

```sh
python -m pytest tests/integration/parity/test_parity_compiles.py \
    tests/integration/parity/test_conformance_dual_engine.py
```

To run tests on Core in the place of the Python engine, set `NIRS4ALL_CORE_SWITCH=1`:
`nirs4all.run` then sends the recipe to `nirs4all_core`, which calls Python for the operators
of its libraries. The end of the session gives the number of tests that pass through Core,
and the refusals in order. See `core_switch.py`.

```sh
NIRS4ALL_CORE_SWITCH=1 python -m pytest tests/integration/pipeline/test_merge_strategies.py
```

To verify historical behaviour, pass the **absolute path** of the
`historical-reference.txt` manifest to `python -m pytest @/absolute/path/to/historical-reference.txt`
from a clean 1.10.0 checkout with the matching installed SDK. These tests
call the former engine, or check the store. Their results must stay
separate from candidate outcomes. The manifest assigns ownership only.
It removes no tests from full collection or execution.

## Add a test

Place unit tests in `tests/unit/`, integration tests in `tests/integration/`
and end-to-end workflows in `tests/e2e/`. Use `tests/fixtures/` for reusable
data and [TestDataManager](fixtures/data_generators.py) for generated data.
Name modules `test_*.py`, classes `Test*` and functions `test_*`.

Add the file to one selector. If a file spans responsibilities, use
`path::Class`, `path::function` or a parametrized node ID on its own line.
A file selector already includes every test in that file. The historical
manifest accepts exact node IDs only, so new tests cannot be assigned
there implicitly by a file or class selector. Check the
selections against full collection in the same environment. Optional
dependencies can change which tests pytest discovers. The fast CI job runs
this collection-only check after installing the declared CPU cohort.

```bash
python scripts/ci/check_pytest_suites.py
```

## Continuous Integration

Hosted runs are CPU-only (`CUDA_VISIBLE_DEVICES=""`, `-m "not gpu"`) on Python
3.11 with the cohort of `requirements-test.txt`, the official CPU `torch` wheel
and no `triton` (importing it next to TensorFlow/JAX aborts the interpreter).

| Where | When | What |
| --- | --- | --- |
| `CI.yaml`, job `tests` | every push and pull request | `tests/` except `tests/integration/parity`, `tests/integration/api`, `tests/integration/pipeline` and `tests/e2e` |
| `tests-full.yml` | nightly, on demand, and on pull requests that change it or `requirements-test.txt` | the whole of `tests/` in three shards (`integration-parity`, `integration-api`, `remainder`) |

`tests-full.yml` also builds the `dag-ml-cli` of the installed DAG-ML release
(`N4A_DAGML_CLI`) and installs the built SDK wheel in a second interpreter
(`NIRS4ALL_U07_INSTALLED_PYTHON`), so the subprocess parity tests and the
installed-replay tests execute instead of being skipped or failing. Without a
`dag-ml-cli` binary about 400 parity tests are skipped.

Still skipped everywhere unless explicitly enabled: the release-qualification
gates (`NIRS4ALL_REQUIRE_*=1`, `NIRS4ALL_*_INSTALLED_PYTHON`, Octave), tests of
optional packages that are not in the cohort (`xgboost`, `docutils`) and the
CUDA test.

`tests/unit/workflows/test_publish_workflow.py` checks that the shards cover
every test file and that no test is deselected by keyword or node id.

To reproduce the full run locally:

```bash
python -m pip install numpy -r requirements-test.txt && python -m pip install -e . --no-deps
python -m pip uninstall -y triton
export CUDA_VISIBLE_DEVICES="" N4A_DAGML_CLI=/path/to/dag-ml/target/debug/dag-ml-cli
python -m pytest -n auto --dist worksteal -m "not gpu" tests/ \
  --ignore=tests/integration/pipeline/test_merge_mixed.py --ignore=tests/integration/pipeline/test_merge_per_branch.py
python -m pytest -n 0 tests/integration/pipeline/test_merge_mixed.py tests/integration/pipeline/test_merge_per_branch.py
```

## Migration Notes

The test suite was reorganized in October 2025 to improve maintainability and clarity:

### Directory Structure Changes
- Moved `tests/dataset/` → `tests/unit/data/`
- Moved `tests/pipeline/` → `tests/unit/pipeline/`
- Moved `tests/serialization/` → `tests/unit/pipeline/`
- Moved `tests/pipeline_runner/` → `tests/unit/pipeline/`
- Moved `tests/utils/` → `tests/unit/utils/`
- Created `tests/unit/controllers/` for controller tests
- Created `tests/unit/transforms/` for transform tests
- Created `tests/unit/models/` for model tests
- Created `tests/fixtures/` for test data

### File Naming Improvements
- Renamed `test_header_units_step*.py` → descriptive names (e.g., `test_feature_source_header_units.py`)
- Renamed `test_phase*_*.py` → removed phase numbers (e.g., `test_catalog_export.py`)
- Renamed controller tests for consistency (e.g., `test_sample_augmentation_controller.py` → `test_sample_augmentation.py`)
- Renamed `test_resampler.py` → `test_resampler_integration.py` in integration_tests

All import paths were updated to reflect the new structure.
