# Coding agent instructions for nirs4all

## Locate the change

Start with [Contributing](CONTRIBUTING.md), the [public API](docs/source/reference/public_interfaces.md)
and [native migration](docs/source/migration/native_v1.md). Preserve existing
edits and work on a topic branch from the requested base. Trace `nirs4all.run`
and `nirs4all.session` through [catalog.py](nirs4all/api/catalog.py) for IO
package requests. Python owns conversion and Python controllers. Core admits
native recipes, DAG-ML schedules folds and Methods owns the numerical fit.

With an IO dataset package containing a source named `spectra`, run
`nirs4all.run({"steps": [{"method_id": "preprocessing.scatter.snv", "role": "transformer"}], "candidates": [{}]}, package, engine="native")`.
Expect transformed blocks with sample IDs. A prediction without a model
must fail. Requests for `legacy`, `dual` or fallback must also fail.

## Implement and verify

Keep fits local to the training IDs of each fold. Compare ordered features,
masks and predictions against the direct binding. Check held-out perturbations,
mixed callback counts, cold replay and refusal of mismatched state. Preserve
fixture origins and licenses. Follow [development](docs/development.md)
and the [test guide](tests/README.md). With Python 3.11 or later and the
compatible owner packages installed in a virtual environment, run

```sh
python -m pip install -e ".[dev]"
python -m pip install -r requirements-test.txt
ruff check .
mypy nirs4all
python -m pytest tests/regression/test_public_api_contract.py
python -m pytest tests/unit tests/integration
(cd examples && ./run.sh)
```

For catalog changes run the [Core comparison](https://github.com/GBeurier/nirs4all-core/blob/main/tests/parity/catalog/README.md)
with [the Python runner](tests/parity/catalog_runner.py) and the matching
native library. For changes to trained selectors, also run the R peer scripts.

## Prepare and open the PR

Review the complete diff, run `git diff --check` and prepare a focused
English commit. Record the issue, behavior, migration impact, checks,
versions, fixtures and skips in the [PR template](.github/PULL_REQUEST_TEMPLATE.md).
For an authorized PR, specify the remote, base and head. Keep credentials,
build products and generated workspaces out of Git. Documentation alone
does not authorize a tag or release.
