# Python SDK contributor instructions

## Repository map

The Python SDK is at the root. Follow [Core instructions](core/AGENTS.md) for the engine and bindings and [R instructions](r/AGENTS.md) for the R package. See [release channels](RELEASING.md) for versioning, tests and packaging.

## Supported role and ownership

- The SDK supplies the public Python functions, the hosts that run the operators of Python libraries (scikit-learn, PyTorch, TensorFlow, JAX, AutoGluon), the operators that only Python has, and SHAP figures. Core runs the recipes.
- Existing duplicated portable algorithms migrate to their owners, not another Python shim.
- [Core](core/AGENTS.md) aggregates [Methods](../nirs4all-methods/AGENTS.md), [DAG](../dag-ml/AGENTS.md), [DMD](../dag-ml-data/AGENTS.md), [Formats](../nirs4all-formats/AGENTS.md), IO and Datasets.
- Methods owns numerics/splitter algorithms; DAG execution/variant/fold/selection/scoring context, with its named generic identity-aligned conformal exception.
- Sibling links are optional navigation.
- There is one engine, Core. A recipe, a dataset or an option that it does not run raises `UnsupportedRecipe` with what to change. Nothing else may run it: no second engine, no fallback, no compatibility shim.
- Read the [public functions](docs/source/api/module_api.md), the [architecture](docs/source/developer/architecture.md) and the [migration page](docs/source/migration/python_1_11.md) before a change of the execution or of the files.
- Discover current package/license/version from owner manifests and LICENSE/notices; never freeze old instruction release labels.
- Core owns `.n4a` container/inventory; payload owners keep semantics.
- A `.n4a` file with Python operators holds their pickled objects: open only a file of a trusted producer.
- Route by declared schema/owner/profile/operation, not suffix; a readable artifact is not executable support.
- [Development](docs/development.md) and [agent workflow](docs/AGENT_WORKFLOW.md) retain local commands/mechanics. [Pipeline keywords](docs/source/reference/pipeline_keywords.md) links its generator reference; neither is a complete inventory of all registered tokens.

- The public functions are the names of `nirs4all.__all__`: `run`, `predict`, `explain`, `retrain`, `session`, `calibrate`, `robustness` and the others. `tests/regression/test_public_names.py` holds this list. Change both together, and add a line to the migration page.

- Preserve the distribution-specific licensing boundaries in LICENSE/notices: AGPL-3.0-or-later, the documented GPL-3.0/CeCILL-2.1 variants and commercial terms are not interchangeable redistribution grants.

- An operator with the interface of scikit-learn needs no code here. A library with another interface needs a host in `nirs4all/hosts/`, with the methods of `HostMember` (`owns`, `reference` and `__call__`): see the [architecture](docs/source/developer/architecture.md). An algorithm that every language must have belongs to Methods.

- [Module API](docs/source/api/module_api.md) documents the functions and their results.

## Local gates and engineering

```bash
python -m pip install -e ".[dev]"
python -m pip install -r requirements-test.txt
ruff check .
mypy nirs4all
pytest tests/unit/
pytest tests/integration/
pytest tests/ --cov=nirs4all --cov-report=xml
sphinx-build -b html docs/source docs/_build/html --keep-going
python -m build --sdist --wheel --outdir dist
```

- Use the package venv, Python 3.11+, Google docstrings, explicit public types, PEP8/existing patterns, configured Ruff/import ordering/220 columns, snake_case modules/functions/keys and PascalCase classes.
- Retain the documented additional `mypy .` scope and pre-publish/examples commands in workflow.
- Tests mirror unit/integration areas, `test_*.py`/Test*/test_*; use slow/sklearn/tensorflow/torch/keras/jax/gpu/stress markers and small reusable fixtures.
- API changes require `cd examples && ./run.sh`; user-facing changes update docs/examples.
- `import nirs4all` loads no library of networks. Keep these imports inside the functions that need them.
- No impossible-case defenses, one-use abstractions, hard-coded test workarounds or unrelated speculative cleanup; validate at external/user/API boundaries.
- Read files before proposing edits and again before/after edits; preserve local read/output bounds and complete rename coverage in workflow.
- CodeGraph-first supersedes grep-only navigation, not direct/type/string/dynamic-import/re-export/test coverage.
- Versioning: versions are `X.Y.Z`. `Z` (patch) = fixes and purely additive, backward-compatible features (existing outputs, wire formats, schemas and ABI symbols unchanged); `Y` (minor) = any compatibility break (changed/removed API signature, ABI break or ABI version change, wire/byte/schema/fixture change, renamed ids, changed numerical results of existing operations); `X` = product version. The package that bumps classifies its change. Cross-repository dependencies accept one tested series, `>=X.Y[.Z],<X.(Y+1)` (patch floor only when a fix or feature from that patch is required); for 1.x packages never npm `^1.x` or Cargo `"1.x"` (they accept the next minor): use `~1.4.1`, `">=1.4.1, <1.5"`, `>=1.4.1,<1.5`. Exact pins only in lockfiles, wheel locks and product install lists; intra-repo lockstep may stay exact. See the [ecosystem version constraints](https://github.com/GBeurier/nirs4all-ecosystem/blob/main/docs/contracts/release/VERSION_CONSTRAINTS.md).
- Keep scoped imperative Conventional Commits and PR issue/context/checks; screenshots only for visualization/docs UI changes. Dependency/license changes update requirements/pyproject/notices. Never force-add private notes/native binaries.
- Local phase/cleanup/review/delegation rules apply within current user authorization; no extra commit, approval, agent, source/frontend or publication authority is created by the workflow.

## Working rules

- Read applicable local and deeper instructions before editing. Preserve dirty/concurrent work; make authorized owner fixes and propagate affected contracts/bindings/consumers. Do not reset another author's work.
- Use CodeGraph FIRST for implementation navigation only if this checkout's root already has `.codegraph/`; use its exact projectPath or run the CLI here. Never auto-index or silently substitute an ancestor index.
- Unindexed code and documentation use ordinary source navigation. Explicit source, tests and build tools are final authority. Owner links are navigation; this policy works without a parent workspace.
- All application/project content is English: UI text/subtitles/tooltips/errors, docs/comments/docstrings, test/fixture prose, reports/issues/PRs, commits and generated material. Preserve identifiers, quotations and historical/provenance meaning; converse with the maintainer in French.
- Do not commit credentials, private data, generated workspaces, caches or build outputs. Follow local licensing/fixture restrictions and report actual commands/exits/skips; a command reference grants no execution/publication permission.
