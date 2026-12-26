# Python SDK agent workflow

## Commands

```bash
# Tests
pytest tests/                     # All tests
pytest tests/unit/                # Unit only
pytest tests/integration/         # Integration only
pytest -m sklearn                 # sklearn-only
pytest --cov=nirs4all             # With coverage

# Examples (from examples/ directory)
./run.sh                          # All examples
./run.sh -c user                  # User examples only
./run_ci_examples.sh -c all -j 4  # CI runner with 4 parallel workers

# Code quality
ruff check .                      # Lint
mypy .                            # Type check

# Installed CLI (entry point: nirs4all.cli.main:main)
nirs4all --version
nirs4all --test-install           # Verify dependencies
nirs4all --test-integration       # Run integration smoke tests
nirs4all help                     # Commands of nirs4all-core: recipe-check, dataset-check, workspace-*, ...

# Pre-publish validation (mirrors CI locally, runs all steps with -j nproc parallelism)
./scripts/pre-publish.sh                    # Full: ruff, mypy, tests, docs, examples, build
./scripts/pre-publish.sh -j 4               # Limit to 4 parallel workers
./scripts/pre-publish.sh --only tests       # Single step
./scripts/pre-publish.sh --skip-docs        # Skip a step
./scripts/pre-publish.sh --docker           # Run in clean ubuntu:24.04 container
```

## The recipe language

The rules are in the [pipeline keywords](source/reference/pipeline_keywords.md), the
[generator keywords](source/reference/generator_keywords.md) and the [pipeline syntax](source/reference/pipeline_syntax.md).
`nirs4all.get_keyword_registry()` gives the words that Core reads, with their place and a sentence for each. DAG-ML owns
them: this package adds none.

## Code Conventions

- Google-style docstrings
- Line length: 220 (`pyproject.toml`)
- Ruff for linting, mypy for types
- Type hints required for public APIs
- Use `.venv` for running scripts/tests
- `import nirs4all` loads no library of networks
- YAML: tuples may convert to lists during serialization
- No dead code, no deprecated code, no backward compatibility shims

## Constraints

- Read and understand files before proposing edits. Never speculate about unread code.
- No over-engineering: minimum complexity for the current task. No hypothetical features.
- No unnecessary error handling for impossible scenarios. Validate only at system boundaries.
- No helpers/utilities/abstractions for one-time operations. Reuse existing abstractions (DRY).
- Write general-purpose solutions, not hard-coded workarounds for specific test inputs.
- After API changes, run: `cd examples && ./run.sh`
- Versioning: `Z` (patch) = fixes and purely additive, backward-compatible features; `Y` (minor) = any compatibility break (API signature, ABI version, wire/schema/fixture, renamed ids, changed numerical results). Cross-repository ranges accept one tested series, `>=X.Y[.Z],<X.(Y+1)`; never `>=1.x,<2`. See the [ecosystem version constraints](https://github.com/GBeurier/nirs4all-ecosystem/blob/main/docs/contracts/release/VERSION_CONSTRAINTS.md).

## Scoped local agent mechanics

These local mechanics are subordinate to current user authorization and owner-first fixes. They grant no extra approval gate, commit, delegation or frontend scope.

### Pre-work

1. THE "STEP 0" RULE: Dead code accelerates context compaction. For an authorized structural refactor on a file >300 LOC, identify dead props/exports/imports/debug logs and perform the necessary cleanup within scope. Keep unrelated cleanup out; a separate cleanup commit applies only when commits are authorized, never as an integration prerequisite here.

2. PHASED EXECUTION: Never attempt multi-file refactors in a single response. Break work into explicit phases. Complete and verify each phase; seek direction only for scope outside existing authorization. Each phase must touch no more than 5 files.

### Code quality

3. THE SENIOR DEV OVERRIDE: Trace demonstrated architectural defects/duplicate state/inconsistent patterns to their owner and fix them within authorized scope; do not introduce unrelated speculative structural changes. Ask yourself: "What would a senior, experienced, perfectionist dev reject in code review?" Report remaining out-of-scope issues explicitly.

4. FORCED VERIFICATION: Your internal tools mark file writes as successful even if the code does not compile. You are FORBIDDEN from reporting a task as complete until you have:
- Run `npx tsc --noEmit` (or the project's equivalent type-check)
- Run `npx eslint . --quiet` (if configured)
- Fixed ALL resulting errors
- In particular ensure ruff and mypy checks pass !


If no type-checker is configured, state that explicitly instead of claiming success.

### Context management

5. SUB-AGENT SWARMING: For tasks touching >5 independent files, split coherent reviewable packets; use parallel subagents only when the user explicitly authorizes delegation. Never infer agent permission from file count.

6. CONTEXT DECAY AWARENESS: After 10+ messages in a conversation, you MUST re-read any file before editing it. Do not trust your memory of file contents. Auto-compaction may have silently destroyed that context and you will edit against stale state.

7. FILE READ BUDGET: Each file read is capped at 2,000 lines. For files over 500 LOC, you MUST use offset and limit parameters to read in sequential chunks. Never assume you have seen a complete file from a single read.

8. TOOL RESULT BLINDNESS: Tool results over 50,000 characters are silently truncated to a 2,000-byte preview. If any search or command returns suspiciously few results, re-run it with narrower scope (single directory, stricter glob). State when you suspect truncation occurred.

### Edit safety

9.  EDIT INTEGRITY: Before EVERY file edit, re-read the file. After editing, read it again to confirm the change applied correctly. The Edit tool fails silently when old_string doesn't match due to stale context. Never batch more than 3 edits to the same file without a verification read.

10. COMPLETE RENAME COVERAGE: Use CodeGraph first only with this checkout's existing index, then verify source references directly. When renaming or
    changing any function/type/variable, you MUST search separately for:
    - Direct calls and references
    - Type-level references (interfaces, generics)
    - String literals containing the name
    - Dynamic imports and require() calls
    - Re-exports and barrel file entries
    - Test files and mocks
    Do not assume a single grep caught everything.

## Applicability and tools

- Version 1.11 has one engine and no compatibility layer for 1.10, except the reader of its `.n4a` files. Each public name that changes has its line in the [migration page](source/migration/python_1_11.md).
- Shared managed RTK catalogues are not reinjected here. Respect current scoped tool policy, raw exit evidence and secrecy; no tool description grants installs, network, Git or publishing.

## Where a run is stored

- Core writes the workspace: the runs with their recipes, scores, predictions and models, the named recipes and the records. [Storage](source/reference/storage.md) shows how to read it. This package holds no second store.
- `nirs4all/workspace/` is a thin set of functions over it. A missing feature of a workspace goes to Core.
- `result.export` writes a `.n4a` file. An operator of Python in this file is a pickled object: open only the files of people that you trust.
