# Parity Strategy

`nirs4all-core` needs parity gates because it is intended to become the portable
core behind multiple host-language APIs.

## Cross-language results for Core 0.9

These results cover installed Linux x86-64 candidates on WSL2. The cohort
includes the Python SDK 1.8, R product 0.10, DAG-ML 0.12, IO 0.6.1 and Methods
1.10. The clients used a native CPU runtime except where WASM is specified.
Run the [installed workflow tests](https://github.com/GBeurier/nirs4all-core/blob/main/tests/parity/workflows/README.md)
to check an installation. The workflow report includes the fixture hashes
and every required combination of host, operation, case and outcome.

| What the producer saves | Who can read it in this test | What the test checks |
|---|---|---|
| Four-source U07 predictor JSON from Core Python | Core Python, R, Octave and Node with Methods WASM | Each reader predicts from two valid artifacts and rejects nine malformed artifacts. The oracle checks 12 independent rows after training on 36. |
| U07 search results from the Python SDK and Core Python | Core replays both predictors | Each producer evaluates eight candidates over three grouped folds. The oracle checks out-of-fold RMSE, the selected candidate, one final refit and held-out predictions. |
| Native multimodal regression JSON from each of Core Python, R, Octave and Node | Each of the four clients, including the producer | Standardization and Ridge with two masked targets. The reference checks identities, folds, masks, scores and predictions against an independent fit. |
| Native multimodal classification JSON from the same four clients | Each of the four clients, including the producer | One-component PLS-LDA with a binary and a three-class target. The oracle checks votes, balanced-accuracy selection and scores on observed labels. |

Both multimodal profiles combine spectra, irregular kinetics and explicit
absence indicators. For **each** profile the four fits yield 16 producer
and reader pairs. Each pair predicts on the original and an unseen cohort
and explicitly retrains. Six queries and two additional predictions from
the R workspace record bring the total to 60 observations per profile.
Together with U07 this gives **166 observations**, including 36 expected
refusals. The Python SDK re-exports Core's `run_multimodal`. Its generic
`MultimodalClassifier` has separate admission rules.

### Other tested operations

| Artifact or interface | Tested direction and boundary |
|---|---|
| [Native workspace](native_workspace.md) | Python creates the project, R appends and backs it up, Octave restores it. Octave, Node and Go query both runs. |
| [Native project snapshot](workspace-session-bridge.md) | Python, R, Octave and Node/WASM replay a fitted Methods experiment and verify ordered sample identities. A second experiment checks both finite and unbounded conformal intervals. |
| Dense JSON and YAML | R, Octave, Node and Chromium consume four paired definitions. Python, R, Node and Octave refuse duplicate split keys. |
| [Native .n4a actions](n4a_native_actions.md) | Native Rust exchanges a standardized two-target Ridge model with WASM in Node and separately in Chromium 160. Both directions cover fresh prediction and explicit retraining. A separate Chromium probe observed zero estimator fits across four cold prediction sessions. |
| PLS | Python replays a DAG-ML 0.3.23 package preserved inside a current V1 container. Calibration uses a separate fresh model. R replays N4ME and role PLS Package V2/V3 with Python absent from PATH. |
| Go 1.22 | A CLI client runs a JSON and YAML PLS sweep, fits ragged regression, moves the export and predicts twice in new processes before explicit retraining. |
| Python SDK mixed processes | Trusted Python and R workers train a nested regression ensemble using out-of-fold features. The SDK backs it up and predicts in new processes. A separate fixed regression graph uses four installations as described below. |

### Four installations in one regression graph

The Python SDK 1.8 host trained a fusion model on Python 3.11.15 and a
packaged SGD regressor on Python 3.12.12. R 4.3.3 and 4.4.3 each ran
a separately named Ridge controller with the same NIR inputs and different
penalties. Each controller used its own [approved lock](native_workspace.md#bind-installations-before-training).
The three grouped folds covered 36 training observations. Another 12
observations stayed outside the fits.

After backup, the test removed the original project and runtime cache.
It restored all four installations, verified their inventories and
predicted on 12 new observations without a fit. Swapping the two R
approvals failed before worker launch. All 48 RMSE reports and 16 blocks
of aggregated predictions matched independent calculations within
`2e-7` absolute tolerance, tightened to `1e-10` for SGD. Explicit
retraining reproduced the predictor package byte for byte.
This graph has independent outputs and fixed parameters. The nested
ensemble uses one R installation for both the base and meta models.

Use the [capability matrix](CAPABILITIES.md) for supported operations and
the [release checks](RELEASE.md) for distribution requirements. These
results are specific to the listed directions. They do not establish native
Windows, macOS or licensed MATLAB parity, browser access to the native
project database, or transfer of arbitrary host estimators to WASM.

## Tiers

The [catalog runner](https://github.com/GBeurier/nirs4all-core/blob/main/tests/parity/catalog/README.md) compares public
workflows with same-host bindings in Rust, Python, R, Octave and Chromium.
On the Core 0.9 Linux candidate each host passed 282 method and role
comparisons for 275 method IDs. All four native hosts used the same
Methods 1.10.0 library from the Linux x86-64 wheel. The R binding and
Octave MEX files were built against that library. The browser comparison
used the npm build in Chromium 149. The 1,410 comparisons establish
agreement between interfaces within each host. The independent scientific
references and the exchanges between hosts are separate checks.

Core 0.8 lowers manifest roles and gathers named operands on each effective
training population. DAG-ML owns the split, OOF joins and refit. Two AOM
campaigns use native regressors. The two stack recipes use held-out base
predictions. Keep the direct primitive comparisons and nested isolation checks
when changing these paths. A fitted Package V2 replay test covers a different
operation from archive validation.

1. **Upstream native vs upstream binding**: each upstream project proves its own
   binding parity first, especially `nirs4all-methods`.
2. **nirs4all-core native vs core-owned bindings**: portable aggregate pipelines
   produce identical results across Rust, Python, MATLAB/Octave, and WASM within
   declared tolerance. The external `nirs4all-r` product uses the same oracle.
3. **nirs4all-core vs full Python nirs4all**: equivalent pipelines match the
   current Python library before this binding can replace any core path.

## Static surface parity (no runtime required)

### Portable execution and split order

The Core owner accepts one optional Kennard-Stone splitter before the final
model. It computes distances on the input representation at that point.
For example, `KS → SNV → SG → PLS` uses raw spectra, `SNV → KS → SG → PLS`
uses normalized spectra and `SNV → SG → KS → PLS` uses smoothed normalized
spectra. `splitter.distance_prefix_length` records a nonempty prefix in the
no-fit plan. Moving KS can change calibration IDs, scores and the winner.
Core 0.9 and earlier always used raw distances on this route.

Only calibration X is available to the temporary preprocessing chain.
For a learned transformation such as standard scaling, **all calibration
spectra** influence the design of the partition. No target is used.
The owner discards that matrix and state. Each model starts again from raw
rows and fits its full preprocessing chain on fold training rows only.
Pass only the calibration pool to the dense API. The IO record route refuses
non-training partitions. A selector, branch or training augmentation cannot
precede KS. Ambiguous steps, duplicate splitters and steps after a model
are refused before runtime loading.
Integer parameters accept finite integral numbers or numeric strings in the
signed 32-bit range; booleans and lossy conversions are refused. Component
counts are positive. Inclusive `_range_` sweeps have a positive stride,
ascending bounds and at most 10,000 variants. Their terminal addition never
overflows, including a single `2147483647` candidate. Methods still validates
whether a component count is valid for the actual matrix.

`tests/parity/fixtures/execution_contract_cases.json` is the shared positive
and negative input corpus. The copy shipped in Rust is checked for byte
equality by the Python gate; `nirs4all-r` pins its copy by checksum and tests
every positive/negative case. This complements the numerical oracle fixtures.

The runner's scores describe **training** when there is no splitter and
**selection_validation** when Kennard-Stone reserves rows. The selected
component minimizes the same reported RMSE, so this result provides **no
independent test estimate after selection**. MATLAB/Octave returns
`evaluation = {scope, independent_test: false}`. The former JS comparison and
other-language reference records remain historical. Existing `testIndices` identifies
the scored rows for compatibility; its name does not establish independence.
The original splitter-first fixtures retain their numerical results.
Full Python `nirs4all.run` / DAG-ML validation and independent test
paths are separate APIs and are not replaced by this convenience runner.

### Registered operator surface

Before any numeric gate runs, the public *surface* must be identical across
bindings. `bindings/python/tests/test_cross_language_surface.py` proves, in pure
Python by reading the binding sources, that the upstream registry (keys + role
strings) is identical across the **four core-owned** bindings — Python, WASM,
MATLAB/Octave, and Rust — plus the machine-readable `compat/upstreams.toml`.
`bindings/python/tests/test_capability_matrix.py` additionally proves that the
two native execution profiles in `compat/capabilities.toml` match the generated
host data and the entrypoints and producers in the sources (see
[`EXECUTION_PROFILES.md`](EXECUTION_PROFILES.md)). That registry is a metadata
contract, not numerical parity.

Because these gates need no Node/Octave/`cargo` toolchain, surface drift in any
core-owned binding is caught in the required Python suite even on machines where the other
runtimes are unavailable. They run in `make test-python-v1-surfaces`.

## Runtime-mode parity (Rust role pipeline)

The Rust crate's two exclusive Methods runtime modes (`methods-dynamic`,
`methods-linked`) were compared for the generic n4m role pipeline over the
Python SDK's matched regression, predictive-registry and classification
operands (216 operands) with one pre-release Methods build (native 1.6.0
candidate, ABI 2.25.0, portable profile) and unreleased owner checkouts. It has
not been repeated with the published Methods 1.6.1, `n4m` 0.6.0 and DAG-ML
0.8.3. Recipe, outputs, fitted-envelope SHA-256, effective input
hashes and shapes, library SHA-256, revision and ABI are identical in both
modes. Outputs are byte-identical. The claim covers that pipeline, those
operands, Linux x86-64 and one library build; it is not a statement about
other profiles, platforms or the retained portable PLS runner. Commands, the
three further native builds and limits are in
[`METHODS_RUNTIME.md`](METHODS_RUNTIME.md#pre-release-qualification-record).

## Fixture policy

Fixtures must record:

- dataset identity and provenance;
- pipeline descriptor;
- upstream versions or commit SHAs;
- numeric tolerance and dtype;
- platform/runtime notes when relevant.

Golden outputs should be generated from the owning upstream implementation, not
from host-language rewrites.

Historical portable definition fixtures retain the full Python `nirs4all`
JSON/YAML syntax and the `pipeline` envelope used in
`nirs4all/examples/pipeline_samples`. The JS loader retains JSON/YAML text,
direct arrays and `pipeline` / `steps` envelopes for manifest-resolved
`n4m:<method id>` roles; it refuses the old Python class aliases. Parsing is
separate from execution qualification: only equivalent declared protocols may
be compared, with their training, selection and refit populations identified.

External operators follow the same rule. A language binding can expose operator
metadata before execution support exists, but an operator is not claimed as
executable until a fixture proves that the host-language adapter delegates to
the same upstream behavior.

## Initial parity targets

- PLS pipelines backed by `nirs4all-methods`.
- Format load/record conversion backed by `nirs4all-formats`.
- Dataset materialization backed by `nirs4all-io`.
- Catalog resolution backed by `nirs4all-datasets`.
- DAG execution descriptors backed by `dag-ml` and `dag-ml-data`.
- External operator adapters once the relevant executor can plan or call them.

## Current execution gates

The browser evaluator runs the four paired dense recipes through the same
Rust evaluation path as native Core. With the Methods JS distribution
available, run `cd bindings/wasm && npm run build:native` followed by
`NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1 node --test tests/browser-portable-pipeline.test.js`.
This gate uses Node to exercise the browser modules. It checks ordered
identities and split indices, all candidate predictions, RMSE and the
selected candidate against the Python oracle. It exercises no saved model.

The Rust, Python, Octave and Node/WASM gates compare the four original
portable recipes with the frozen SDK oracle. The additional
`portable_split_order.json` reference covers three placements after
preprocessing, including a split between SNV and Savitzky-Golay. The tests
check both ordered index arrays, targets, every candidate and selection.
An omitted Savitzky-Golay value takes the default of Methods for an owner ID such as
`n4m.SavitzkyGolay` (window 5, order 2, `mirror`), and the default of the Python SDK for its class path
`nirs4all.operators.transforms.SavitzkyGolay` (11, 3, `interp`).
Core retains explicit `mirror`, `constant`, `nearest`, `wrap`, `interp` and `cval`.

`tests/parity/expected/portable_python_oracle.json` retains its original
`scripts/parity/generate_python_oracle.py` provenance (full Python nirs4all
operators plus sklearn PLS), split indices and declared tolerances. The old JS
runner comparison, including selected coefficient replay, is archived verbatim
as `.txt` under `tests/parity/reference/core-js-runner/`. It is not an active
production qualification or a protocol-equivalent replacement for DAG refit.

Active JS `bindings/wasm/tests/parity.test.js` preserves MBPLS and corrected
GroupSparsePLS held-out references through Methods `fitModel` / `predictModel`
with their original vectors and `<1e-10` tolerance.
`bindings/wasm/tests/native-augmentation.test.js` preserves the 22 native/R
augmentation cases at seed 42, exact inputs and `1e-10 * max(1, abs(expected))`
tolerance. Current Python/R v8 envelope replay and named-refit checks remain
unchanged (`1e-12` historical replay; `1e-9` versioned fresh fit).

Historical Python/R/Rust comparison commands below are retained as reference
navigation; they do not restore the removed JS execution API.

The historical oracle generation command is recorded for provenance; retirement
does not regenerate it:

```bash
PYTHONPATH=/path/to/nirs4all \
  /path/to/nirs4all/.venv/bin/python \
  scripts/parity/generate_python_oracle.py
```

Run the retained WASM numerical and role parity gates against a matched
`nirs4all-methods` JS/WASM artifact. The Core tests need a complete Methods JS
dist containing `index.js`, `n4m.js`, and `n4m.wasm`. The artifact-dependent
checks skip by default when absent; strict mode requires the artifact. Use the preflight to
turn an incomplete local Methods checkout into an explicit failure without
requiring Node or Emscripten to be available in the Core repo:

```bash
make check-wasm-methods-artifact \
  NIRS4ALL_METHODS_ROOT=../RC-v1-methods
```

Build/stage the Methods package from a checkout with Node/npm and Emscripten
(`emcc`/`emcmake`) available:

```bash
cd /path/to/nirs4all-methods
cmake --preset emscripten
cmake --build --preset emscripten --target n4m_wasm --parallel
cd bindings/js
npm ci
npm run build
npm run stage:wasm
```

Set `NIRS4ALL_METHODS_JS_DIST` when the methods checkout is not the default
sibling. Set `NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1` to make a missing methods
artifact fail instead of skip:

```bash
NIRS4ALL_METHODS_JS_DIST=/path/to/nirs4all-methods/bindings/js/dist \
NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1 \
npm test --prefix bindings/wasm
```

The equivalent strict make target is:

```bash
make test-wasm-parity-strict \
  NIRS4ALL_METHODS_ROOT=/path/to/nirs4all-methods
```

Historical Python reference command, with `nirs4all-methods` importable and a
local libn4m build:

```bash
PYTHONPATH=bindings/python/src:/path/to/nirs4all-methods/bindings/python/src \
N4M_LIB_PATH=/path/to/libn4m.so \
NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1 \
python -m unittest bindings/python/tests/test_execution_parity.py -v
```

Historical Rust reference command, with a local libn4m build:

```bash
NIRS4ALL_METHODS_LIB=/path/to/libn4m.so \
LD_LIBRARY_PATH=/path/to/libn4m-directory \
NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1 \
cargo test -p nirs4all rust_binding_execution_matches_full_python_nirs4all_oracle -- --nocapture
```

Historical R reference command in the separate `nirs4all-r` repository,
using the shared JSON/YAML fixtures and Python oracle retained here:

```bash
Rscript ../nirs4all-r/tests/portable-json-yaml.R
```

Run the strict MATLAB/Octave parity gate with `NIRS4ALL_CORE_CLI` and
`N4M_LIBRARY_PATH` set:

```bash
NIRS4ALL_CORE_PARITY_ORACLE=$PWD/tests/parity/expected/portable_python_oracle.json \
NIRS4ALL_CORE_PARITY_FIXTURES=$PWD/tests/parity/fixtures \
NIRS4ALL_CORE_REQUIRE_METHODS_PARITY=1 \
octave --quiet --eval "addpath('bindings/matlab/tests'); parity"
```
