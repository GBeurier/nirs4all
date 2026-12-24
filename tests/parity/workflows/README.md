# Shared CPU workflow tests

## Example catalogue by client

Run these commands from the Core root. Listing checks uses only the Python
standard library. Each row gives the client, example, operation, case and
expected result. The same index checks the observations during execution.

```sh
python tests/parity/workflows/qualify.py --list-examples
python tests/parity/workflows/qualify.py --list-examples sdk
python tests/parity/workflows/qualify.py --list-examples r
```

Use `sdk` for the public Python SDK, `python` for Core Python and `core` for
the direct U07 controller. R and Octave use `r` and `octave`. JavaScript
has two paths, `js` for the WASM cases and `node` for native CPU workflows.
`workspace` identifies direct workspace replay and `go` the Go reader.
An absent entry means this suite makes no claim for that client.

With the dependencies below, run a whole example or exercise each client
independently on the same JSON and YAML recipes and Python reference.

```sh
python tests/parity/workflows/qualify.py --example ragged
python tests/parity/workflows/qualify.py --example standalone_workspace
python tests/parity/workflows/qualify.py --example score_links
python tests/parity/workflows/qualify.py --example stacking
python tests/parity/workflows/qualify.py --example weighted_pls
python tests/parity/workflows/qualify.py --example conformal
python tests/parity/workflows/qualify.py --example portable_selection
for client in sdk python r octave js; do
    python tests/parity/workflows/qualify.py --example portable_selection --client "$client" || exit 1
done
```

Only `portable_selection` supports independent client runs so far. The
other examples run all their listed participants together. Only the full
check can write release evidence. Keep language-specific controllers,
serialization and API tests in the relevant SDK or binding suite.

## Installed Linux release check

The installed gate also runs [a Python host experiment](host_experiment.py).
R reads the results and takes a backup. Octave opens the moved backup and
exports the original members. Both readers run without Python on their
search path. The test compares the full result and verifies the exported
bytes. This separate check does not imply that either reader can execute
the Python model.

The same gate trains two Ridge runs under one Python group, closes it,
and retires the group in one publication. Python, R, Octave and Node
inspect a newly packed snapshot without the original workspace. They
check the two retirement receipts, the five historical records and the
empty active inventory. Node must refuse prediction for both retired IDs.

The installed gate also runs [a native snapshot exchange](native_snapshot.py).
Python fits the shared dense PLS fixture once, saves a native experiment and
packs and unpacks the whole project as `.n4w`. The installed Python, R and
Octave handles query the same restored project. Node reads the exact
archive members through `openWorkspace` and replays with Methods WASM.
All four readers check the same five prediction rows and replay 12 fresh
samples in explicit order against the original native model's predictions.
The Node test rejects a corrupted member and disables Methods FIT during
replay. A separate calibrated snapshot reuses the fitted model with a
synthetic calibration cohort and checks the installed Python, R, Octave and
Node/WASM handles against `predict_calibrated`. The two coverages, 0.8 and 0.999,
exercise finite bounds and the unbounded small-sample policy on the same
ordered input. Each host checks the tagged interval cells and their row and
target alignment, including absence of bounds on unbounded cells. Node obtains
the conformal presentation from the native WASM bridge and also checks the
model archive and calibration identities against the Core oracle.
A missing client fails the gate. Evidence is written to
`native-snapshot.json` and `native-snapshot.log`.

The [canonical .n4a exchange](canonical_n4a.py) sends a two-target native
regression in both directions between the installed Python and R SDKs. Each
SDK trains and archives the same recipe, and the other one reads the archive
and predicts two physical row orders. The driver checks the archive pin, the
ordered sample IDs and target names, the predictions of the writer within
1e-12, and the same recipe computed with NumPy within 1e-10. The R half is
[canonical_n4a.R](canonical_n4a.R). The runner fails if either client is
missing or the R assertions do not run. Evidence is written to
`canonical-n4a/` and `canonical-n4a.log`.

After publication, run [Installed Linux workflow parity](../../../.github/workflows/installed-parity.yml)
from the Core revision that contains the tests to qualify. Supply exact
release versions without tag prefixes for Core 0.11.x, Python SDK 1.11.x,
R SDK 0.12.x, DAG-ML 0.13.x, IO 0.8.x and Methods 1.11.x.
Supply the SHA-256 digests of the matching Methods R source and MATLAB/Octave
archives. The workflow pins DAG-ML Data 0.3.3 and Formats 0.6.0.
Use the Core recipe ID `nirs4all.operators.splitters.KennardStoneSplitter`
for the ordered truth checks. For the earlier
274 observations with SDK 1.9, use [the previous runner](https://github.com/GBeurier/nirs4all-core/tree/e9bb4c34a13dac13afeab82c6d783b3b576f2d52/tests/parity/workflows).
To reproduce
the 166 historical checks for Core 0.9.0, SDK 1.8.0 and R 0.10.0, use
the workflow at the Core 0.9.0 tag, which selected Methods 1.10.0, DAG-ML
Data 0.3.1 and Formats 0.5.0. The installed parity workflow has read-only
repository access and never publishes.

The runner installs released Python wheels, npm clients and the Core CLI
from the published crate with its packaged lock. DAG-ML and IO must match
that lock. The SDK tag supplies the U07 example. The R product is installed
from its `vX.Y.Z` tag. The Methods R source archive supplies the matching
headers for both the R binding and the single multimodal Octave MEX.
Both link to the Python wheel's libn4m. The two MATLAB/Octave ZIPs come
from their owners' GitHub releases.

The [installed runner](installed.sh) checks that an absent Node client fails
at import, generates U07 and its independent reference, then runs the two
Make targets below. It rejects skipped pytest cases. The
`installed-workflow-evidence` artifact includes the observations listed
under [Combined check](#combined-check), client paths and hashes,
package reports and locks, phase timings and JUnit reports. A failed
run can leave partial diagnostics. Only a successful job qualifies this
Linux cohort. The Node CPU and Methods WASM cases do not
qualify Chromium, licensed MATLAB or mixed-runtime workers.

## Local prerequisites

Run from the Core checkout on Linux with the candidate Core wheel, IO,
Methods, NumPy, sklearn, pytest, Node 22 and R package installed. Unpack the Core
Octave ZIP. Set `NIRS4ALL_CORE_CLI` and `N4M_LIBRARY_PATH` to absolute files
and `N4M_EXPECTED_LIBRARY_SHA256` to the verified Methods digest.
Set `NIRS4ALL_IO_JS` to the absolute path of the IO public-dataset module.
Set `NIRS4ALL_MATLAB` to the unpacked directory containing `+nirs4all`.
Use `R_LIBS_USER`, `RSCRIPT`, `OCTAVE` and `OCTAVE_HOME` as needed.
The installed R client must export both `nirs4all_native_workspace` and
`nirs4all_native_workspace_capabilities`. Check the exports on the selected
installation because candidate and release builds can have the same version.

```sh
"${RSCRIPT:-Rscript}" --vanilla -e '
  required <- c("nirs4all_native_workspace", "nirs4all_native_workspace_capabilities")
  stopifnot(all(required %in% getNamespaceExports("nirs4all")))'
```

### Run the native snapshot case independently

With the installed environment configured, set the two Node module paths
as the installed runner does and run the case from the Core root.

```sh
export NIRS4ALL_RAGGED_NODE="$NODE_CLIENT/node_modules/nirs4all/src/index.js"
export NIRS4ALL_METHODS_JS="$NODE_CLIENT/node_modules/@nirs4all/methods/dist/index.js"
CUDA_VISIBLE_DEVICES='' "$PYTHON" -I tests/parity/workflows/native_snapshot.py /path/to/evidence.json
```

This case needs the native workspace handles in Python Core, the R SDK
and the installed Core Octave package. Use a matching Core CLI with
`pack`, `unpack` and calibrated `predict_matrix`, the Methods library
selected by `N4M_LIBRARY_PATH`, and the installed DAG Python writer
`write_native_results_v2` for the calibrated experiment closure. These are
the same clients and libraries selected by `installed.sh`. The case runs
locally with no runtime downloads. Its WASM check runs in Node.

### Installed Node client

Set `NIRS4ALL_CORE_TARBALL` to the absolute path of the verified Core npm
candidate. Install it in a fresh client directory and keep the exported
entry point for all commands below.

```sh
client=$(mktemp -d)
npm install --prefix "$client" --ignore-scripts --no-audit --no-fund "${NIRS4ALL_CORE_TARBALL:?}"
export NIRS4ALL_RAGGED_NODE="$client/node_modules/nirs4all/src/index.js"
test -f "$NIRS4ALL_RAGGED_NODE"
```

The ragged regression, masked classification and U07 RAW clients all use
this entry point. U07 still needs the separate IO and Methods modules.
A missing installed module fails the run. Unset `NIRS4ALL_RAGGED_NODE` to
exercise the checkout adapters locally. Record the tarball digest and
the client's `package-lock.json` before removing the disposable directory.

## Shared workspace

```sh
python tests/parity/workflows/workspace.py
python -m pytest -q -rs bindings/python/tests/test_native_workspace.py
```

The runner uses the synthetic two-target ragged fixture with distinct
origin IDs for regression and classification. Python creates the project, retains the IO dataset and registers opaque
bytes. R verifies the dataset, appends a second run and backs up the project.
Octave restores the exact dataset bytes and the inert state from the relocated
backup after removal of the source files. Each directed fit and retraining
export must match the registered dataset fingerprint on append. Node and Octave then fit the same
two-target recipe. All four hosts replay each exported model on both
cohorts and explicitly retrain every export after prediction.
For Node training, pass the recipe's original JSON text to
`runMultimodal` so numeric parameter
types such as `1.0` survive transport. A JavaScript object can lose this
distinction. The workspace checks recipe identity on append. The Node example and the optional Go reader
(`workspace.py --go`, tested with Go 1.22) read the same responses using
only Core CLI and reject an unknown run. R and Octave run with an allowlist of
shell utilities and check that Python is absent from PATH. The Python harness
verifies the raw responses, including fold membership, score populations,
masks and sample order. The independent StandardScaler and Ridge reference
uses full precision and the original mixed tolerance of 2e-8. A separate
assertion retains the rounded feature witness. This tests a local process
boundary and CPU replay, without claiming isolation from the host filesystem.

### Masked classification

The combined check repeats the same directed cases with a binary target and
a three-class target whose labels are 3, 7 and 11. Both have missing values
with a sentinel outside the label vocabulary. Each of the four native CPU
hosts fits and explicitly retrains a separate one-component PLS-LDA model
per target. The oracle fits the scaler on each training population, then
uses only observed training labels for the centered PLS direction and LDA.
It checks exact votes, identities, target masks and refit predictions.
The two validation folds have different balanced accuracies on the
three-class target. The equal and weighted train votes differ. The oracle
checks accuracy, balanced accuracy and weighted F1 on each report against
sklearn with absolute tolerance 1e-14. Each report counts the full population
in `row_count`. Only rows with observed labels contribute to its metrics.
The selection policy maximizes balanced accuracy on the pooled, observed
OOF labels. The test checks its ID, selection influence and selected score.
It also changes one OOF label in both the export and the query to check
that the independent reference detects the error. This profile covers Core's native
multimodal operations. The Python SDK's generic estimator has its own
target policy.

## U07 four-source predictor

Use the same installed clients, Node 22, and the Methods Octave package with
its MEX built. Set `NIRS4ALL_METHODS_MATLAB` to that package directory.
`NIRS4ALL_IO_JS` and `NIRS4ALL_METHODS_JS` are absolute module paths for
IO public-dataset and Methods with its WASM assets. Use a new fixture
directory and a matching full Python SDK installation and checkout.

```sh
export NIRS4ALL_SDK_SOURCE="$(cd ../nirs4all && pwd)"
export NIRS4ALL_MULTIMODAL_FIXTURE="$(mktemp -d)/u07"
python bindings/python/tests/qualification/make_multimodal_fixture.py \
    --sdk-source "$NIRS4ALL_SDK_SOURCE" --output "$NIRS4ALL_MULTIMODAL_FIXTURE"
python bindings/python/tests/qualification/check_multimodal_oracle.py \
    --sdk-source "$NIRS4ALL_SDK_SOURCE" --directory "$NIRS4ALL_MULTIMODAL_FIXTURE"
python tests/parity/workflows/raw_u07.py
```

All four consumers read the same JSON files. The test checks nine malformed
envelopes and compares the two valid predictions against both the original
output (absolute tolerance 1e-8) and the independent sklearn computation
(relative and absolute tolerance 2e-7). Sample IDs must match the input in
order. Labels include a UTF-8 singleton. Missing and deliberately shifted
predictions exercise the comparator. Keep the existing fit, cold replay,
grid selection, archive and schema checks in the individual hosts.

## U07 grouped selection

Run `python tests/parity/workflows/u07_selection.py` with the same environment,
including the installed SDK, DAG-ML and a trusted SDK source directory.
The test loads the example from that directory and trains the public SDK
grid. A fresh Core Python controller executes the same signed campaign in
DAG-ML. Both paths use Methods for numerics and DAG-ML for scheduling and
selection. They share the request and grouped folds.

The test compares both exported training outcomes, including all 47 score
reports, the eight candidates, their OOF predictions and the selected recipe.
It verifies the fit populations in all 24 candidate folds and confirms that
the winner reuses its original CV predictions before a single refit on the
36 training samples. The 12 held-out
samples belong to separate groups. Independent sklearn fits check per-fold
and pooled validation RMSE, the winner and held-out RMSE. The two test
ensembles average the winner's three fold predictions with equal weights
or inverse validation RMSE. Both predictions and scores use the original
absolute and relative tolerances of 2e-7. Core replays both
archives on the 12 target-free rows against the same RAW references and
tolerances above. The other RAW clients do not run this grid.

## Split geometry and fitting scope

The installed SDK, Core Python, R, Octave and JS/WASM clients exercise
Kennard-Stone before and after row SNV on the same 130 calibration spectra.
The 59 external test spectra stay outside the pool. Ordered identities are
frozen for both designs. Direct Methods and sklearn calls provide a second
check on predictions, targets and RMSE. The third case uses the 40-row
portable fixture with column standardization and unscaled PLS. Reusing the
partitioner's scaler for learning would change at least one prediction by
more than 0.003. The allowed absolute prediction error is 0.00001.

Two cases on those 40 rows put KS between SNV and column standardization.
Methods splits a NumPy SNV reference. An independent sklearn fit estimates
the scaler and unscaled PLS on the resulting training rows. Moving the
scaler into the design changes validation membership. Fitting it on all
calibration rows changes at least one prediction by more than 0.01.
Core Python, R, Octave and JS/WASM verify the original non-lexical sample
IDs in both split partitions. R receives the declared IDs through its IO
dataset input. The Python SDK verifies its assigned row IDs using the
same input order. Changing all 12 validation labels preserves the ordered
split and predictions exactly on each host. Returned targets and RMSE
match the changed labels. The receipt includes prediction and target
digests and the measured changes in the controls.

The same five clients run SPXY before and after the scaler on the 40-row
fixture. A NumPy reference normalizes the spectra and target distance
matrices separately and selects calibration rows by joint maximin
distance. Both split orders verify ordered IDs, aligned targets,
predictions and RMSE. The R input declares source rows in reverse order
while retaining dataset and target order. Rolling the target vector in
the reference changes the split in both cases. Independent sklearn fits
check that the prediction scaler was fit on the training rows, including
when a separate scaler operated on all calibration rows for SPXY.

The third SPXY case puts SNV before the split and standardization after it.
The NumPy reference applies SNV row by row to the joint distance design.
The holdout membership changes if the design omits SNV or sees the later
scaler. An independent sklearn fit uses only the ordered training rows.
Letting the prediction scaler see all calibration rows changes a held-out
prediction by more than 0.01. The test records the sizes of these
membership changes alongside the ordered identities, predictions and RMSE.

For both tasks, Python, R, Octave and Node query a backup after removal of
the fitted packages, full outcomes and score sets. Each reader checks the
selected observation blocks, including the target masks, against the verified
Python export. For the three-class target, two selectors retrieve the equal
and weighted train votes for the same sample where their labels differ.
An unknown sample ID or wrong unit level must return no blocks.
Masked-target interventions test both tasks.
For regression, perturbing the held-out features and targets must preserve
the fitted state, validation predictions and candidate ranking.

## Selection from JSON and YAML

The same five clients run the historical
`portable_methods_pipeline.json` and `portable_methods_pipeline.yaml` files
unchanged. Both representations declare a Kennard–Stone holdout, row SNV,
Savitzky–Golay smoothing and a PLS component sweep from 2 through 10 in
steps of 2. Compare the ordered train and validation IDs, the target values,
each candidate's predictions and RMSE, and the DAG selection. NumPy,
SciPy and sklearn independently calculate the predictions on the frozen
split. The validation winner has six components. Ranking by in-sample RMSE
would select ten. JSON and YAML each contribute one observation per host
for this single scientific scenario. This check covers validation and
selection with no archive replay claim.

## Native HPO with pooled OOF R²

Run `python tests/parity/workflows/qualify.py --example tuning_r2` with the
installed SDK and Core Python packages, native Core CLI and Methods library,
and the R, Node and Octave clients. These hosts invoke the native CLI.
The scenario exercises the bounded public
PLS tuning profile with four trials at seed 91. It uses the checked-in
12-spectrum dense fixture. The two alternating folds over canonical sample
IDs each fit PLS on six training spectra.

The expected proposal sequence pins the native sampler at this seed.
Starting with these proposals, an independent calculation with NumPy,
SciPy and sklearn applies row SNV and
Savitzky–Golay smoothing, fits each candidate independently in both folds,
and scores the pooled out-of-fold predictions. The four trial scores are
0.9486783985607619, 0.9486783985607619, 0.9494844150840375 and
0.9198371463771471. All clients must report trial 2 as the R² maximum,
with three components and scaling enabled. The repeated proposal retains its
own identity. The check compares fold prediction values and fit populations
and replays the full-data refit on two perturbed, target-free spectra with
explicit IDs. Absolute numerical tolerance is 2e-10. The negative case marks
one training row as Test and requires the profile's explicit partition
refusal before archive publication.

This case uses the fixed native PLS search space. Structural HPO, optimizer
resumption and browser execution are outside this profile.

## Split conformal prediction

[The shared test](conformal.py) fits a native PLS model on the synthetic
dense fixture. It changes spectral shape and specimen IDs for calibration
and again for evaluation. Targets are constructed from frozen predictions
with known signed errors. The test checks finite-sample quantiles, both
interval endpoints, empirical coverage, signed coverage gap, mean and median
width and the Winkler interval score. The errors include misses on both
sides at each coverage level. All five clients repeat the checks after
the same permutation of spectra, identities and truth.

Core Python, R, Octave and Node with WASM reopen the calibrated archive
and receive only spectra and IDs for prediction. Scoring must reject a
reversal of the truth IDs alone. The Python SDK calibrates the replayed
point arrays without reopening the archive, checks the truth IDs and rejects
the same reversal. It also verifies that positional scoring agrees when the
order is correct.

A separate small-sample check evaluates coverages 0.8 and 0.999 together
on the same permuted rows. The 12 calibration residual magnitudes range
from 1/8 through 12/8. The finite-sample rank at 0.8 is 11, so the band
extends 11/8 on either side of the point. The rank at 0.999 is 13, so the
band is unbounded. Python SDK calibration uses its built-in unbounded
rule and checks signed infinite endpoints and exact point values. Core
calibration explicitly selects `small_sample_policy="unbounded"`.
Core CLI, Core Python, R, Octave and Node with WASM reopen
the moved archive, check sample and target identities and the calibration
fingerprint, and compare the point predictions and finite endpoints.
Their unbounded cells carry the unbounded tag without numeric endpoints.
The 20 finite-metric and truth-ID observations and the six small-sample
prediction observations give 26 required cells. The synthetic errors
verify the calculation.

## Linked score reports in a closed Ridge experiment

Run `python tests/parity/workflows/qualify.py --example score_links` with the
same installed clients. The SDK publishes two small Ridge experiments.
Core takes a pinned backup of each, then the six clients read that backup
at the same revision. The cross-validation case compares all 17 prediction
rows and 20 score reports. It requires the SDK writer to emit
`dag-ml.score-links.v1` and resolves the declared report identities for
fold measurements, weighted and unweighted summaries, held-out refit
measurements and OOF model-selection context. The Go example is built
once with the other workflow readers. The earlier host-experiment backup
and export check remains a separate installed gate.

The second case fits on four training observations without validation.
It requires final training and test measurements, with no selection report.
For Ridge with `alpha=2`, the intercept is 1 and the slope is 5/3. At
inputs 3 and −3 the expected predictions are 6 and −4. The test targets
are 7 and −5, giving RMSE 1. The absolute tolerance is `2e-6`.

## Nested OOF regression stack

Run `python tests/parity/workflows/qualify.py --example stacking` with the
same installed clients. The Core CLI, Python SDK, Core Python, Node, R and
Octave fit two native Ridge bases with different penalties. DAG constructs
the meta-training features inside each outer training pool, and Methods
fits the Ridge meta-model and refits the three models. An independent
scikit-learn oracle checks outer OOF outputs by sample ID and the final
meta-model outputs on its refit OOF matrix. The fixture's cold probes also
distinguish this result from a meta-model trained on in-sample predictions.

Each fit is saved as a native JSON package and reopened for predictions on
the same three query rows. The SDK tests its own predictor and reopens its
saved package through Core Python. All six clients repeat the fit after
changing only the labels of the retained Test rows. The same independent
oracle checks OOF, final predictions and cold replay on unchanged queries.
Fold membership and recorded fit influence must match the baseline.
A separate CLI retrain changes both the retained Test spectra and labels
and checks that training scores, OOF predictions and fitted states remain
identical. The six baseline fits, six cold predictions, six label-only
interventions and one CLI retrain intervention give 19 required cells.

## Identity-weighted PLS

Run `python tests/parity/workflows/qualify.py --example weighted_pls`. The
Core CLI, Python SDK, Core Python, Node, R and Octave fit a centered,
unscaled one-component PLS model with sample weights keyed by ID. The
fixture reverses weight-key order, assigns distinct positive weights to
training rows and supplies large weights on Test rows. Two training rows
share an origin whose weight conflicts with their row-specific weights.
The independent weighted cross-moment oracle checks out-of-fold
predictions, full-training refit and cold replay. Fit influence is checked
separately for every fold, model selection and refit. Each client repeats
the fit and cold replay on two independent interventions through the
generic Methods role. One assigns zero weight to `q7`. The other omits
the physical overrides for `q1` and `q3`, so their shared `origin_pair`
supplies both weights. Each intervention must move a cold prediction by
more than 0.001 from the positive-weight baseline. Every fitted package
is reloaded before predicting the same three cold sample IDs in order.
Each client also refuses a missing or negative training weight with the
expected diagnostic. The CLI must leave the requested output path absent.
Three fits, three replays and two refusals per client
give 48 required cells.

## Standalone prediction workspace

Run `python tests/parity/workflows/qualify.py --example standalone_workspace`
with Core Python, the matching `NIRS4ALL_CORE_CLI`, the installed R and Octave
clients, Go, and the Node package entry point in `NIRS4ALL_RAGGED_NODE`. The
scenario uses a fresh temporary directory and the restricted workflow client
environment. It needs no trained package, training fixture or Methods library.

Core Python seeds a prediction-only backup from the
[shared fixture](../fixtures/standalone_prediction.json). R and Octave each
append it to their own workspace and read it back. R, Octave, Node and Go each
list, read and verify the backup while the original is offline. The comparator
checks the same ordered labels, point values, signed zeros and finite and
unbounded intervals across all readers. The public Go example also uses
`--workspace-operation` with an explicit `--write` for the append and reads
its own relocated backup. R then appends an opaque host record and backs up
its workspace. Core Python, Node and R verify the same profile, UTF-8 ID,
host-declared fingerprint and exact JSON text, including integers larger than
the JavaScript and unsigned 64-bit exact ranges. Each client checks that a
valid but absent profile or ID returns null. The catalogue requires 25
observations for this scenario. The complete run shares one build of the Go
example across the ragged, classification and standalone scenarios.

## Exchange ONNX linear models

Install the Python SDK with its `onnx` extra and `onnxruntime-web@1.23.2`
in the Node client. Use an installed Core wheel and npm package.

```bash
export NIRS4ALL_ORT_JS="$client/node_modules/onnxruntime-web/dist/ort.node.min.mjs"
python tests/parity/workflows/qualify.py --example onnx_linear
```

The Python SDK exports two fitted, two-target Ridge models, one of them
preceded by a StandardScaler. Node packs the same graphs through the Core
writer. Each runtime predicts from the other writer's archive. The test
requires byte equality, graph and container hashes, exact row and target
order, and agreement with the fitted sklearn pipeline to an absolute
tolerance of `3e-5` on three unseen rows. Both readers must refuse a
permutation of the features. For the scaler pipeline they must also refuse
inputs declared as already scaled when the archive requires raw values.
The scenario covers dense float32 point
predictions on ORT CPU and ORT Web WASM. It does not exercise retraining.

## Combined check

With the U07 fixture and environment above, run
`make test-workflow-parity PYTHON=/path/to/installed/python`. This target
requires both readers, compiles the Go example in the disposable test
directory and fails on a missing adapter. The Go executable receives
no SDK path, compiler path or Methods library at runtime.

For a machine-readable receipt, add `WORKFLOW_EVIDENCE=/new/path/report.json`.
The parent must exist. The runner records only the named cases and
never overwrites an existing file. Its index in `qualify.py` requires all
409 observations, including the expected refusals. It checks that a missing
observation fails even if another result replaces it.

| Input | Operations | Required observations |
| --- | --- | --- |
| U07 | Two target labels for prediction and nine malformed envelopes refused on load by Python, R, Octave and JS | 44 |
| U07 | Grouped grid selection via the installed Python SDK and direct Core Python controller | 2 |
| Ragged regression | Python, R, Octave and Node fit. Octave, Node and Go query the initial Python and R runs | 10 |
| Ragged regression | Four hosts replay each of the four exports on the original rows and four unseen samples with irregular timing and an absent signal | 32 |
| Ragged regression | Core workspace replay of the R run on both cohorts | 2 |
| Ragged regression | Each of the four hosts explicitly retrains all four exports | 16 |
| Masked classification | The same four fit, six query, 34 replay and 16 explicit retraining cases | 60 |
| Regression observations | Two targets queried by four readers | 8 |
| Classification observations | Binary and three-class targets queried by four readers from a model-free backup | 8 |
| Fit scope | Four hosts check masked labels on two tasks and held-out rows on regression | 12 |
| Repeated observations | Four hosts fit six pairs of visits and refuse a shared origin crossing a fold or the test boundary | 12 |
| Target-specific refit | Four hosts and the Python SDK multimodal facade select different winners for two targets, reload their exports and predict four unseen samples | 5 |
| Kennard-Stone | Five clients verify four split designs and one validation-label intervention | 25 |
| SPXY | Five clients verify split geometry and fitted predictions before and after standardization and between SNV and standardization | 15 |
| Portable sweep | Five clients each select and score the same candidate bank from JSON and YAML inputs | 10 |
| Bounded native HPO | Six clients verify pooled OOF R² maximization, replay the full refit and refuse a Test row | 12 |
| Split conformal | Five clients verify metrics and refuse reversed truth IDs in two orders. Six clients predict finite and unbounded bands together on the permuted rows | 26 |
| Linked Ridge experiment | Core CLI, Python, Node, Go, R and Octave query one backed-up SDK run and preserve its score links | 6 |
| Nested OOF regression stack | Six hosts fit, cold-predict and repeat after changing retained Test labels. Core CLI also retrains after changing their spectra and labels | 19 |
| Identity-weighted PLS | Six hosts fit and replay positive, zero and origin-fallback weights, and refuse missing and negative weights | 48 |
| ONNX linear | SDK export, Node write, two directed predictions and two refused feature orders for each of two fitted models | 12 |
| Standalone workspace | R, Octave and Go append the shared prediction fixture. R, Octave, Go and Node list, read and verify its backup. R appends a host record, and Core Python, R and Node read it and check two absent lookups from a backup | 25 |

For the grouped regression case, each specimen has two nonadjacent visits.
The comparator checks declared folds, fitted origins, sample identities and target
masks. It independently fits a scaler on each training fold, trains two Ridge
candidates on observed targets and checks their scores and the selected OOF
predictions. Only an explicit origin-boundary error counts as `invalid_origin`.

In `target_refit`, increasing one observed moisture value by five changes the
winning Ridge penalty for moisture from 0.1 to 5.0. Protein keeps 0.1.
Each client reloads its own export. The comparator checks sample and target
identities, prediction-only lineage and fresh predictions against independent
full-training sklearn fits with each target's observation mask. Both absolute
and relative prediction tolerances are 2e-8.

The SDK row calls the public `nirs4all.run_multimodal` and
`nirs4all.NativeMultimodal.load` entry points, which re-export the Core Python
implementation. The comparison associates each validation score with its
declared ridge penalty before selecting each target's winner. This check
covers the multimodal entry point only.

The receipt includes input digests, fit evidence with scopes and masks,
reader response digests, exact source outcome references and ordered predictions. `invalid_predictor` records
a recognized load refusal. A failure at prediction cannot count as a
successful refusal. The JS U07 client uses Methods WASM. The Node ragged
client uses native CPU execution. The index covers these directions only.

## Offline runtime providers

On Linux, install the matching Core wheel, native CLI, R package and
Octave ZIP. Use a disposable machine or private user account with the
approved inputs below. Both providers execute trusted package code.
Set absolute paths in the environment.

| Variable | Input |
| --- | --- |
| `NIRS4ALL_PYTHON_BASE`, `NIRS4ALL_UV` | Python and uv executables |
| `NIRS4ALL_PYTHON_LOCK`, `NIRS4ALL_WHEELHOUSE` | [Python resolution](../../../docs/python_provider.md) and offline wheels |
| `NIRS4ALL_R_LOCK`, `NIRS4ALL_R_BUNDLE` | [R resolution](../../../docs/r_provider.md) and private distribution |
| `NIRS4ALL_CORE_CLI`, `NIRS4ALL_MATLAB` | Native executable and unpacked Octave package directory |

Use R 4.x with a private jsonlite version in `[1.0, 3.0)` for the
distribution check. Run `python tests/parity/workflows/providers.py` with
the installed wheel. Python uses the embedded library. R and Octave use
the CLI. All three resolve the private R bundle and local Python wheels,
prepare both runtimes in new caches and refuse a different restore digest.
The runner compares exact path-free locks and resolution hashes across
hosts. Allow space for three copies of each installation.

The same run restores both managed installations and compares binding
receipts across all three clients. It uses an independent signed DAG
training request with a transform and a model to check admission before
dispatch. The mock controllers in this request are never executed.
