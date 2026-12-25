# nirs4all for R

[Workflow guide](docs/README.md) · [Contributing](CONTRIBUTING.md) · [Coding agent instructions](AGENT_OPERATIONS.md)

License: `CeCILL-2.1 OR AGPL-3.0-or-later` (your choice; R: `CeCILL-2.1 | AGPL (>= 3)`),
with an optional commercial license (<nirs4all-admin@cirad.fr>); see `LICENSING.md`
and `THIRD_PARTY_NOTICES.md`. R-universe builds this package from `nirs4all-r`.
Version 0.12.0 targets the R `n4m` 1.11 series (required lower bound 1.11.0),
DAG-ML 0.13, DAG-ML-Data 0.3 and Core 0.11. The package has not been
submitted to CRAN. See [`NEWS.md`](NEWS.md) for the numerical changes,
profiles and their limits.

## Get started

Once the 0.12 series and its dependencies are available for your platform
on [R-universe](https://gbeurier.r-universe.dev), install the R package and
check which upstream packages this R session can load.

```r
install.packages("nirs4all", repos = c(
  "https://gbeurier.r-universe.dev", "https://cloud.r-project.org"))
library(nirs4all)
packageVersion("nirs4all")
nirs4all_upstreams()
```

Then read [a first model](https://github.com/GBeurier/nirs4all-core/blob/main/docs/getting_started.md#a-first-model-in-r-javascript-octave-rust-or-the-command-line):
R code that reads a CSV file with decimal commas, trains a PLS model with
cross-validation, prints the scores, predicts, and writes a `.n4a` file that Python,
JavaScript, Octave and Rust can open.

Upgrading from 0.10? Portable Kennard-Stone now uses the preprocessing
steps before the splitter. Put the splitter first to keep raw distances.
See [portable holdouts](docs/PORTABLE_RUNNER_PROFILES.md) for split order
and SPXY. Check the separate [Core executable and workspace
commands](docs/README.md#find-core-and-inspect-a-project) before opening a
project. See [mixed R roles](docs/README.md#prepare-a-mixed-r-role)
to prepare a worker. For regression DAG adapters, REFIT returns
full-training truth and a distinct test block when an external view is present.

## Learn more

- [What a run guarantees](https://github.com/GBeurier/nirs4all-core/blob/main/docs/SCIENTIFIC_GUARANTEES.md):
  which rows each step is fitted on, how out-of-fold predictions are assembled,
  and how the winner is chosen.
- [The same function in each language](https://github.com/GBeurier/nirs4all-core/blob/main/docs/SDK_API_PARITY.md):
  Python, R, MATLAB/Octave and JavaScript side by side, with what is not available.
- [How the SDKs are tested](https://github.com/GBeurier/nirs4all-core/blob/main/docs/SDK_TESTING.md):
  where to add a test, and how to run the shared scenarios from R.

## Version constraints

Versions are `X.Y.Z`. A patch (`Z`) carries fixes and purely additive,
backward-compatible features (existing outputs, wire formats, schemas and ABI
symbols unchanged); a minor (`Y`) carries any compatibility break (changed or
removed API signature, ABI break or ABI version change, wire/schema/fixture
change, renamed ids, changed numerical results). Dependencies on packages from
other nirs4all repositories accept every patch of one tested minor series. R
can express an upper bound only by repeating a package entry, so `DESCRIPTION`
declares lower bounds only (`n4m (>= 1.11.0)`, `dagml (>= 0.13.0)`,
`dagmldata (>= 0.4.0)`, `nirs4allformats (>= 0.6.0)`, and
`nirs4allio (>= 0.8.0)`). The tested R Formats and IO series are 0.6 and 0.8.
See [NEWS](NEWS.md) for the exact qualification cohort.
Moving to a new minor series requires explicit qualification and a consumer
decision recorded in `NEWS.md`. The exact cohort an installation receives comes from the
R-universe build and the release order. The Core CLI targets 0.11. The separate Python snapshot reader targets
Python Core 0.11. The optional DAG CLI targets 0.13. Optional Python snapshot
access targets the full SDK 1.11 series (`>=1.11.0`). Local R fit and
prediction do not require the Python snapshot bridge.
The native `n4m` library is accepted by
its runtime ABI check, not by its version. The full policy is
[`docs/contracts/release/VERSION_CONSTRAINTS.md`](https://github.com/GBeurier/nirs4all-ecosystem/blob/main/docs/contracts/release/VERSION_CONSTRAINTS.md) in
`nirs4all-ecosystem`.

The experimental native project command is independent of SDK snapshots.
With a Core CLI that provides `workspace-capabilities`, call
`nirs4all_native_workspace_capabilities()` to list supported operations
and their `read_only` flags without opening a project. Use
`nirs4all_native_workspace(path, "list", read_only = TRUE)` to inspect
a project. The installed cross-language journey and operation fields are
documented in the [Core guide](https://github.com/GBeurier/nirs4all-core/blob/main/docs/native_workspace.md).

Local method declarations come directly from the installed R `n4m` engine.
Fitting selectors (including SPA), fitting or retraining role recipes and
running the DAG role controller require `nirs4all-core-archive` on PATH or
via `NIRS4ALL_CORE_CLI`. For a dynamic Core build, set `N4M_LIBRARY_PATH`
to the Methods shared library. Package checks report skipped Core operations
when the CLI is absent. CI installs the published CLI and requires the role
checks with `NIRS4ALL_REQUIRE_R_ROLE_ADAPTER=1`.

The public native API now includes `nirs4all_run`, workflow prediction/export/
reload/retraining, result views and experiment persistence, resumable tuning,
split-conformal calibration and frozen robustness audits. These workflows use
the bounded dense SNV/Savitzky–Golay/PLS regression profile. They require the
optional Core CLI, and preserve explicit runtime paths through reload and resume.
`nirs4all_dataset` and `nirs4all_multimodal_*` provide a separate raw multimodal
predictor/state path. These additions do not establish general SDK parity,
arbitrary host-model portability or support for every missing-source/ragged
profile.

This is the dedicated R product package named `nirs4all`. The former
`nirs4all-core/bindings/r` package and release workflow were retired from
Core's `main` by [PR #14](https://github.com/GBeurier/nirs4all-core/pull/14),
so the two repositories no longer own the same public R package. Full native
DAG and cross-language trained-pipeline parity remain development gates.

The package composes `n4m` numerical preprocessing and PLS with R learner
controllers on real numeric matrices. Local fit/predict and a first native
DAG-ML path are separate surfaces. The native path covers fixed candidate
selection by CV → OOF → one winner refit → replay. The persisted R refit
artifact can predict new samples locally; bounded parallel preprocessing
branches can be concatenated before a model. General prediction stacking,
adaptive HPO for arbitrary R learner pipelines and Python/R host-model
conversion remain outside that local API. The separate native workflow API
supports bounded HPO and external-cohort prediction.

`nirs4all_dag_role_adapter()` prepares a persistent native Methods regression
controller for an already compiled DAG with explicitly named numeric sources.
The existing five-model numeric multimodal topology can use it through DAG-ML's
process callbacks: four source RolePipelines and an OOF-trained meta-model.
Each source supplies a finite matrix and unique sample IDs; independently
permuted source rows are resolved by those IDs. Native upstream prediction
blocks are joined by sample identity, with phase checks that require validation
OOF for meta-model training. No fold, OOF or numerical algorithm is implemented
in the R adapter.

For direct numeric sources, an explicit DAG `predict` view during FIT_CV or
REFIT adds a separate `test` prediction block with matching sample IDs and
truth. Its feature order must match the fit view. Its rows must be disjoint
from training and validation. Only training IDs enter the native fit.
For regression, REFIT also returns the training truth for the separate
final report. The loaded PREDICT path remains target-free.

Pass the current compiled operator map, the native-derived R controller
manifest (`controller:methods.r.regression`, version `1.0.0`) and a separate
independently trusted installed manifest. Training requires explicit targets
and `allow_fit = TRUE`; prepare a new target-free adapter with `allow_fit = FALSE`
for loaded replay. The returned `adapter` executable uses published persistent
JSONL frames and can be passed to the native `dagml` process APIs. Its
`audit_path` records lifecycle operations and sample IDs for qualification.
Native DAG-ML must validate signatures, plans, trust and complete artifact
coverage before calling the adapter.

REFIT exports the original native recipe and opaque N4ME states in the closed
`dagml.methods.regression.v1` RAW wrapper, using the distinct
`dagml.methods.r.regression` plugin identity. The adapter verifies artifact
hash/size/URI, effective recipe and current ordered feature names before
prediction. Recipes without one native state per step and states retaining
training rows are refused at portable export. The R native finalizer releases
states on worker close and errors as well as normal replay. This profile covers
numeric regression projections. Canonical U07 encoding and the product's
Core archive replay are separate profiles, qualified independently; the new
release does not turn arbitrary historical process captures into supported
archives.

Canonical V1 `.n4a` containers (manifest schema `nirs4all.n4a.container.v1`)
are a separate route from Core Archive V2/V3 and from the JSON Package
functions, and the two never fall back to each other. Four thin file-based
functions drive the `n4a-inspect`, `n4a-produce`, `n4a-predict` and
`n4a-retrain` commands of `nirs4all-core-archive`:

```r
model <- nirs4all_n4a_produce(
  "train.json", "recipe.json", "model.n4a",
  methods_library = "/installed/lib/libn4m.so",
  methods_library_sha256 = verified_methods_sha256,
  embed_training_record = TRUE
)
nirs4all_n4a_inspect("model.n4a")$executability  # "not_evaluated"
prediction <- nirs4all_n4a_predict(
  model, "future.json", partition = "predict",
  methods_library = "/installed/lib/libn4m.so",
  methods_library_sha256 = verified_methods_sha256
)
prediction$values  # rownames = sample IDs, colnames = target names
fresh <- nirs4all_n4a_retrain(model, "train-v2.json", "retrained.n4a",
  methods_library = "/installed/lib/libn4m.so",
  methods_library_sha256 = verified_methods_sha256)
```

Scope and requirements:

- The functions need a `nirs4all-core-archive` that provides the `n4a-*`
  commands (`core_cli` or `NIRS4ALL_CORE_CLI`); an older executable signals a
  `nirs4all_n4a_unavailable` condition. Produce, predict and retrain also need
  the real Methods library and its independently attested SHA-256; there is no
  default hash and no fallback runtime.
- Records are JSON **file paths**, so the owner reads the exact bytes; datasets
  and lists are refused on this route.
- Inspect reports readability only and never claims executability. Whether a
  recipe, target count or profile can run is decided by the Core, DAG and
  Methods owners, not by R; refusals are signalled as `nirs4all_n4a_refusal`
  conditions carrying the native message.
- Prediction never refits. Rows follow the physical record order, aligned once
  by the owner-provided sample IDs, and the owner `replay` and `receipt` are
  returned unchanged. Prediction on the embedded training record is in-sample.
- Retrain calls the Core owner `retrain_n4a_native`: the source ID and the
  validated stored recipe come from the container, so R accepts neither and runs
  no training. The source is left untouched and owner errors are signalled
  unchanged. With `mode = "transfer"` the fitted transformers and selectors are
  kept and only the model is fitted on the new rows, without folds or a score.
  `new_model = list(method_id = ..., role = ..., params = ...)` fits another model.
- `tests/n4a-canonical.R` exercises the `standard_scale` + `ridge` recipe with
  two ordered targets. It is one profile witness, not universal support, and it
  prints an explicit `SKIP` unless `NIRS4ALL_CORE_CLI`, `N4M_LIBRARY_PATH`,
  `N4M_EXPECTED_LIBRARY_SHA256` and `NIRS4ALL_N4A_FIXTURE_DIR` are set
  (`NIRS4ALL_REQUIRE_CORE_N4A=1` makes that a failure). Linux only.

For that two-target profile, the Core WASM package can read and use an archive
produced by R. R can also read archives produced or retrained by the browser.
Keep the exact archive and IO record bytes. Align prediction results using
their sample IDs and target names.

For four-source U07 archives, use `nirs4all_multimodal_archive_predict()` with
the target-free public dataset. The corresponding Core WASM function is
`predictMultimodalArchive()`. This profile supports cold prediction and
byte-level member reads via `nirs4all_n4a_read()`. Stored-recipe retraining
currently requires the canonical single-source native pipeline profile.

Every `nirs4all_n4a_*` function accepts an optional `memory_budget_bytes`. It is
forwarded to the CLI as the exact decimal text of `--memory-budget-bytes <u64>`
and Core decides admission; `NULL` or `""` (the default) sends no flag, and R adds
no cap, default or memory detection. Pass a whole number up to 2^53 - 1, or exact
decimal text up to `"18446744073709551615"` for larger budgets; other values,
including a double above 2^53 - 1 that may already have been rounded, are refused
before any CLI call. Reports are decoded with `bigint_as_char = TRUE`, so large
integers appear as strings in `report`, and `native_json` always holds the exact
numbers. The flag is source-only until the shared campaign runs the real CLI.

Owner-neutral exchange uses the same route and needs no Methods library:
`nirs4all_n4a_write()` and `nirs4all_n4a_read()` store and return arbitrary data,
recipes, results, scores and opaque host models as bytes.

```r
# manifest.json: exact manifest file. members.json: [{"path": ..., "file": ...}].
w <- nirs4all_n4a_write("manifest.json", "members.json", "exchange.n4a")
sha <- digest::digest("exchange.n4a", algo = "sha256", file = TRUE)
r <- nirs4all_n4a_read("exchange.n4a", "extracted", expected_sha256 = sha,
                       member = "models/host.bin")
readBin(r$member_files[[1]], "raw", file.size(r$member_files[[1]]))  # exact bytes
# Update: a new container; the base is verified, never modified or overwritten.
u <- nirs4all_n4a_write("manifest.json", "changed-members.json", "v2.n4a",
                        base = "exchange.n4a", base_sha256 = sha)
```

- Manifest, member list and members are **files**; R encodes, parses and
  deserializes none of them, and lists are refused. Bytes (including NUL and
  0xFF) and array shapes reach Core unchanged.
- `nirs4all_n4a_read()` writes `member-000000.bin`, ... and the exact
  `manifest.json` into a new directory. Paths inside the container are never
  operating-system paths; the unchanged owner `report` maps files to archive
  paths, and R relies on no particular report key.
- An update always creates a new container and needs the base's independently
  known SHA-256. Nothing is overwritten.
- Readable is not executable. These functions need no Methods runtime or
  admission; an opaque host model stays an opaque byte member, which R never
  loads or runs. Whether anything can be executed is decided by its owner.
- Relative `file` entries of the member list resolve against the directory that
  contains the list file.
- `tests/n4a-exchange.R` needs the real CLI plus the Core owner fixture
  directory `tests/parity/fixtures/n4a_host_opaque_v1`. Qualification run
  (no optional skip):

  ```bash
  NIRS4ALL_REQUIRE_CORE_N4A=1 NIRS4ALL_CORE_CLI=/path/to/nirs4all-core-archive \
  NIRS4ALL_N4A_HOST_FIXTURE_DIR=/path/to/n4a_host_opaque_v1 \
  Rscript tests/n4a-exchange.R
  ```

  Without `NIRS4ALL_REQUIRE_CORE_N4A=1` a missing prerequisite prints an
  explicit `NOT RUN` line and nothing native is asserted. The test needs no
  Methods library.

The built-in `n4m` preprocessing steps now include SNV (with centering/scaling
flags), local SNV, robust SNV, area normalization, polynomial detrend and
Savitzky–Golay. They use the upstream C ABI through the R `n4m` binding;
their numerical kernels are not reimplemented here. Four new operators have
frozen matrix parity tests against Python `n4m` and are exercised in local
and native DAG pipelines. MSC and EMSC learn a reference on each training fold,
store only that vector in the fitted R bundle, and reuse it for validation or
future samples. EMSC also records its polynomial degree in the step definition.
SPA selects wavelengths from each training fold's predictors and targets;
validation and prediction reuse its saved indices. Name the profile:
`nirs4all_spa(profile = "auswahl_0_9", top_k = 5L, n_components = 2L)`, or
`profile = "authors"` for the authors' procedure. The R
fit keeps the native selection rank but projects columns in input order, as
Python's selector does. The JSON/YAML reader and writer recognize `n4m.SPA`
with the same parameters, and refuse a step without a profile. R/Python selector and DAG fold parity are checked locally;
Core/WASM recipe qualification remains open.
Other train-fitted preprocessing such as baseline centering still needs an
explicitly serialized fit state.

Install the optional `nirs4allformats` package (0.6 series) to use
`nirs4all_from_formats()`. With `nirs4allio` (0.8 series) also installed, IO
assembles the data; the result is the same. The reader and adapter preserve
sample IDs, spectral axes, units and signal types for homogeneous
one-dimensional signals.

```r
pipeline <- nirs4all_pipeline(list(nirs4all_snv()), nirs4all_pls(2))
dataset <- nirs4all_from_formats("spectra.csv", target = "protein")
fit <- nirs4all_fit(pipeline, dataset)
predictions <- predict(fit, nirs4all_from_formats("new_spectra.csv"))
# Or: outcome <- nirs4all_dag_cv_refit_predict(pipeline, dataset,
#                                              cli = ".../dag-ml-cli")
#     nirs4all_dag_predict(outcome, nirs4all_from_formats("new_spectra.csv"))
```

For classification CSVs, the Rust reader puts text reference labels in
per-record metadata. If explicitly selected as `target`, the R converter
requires that label to be present and non-empty for every sample, then passes
the named character vector to a classification controller. Numeric targets
retain their original regression behavior. No CSV parsing is duplicated here.

The former `nirs4all-core` R JSON/YAML PipelineConfigs reader has moved here.
`nirs4all_load_pipeline()` and `nirs4all_run_portable_pipeline()` preserve its
bounded Kennard-Stone/SNV/Savitzky-Golay/PLS subset, including component
sweeps, and add the n4m preprocessing listed below. The original subset is
checked against four frozen Python examples; unsupported operators fail
explicitly. Holdout selection RMSE is not an independent test score; use the
native DAG path for CV/OOF/refit.

`nirs4all_export_pipeline()` emits JSON or YAML from an unfitted R pipeline.
The original default SNV/unit-spacing SG/PLS profile is checked by R, Python
and WASM readers; the additional n4m preprocessing below is checked by R and
the full Python `nirs4all` parser, with Core/WASM qualification still open.
Unsupported settings fail rather than being dropped. This exports a recipe,
not a trained model.

Thirteen native affine regressions have explicit R↔Python recipe aliases:
`n4m.Ridge`, `n4m.RidgePLS`, `n4m.RobustPLS`, `n4m.CPPLS`,
`n4m.SparseSIMPLS`, `n4m.ECR`, `n4m.ContinuumRegression`, `n4m.MIRPLS`,
`n4m.FusedSparsePLS`, `n4m.BaggingPLS`, `n4m.BoostingPLS`,
`n4m.RandomSubspacePLS` and `n4m.NPLS`.
Their JSON/YAML definitions fit and predict on held-out samples through the
same n4m kernels in both languages. Deterministic fits have independent
frozen numerical oracles; seeded BaggingPLS and RandomSubspacePLS are checked
for same-platform Python/R agreement and repeatability. Their C++
`uniform_int_distribution`/`shuffle` draws can differ between standard
libraries, so identical seeds do not yet promise identical *retraining*
across operating systems. An exported trained N4MM model replays its fixed
coefficients without drawing again. The alias defaults make Ridge's X scaling
and the robust/Ridge-PLS settings explicit; using similarly named host classes
without these settings
does not guarantee parity. `nirs4all_run_portable_pipeline()` runs these names in
Core, with the same defaults. Trained-state transfer is separate
from this level-1 recipe support and is not implied by this paragraph.

R additionally supports `n4m.MBPLS` with required `block_sizes`, at least
two positive integer block widths summing to the feature count after
preprocessing. Its recipe uses the low-level Methods NIPALS kernel with
centered X/Y and `scale_x = scale_y = FALSE`. The native fit returns
original-scale coefficients and a separate intercept; held-out prediction
is `X %*% coefficients + intercept`. The Python
`pls4all.sklearn.MBPLSRegression` class scales X and not Y by default, so its
default fit is a different recipe. The R JSON/YAML and v5 trained envelopes
carry the block layout for refitting; the N4MM model carries affine prediction
only and cannot attest the fit algorithm or block layout. Cross-language
refitting requires a Python shared reader with the matching `n4m.MBPLS`
alias and unscaled Methods configuration.

For an R-specific JSON/YAML recipe, use `scope = "r_native"` and
`nirs4all_r_pipeline_from_recipe()`. The closed model aliases cover regression
and classification forests via `ranger`, Gaussian elastic-net via `glmnet`,
and CPU MLPs via R `torch`; the same n4m preprocessing and feature-branch
syntax can precede them. For example:

```r
recipe <- nirs4all_export_pipeline(
  nirs4all_pipeline(list(nirs4all_snv(ddof = 1L)),
                   nirs4all_ranger(num.trees = 200L, seed = 7L)),
  format = "yaml", scope = "r_native")
fitted <- nirs4all_fit(nirs4all_r_pipeline_from_recipe(recipe), X, y)
```

These `r.*` aliases deliberately remain R-only: they neither convert a
scikit-learn pipeline nor transfer fitted `ranger`/`glmnet`/`torch` binaries.
The default cross-language export remains restricted to qualified n4m recipes.

The R reader also imports Python-style `branch` → `merge: features` recipes
with n4m-only preprocessing branches. For branches containing only default
SNV/SG, the R exporter emits the named Python feature-merge syntax; Python's
topology analyzer recognizes it. This branch export has **not** yet been
qualified by the Core/WASM portable readers, unlike the flat profile above.

For the exact default SNV → Savitzky-Golay smoothing → SIMPLS profile,
`nirs4all_fit()` now embeds preprocessing in the native N4MM format-2/3 model.
`nirs4all_export_native_model()` returns that fitted state as raw bytes;
`nirs4all_import_native_model()` accepts that JSON/YAML recipe or an R
pipeline, validates its native descriptor and predicts directly on raw
spectra. A strict test
fits in R and predicts in a fresh Python process, then fits via Python n4m
and predicts in R, with numerical equality. Other preprocessor combinations
still use R-owned fit state and are refused by this raw-N4MM export API.
For n4m PLS regression and sparse PLS-DA classification pipelines covered by
the portable recipe,
`nirs4all_export_trained_pipeline()` writes a bounded JSON envelope with the
recipe, fitted MSC/EMSC references (including feature-merge branches), and an
exact hash-checked N4MM model. The classification envelope additionally carries
ordered class labels and native affine decision scores. R imports it with
`nirs4all_import_trained_pipeline()`; full Python `nirs4all` imports it with
`PortableN4MTrainedPipeline.from_json(...)` and can fit a fresh Methods model
via `.retrain(X, y)`. Python can also create the same envelope with
`PortableN4MTrainedPipeline.fit_recipe(recipe, X, y).to_json(...)`, which R
imports. Held-out PLS predictions from both directions agree for plain,
stateless, stateful, embedded and branch profiles. Sparse PLS-DA classification
has been tested in both directions for plain, SNV and MSC profiles, including
retraining. This is **not** a DAG-ML Archive V2/V3 package and does not cover
arbitrary native methods or non-n4m controllers. See
[`docs/PORTABLE_TRAINED_PIPELINES.md`](docs/PORTABLE_TRAINED_PIPELINES.md) for
the exact envelope boundary and validation guarantees.
The RDS bundle remains R-specific.

The former core R upstream accessors are also available here:
`nirs4all_upstreams()`, `nirs4all_require()`, `formats()`, `methods()`,
`dag_ml()` and the DAG-ML local implementation registry delegate to their
owning packages. Missing optional domains fail explicitly.

The Rust `nirs4all-formats` registry owns file decoding. Files with different
axes, multidimensional signals, missing targets or duplicate sample IDs are
not silently coerced into a training matrix. The converter retains per-record
provenance when the installed `nirs4allformats` version supplies it; older
releases expose it only through `nirs4allformats_open_records()`.

```r
library(nirs4all)
X <- matrix(rnorm(160), 16, 10)
y <- 1 + X[, 2] - 0.5 * X[, 5]
pipeline <- nirs4all_pipeline(
  steps = list(nirs4all_snv(), nirs4all_savgol(5)),
  learner = nirs4all_pls(n_components = 2)
)
fit <- nirs4all_fit(pipeline, X, y)
predictions <- predict(fit, X)
nirs4all_save(fit, "model.rds")
```

`nirs4all_preprocess(fit, X)` returns the matrix that the fitted learner
receives for `X` (fitted preprocessing and feature selection, without the
learner), with the same row order and row names. The owner of the fitted state
computes it: n4m's role-pipeline transform for `nirs4all_fit_role_recipe()`
results and imported v8 envelopes, and the fitted legacy or native N4MP step
states otherwise. The exact default SNV → Savitzky-Golay → SIMPLS profile
above runs its preprocessing inside the native model, so its preprocessing
output is not available and the call is refused.

With `dagml` and a matching `dag-ml-cli` installed, the same pipeline can
delegate folds, OOF evidence, refit and replay to DAG-ML:

```r
outcome <- nirs4all_dag_cv_refit_predict(
  pipeline, X, y, folds = 4,
  cli = "/path/to/dag-ml-cli"
)
outcome$fit_cv_result_count
outcome$replay_prediction_blocks
```

Generated DAG and archive adapter launchers use the current R installation
with `--vanilla` and the creating session's library search order. Configure
trusted libraries before creating an adapter. Changes to `R_LIBS`,
`R_LIBS_USER`, `R_LIBS_SITE`, startup profiles or environment files at
invocation do not select a different package library. Launchers contain
machine-local paths. Recreate them after moving installations. This assumes
a trusted creating session and unchanged installed packages.

For classification, use factor or character labels with the native
`nirs4all_sparse_pls_da()` controller, the optional `ranger` probability
forest, a `parsnip` classification specification with
an explicit engine, or an untrained `mlr3` `LearnerClassif` supporting
probabilities. Optional `torch` CPU MLP and custom-module classification
controllers use cross-entropy and softmax probabilities. The local API returns factors and a probability matrix whose
columns follow the training class order. DAG-ML encodes those
classes as stable numeric labels, validates probabilities in each CV fold,
selects variants by OOF accuracy, and restores factor labels for local
external inference. Every training fold must contain every class; the R
frontend rejects a fold assignment that violates this requirement.
The sparse PLS-DA controller fits through `n4m`, accepts the portable
`n4m.SparsePLSDA` JSON/YAML model alias, and matches the Python n4m decision
scores on unseen samples. Its softmax outputs are **not calibrated
probabilities**; they are only a DAG-compatible normalization of class scores.
Its decision-score predictor is now an N4MM affine payload inside either a
local RDS bundle or the bounded cross-language trained envelope. Neither is a
DAG-ML Archive V2/V3 package; its softmax remains uncalibrated.
The bounded `nirs4all_run_portable_pipeline()` reader can execute such a
recipe on categorical R data, including a `nirs4all-formats` dataset, and
select a component variant by accuracy. Numeric Python-style class codes are
accepted by this recipe runner and returned unchanged in type. This alias has
not yet been qualified
in the Python/Core/WASM pipeline readers, so the recipe is not currently a
proven level-1 cross-language classifier.

```r
X <- as.matrix(iris[, 1:4])
y <- iris$Species
classifier <- nirs4all_pipeline(
  list(nirs4all_snv()),
  nirs4all_ranger_classifier(num.trees = 200, seed = 7)
)
fit <- nirs4all_fit(classifier, X, y)
labels <- nirs4all_predict(fit, X)
probabilities <- nirs4all_predict_proba(fit, X)
outcome <- nirs4all_dag_cv_refit_predict(classifier, X, y,
  folds = 4, split_steps = TRUE, cli = "/path/to/dag-ml-cli")
new_labels <- nirs4all_dag_predict(outcome, X[1:3, , drop = FALSE])
```

The `ranger`, `parsnip` and `mlr3` models are RDS sidecars, not
cross-language trained-model formats. Their JSON/YAML aliases and trained
artifacts are not yet portable to Python or WASM. For example, the two
framework controllers can replace the `ranger` learner above:

```r
tidymodels_learner <- nirs4all_parsnip_classifier(
  parsnip::set_engine(parsnip::decision_tree(mode = "classification"), "rpart")
)
mlr3_learner <- nirs4all_mlr3_classifier(
  mlr3::lrn("classif.rpart", cp = 0)
)
```

For repeated samples, batches or sites, pass aligned `group_ids`, as text or
as a factor. A sample or group ID is any text of 1 to 128 characters, not blank,
without control characters. The R
frontend assigns whole groups to folds deterministically; DAG-ML validates
group boundaries before fitting. Named group IDs must match `sample_ids`
exactly, and there must be at least one distinct group per fold:

```r
outcome <- nirs4all_dag_cv_refit_predict(
  pipeline, X, y, folds = 4,
  sample_ids = rownames(X), group_ids = batch_id,
  cli = "/path/to/dag-ml-cli"
)
```

Pass a named list to compare complete preprocessing/learner pipelines on the
same folds. DAG-ML ranks their OOF RMSE and refits only the winner:

```r
candidates <- list(
  pls2 = nirs4all_pipeline(list(nirs4all_snv()), nirs4all_pls(2)),
  pls4 = nirs4all_pipeline(list(nirs4all_snv()), nirs4all_pls(4))
)
outcome <- nirs4all_dag_cv_refit_predict(candidates, X, y,
                                        cli = "/path/to/dag-ml-cli")
outcome$bundle$selected_variant_id
outcome$bundle$metadata$variant_catalog
```

Set `split_steps = TRUE` to execute each preprocessing step as its own DAG-ML
transform node. Fixed candidates may use different n4m steps and learners,
provided they have the same number of preprocessing steps:

```r
candidates <- list(
  snv_pls = nirs4all_pipeline(list(nirs4all_snv()), nirs4all_pls(2)),
  msc_pls = nirs4all_pipeline(list(nirs4all_msc()), nirs4all_pls(3))
)
outcome <- nirs4all_dag_cv_refit_predict(candidates, X, y,
  split_steps = TRUE, cli = "/path/to/dag-ml-cli")
```

The R process adapters exchange fold-scoped matrices locally. Eligible
native-only n4m refits (plain PLS, embedded SNV→SG→PLS, or an affine
MethodResult without external preprocessing) now carry N4MM bytes in the
DAG-ML bundle rather than an RDS model sidecar. Python can consume those
same model bytes. This is still not a full interlanguage training archive:
the DAG plan, recipe, data identities, and retraining contract need a portable
Archive V2/V3 package. Other controllers remain RDS-backed.

To combine two feature views, `nirs4all_concat()` fits each named branch on
the same training rows, then concatenates its output columns before the
learner. With `split_steps = TRUE`, DAG-ML runs each branch step and the join
as separate nodes. A concat can follow and precede other n4m preprocessing
steps within one pipeline; fixed-candidate variants containing a concat are
not yet supported:

```r
pipeline <- nirs4all_pipeline(
  list(nirs4all_spa(profile = "auswahl_0_9", top_k = 6L, n_components = 2L),
       nirs4all_concat(list(
         scatter = list(nirs4all_msc(), nirs4all_detrend(1)),
         normalized = list(nirs4all_snv())
       )),
       nirs4all_snv()),
  nirs4all_pls(2)
)
outcome <- nirs4all_dag_cv_refit_predict(pipeline, X, y,
  split_steps = TRUE, cli = "/path/to/dag-ml-cli")
```

Use `nirs4all_dag_predict(outcome, new_X)` for independent samples after the
refit. It verifies the winning model and transform artifacts' SHA-256
fingerprints before loading them and enforces the model's training feature
order. A native-only raw bundle predicts after transfer to a fresh R process
without its original `workdir`. RDS-backed pipelines require their trusted
sidecars. Prediction runs locally and leaves the campaign scores unchanged.

For a packaged `mlr3` regression winner fitted with R SDK 0.11.1 or later,
use `nirs4all_dag_export(outcome, "winner.n4a")` to move the predictor to
another trusted R installation. The [two-band learner example](docs/examples/packaged-learner/README.md)
checks validation predictions, removes the training directory and reopens
the archive with fitting disabled. The archive requires the recorded R
platform and package versions. Core can inspect it without running R code.

For train-fitted column normalization, use the optional `recipes` package
(tested with 1.3.1) and declare the full, ordered predictor schema:

```r
X <- cbind(ref = c(1, 2, 1.3, 1.4, 1.6, 1.7),
           sample = c(0.7, 1.1, 1.4, 0.6, 1.5, 1.4))
y <- c(3, 5.3, 1.5, 5.2, 2.6, 3.3)
pipe <- nirs4all_pipeline(
  steps = list(nirs4all_recipes_normalize(c("ref", "sample"))),
  learner = nirs4all_mlr3(mlr3::lrn("regr.rpart", minsplit = 2L))
)
fit <- nirs4all_fit(pipe, X, y)
nirs4all_predict(fit, X[c(5, 2), ])
outcome <- nirs4all_dag_cv_refit_predict(pipe, X, y, folds = 3L,
                                        split_steps = FALSE)
archive <- nirs4all_dag_export(outcome, "normalized.n4a")
nirs4all_dag_inspect(archive$path)$refit$runtime$packages$recipes
```

Each fold fits `recipes::step_normalize()` on its training rows and applies
that fitted state to its validation rows. The refit learns a new state on
the refit cohort. Configured train-only augmentations run before the recipe
is fitted, so its estimates include the effects of those augmentations.
At both fit and prediction, the columns must match the
declared names and order. Pass predictors in `X` and targets separately
in `y`. Arbitrary recipe objects, selectors and roles are unsupported.
The R replay archive records the training worker's `recipes` version.
Import requires the trusted archive SHA-256 and the recorded runtime.
This preprocessing uses an R sidecar and requires `split_steps = FALSE`.

This is a fixed candidate grid, not nested CV or adaptive hyperparameter
search. Its selected OOF score is optimistic if reported as an unbiased
generalization estimate; use independent outer validation for that purpose.

The CLI and `dagml` are still external development dependencies; the package
does not install either automatically. The replay in this path uses the
training cohort, so its predictions are **not** an independent test score.
The returned `workdir` contains the native contracts and any host sidecars;
pass an explicit persistent `workdir` when an RDS-backed pipeline must
survive the current R session. Native-only N4MM bytes are inside the bundle.
The adapter reads a trusted RDS data sidecar; do not run it on untrusted files.
Set `NIRS4ALL_REQUIRE_DAG_PARITY=1` and `NIRS4ALL_DAGML_CLI=/absolute/path`
when running the package tests to require native CV/OOF/refit/replay checks.
The R tests never start Python. Numerical results are compared with formulas
written in base R (`tests/helpers/reference_models.R`) and with R packages.
Pipelines trained in Python are read from `tests/fixtures/trained_pipelines.json`.

`nirs4all_n4m_method()` exposes fifteen cross-language-qualified native
linear MethodResult regressors:
ridge, ridge-PLS, robust PLS, CPPLS, sparse SIMPLS, ECR, continuum regression,
MIR-PLS, fused sparse PLS, bagging PLS, boosting PLS, random-subspace PLS,
N-PLS, MB-PLS, and group-sparse PLS. N-PLS requires explicit positive `mode_j` and `mode_k` with
`mode_j * mode_k` equal to the feature width after preprocessing.
MB-PLS requires an explicit positive integer `block_sizes` vector summing to
that width.
One further native regressor is available locally in R:
`nirs4all_n4m_method("di_pls", ..., params = list(X_target = ...))` for
target-domain adaptation. `nirs4all_group_sparse_pls()` takes an explicit
feature-group assignment and coefficient penalty. Its JSON/YAML recipe uses
`n4m.GroupSparsePLS` with `n_components`, positional `group_assignment`, and
`group_lambda`. Group IDs refer to the
columns reaching the learner, after preprocessing. Native transformations
such as SNV may drop column names; use positional IDs in that case.
Group-sparse PLS applies
post-SIMPLS group shrinkage to predictive coefficients; it is not
`sgPLS::gPLS`. For both methods, RDS and DAG-ML CV/OOF/refit/replay work;
an N4MM affine export preserves prediction, but it does not attest the fitting
inputs. DI-PLS has no qualified cross-language recipe.
Because an earlier n4m development build exposed a no-op group penalty under
the same package version, the first GroupSparsePLS fit checks the native
coefficient-shrinkage behavior and refuses that defective build.
These use `n4m` for fitting. Their R bundles now contain a
portable N4MM affine predictor, and a preprocessing-free fit can be exported
as N4MM for Python/R inference. That artifact attests the fitted affine
prediction, not the original fitting method, its hyperparameters, or a
retrainable pipeline; export the recipe separately. A MethodResult fit with
R preprocessing can still be saved and replayed in R, but its bare N4MM
export is rejected because it would omit the preprocessing. `nirs4all_lm()`
uses base R.
`nirs4all_ranger()` and
`nirs4all_glmnet(lambda, alpha)` are optional random-forest and
regularized-regression controllers. `nirs4all_parsnip(spec)` accepts an
engine-selected `parsnip` regression model, widening the R backend surface
without copying engine implementations. `nirs4all_mlr3(learner)` accepts an
untrained `mlr3` regression learner, clones it independently for every fit,
and uses DAG-ML rather than `mlr3` for CV/OOF/refit. A user-defined controller can be
provided with `nirs4all_controller(fit, predict, name)`; its state is R-only.
The `parsnip`, `mlr3` and user-defined controllers have an argument `seed`, 1 by
default. Their fits do not depend on a `set.seed()` of your session, and your
random state is the same after a fit.
The `n4m` PLS model is saved as portable N4MM bytes inside the RDS bundle.
Methods 1.3.7 and later export fitted PLS as N4MM format 3, including
component-resolution state and the embedded preprocessing when present.
Legacy plain SIMPLS format 1 and embedded SNV → SG → SIMPLS format 2
remain readable. Reading format 3 requires Methods 1.3.7 or newer; older
native installations retain their format 1/2 support. Both profiles have fresh-process
R↔Python prediction tests. Other pipelines still leave R preprocessing
outside the model. The separate recipe is required to retrain, and plain PLS N4MM
does not expose scaling flags for independent recipe verification.
`parsnip` and `mlr3` fitted states remain R-specific, as do custom-controller
code and state.
For portable n4m recipes, `nirs4all_expand_portable_pipelines()` is a no-fit
operation: the Core `portable-pipeline-expand` command (a `nirs4all-core-archive`
build that provides it; pass `core_cli` or set `NIRS4ALL_CORE_CLI`, no Methods
library, no local fallback) expands the bounded Python `_or_`/`_cartesian_`
generators and PLS component ranges, and R builds the named R pipelines
(`variant_0001`, ...) from the returned concrete definitions. These can be passed to
`nirs4all_dag_cv_refit_predict()` for native OOF selection; generator modifiers,
other operators, and general DAG branch/stacking constructs still fail
explicitly; the feature-only branch/merge form above is the bounded exception.
The R JSON/YAML reader and exporter resolve `n4m.LSNV`, `n4m.RNV`,
`n4m.AreaNormalization`, `n4m.Detrend`, `n4m.MSC` and `n4m.EMSC` through the
native Methods binding. Exported recipes have been parsed and executed in the
full Python `nirs4all` step parser with its n4m-backed aliases, including
stateful MSC/EMSC fitted on training rows only; predictions match R. Core/WASM
qualification of these additional aliases is still pending. Recipe export does
not include fitted state; use a native N4MM bundle for a supported trained
model, and preserve external fitted preprocessing separately.
`nirs4all_torch_mlp()` provides an optional CPU neural-network regressor
through the R `torch` runtime. `nirs4all_torch_module(builder, name)` accepts
a self-contained builder for a custom `nn_module` mapping `N × p` inputs to
`N × 1` regression outputs. DAG-ML invokes a fresh module for each fold and
stores the builder behind a validated R-specific specification fingerprint.
The corresponding `nirs4all_torch_mlp_classifier()` and
`nirs4all_torch_module_classifier(builder, name)` controllers accept factor
targets; a classification builder receives both the feature and class counts
and emits `N × classes` raw logits. Fold-local OOF and fresh-process replay
are tested. Torch modules are saved with `torch`'s own serializer inside the RDS bundle;
they are R-specific and not ONNX exports or portable Python weights.
Custom controllers may capture non-serializable R state; their bundles are
only reliable when the controller author has tested a fresh-process load.

The optional `nirs4all_xgboost()` and `nirs4all_xgboost_classifier()`
controllers fit CPU XGBoost boosters per training fold. The following
example requires the R package `xgboost` and the DAG CLI.

```r
pipeline <- nirs4all_pipeline(
  list(nirs4all_snv()),
  nirs4all_xgboost_classifier(nrounds = 80, max_depth = 3,
                              eta = 0.1, seed = 7, nthread = 1)
)
fit <- nirs4all_fit(pipeline, X, factor(y))
probabilities <- nirs4all_predict_proba(fit, X)
outcome <- nirs4all_dag_cv_refit_predict(pipeline, X, factor(y), folds = 5)
new_labels <- nirs4all_dag_predict(outcome, new_X)
```

Multiclass probabilities have one row per sample and one column per
training factor level. With XGBoost before 2.1, the controller sets the
R seed during training and restores the caller's RNG state. Newer bindings
accept the seed directly. For reproducible runs keep the XGBoost version
and thread count fixed.

The fitted booster is saved as XGBoost model bytes inside the R sidecar.
This provides RDS replay with the XGBoost runtime installed; it does not add
XGBoost to the cross-language N4MM or JSON/YAML recipe subset.
When feature names exist, prediction requires their exact training order; when
both row names and target names exist, fitting requires exact sample alignment.
Unnamed data are treated positionally. The package test suite always compares
all four portable Python examples (SNV, Savitzky-Golay, Kennard-Stone, and a
PLS component sweep) against a vendored Python oracle. This tests the n4m
numerical path. A second frozen Python `n4m` oracle checks six MethodResult
regressors, including solver-sensitive CPPLS, ridge-PLS and continuum
regression. A separate strict test checks native DAG-ML execution with
PLS, `n4m` ridge/CPPLS, `lm`, `ranger`, `glmnet`, `parsnip`, `mlr3` and two R `torch` architectures against manual
fold-local fits. It also checks a five-candidate PLS sweep against manual
fold-local OOF calculations and the selected refit, plus cross-family
selection among `n4m` PLS/ridge and `ranger`. Grouped CV is tested against
manual group-exclusive fold fits, including a tampered group-ID rejection.
External predictions are checked
against independent full-data fits.
Neither test qualifies arbitrary n4m compositions or complex DAG graphs.

Current missing product gates are documented in
[`dag-ml/docs/migration-nirs4all/R_BINDING_PARITY_AND_INTEROP.md`](https://github.com/GBeurier/dag-ml/blob/main/docs/migration-nirs4all/R_BINDING_PARITY_AND_INTEROP.md).

Native Core N4a V1 package replay (Package schema 2 predictor / 3 refit) is exposed through native executables:

```r
archive <- nirs4all_core_archive("trained.n4a")
adapter <- nirs4all_core_multimodal_adapter(
  current_sources, current_operators, current_node_params, source_ids,
  expected_producer_manifest, independently_installed_manifest
)
prediction <- nirs4all_core_archive_predict(
  archive, "signed-prediction-request.json", "current-prediction-envelopes.json",
  adapter, "independently-installed-manifests.json"
)
```

Use the selected `nirs4all-core-archive` 0.11 series, `dag-ml-cli` 0.13 series
and R `n4m` 1.11 series for this optional replay route. Core validates
the V1 container, resolves the entrypoint and passes the selected signed package bytes to DAG-ML; DAG-ML hydrates
the state, schedules PREDICT and releases it through the persistent R process
protocol. No Python interpreter is used. The installed raw adapter covers the
closed U07 four-source scaler/tensor-PCA/mixed-column plus native Ridge profile
with explicit fixed shapes. Other compatible installed process adapters can
be supplied. Requests and current prediction envelopes are explicit native
contracts; archive contents do not establish controller trust. This POSIX route
refuses fitting, HPO, target access and host sidecars, and rechecks the opened
archive's original SHA before replay. Historical Python joblib bundles are a
different archive family and are not accepted by this API.

For N4MM, N4ME and RolePipeline packages produced by native Methods controllers,
use the direct route, with the independently verified library identity:

```r
prediction <- nirs4all_core_archive_predict_methods(
  archive, "signed-prediction-request.json", "current-prediction-envelopes.json",
  "current-methods-inputs.json", methods_library = "/installed/lib/libn4m.so",
  methods_library_sha256 = verified_methods_sha256
)
```

This calls the existing Core Package 2/3 replay and native Methods controllers. It
requires no user-written adapter and preserves the package's controller identity.
Each numerical input declares its ordered sample IDs, matrix `x` and target names;
target values `y` are refused. Core checks the exact loaded library snapshot and
ABI, DAG-ML validates and schedules PREDICT, and Methods owns the numerical state.

### Native catalog requests

Set `NIRS4ALL_CORE_CLI` and `N4M_LIBRARY_PATH` to matching builds of the
Core archive executable and Methods. The installed R SDK uses the Core
manifest for catalog discovery. For example, given an IO dataset record in the
file `train.json` and a named list of weights indexed by sample ID, run

```r
dataset <- nirs4all_dataset("train.json")
step <- list(method_id = "models.regularized.weighted_pls", role = "regressor",
             params = list(n_components = 2L),
             fit_inputs = list(sample_weight = list(metadata = "weight")))
model <- nirs4all_run_pipeline(dataset,
  list(steps = list(step), candidates = list(list())),
  operands = list(metadata = list(weight = weights)))
```

DAG schedules the folds. Core joins the weights to the training identities
and refuses missing rows. Supply new operands to `nirs4all_pipeline_retrain`.
For a stack, pass the Core recipe with its ordered `bases`. For a retained-row
artifact, set `allow_training_rows_in_artifact` on the step only when authorized.
Use `nirs4all_run_procedure_charts` with the library digest in
`N4M_EXPECTED_LIBRARY_SHA256` for typed procedures and chart packages.
Use `nirs4all_run_numerical_procedure` for dedicated analysis requests, with
`list(1)` where a request wants a list of one value.
See `?nirs4all_run_pipeline`, `tests/catalog-native.R` (charts) and
`tests/testthat/test-numerical-procedure.R` for details.
