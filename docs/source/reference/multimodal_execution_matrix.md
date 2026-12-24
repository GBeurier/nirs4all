# Public execution matrix

The Python SDK 1.11 series uses Core 0.11, DAG-ML 0.13, DAG-ML-Data 0.3,
IO 0.8, Formats 0.5 and Methods 1.11. See {ref}`native-runtime-setup` for
native executables and the [workspace guide](workspace.md#run-a-mixed-regression-dag-in-a-native-project)
for the optional R 0.12 host.

`Existing` and `New` describe when the routes entered the matrix.
`Refused` means execution stops without retrying another engine. Each row has
its own contract. Check the named witnesses before combining features.

## Installed release checks

- The [1.9.0 release](https://github.com/GBeurier/nirs4all/actions/runs/50474614634)
  matched the qualified Python wheel. Its [coordinated rebuild](https://github.com/GBeurier/nirs4all-ecosystem/actions/runs/50459138356)
  passed all 1,698 parity cases. Recheck earlier conformal intervals if the
  order or identity of calibration predictions could differ from the selected rows.
  See the [calibration contract](pipeline_keywords.md#calibration-row-identity).
- The [1.8.0 package workflow](https://github.com/GBeurier/nirs4all/actions/runs/50360817506)
  compared the wheel hash with the qualified build and checked a fresh PyPI
  installation. The [macOS check](https://github.com/GBeurier/nirs4all/actions/runs/50358751513)
  covered package imports, dependency versions and native ABI.
- The Linux CPU mixed regression checks used CPython 3.11 and 3.12 and R 4.3
  and 4.4. The four installations produced independent model outputs.
  Restoring their locks into an empty cache reproduced predictions without
  fitting. Explicit retraining reproduced the selected package, 48 reports
  and 16 validation and test blocks. The two-language nested stack is a
  separate case. Mixed search, stacking all four outputs and GPU workers
  are outside this result.
- On Windows 11 with CPython 3.13 the installed SDK replayed a classifier
  with overlapping folds. A separate Core client read the Linux workspace
  backup. These checks do not qualify mixed worker execution on Windows.
- Browser, Node and R use their own distribution and test procedures.
  Verify the exact installed dependency set before claiming an exchange
  between clients.

## Python training and replay

Unless stated otherwise, these routes use `nirs4all.run(..., engine="dag-ml")`.
Python estimator archives require a trusted producer and the recorded Python
dependencies. They do not become R/WASM models by using the `.n4a` extension.

| Public journey | Code status | Supported contract and explicit boundary | Regression or new integration witnesses |
| --- | --- | --- | --- |
| Simple NIRS regression, CV or full training | Existing | Dense array/dict/directory inputs, fold-local transforms, native scores and captured replay. Explicit engine selection stays strict. | `test_general_dag_run.py`, `test_full_train_dag_run.py`, `test_general_dag_replay.py` |
| Parallel branches and concatenated features | Existing | Declared branches and source layout; export retains the fitted transforms and exact concatenation order. Unconsumed merge options and ambiguous flat replay are refused. | `test_source_concat_public.py`, `test_named_dag_stacking.py` |
| Complete multisource early/intermediate fusion | Existing | Typed signal/image/series/metadata sources keep their dimensions until each encoder. Train/Test and groups remain explicit; unknown IDs, changed units/axes or incompatible dimensions fail. | `test_multimodal_dagml.py`, `test_multimodal_targets.py` |
| Operator/parameter generators | Existing; new `by_source` capture route | Native enumeration and selection. Captured `by_source` operator choices preserve per-source producer identities. Mixing operator and parameter generation in that new capture route is refused. | `test_attested_by_source_packages.py`; generator parity cases |
| Ranked `by_source` selection, Python or CLI | New | Original native ranking, a signed requested rank and a real CV/REFIT capture for each rank. Repeated CV work is intentional. Dynamic HPO-study top-k is refused. | `test_attested_by_source_packages.py` |
| Feature/sample augmentation on supported dense pipelines | Existing | Train-only augmentation and repetition/origin lineage; feature `extend`, `add` and `replace` retain their replay layout. This does not enable augmentation of named Torch inputs or partial-source late stacks. | `test_repeated_feature_augmentation.py`, `test_dagml_cv_augmented_train_view.py`, `test_dagml_full_train_augmentation.py` |
| Prediction stacking | Existing | Native inner OOF joins and learned meta-model, with genuine group/fold scopes. Training predictions cannot silently replace OOF features. | `test_source_stacking_native.py`, `test_resampled_dag_stacking.py`, `test_dagml_shared_stacking.py` |
| Target transformations | Existing | Target transforms remain fold-local and captured for replay on supported complete-data routes. Separate target-transform steps are refused by the new partial late and experimental-unit profiles. | `test_general_dag_run.py`, `test_residual_target_preprocessing.py` |
| Partial-source early/intermediate fusion | Existing | Explicit `zero_with_indicator`, per-source presence and optional `per_target` regression. Encoders fit only present/observed rows; target values are never imputed. | `test_multimodal_missing_sources.py`, `test_multimodal_partial_targets.py` |
| Partial-source late regression/classification | New | Two to four branches, true inner OOF, one learned fusion model, global stack HPO, complete mono-target classification or per-target regression. Classes must remain available in each fitting scope. Branch-local HPO, mixed task types and partial class labels are refused. | `test_multimodal_late_partial.py`, `test_incomplete_source_stacking_execution.py` |
| Upstream preprocessing before partial `by_source` | New | Ordinary reconstructible X transforms are cloned per source and fitted inside each native source/target training intersection. Whole-stack HPO addresses the expanded chain; selected REFIT and replay apply it once. Global-fit/transfer/structured operations stay refused. Experimental units require explicit weighted support in every upstream and branch component before compilation/ask. | `test_incomplete_source_stacking_upstream.py`; `test_source_stacking_upstream.py` (unit) |
| Late archive capture and cold prediction | New | Exact REFIT components, masks, vocabularies and per-target row identities; target-free prediction can omit an entire declared source. Original native artifact identities and serialized-file hashes are checked separately before unpickling. | `test_multimodal_late_missing_export.py`, `test_attested_by_source_packages.py` |
| Ragged series via `RaggedSeriesEncoder(n4m.roles.RaggedSummary(...))` | Existing; new domain constraints | Packed variable lengths, fixed channels; explicit minimum length and inclusive channel bounds are checked at fit and predict. No implicit interpolation, clipping or padding; time coordinates do not weight the summary. | `test_multimodal_series_domain.py`; official U12 |
| Independent experimental units | New | Explicit unit/repetition identities, native scope-local equal-unit weights and unit-level scores, while OOF/predictions stay observation-level. Weighted sklearn components are required; no automatic substitution of split groups. | `test_multimodal_experimental_units.py` |
| Joint named Torch fusion | New | CPU, two to four complete numeric fixed-shape sources, raw axes passed to user `forward(**inputs)`, one complete numeric target, Adam/MSE, native CV/REFIT and Python replay. Ragged joint tensors, missing modalities, mixed metadata, other frameworks and portable Torch weights are outside this profile. | `test_named_torch_training.py`, `test_named_torch_nd.py` |
| Finite data provider | Existing | The provider supplies a bounded dataset/view under the native run/fold lifecycle. Prediction replay does not regenerate the training data. Infinite streams and checkpointed mid-epoch continuation are separate work. | `test_data_provider.py`, `test_data_provider_views_probe.py`; official U11/U12 |

The named files live under `tests/integration/api/`, except the augmentation and
residual-target parity witnesses under `tests/integration/parity/`. The
[multimodal guide](../user_guide/data/multimodal.md) gives input and model syntax;
[partial late fusion](../user_guide/data/multimodal_late_partial.md) describes its
mask and archive rules. See [pipeline keywords](pipeline_keywords.md) for the
established generator, branch and model-local tuning syntax.

## Mixed regression on Linux CPU

The experimental [mixed host](workspace.md#run-a-mixed-regression-dag-in-a-native-project)
accepts a fixed four-source Python Methods declaration, a separate R Ridge
on NIR and an optional grouped stack or installed controller. Its three
outer folds use disjoint groups. The stack builds each training feature
from inner out-of-fold predictions. Authorize the exact installations and
controller packages before execution. The retained training request and
matching data support explicit retraining. Fresh target-free prediction
loads the fitted states. Mixed parameter search and arbitrary host objects
are outside this profile.

## Internal process qualification

The POSIX CPU qualification uses a matching DAG-ML CLI and an explicitly
trusted Python installation. These adapters are internal. Public
`nirs4all.run` defaults are unchanged.

- `test_methods_process.py` compares the four-source U07 regression grid,
  validation and test predictions, scores and selected RAW bytes against the
  in-process run. Training requires one grouped, fully observed target named
  `y`. The worker checks source order, sample and group identity, fingerprints
  and the installed controller manifest. A separate target-free worker loads
  the package after the training directory has been deleted. It accepts
  hydration, PREDICT and release. The general Python adapter retains its
  separate trusted host-state contract.
- `test_methods_mixed_process.py` freezes that U07 winner and adds a
  separate R Ridge output on the NIR source in the same DAG. Each model
  sees three grouped folds over 36 training samples and a disjoint 12-row
  test cohort. The test checks 24 reports, both REFIT populations and
  predictions by ID for 12 fresh samples after cold RAW replay. This
  first case covers independent outputs. The second case fixes all three
  models independently of the grid winner and adds an R Methods Ridge
  meta-model. DAG supplies two group-disjoint inner folds per outer
  training population. Full REFIT uses 36 outer OOF rows. An independent
  sklearn calculation checks the 11 meta-model RMSE reports including
  both test ensembles, and all three reloaded outputs. The R regression
  roles standardize their features. The Python encoder recipe disables
  additional Ridge scaling. These cases require a CLI supporting
  repeated `--controller-adapter ID=PATH` and an installed R SDK with
  external test and nested OOF support. Set `NIRS4ALL_REQUIRE_MIXED_PROCESS=1`,
  `N4A_DAGML_CLI`, `RSCRIPT`, `R_LIBS_USER`, `NIRS4ALL_CORE_CLI`,
  `N4M_LIBRARY_PATH` and `N4M_LIB_PATH` for the matching CPU builds.
- `test_multimodal_hpo_cli_parity.py` compares serial Sobol search over one
  continuous parameter, without pruning. It extends a two-trial run to three
  trials and checks the winner and REFIT predictions. A stale DAG checkpoint
  cannot resume against a different optimizer state.

The RAW test requires `execute-training` to preserve the signed
`portable_required` policy and emit `native_portable` bindings. The original
DAG-ML 0.10.0 CLI emitted host-sidecar bindings for that request.

## Native portability

| Public journey | Code status | Boundary |
| --- | --- | --- |
| Methods Archive V2 and four-modality U07 replay | Existing | Real exported Methods states, native DAG scheduling and exact byte identities. Python/R/WASM role adapters have bounded supported recipes. |
| Native full-refit Archive V3 with N4ME states | New | A genuine new REFIT produces V3; DAG owns semantics and Core owns ZIP/inventory validation. `NativeMethodsRefitResult.from_package_json`, `export`, `load_archive` and `predict` expose the fitted child in Python. This does not add every N4ME method to `nirs4all.run(engine="native")`. |
| Native PLS RolePipeline in V3 | New | The persisted native controller and its selected recipe survive export/replay. Host Python/R wrappers cannot impersonate this controller. |
| Autonomous R ZIP replay | New | Public R APIs call native Core ZIP validation and DAG replay without Python. Direct Methods replay covers native Role V2/V3 and N4ME V3; the separate process adapter covers the explicit U07 recipe in V2. A process V3 route requires a genuine compatible producer and is not qualified by the direct Methods witnesses. |
| Web full-refit and prediction replay | New | Native DAG initial full-refit and replay operations schedule the browser controller. The fitted browser pipeline is an explicit JSON sidecar, not a native RAW model. Existing cross-validation preprocessing/branches remain host-controlled on native folds. |
| Web grouped folds and observation lineage | New | Explicit group/origin/repetition/augmentation roles pass from input metadata to DAG data. Native GroupKFold uses declared groups; missing identities or unsupported combinations are refused. |
| Torch/joblib in R or WASM, arbitrary mixed-language nodes | Refused | Deferred portability profiles; no conversion or host-runtime fallback is implied. |

When qualifying a new build, exercise independent numerical oracles,
unequal repetitions and leakage refusals, exact input-contract refusals, and
fresh-process replay with FIT/HPO disabled. Small deterministic multimodal
datasets used for these checks are test fixtures. The existing NIRS synthetic
generator remains a separate product feature.
