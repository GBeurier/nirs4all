# Pipeline Keywords Reference

Pipeline steps in nirs4all can be plain operators (class or instance) or **dict-wrapped steps** with special keywords that control how the operator is applied. This page documents the core workflow keywords and the versioned lifecycle vocabulary used for tuning, training, retraining, and conformal calibration.

## Quick Reference

| Keyword | Purpose |
|---------|---------|
| `model` | Define model step |
| `y_processing` | Target (y) scaling with automatic inverse during prediction |
| `tag` | Mark samples with a tag without removing them |
| `exclude` | Remove flagged samples from training |
| `branch` | Parallel sub-pipelines (duplication) or sample splitting (separation) |
| `merge` | Combine branch outputs |
| `sample_augmentation` | Data augmentation applied to training samples |
| `feature_augmentation` | Feature-level augmentation with multiple action modes |
| `concat_transform` | Concatenate features from multiple transforms |
| `rep_to_sources` | Convert repetition groups to multi-source format |
| `rep_to_pp` | Convert repetition groups to preprocessing pipelines |
| `name` | Name a pipeline step for display and identification |

---

## Words of the recipe language

DAG-ML publishes this list for every language. A run
accepts a `supported` word. An `alias` is another spelling of a word, which its text names. Only the
graph compiler of DAG-ML reads a `plan` word: a training recipe refuses it. The arguments of
`run`, `calibrate`, `predict` and `robustness` are not words of a recipe: see
{doc}`/reference/public_interfaces`.

```{keyword-effects}
```

(model-local-hpo-finetune-params)=
### Model-local HPO: `finetune_params`

`finetune_params` is the historical spelling for **model-local hyperparameter
optimization**. It does not mean continuing from trained weights.

```python
{
    "model": PLSRegression(),
    "finetune_params": {
        "engine": "n4m",
        "sampler": "tpe",
        "eval_mode": "mean",
        "n_trials": 30,
        "model_params": {
            "n_components": ("int", 2, 30),
        },
    },
}
```

`run(engine="dag-ml")` supports both deterministic generation and model-local
adaptive search through the n4m or Optuna host adapter. DAG-ML owns the inner
folds, training-only preprocessing, scoring, selection and terminal refit;
the host optimizer supplies candidates. Each outer fold and refit has a
separate training scope. Neither path implicitly selects legacy execution.
This does not make continuing from trained weights or arbitrary full-graph
structure search available.

Development `main` also composes local Optuna/n4m search with global multimodal
`run(tuning=..., engine="dag-ml")` for a direct multimodal model or a `by_source`
base model. Global and local parameter paths must be disjoint, including
ancestor paths, forced parameters and local trial-training parameters. Each
native outer task selects local parameters using raw training-only source
buffers and fresh inner-fold preprocessing. Meta-model local search, generated
views, augmentation, joins, incomplete source/target cohorts and all-observation
fit policies remain refused in this composition. The narrower closed
`engine="native"` contract is unchanged. See
{doc}`nested multimodal search </user_guide/data/multimodal>` for an example.

The W2 native integration now has an internal
`nirs4all.pipeline.dagml.native_client` seam that can call the installed
`dag_ml.execute_training()` and `dag_ml.replay_loaded_predictor_package()`
bindings when they are available. The replay seam forwards the signed
`TrainingReplayRequest` unchanged, so the native DAG-ML package runtime owns the
`phase` semantics: `PREDICT` returns final bound predictions and `EXPLAIN`
returns explanation blocks, optionally with final bound predictions for the
requested output bindings.

The same boundary applies to DAG-ML D10 cache namespace proofs. If a native
training request, replay request, execution bundle or prediction-cache payload
contains `cache_namespace_fingerprints`, nirs4all forwards those fingerprints
unchanged to `dag_ml`; DAG-ML owns validation, handle derivation, persistent
payload naming and manifest exposure. There is no public nirs4all keyword that
edits this proof: changing the candidate, data identity, fold, trial or seed
must happen before the DAG-ML contract is signed.

Public `run(engine="dag-ml")` also lowers the
deterministic model-local subset of `finetune_params` to the existing native
DAG-ML generator path before routing:

```python
run(
    [
        roles.SNV(),
        KFold(n_splits=5, shuffle=True, random_state=42),
        {
            "model": PLSRegression(),
            "finetune_params": {
                "engine": "dag-ml",
                "metric": "rmse",
                "direction": "minimize",
                "model_params": {
                    "n_components": [5, 10, 15],
                    "scale": [True, False],
                },
            },
        },
    ],
    "dataset.csv",
    engine="dag-ml",
)
```

Accepted native `model_params` forms are:

- a plain JSON grid, lowered to step-level `_grid_`;
- a per-parameter `{"_range_": [start, stop, step]}` list form;
- a per-parameter `{"_log_range_": [start, stop, count]}` list form.

For deterministic lowering, `metric` selects the native DAG-ML selection
metric. This profile accepts the metrics supported by both native
selection surfaces without implicit fallback: `rmse` for regression and
`accuracy`/`balanced_accuracy` for classification. `direction` must agree with
that metric's native objective (`rmse` minimizes;
`accuracy`/`balanced_accuracy` maximize). Direction overrides that contradict
the metric are rejected rather than silently inverted. Broader core/training
metrics (`mse`, `mae`, `r2`) remain internal training-contract work until CLI
and in-process public selection metric parity is closed. Adaptive keys such as
`n_trials`, `sampler`, `pruner`, phases, and `engine="n4m"`/`"optuna"` are known
model-local HPO controls. The DAG-ML host Optuna and n4m profiles support
`n_trials`, `sampler` (including the `sample` alias),
`single`/`grouped`/`individual`, `best`/`mean`, and supported estimator controls
in trial-fit `train_params`; deterministic lowering remains a separate
grid/range profile. Both host adapters support native fold-score pruning.
Optuna additionally supports `n_jobs`, phased budgets and durable
`storage`/`study_name` with paired native checkpoints for `resume`.
The n4m adapter preserves its sequential model-local contract even when
`n_jobs` is supplied; it does not support these Optuna storage/resume keys.
This model-local API is separate from the full multimodal `tuning` API.

| `finetune_params` key | Lifecycle/effect | Optuna | n4m | DAG-ML |
| --- | --- | --- | --- | --- |
| `model_params` | Defines model-local candidate parameters; changing it changes candidates, selection and the final predictor, so existing calibration is stale. | Adaptive DSL supported. | Adaptive DSL supported. | Deterministic grids/ranges or adaptive host Optuna/n4m search. |
| `metric` | Selects trial ranking/selection metric; invalidates calibration if the selected predictor changes. | Supported. | Supported. | Deterministic: `rmse`, `accuracy`, `balanced_accuracy`; host search also supports `mse`, `mae`, `r2`. |
| `direction` | Selects minimize/maximize objective; invalidates calibration if winner changes. | Supported. | Supported. | Partial: must agree with the native metric objective. |
| `n_trials` | Sets adaptive trial budget and may change the winner. | Supported. | Supported. | Host Optuna/n4m; deterministic generation uses the grid/range candidate set. |
| `sampler` | Selects adaptive trial sequence and may change the winner. | Supported. | Partial: some names remap internally. | Host Optuna/n4m. |
| `pruner` | Selects adaptive pruning/early stopping and may change the winner. | Supported. | Partial: overlapping but not identical pruner vocabulary. | Host Optuna/n4m use native fold-score feedback; deterministic lowering rejects it. |
| `approach` | Controls fold search strategy and may change trial ranking/winner. | Supported. | Partial. | Deterministic: `grouped`; host Optuna/n4m: `single`, `grouped`, or `individual` with a fresh training-only search per outer fold and refit. |
| `eval_mode` | Aggregates trial scores and may change ranking/winner. | Partial. | Partial. | Deterministic: `mean`; host Optuna/n4m: `mean` (default) or `best` for grouped search. |
| `train_params` | Configures trial-fit kwargs, not terminal refit kwargs. | Supported. | Supported. | Host Optuna/n4m sample supported estimator controls; deterministic lowering rejects it. |

(execution-engine-versus-optimizer-engine)=
### Execution engine versus optimizer engine

The same token has two independent scopes:

- `run(engine="dag-ml" | "native")` selects the **pipeline execution backend**.
  With `engine=None`, the SDK uses `N4A_ENGINE` when set or selects a profile
  from the input contract.
- `finetune_params["engine"]` selects the **model-local HPO/generation
  driver**:
  - `"optuna"` or `"n4m"` request adaptive optimization;
  - `"dag-ml"` or `"grid"` request deterministic native DAG-ML generation over
    `model_params`.

The full-DAG `tuning["engine"]` also selects an HPO driver. It must never be
used as an alias for `run.engine`. Likewise, `finetune_params["engine"] =
"dag-ml"` does not switch the whole run to DAG-ML; it only declares that the
model-local search space is deterministic and can be represented as native
DAG-ML generators when the execution backend is already DAG-ML. Explicit and
ambient `legacy` and `dual` requests are refused.

(canonical-aliases)=
### Canonical aliases

New code, documentation, manifests, and Studio forms use:

- `finetune_params.engine="dag-ml"`; the old spelling `"dagml"`
  remains readable for the deterministic DAG-ML generation subset;
- `finetune_params.engine="n4m"`; the old spellings `"native"`, `"methods"`
  and `"libn4m"` select the n4m host adapter during migration;
- `sampler`; the old key `sample` remains readable during migration;
- `eval_mode="mean"`; the old value `"avg"` remains readable during migration.

Aliases are read-only compatibility inputs. Canonical exports must not emit
`dagml`, `native`, `methods`, `libn4m`, `sample`, or `avg`.

The current status is partial: the shared n4m objective adapter now passes
`sampler="grid"` to a native `GRID` enum when the installed bindings expose it,
and otherwise fails closed with an explicit enum error. Other n4m sampler names
such as `binary` and `ternary`, plus `best` versus `robust_best`, are not
behaviorally distinct in all ranking paths. These names must not be advertised
as separate guarantees until capability tests prove them.

For public tooling, `nirs4all.FINETUNE_ENGINES`,
`FINETUNE_ENGINE_ALIASES`, `FINETUNE_SAMPLER_KEY_ALIASES` and
`FINETUNE_EVAL_MODE_ALIASES` expose the registry-level vocabulary and read-only
migration aliases. Engine-specific controls are split intentionally:
`FINETUNE_OPTUNA_SAMPLERS`/`FINETUNE_OPTUNA_PRUNERS` mirror the legacy Optuna
validator, `FINETUNE_N4M_SAMPLERS`/`FINETUNE_N4M_PRUNERS` mirror the native n4m
validator, and `FINETUNE_DAGML_DETERMINISTIC_ENGINES`,
`FINETUNE_DAGML_META_KEYS`, `FINETUNE_DAGML_SELECTION_METRICS`,
`FINETUNE_DAGML_APPROACHES` and `FINETUNE_DAGML_EVAL_MODES` describe only the
deterministic native DAG-ML lowering subset. Studio, bindings and generators
should use these constants rather than assuming one global finetuning capability
matrix.

(three-training-parameter-scopes)=
### Three training-parameter scopes

These similarly named dictionaries act at different lifecycle stages:

1. `finetune_params.train_params` configures or samples fit arguments inside
   HPO trials.
2. Step-level `train_params` configures ordinary model training and the
   terminal fit.
3. Step-level `refit_params` overrides `train_params` only for the selected
   winner's refit; missing values inherit from `train_params`.

DAG-ML applies recognized step-level `train_params` in each fold and the final
fit, with `refit_params` taking precedence in REFIT. For sklearn-compatible
models these are estimator `set_params` overrides; for built-in PyTorch,
TensorFlow and JAX model factories they include training-loop settings such as
`epochs` and `batch_size`. Unknown keys fail explicitly. Specialized controller
policies such as warm-starting from CV weights remain unsupported. The exact
built-in `{"use_all_partitions": True}` PLSRegression no-op remains accepted.

The deterministic DAG-ML HPO lowering still rejects
`finetune_params.train_params`. The host Optuna/n4m profiles sample supported
estimator fit controls inside each trial. A fixed value acts on the trials only.
The best value of a searched control also trains the model of the fold and the
final model, unless the step-level `train_params` or `refit_params` name the same
control. Changes to these scopes can change the deployed predictor, so an
earlier conformal calibration must be renewed.

(planned-full-dag-tuning)=
### Full-DAG tuning

`nirs4all.run(..., tuning={...})` is the fixed-topology full-DAG HPO surface.
Its current status is **partial**. The executable public subset currently
requires:

- `engine="dag-ml"`;
- an explicit array dataset, `(X, y)`, `[X, y]`,
  `(X, y, sample_ids, groups, metadata)`,
  `[X, y, sample_ids, groups, metadata]`, or a mapping such as `{"X": X, "y": y}`;
- an explicit `SpectroDataset` mapping
  `{"dataset": ds, "selector": {...}, ...}` for a selected fit cohort;
- either a single estimator or a linear transformer→estimator chain accepted by
  `tune_single_estimator()`, optionally wrapped as `{"steps": [...]}` or the
  legacy public alias `{"pipeline": [...]}`;
- `tuning.score_data` with an explicit score cohort, as a mapping or tuple/list.

All broader forms still fail closed with `DagMLTuningNotImplementedError` or a
specific validation error. In particular,
splitters, branches, dataset loaders, model aliases and non-linear preprocessing
graphs are not public yet.

The typed optimizer shape is:

```python
{
    "engine": "n4m",          # or "optuna"; optimizer driver, not run.engine
    "space": {
        "model.n_components": [2, 3, 4],
        "preprocess.savgol.window_length": {"type": "int", "low": 5, "high": 15, "step": 2},
    },
    "force_params": {"model.n_components": 3},  # optional first optimizer trial
    "metric": "rmse",
    "direction": "minimize",
    "n_trials": 50,
    "sampler": "tpe",
    "pruner": "median",
    "seed": 42,
    "resume": False,
}
```

For public tooling, `nirs4all.TUNING_ENGINES` and
`nirs4all.TUNING_DIRECTIONS` expose the strict `DagMLTuningSpec` optimizer
engine and objective-direction vocabularies. `nirs4all.TUNING_CONTRACT_KEYS`
lists the keys that enter the deterministic tuning fingerprint, while
`nirs4all.TUNING_RUNTIME_KEYS` lists the runtime wrapper keys accepted by
`run(tuning=...)` but excluded from that strict tuning contract.
`force_params` is part of the strict contract: it enqueues a caller-provided
warm-start assignment as the first optimizer trial. Its keys must be a subset of
`space`, and categorical values use the public decoded syntax shown in
`space`/`NativeTuning`, not Optuna or n4m internal labels.
For the supported shared objective subset, Optuna and n4m publish the same
decoded warm-start semantics: the first trial row, winning `best_params` when
applicable, and `search_space_fingerprint` are stable nirs4all values even if a
backend uses private labels or encoded categorical tokens internally.
Before adapter dispatch, `space` is lowered to an ordered search-space contract:
dotted paths and sklearn double-underscore paths are canonicalized to the same
dotted spelling, duplicates after canonicalization are refused, and every
candidate or `force_params` assignment becomes a `ParameterPatch` with a
canonical string path and JSON-native value.
Trial diagnostics expose `search_space_fingerprint` alongside the tuning
fingerprint so the score tape records the exact ordered parameter contract.
`nirs4all.inspect_tuning_space(...)` exposes this same JSON-native
`nirs4all.tuning.ordered_search_space` artifact before execution for CLIs,
bindings, Studio previews and documentation examples. Its static JSON Schema is
available through `get_tuning_space_schema()` and
`tuning_space_schema_json()`.
Direct construction of `SearchSpaceParameter`, `ParameterPatch`,
`OrderedSearchSpaceSpec`, `DagMLTuningSpec`, `TrialResult` and `TuningResult`
is fail-closed: paths are canonicalized, values must stay TCV1 JSON-native,
scores must be finite, integer contract fields reject booleans, trial ids are
unique, and candidate/best params must stay inside `tuning.space` before a
fingerprint or summary artifact can be published. `TuningResult.from_dict()`
and `load_json()` apply the same strict `best_value` boundary, so booleans and
numeric strings fail closed instead of being parsed as floats.

The executable array subset adds runtime-only blocks that are not part of the
deterministic optimizer fingerprint:

```python
result = nirs4all.run(
    pipeline=[{"model": estimator}],
    dataset={"X": X_dev, "y": y_dev},
    engine="dag-ml",
    workspace_path="workspace/",
    tuning={
        "engine": "optuna",
        "space": {"alpha": [0.1, 1.0]},
        "metric": "rmse",
        "direction": "minimize",
        "sampler": "grid",
        "n_trials": 2,
        "resume": False,
        "score_data": {
            "X": X_score,
            "y": y_score,
            "sample_ids": score_sample_ids,
            "groups": score_groups,
            "metadata": score_metadata,
        },
        "winner": {
            "X": X_external_test,
            "y_true": y_external_test,
            "score": 0.42,
            "metric": "rmse",
            "sample_ids": physical_sample_ids,
        },
        "workspace_tuning_id": "single-estimator-hpo",
        "workspace_metadata": {"purpose": "first-public-run-tuning-subset"},
    },
    calibration={
        "y_pred": new_point_predictions,
        "prediction_sample_ids": new_sample_ids,
        "coverages": 0.9,
        "workspace_conformal_id": "single-estimator-conformal",
    },
)
```

These blocks exist only at run time. `score_data` takes explicit `X`/`y`,
`X_score`/`y_score`, dataset-backed `dataset` + `selector`, and tuple forms.
`winner` takes explicit `X`/`y_true` and dataset-backed forms.
`calibration` takes `y_pred`, `prediction_sample_ids`, single or
several coverages, and workspace metadata. The calibration rows are those of
`winner`.

In a pipeline with several steps, a tuning path starts with the name of the step
(`model.alpha`). A pipeline with one model takes the argument alone (`alpha`).

The same public subset can be expressed with typed helper objects. These helpers
only normalize syntax; they do not widen the supported runtime. Their
``to_dict()`` output is the same mapping consumed by ``run(tuning=...)``.

```python
tuning = nirs4all.NativeTuning(
    engine="optuna",
    space={"scale": [nirs4all.TuningPassthrough()], "model.alpha": [0.1, 1.0]},
    force_params={"scale": nirs4all.TuningPassthrough(), "model.alpha": 0.1},
    metric="rmse",
    direction="minimize",
    sampler="grid",
    n_trials=2,
    score_data=nirs4all.TuningScoreData(
        X=X_score,
        y=y_score,
        sample_ids=score_sample_ids,
        groups=score_groups,
        metadata=score_metadata,
    ),
    winner=nirs4all.TuningWinner(
        X=X_external_test,
        y_true=y_external_test,
        metric="rmse",
        sample_ids=physical_sample_ids,
    ),
    workspace_tuning_id="single-estimator-hpo-typed",
    workspace_metadata={"purpose": "typed-public-run-tuning-subset"},
)

result = nirs4all.run(
    pipeline=[
        {"name": "scale", "transform": StandardScaler()},
        {"model": estimator},
    ],
    dataset=(X_dev, y_dev, train_sample_ids, train_groups, train_metadata),
    engine="dag-ml",
    workspace_path="workspace/",
    tuning=tuning,
    calibration=nirs4all.TuningCalibration(
        y_pred=new_point_predictions,
        prediction_sample_ids=new_sample_ids,
        coverages=0.9,
        workspace_conformal_id="single-estimator-conformal",
    ),
)
```

A single declarative sklearn model can use the same class-path form without a
`steps` wrapper:

```python
result = nirs4all.run(
    pipeline={
        "name": "ridge",
        "class": "sklearn.linear_model.Ridge",
        "params": {"fit_intercept": False},
    },
    dataset=(X_dev, y_dev),
    engine="dag-ml",
    tuning=nirs4all.NativeTuning(
        engine="optuna",
        space={"ridge.alpha": [0.0, 0.1]},
        sampler="grid",
        n_trials=2,
        score_data=nirs4all.TuningScoreData(X=X_score, y=y_score),
    ),
)
```

`NativeTuning.to_tuning_spec()` returns the normalized deterministic optimizer
contract. Runtime blocks such as `score_data`, `winner`, `calibration`,
`workspace_tuning_id`, and `workspace_metadata` remain outside that fingerprint.
It applies the same public validation as raw `tuning` mappings: Optuna
`storage` must be an explicit URI such as `sqlite:///study.db`, and
`study_name` is trimmed and cannot contain NUL characters.
`TuningPassthrough()` serializes to the structured JSON-native
`{"kind": "passthrough"}` marker for optional non-final preprocessing steps.
That marker is exact: `kind` must be the literal string `"passthrough"` and
objects that merely stringify to that value are rejected before native tuning.
`TuningScoreData` and `TuningWinner` also accept the explicit dataset-backed
form through `dataset=...` and `selector=...`; selector omission is rejected,
and typed dataset-backed helpers reject mixed `dataset` + explicit `X`/`y`
or `X`/`y_true` arrays.

Tuple datasets can also carry fit identities without switching to a mapping:

```python
dataset = (X_dev, y_dev, train_sample_ids, train_groups, train_metadata)
```

The tuple order is fixed. Tuples longer than five fields are rejected as
ambiguous, and `sample_ids`, `groups`, and `metadata` must be row-aligned with
`y` when present.

`score_data` accepts the same explicit identity convention for the scoring
cohort:

```python
"score_data": (X_score, y_score, score_sample_ids, score_groups, score_metadata)
```

Mapping form remains available when the scoring metric must be overridden:
`{"X": X_score, "y": y_score, "metric": "mae", ...}`. The read-only input alias
`score_metric` is also accepted, but canonical exports use `metric` and providing
both names is rejected. Tuple `score_data` longer than five fields is rejected as
ambiguous, tuple/list forms shorter than `(X_score, y_score)` are rejected, and
metadata in the fifth position must use canonical non-empty string keys in either
mapping or row-style sequence form. `NativeTuning.to_dict()` publishes valid
tuple inputs as JSON-native lists, rejects scalar/object `score_data` values that
are neither mapping nor tuple/list, and identity fields must align with
`y_score`.

For conformal-aware development scoring, mapping form can add an explicit
temporary calibration cohort:

```python
"score_data": {
    "X": X_score,
    "y": y_score,
    "metric": "conformal_mean_width",
    "conformal_coverage": 0.9,
    "conformal_calibration": {
        "X": X_dev_calibration,
        "y_true": y_dev_calibration,
        "sample_ids": dev_calibration_ids,
    },
}
```

The same syntax is available through the typed public helpers:

```python
tuning = nirs4all.NativeTuning(
    engine="optuna",
    space={"alpha": [0.2, 0.9]},
    metric="conformal_mean_width",
    direction="minimize",
    score_data=nirs4all.TuningScoreData(
        X=X_score,
        y=y_score,
        conformal_coverage=0.9,
        conformal_calibration=nirs4all.TuningConformalScoreCalibration(
            X=X_dev_calibration,
            y_true=y_dev_calibration,
            physical_sample_ids=dev_calibration_ids,
        ),
    ),
)
```

`NativeTuning` rejects inconsistent typed payloads before runtime execution:
`conformal_calibration` requires one of the supported conformal score metrics,
`conformal_coverage` (read-only mapping alias: `coverage`) requires
`conformal_calibration`, must be a finite numeric scalar in `(0, 1)`, and a
conformal metric requires a mapping `score_data` with a temporary calibration
cohort. Multi-coverage lists belong to final calibration/prediction, not to the
temporary tuning scorer. The keyword/effect registry exposes both
`run.tuning.score_data.conformal_calibration` and
`run.tuning.score_data.conformal_coverage` for generated docs and future Studio
forms. The typed `TuningConformalScoreCalibration(...)` helper accepts
exactly one feature alias among `X`, `X_calibration`, and `features`, plus
exactly one target alias among `y_true`, `y`, `y_calibration`, `target`, and
`targets`; it emits canonical `X`/`y_true`. It also accepts
`calibration_sample_ids` and `physical_sample_ids` as identity aliases and emits
canonical `sample_ids`. The typed `TuningScoreData(...)` helper likewise accepts
either `X`/`y` or `X_score`/`y_score`, plus either `metric` or `score_metric`,
`groups` or `score_groups`, and `metadata` or `score_metadata`, then emits
canonical `X`/`y`, `metric`, `groups`, and `metadata`. Metadata keys must be
canonical non-empty strings for both column-style mappings and row-style
sequences of mappings; raw `NativeTuning.score_data.metadata` follows the same
rule. Metadata values must also stay strict JSON-native and finite. `metric`/`score_metric` must be real non-empty strings, not values that can
only be accepted through Python stringification; blank or NUL-containing strings
fail closed, and the published spelling is lowercase canonical `metric`. The conformal calibration
helper similarly canonicalizes `calibration_groups` and `calibration_metadata` to
`groups` and `metadata`. Metadata keys must be canonical non-empty strings for
both column-style mappings and row-style sequences of mappings; raw
`score_data.conformal_calibration.metadata` follows the same rule before
`NativeTuning.to_dict()` can publish it, including the same strict JSON-native
value boundary. The registry uses separate `oneOf` groups for feature
and target aliases so generated forms should ask for one spelling from each
group, not multiple. Raw `score_data` mapping payloads in `run(tuning=...)` are
checked with the same alias-exclusivity rules before nirs4all builds the standard
or temporary conformal scorer, including nested conformal calibration aliases and
the `conformal_coverage`/`coverage` spelling.

This is an objective-scoring feature, not final calibration. nirs4all predicts
the `conformal_calibration` cohort with each candidate, fits a temporary split
conformal calibrator for that candidate, scores intervals on `score_data`, and
discards the temporary calibrator. The final `run(..., calibration=...)` payload
still derives its calibrator from `tuning.winner`. The current conformal-aware
score metrics are `conformal_mean_width`, `conformal_median_width`,
`conformal_interval_score`, `conformal_mean_interval_score`,
`conformal_abs_coverage_gap`, `conformal_missed_rate`, and
`conformal_observed_coverage`. The same vocabulary is exposed programmatically
as `nirs4all.CONFORMAL_TUNING_SCORE_METRICS`.

Completed tuning results keep this boundary visible in every conformal-aware
trial diagnostic: `score_family="conformal"`,
`score_extractor="conformal_temporary_calibration"`, and
`final_calibration_scope="unmodified_by_score_data"`.

`score_data` can also select an explicit dataset-backed scoring cohort:

```python
"score_data": {
    "dataset": spectro_dataset,  # or DatasetConfigs / config mapping / "dataset.json"
    "selector": {"partition": "val"},
    "sample_id_column": "Sample_ID",
    "group_column": "Batch",
    "metadata_columns": ["Site"],
}
```

As for fit data, the selector is mandatory and the scoring cohort is not guessed.
The dataset source must resolve to exactly one dataset when it is loaded through
`DatasetConfigs` or a path/config mapping. Use `"metric": ...` or the typed
`TuningScoreData(metric=...)` helper when the scoring cohort needs a metric
override; `score_metric` is accepted only as an input alias.
`TuningScoreData(dataset=..., selector=...)` executes the same selected cohort
and forwards selected sample ids, groups and metadata to compatible `predict()`
methods. Dataset-backed column selectors are canonical: `sample_id_column` and
`group_column` must be non-empty strings without surrounding whitespace or NULs,
and `metadata_columns` must be one canonical string or a duplicate-free sequence
of canonical strings. Raw `NativeTuning.score_data` and `NativeTuning.winner`
dataset-backed mappings apply the same rule before publication.

Dataset-backed fit cohorts are supported only through an explicit mapping so the
fit cohort is never guessed:

```python
dataset = {
    "dataset": spectro_dataset,  # or DatasetConfigs / config mapping / "dataset.json"
    "selector": {"partition": "train"},
    "sample_id_column": "Sample_ID",
    "group_column": "Batch",
    "metadata_columns": ["Site", "Instrument"],
}
```

This resolves the dataset source, then extracts `X` with
`dataset.x(selector, layout="2d", concat_source=True)` and `y` with
`dataset.y(selector)`. `include_augmented` defaults to `False` for this native
tuning subset; set it explicitly to `True` only when augmented samples are part
of the intended fit cohort. Dataset-backed tuning selectors reject non-string or
whitespace-padded keys plus non-JSON-native values, and `include_augmented`
must be a boolean before `TuningScoreData` can publish a runtime mapping.
Passing a bare `SpectroDataset` without a selector remains fail-closed, and
path/config sources must resolve to exactly one dataset.

The same explicit form is available for the `winner` projection cohort:

```python
"winner": {
    "dataset": spectro_dataset,  # or DatasetConfigs / config mapping / "dataset.json"
    "selector": {"partition": "test"},
    "sample_id_column": "Sample_ID",
    "group_column": "Batch",
    "metadata_columns": ["Site"],
    "score": 0.42,
    "metric": "rmse",
}
```

`TuningWinner(dataset=..., selector=...)` projects this selected cohort into
`RunResult.best`, preserving physical sample ids, optional groups and selected
metadata columns. It uses the same strict selector and `include_augmented`
boundary as `TuningScoreData`; `score` must be a finite number, not a boolean or
numeric string. Raw `NativeTuning(score_data={...})`, `winner={...}` and
`calibration={...}` mappings are checked before `to_dict()` publishes them:
dataset selectors require canonical string keys, `include_augmented` is a
strict boolean, and winner scores are finite numbers. `TuningWinner.metadata` and raw
`NativeTuning.winner.metadata` use the same strict metadata key rule as
`TuningScoreData`. `TuningWinner.metric`, `dataset_name`, `model_name` and
`task_type`, plus the raw `NativeTuning.winner` aliases, must be real non-empty
strings; nirs4all rejects non-string, blank and NUL-containing values instead of
stringifying them. Winner `metric` and `task_type` publish lowercase canonical
values, while dataset and model labels publish trimmed strings. Raw calibration `coverages`,
`workspace_metadata` and `workspace_conformal_id` are validated and
canonicalized like the typed `TuningCalibration(...)` helper. Coverages must be real numbers;
numeric strings such as `"0.8"` are rejected instead of being coerced with
`float(...)`. Top-level
`NativeTuning` core fields are validated through `DagMLTuningSpec` before
publication: engine, metric and direction are canonicalized,
`n_trials`/`seed`/`resume` reject coercive values, and storage, study and
workspace tuning ids must be canonical strings.

This supplies `winner.X`, `winner.y_true`, and physical sample ids from the
selected dataset rows. It is the supported `SpectroDataset` route when the
winner will feed `tuning.calibration`; mappings that combine `dataset` with
explicit `X`/`y_true` arrays are rejected. For single-target dataset selections
whose `y` extraction returns shape `(n, 1)`, the adapter normalizes
`winner.y_true` to a one-dimensional vector before the conformal contract is
applied; multi-target `winner` calibration remains outside this public subset.

Linear preprocessing uses explicit transform steps followed by one model step.
Generated or named step paths are used in `tuning.space`; the final estimator is
addressed as `model`:

```python
result = nirs4all.run(
    pipeline=[
        {"name": "scale", "transform": StandardScaler()},
        {"model": Ridge()},
    ],
    dataset=(X_dev, y_dev),
    engine="dag-ml",
    tuning={
        "engine": "optuna",
        "space": {"model.alpha": [0.1, 1.0]},
        "metric": "rmse",
        "direction": "minimize",
        "sampler": "grid",
        "n_trials": 2,
        "score_data": {"X": X_score, "y": y_score},
    },
)
```

`score_data` drives optimizer selection through `predict(X_score)` and the
selected metric. If `score_data.sample_ids`, `score_data.groups`, or
`score_data.metadata` are supplied, they must be row-aligned with `y`;
compatible estimators receive them as prediction kwargs, while sklearn-style
estimators that do not declare those kwargs are still scored without them. The
typed `TuningScoreData(...)` helper accepts `score_sample_ids`,
`prediction_sample_ids`, and `physical_sample_ids` as aliases and emits canonical
`sample_ids`.
`winner` is optional; when supplied, it projects the refit winner into
`RunResult.best`. `winner.sample_ids`, `winner.prediction_sample_ids`, and
`winner.physical_sample_ids` are accepted aliases for the physical ids stored in
the prediction metadata; the typed `TuningWinner(...)` helper also accepts those
aliases plus `winner_sample_ids` and emits canonical `sample_ids`. Raw `winner`
mappings are fail-closed when multiple aliases of the same field are provided,
including features, target, score, metric, sample ids, dataset name, model name,
task type, and metadata. With `winner.y_true`, `run()` computes the reported
score from the winner predictions, and a warning names a `winner.score` that
differs. Without `winner.y_true`, it reports `winner.score`. When
`workspace_path` is supplied to `run()`, the completed `TuningResult` is stored
before terminal refit; `workspace_tuning_id` and `workspace_metadata` control
that record and the id can be reloaded with `load_workspace_tuning_result()`.
Caller-provided tuning ids are strict workspace identifiers: they must be
canonical non-empty strings without surrounding whitespace or NULs. Omitting the
id generates one; providing an empty or non-string value fails closed.
Optional tuning workspace link ids, including `run_id`, `pipeline_id` and
`chain_id`, use the same strict identifier boundary when supplied.
`workspace_metadata` is constrained to
strict JSON-native values with canonical string keys; it is display/storage
metadata only and never changes optimizer behavior.
The raw `tuning_id` alias is accepted for `workspace_tuning_id`, but providing
both spellings is rejected as ambiguous.
Setting `"resume": True` in this public subset requires both `workspace_path`
and `workspace_tuning_id`. nirs4all then loads the completed workspace
`TuningResult`, verifies that the optimizer contract matches with the
operational resume bit cleared, and sets `RunResult.tuning_resumed` to true.
The optimizer does no new work. The previous trial scores and best value
belong to the original objective. Resume does not compare the pipeline or
data, and the supplied `score_data` is never used to rescore the winner.
With a completed trial, terminal refit uses the current training inputs.
A study with only failures keeps its history and has no winner to refit.
Use a fresh study to evaluate changed data or a different model.

Core stores the completed study as an immutable record. Rerunning the
optimizer with the same ID and a different record raises `identity_conflict`
when the study is saved, after search and before refit. Assign a new ID to
keep both studies. Interrupted optimizer checkpoints have a separate contract.

`calibration` is also runtime-only for this subset. Give it as `tuning.calibration`
or as `run(..., calibration={...})`, not both. `run()` calibrates the best model on
the rows of `winner`, and gives intervals to `y_pred`. It then returns a
`TunedSingleEstimatorConformalResult`: `run` is the `RunResult`, `calibration` is the
record of `nirs4all.calibrate_predictions`, and `prediction` is the `PredictResult`
with the intervals. With `workspace_path`, `workspace_conformal_id` names the stored
calibration.

A complete smoke-tested script is available at
`examples/user/04_models/U09_native_tuning_conformal.py`. It demonstrates
`run(tuning)` with a linear transformer→estimator chain, typed conformal-aware
objective scoring through `TuningConformalScoreCalibration`, conformal
calibration of the projected winner, workspace reload of both artifacts, and
`predict_calibrated()` on new point predictions.

Workspace artifacts can be inspected from the command line:

```bash
nirs4all workspace-records --workspace workspace/
nirs4all workspace-record --workspace workspace/ --profile nirs4all.python.tuning-result.v1 --record-id u09-native-tuning
nirs4all workspace-record --workspace workspace/ --profile nirs4all.python.conformal-result.v1 --record-id u09-conformal
```

In Python, `load_workspace_tuning_result()` and `load_workspace_calibrated_result()` verify
the stored result, and `predict_calibrated()` applies the stored calibrator to new point
predictions without modifying the workspace.

The internal DAG-ML native client is the first implementation seam for this
surface. It reports native training/replay capability and forwards already-built
contracts to DAG-ML, but it deliberately does not parse pipeline keywords,
materialize patches, run Optuna/n4m, or choose fallback behavior.

The next internal seam is `nirs4all.pipeline.dagml.estimator.DagMLPipelineEstimator`.
It is sklearn-cloneable and can call native training/replay when supplied with
compiled DAG-ML contracts, but it is not exported as a public user API yet. In
the current state, missing compilers or decoders raise typed coverage errors;
`predict_proba()` never fabricates one-hot pseudo-probabilities.

The shared objective seam is
`nirs4all.pipeline.dagml.pipeline_objective.PipelineObjective`. It evaluates one
explicit candidate by applying fail-closed parameter patches to a cloned
estimator, fitting through the estimator's native compiler/client path, and
extracting a finite score via an injected callback. The standard callback
factory is
`nirs4all.pipeline.dagml.pipeline_objective.make_prediction_score_extractor()`;
it scores a fitted candidate by calling `predict(X_score)` and evaluating the
requested metric against an explicit `y_score` cohort. It never splits data
implicitly and never reuses a development objective value as a test score. The
companion `make_conformal_prediction_score_extractor()` fits only a temporary
development calibrator per candidate and returns conformal diagnostics as
objective scores; it never mutates the terminal conformal artifact produced by
`run(..., calibration=...)`. The
internal Optuna adapter in `nirs4all.pipeline.dagml.tuning_adapters` can already
drive that objective for the portable subset of the ordered `tuning.space`
contract; the internal n4m
adapter drives the same objective through the native ask/tell optimizer for the
matching `random`/`tpe`/`grid` subset when the native sampler enum is exposed.
If an older n4m binding lacks `Sampler.GRID`, the adapter fails closed instead
of remapping to a different trial sequence. Optimizer `pruner` is now threaded
into the selected backend (`none`/`median`/`successive_halving`/`hyperband`, with
n4m aliases such as `asha`/`racing` where the native enum exists), but the shared
objective does not synthesize intermediate pruning evidence; pruning can only use
signals that the backend receives from this single-score objective. If the
shared objective raises a prune exception, the adapter records a distinct
`TrialResult(state="PRUNED", value=None, diagnostics={...})` with
`score_extractor="pruned"` instead of collapsing it into `FAIL`. n4m publishes
that row only when the installed binding can terminalize the native trial
through `optimizer.tell_result(..., TrialStatus.PRUNED)`; older bindings fail
closed instead of rewriting the candidate as `FAIL` or as a worst completed
score. n4m
`sampler` and `pruner` values are normalized case-insensitively by the public
tuning contract before adapter dispatch. Optuna `storage` must be an explicit
URI string such as `sqlite:///study.db`; bare filesystem paths such as
`study.db` are rejected by the public contract to avoid ambiguous persistence
semantics. When `resume=True`, the Optuna adapter also requires both `storage`
and `study_name`; anonymous or in-memory resume is rejected before optimizer
execution. If `force_params` is present during a non-empty Optuna resume, the
assignment must match the existing warm-start trial; the adapter skips duplicate
enqueue and refuses changed warm-start values under the same
`study_name`/`storage`. Existing materialized trial params must also match the
current `tuning.space` keys exactly; changed search-space keys under the same
persisted study fail closed before optimizer execution. Existing categorical
values must also remain present in the current choices for their key; removing
or renaming a choice under the same persisted study fails closed before
optimizer execution. Existing numeric values must also remain inside the
current range for their key; narrowing a range so that a stored trial falls
outside it fails closed before optimizer execution, and a current numeric
`step` also has to contain every restored value. During Optuna storage-backed
resume, `n_trials` is the target total trial count; a one-trial persisted study
with `n_trials=1` runs no extra trial, while `n_trials=2` runs one remaining
trial. New Optuna storage-backed studies persist nirs4all `study.user_attrs`
for format, schema version, optimizer contract fingerprint and search-space
fingerprint; non-empty studies missing those attrs or carrying mismatched
fingerprints fail closed during resume. Optuna storage-backed resume
reconstructs compact diagnostics for rows already present in the study:
completed rows use
`score_extractor="optuna_storage"`, failed rows use `score_extractor="failed"`
and pruned rows use `score_extractor="pruned"` in summary artifacts.
Restored Optuna `COMPLETE` rows must carry a finite numeric value; missing or
non-finite storage values fail closed instead of becoming completed trials with
no usable objective value.
Restored non-`COMPLETE` rows must not carry a final storage value; failed,
pruned or in-flight rows with final values are rejected as corrupted optimizer
history. Restored `RUNNING` rows fail closed during resume because interrupted
active trials cannot be safely recovered into a terminal HPO tape. Restored terminal Optuna rows must keep exactly the current
`tuning.space` parameter keys when the search space is non-empty; rows whose
stored parameter table was removed fail closed instead of becoming completed
trials with empty public params. Restored queued Optuna `WAITING` rows that
already carry materialized params or `fixed_params` must also satisfy the current
`tuning.space`; incompatible values are rejected before Optuna can consume them.
Restored Optuna trial numbers must be canonical unique integers; corrupt storage
that yields non-integer or duplicate trial numbers fails closed before the HPO
tape is projected.
`study_name` is trimmed and must not contain NUL characters. n4m
optimizer-state persistence is local and checkpoint-based in this seam:
`storage` must be `file:///absolute/checkpoint-dir`, `study_name`
must be filename-safe, and nirs4all writes a JSON manifest containing native
N4MOPT checkpoint bytes plus tuning/search-space fingerprints after each
terminal trial. `resume=True` reloads only a matching manifest and treats
`n_trials` as the target total trial count; incompatible optimizer contracts
fail closed. Restored n4m trial rows are decoded back to public
`TrialResult.params`, ordered canonically by numeric trial id, and rejected when
duplicate or non-integer restored trial ids are present, so optimizer-only categorical labels used for JSON-native
values or named `options` do not leak into the HPO tape. The restored checkpoint
row params must still match the current `tuning.space` keys and value domains:
edited or incompatible checkpoint keys, categorical choices, numeric ranges or
numeric steps fail closed before they can contribute optimizer history. Restored
`COMPLETE` rows must carry a finite numeric score; missing, boolean or non-finite
scores fail closed instead of becoming complete trials with no usable value. Restored failed,
pruned and cancelled rows keep `score_extractor="failed"`,
`score_extractor="pruned"` or `score_extractor="cancelled"` in the compact
diagnostics. Non-terminal checkpoint rows such as `RUNNING` fail closed during
resume. Restored n4m non-`COMPLETE` rows must not carry a final score; failed,
pruned or cancelled checkpoint rows with scores are rejected as corrupted
optimizer history. Candidate failures are recorded as `TrialResult(state="FAIL",
value=None, diagnostics={...})` with the exception type/message and do not erase
successful trials from the tape; if every candidate fails, no terminal refit is
performed and the result uses a finite direction-worst `best_value` so the
`TuningResult` fingerprint and `nirs4all.tuning.summary` artifact remain
TCV1-compatible. Optuna- and n4m-pruned candidates stay visible as `PRUNED` in
the full tape, `trial_states` counts and compact summary rows; n4m requires
native `optimizer.tell_result(..., TrialStatus.PRUNED)` support and otherwise
fails closed instead of rewriting a pruned candidate. Public
`run(tuning=...)` now
executes the narrow single-estimator and linear transformer→estimator array
subset above. Broader pipeline execution still refuses until the full
pipeline-to-objective compiler and complete optimizer save/resume semantics are
closed end to end.

The first compiler seam is
`nirs4all.pipeline.dagml.pipeline_objective_compiler.compile_pipeline_objective()`.
It accepts only the currently honest single-estimator and linear forms:

```python
from nirs4all.pipeline.dagml.pipeline_objective import make_prediction_score_extractor
from nirs4all.pipeline.dagml.pipeline_objective_compiler import compile_pipeline_objective

compiled = compile_pipeline_objective(
    [{"model": estimator}],
    X,
    y,
    tuning={"engine": "optuna", "space": {"alpha": [0.1, 1.0]}},
    score_extractor=make_prediction_score_extractor("rmse", X_score, y_score),
    sample_ids=sample_ids,
)
result = compiled.evaluate({"alpha": 0.1})
```

The supported shapes are `estimator`, `[estimator]`, `{"model": estimator}`,
`[{"model": estimator}]`, `{"steps": [...]}` or `{"pipeline": [...]}` around one
of the supported linear sequences, and linear sequences of transformer instances or
`{"transform": transformer, "name": optional_name}` mappings followed by one
model step. Explicit sklearn class-path mappings are accepted for the same
linear subset, for example `{"name": "scale", "class":
"sklearn.preprocessing.StandardScaler", "params": {"with_mean": False}}`.
Direct string steps such as `("scale", "sklearn.preprocessing.StandardScaler")`
are also accepted when no constructor parameters are needed. The same
no-parameter string import can be used as a direct model
`pipeline="sklearn.dummy.DummyRegressor"` or inside explicit mappings such as
`{"name": "scale", "transform": "sklearn.preprocessing.StandardScaler"}` and
`{"name": "dummy", "model": "sklearn.dummy.DummyRegressor"}`. String
`transform` and final `model` mappings can also pass constructor parameters,
for example `{"name": "scale", "transform":
"sklearn.preprocessing.StandardScaler", "params": {"with_mean": false}}` and
`{"name": "ridge", "model": "sklearn.linear_model.Ridge", "params":
{"fit_intercept": false}}`; the latter also works as a direct single-model
pipeline mapping. These forms are intentionally restricted to explicit
`sklearn.*` import paths. Constructor `params` must use canonical string keys
and TCV1-compatible JSON-native values, so host Python objects and tuple/bytes
payloads fail before import or instantiation. Short aliases and arbitrary
imports remain fail-closed.
sklearn-like
`(name, step)` tuples are accepted for the same linear shapes, for example
`[("scale", transformer), ("ridge", estimator)]`. The final model step may also
carry `name`; when present, that name becomes a supported tuning path prefix,
for example `{"name": "ridge", "model": estimator}` with `tuning={"space":
{"ridge.alpha": [...]}}`. The same dotted path syntax also works for sklearn
`Pipeline([("ridge", estimator)])` objects: the compiler maps `ridge.alpha` to
sklearn's `ridge__alpha` parameter name before calling `set_params()`.
Non-final preprocessing steps may be explicit no-ops through `None`,
`"passthrough"` or the structured JSON-native marker
`{"kind": "passthrough"}`; the structured marker requires the literal string
value and does not coerce arbitrary objects through `str(...)`. The final model
step cannot be a passthrough. A
named preprocessing step can also be toggled by the tuning space itself, for
example `tuning={"space": {"scale": [{"kind": "passthrough"}],
"ridge.alpha": [0.1, 1.0]}}`. Optimizer adapters encode/decode structured
categorical choices internally, so `best_params`, trial rows and terminal refit
still see the public JSON-native value; `force_params` uses that same decoded
syntax and never requires callers to pass backend labels. The named form
`{"type": "categorical", "options": {"label": value}}` uses `label` only as the
stable Optuna/n4m optimizer label and returns `value` in `best_params`, trial
rows and terminal refit. The internal categorical codec is fail-closed on direct
construction: choices must be non-empty, unique, optimizer-native without a
decoder, and TCV1 JSON-native; decoder keys must match encoded choices and
decoded public values must be unique before Optuna/n4m can use them. This
replacement is limited to non-final
preprocessing steps, and the `space` contract remains TCV1-compatible
JSON-native: raw Python transformer objects are not valid candidate values
until a registry/canonicalization layer exists. The `{"steps": [...]}` and
`{"pipeline": [...]}` mappings may carry `name`, but no execution keywords; they
are syntax wrappers, not broader DAG compilers. Supplying both `steps` and
`pipeline` in the same wrapper is rejected as ambiguous.
Splitters, branches, dataset loaders, string model aliases, non-linear
preprocessing graphs and step-level keywords such as `finetune_params` remain
fail-closed in this compiler; they belong to later public `run(tuning=...)`
compiler gates.

The typed `TuningResult` already has deterministic `to_dict()`/`to_json()` and
`save_json()`/`load_json()` helpers with fingerprint verification. The same
verified result can now be stored in a nirs4all workspace through
`save_workspace_tuning_result()` and reloaded with
`load_workspace_tuning_result()`:

```python
tuning_id = nirs4all.save_workspace_tuning_result(
    "workspace/",
    result.tuning_result,
    tuning_id="pls-hpo-main",
    name="PLS HPO",
)
restored = nirs4all.load_workspace_tuning_result("workspace/", tuning_id)
```

This is persistence for already-produced native tuning results. The public
single-estimator/linear `run(tuning=...)` subset can reload such a completed
result via `resume=True`; n4m optimizer-state resume is separately available
through storage-backed N4MOPT checkpoints for the same adapter subset. Broader
pipeline shapes remain a separate gate.

`run_pipeline_objective_tuning()` is the internal orchestration seam that runs
optimizer-driving first and then, only when requested, performs the terminal
winner refit through `PipelineObjective.refit_best()`. This keeps HPO trial
evaluation and deployable predictor training separate. When passed a
`workspace_path`, it now stores the completed `TuningResult` at the
optimizer→refit boundary and returns the `tuning_id`. The storage happens before
terminal refit, so the HPO evidence tape is preserved even if the deployable
winner fit fails later. The public `run(tuning=...)` single-estimator/linear
subset is already an end-user execution path for this seam; full pipeline shapes
still need their broader pipeline-to-objective compiler.

The `RunResult` carrier now has a tuning-evidence projection seam:
`tuning_result`, `tuning_id`, `tuning_best_params`, and `tuning_best_value`.
This makes an optimizer trace visible without fabricating prediction rows,
validation metrics, or a deployable model. The helper
`nirs4all.pipeline.dagml.tuning_projection.project_objective_tuning_to_run_result()`
projects an internal `ObjectiveTuningRunResult` into that carrier.

For CI, release automation, bindings and Studio cards, the public
`TuningResult` also exposes `summary_artifact()`, `to_summary_json()` and
`save_summary(...)`. The lightweight tuning summary payload uses format
`nirs4all.tuning.summary` and carries the result fingerprint, engine, metric,
direction, optimizer, sampler, pruner, seed, best params/value, trial count,
trial state counts and compact trial rows. It is intentionally a
dashboard/indexing artifact; compact diagnostics are scalar-only, so arrays or
mappings under whitelisted diagnostic keys fail closed instead of being
stringified. The full `TuningResult.to_json()` remains the optimizer evidence
tape. The schema is
available at runtime via `get_tuning_summary_schema()` and
`tuning_summary_schema_json()`. The ordered pre-execution tuning-space schema is
separate and available via `get_tuning_space_schema()` and
`tuning_space_schema_json()`.

The same helper can also project an explicit refit winner prediction when the
caller supplies `winner_x` and `winner_y_true`:

```python
from nirs4all.pipeline.dagml.tuning_projection import project_objective_tuning_to_run_result

run_result = project_objective_tuning_to_run_result(
    objective_result,
    winner_x=X_external_test,
    winner_y_true=y_external_test,
    winner_metric="rmse",
    winner_sample_ids=physical_sample_ids,
)
```

In that mode, the projection helper calls `refit_estimator.predict(winner_x)` and
reports the `winner_metric` of these predictions, by default the metric of the
tuning. Without `winner_y_true`, `winner_score` is required and reported. The public `run(tuning=...)`
single-estimator/linear array subset feeds this projection through its `winner`
block. The remaining public gate is the broader compiler/wiring for splitters,
branches, dataset loaders, non-linear preprocessing graphs, and complete
optimizer save/resume semantics.

For Python users who want this lane without going through `run()`, nirs4all also
exposes the explicit single-estimator helper
`nirs4all.tune_single_estimator(...)`:

`tune_single_estimator()` is intentionally lower-level than `run(tuning=...)`.
It accepts explicit array or tuple scoring cohorts, explicit winner cohorts, and
conformal-aware temporary scoring cohorts, but it does not resolve dataset-backed
`TuningScoreData(dataset=..., selector=...)` or
`TuningWinner(dataset=..., selector=...)`. Dataset loading, selector resolution,
identity-column extraction and dataset-backed winner projection belong to
`run(tuning=...)`, so forms, bindings and Studio should use `run(tuning=...)` for
dataset-backed tuning flows.

```python
run_result = nirs4all.tune_single_estimator(
    [{"model": estimator}],
    X_dev,
    y_dev,
    tuning={"engine": "optuna", "space": {"alpha": [0.1, 1.0]}},
    X_score=X_score,
    y_score=y_score,
    winner_x=X_external_test,
    winner_y_true=y_external_test,
    winner_metric="rmse",
    winner_sample_ids=physical_sample_ids,
)
```

This public helper stitches together the current internal seams:
`compile_pipeline_objective()` → optimizer/refit orchestration →
`project_objective_tuning_to_run_result()`. It still accepts only the
single-estimator and linear shapes listed above, including explicit `sklearn.*`
string imports, `{"class": ..., "params": ...}` steps, and the public
`{"steps": [...]}` / `{"pipeline": [...]}` wrappers. Scoring is explicit: provide either
`X_score`/`y_score` (using `tuning["metric"]`, or `score_metric` if supplied) or
a custom `score_extractor`. When `tuning` is a `NativeTuning` or mapping with
`score_data`, the helper can also build the scorer directly from that block for
explicit array/tuple cohorts, including `TuningConformalScoreCalibration`.
Explicit `tuning.winner` and `tuning.calibration` blocks are consumed the same
way as the `winner_*` and `calibration=` arguments; mixing both forms is
rejected. Dataset-backed `score_data` and `winner` remain routed through
`run(tuning=...)`, where dataset loading and selectors are already handled. The
winner score is computed from the winner predictions; the helper does not turn
a development objective value into a test score.

```python
tuned = nirs4all.tune_single_estimator(
    [{"model": estimator}],
    X_dev,
    y_dev,
    nirs4all.NativeTuning(
        engine="optuna",
        space={"alpha": [0.1, 1.0]},
        metric="conformal_mean_width",
        score_data=nirs4all.TuningScoreData(
            X=X_score,
            y=y_score,
            conformal_coverage=0.9,
            conformal_calibration=nirs4all.TuningConformalScoreCalibration(
                X=X_dev_calibration,
                y_true=y_dev_calibration,
            ),
        ),
        winner=nirs4all.TuningWinner(
            X=X_calibration,
            y_true=y_calibration,
            metric="rmse",
            physical_sample_ids=calibration_sample_ids,
        ),
        calibration=nirs4all.TuningCalibration(
            y_pred=new_point_predictions,
            prediction_sample_ids=new_sample_ids,
            coverages=0.9,
        ),
    ),
)
```

For native estimator fits, `nirs4all.pipeline.dagml.fit_identity` now normalizes
row-aligned `sample_ids`, `groups`, and `metadata` before any compiler runs.
Explicit `sample_ids` are the conformant path for leakage and exchangeability
claims. If omitted, the estimator can still mint deterministic
content-hash-plus-position compatibility ids, but those ids are not a basis for
future conformal guarantees.

The first compiler seam is
`nirs4all.pipeline.dagml.training_compiler.PreparedDagMLTrainingCompiler`. It
accepts already-prepared DAG-ML training contracts, validates the estimator-side
contract envelope, adds fit-identity diagnostics, and returns a
`DagMLTrainingExecution` for the native client. It is intentionally not a full
pipeline syntax compiler: arbitrary `finetune_params`, branch lowering,
optimizer objectives, and public routing remain planned follow-up work.
`DagMLTrainingContractFactoryCompiler` adds the adjacent hook for future
lowerers: a callable can build prepared contracts from `(estimator, X, y,
sample_ids, groups, metadata, identity_frame)` and still reuse the same
validation and diagnostics path.

The next request-assembly seam is
`nirs4all.pipeline.dagml.training_contracts`. It provides an internal TCV1
signer, `DagMLTrainingRequestSpec`, `assemble_training_request()`, and
`training_data_identity_from_binding()`. `DagMLTrainingRequestCompiler` then
connects those signed request specs to `DagMLPipelineEstimator`. This closes the
contract-shell part of the native path; it still does not lower arbitrary
pipeline syntax or raw array envelopes by itself.
When the installed DAG-ML binding exposes `dag_ml.sign_training_request()`, the
compiler delegates final request canonicalization and signing to DAG-ML before
execution, so dynamically compiled requests use the same typed Rust
serialization as native validation.

`nirs4all.pipeline.dagml.raw_training_lowerer.RawArrayDagMLTrainingCompiler`
adds the first raw-array lowerer. It accepts a linear list pipeline with one
splitter and one model, converts `fit(X, y, sample_ids=...)` into a minimal
`SpectroDataset`, preserves normalized sample ids in the DAG-ML identity map,
builds folds, envelopes, relations and a training influence manifest, and
connects the existing host node runner as the native `op_callback`. With a
recent source-tree DAG-ML binding exposing both `dag_ml.sign_training_request()`
and `dag_ml.sample_relation_set_fingerprint_json()`, this lowerer can execute
the native `dag_ml.execute_training()` path for that minimal raw-array shape.
The second helper is required so the Python-built data envelope uses the same
relation fingerprint as `dag-ml-core`.

For the same internal raw-array seam, the deterministic subset of
`finetune_params` is lowerable natively by the same shared helper used by public
`run(engine="dag-ml")`: `finetune_params.model_params` may be a plain JSON grid
or native `_range_`/`_log_range_` list-form generator, and `metric`/`direction`
feed the DAG-ML selection policy. Adaptive optimizer controls remain
fail-closed: `engine="n4m"`/Optuna, `n_trials`, samplers, pruners and multiphase
tuning are not silently ignored and still belong to the optimizer-adapter lane.
Branches, augmentation, repetition, full objective adapters, conformal
calibration and Studio forms remain planned lanes for native training.

(continuation-training-retrain-finetune)=
### Continuation training: `retrain(mode="finetune")`

The registry reserves this mode for continuation from an existing predictor's
weights. Its status is **planned**. The current DAG-ML and native retraining
profiles refuse it. Model-local HPO fits a new estimator.

Capability tests must demonstrate that the starting weights were loaded and
updated before this status becomes `supported`.

(planned-conformal-calibration)=
### Prediction intervals and robustness reports

`nirs4all.calibrate` and `nirs4all.robustness` take a model and labelled rows. They are functions, not words of a
recipe: see {doc}`/user_guide/models/calibration_and_robustness`.

## `model`

Defines the model step in the pipeline.

**Syntax:**
```python
{"model": PLSRegression(n_components=10)}
```

**Behavior:** The operator is treated as the model to be trained and evaluated. During cross-validation, it is fit on training folds and evaluated on test folds. During refit, it is trained on the full dataset.

**Notes:**
- Any sklearn-compatible estimator with `fit()` and `predict()` methods can be used.
- A pipeline can have multiple model steps (e.g., in stacking).
- If a bare estimator is detected (not wrapped in a dict), nirs4all auto-detects it as a model based on whether it has a `predict()` method.

---

## `y_processing`

Applies a transformer to the target variable (y) before model training. The inverse transform is automatically applied to predictions.

**Syntax:**
```python
{"y_processing": MinMaxScaler()}
```

**Behavior:** The transformer is fit on y_train, then transforms y_train for model fitting. During prediction, the model output is inverse-transformed back to the original scale.

**Notes:**
- The transformer must implement `inverse_transform()` for prediction to work correctly.
- Common use: `MinMaxScaler()`, `StandardScaler()` for target normalization.

---

## `tag`

Marks samples with a tag for downstream analysis or branching. Tagged samples are NOT removed from the training set.

**Syntax:**
```python
from n4m import roles
# Single filter
{"tag": roles.YOutlierFilter(method="iqr")}

# Multiple filters
{"tag": [roles.YOutlierFilter(method="iqr"), roles.XOutlierFilter(method="mahalanobis")]}
```

**Behavior:** The filter is evaluated and sample tags are stored in the dataset. Tags can be used later for separation branching via `{"branch": {"by_tag": ...}}`.

**Notes:**
- Tags are metadata annotations, not data modifications.
- The tag takes the class name of the filter, such as `YOutlierFilter`.
- To choose the name, write `{"tag": {"my_name": filter}}`.

---

## `exclude`

Removes flagged samples from the training set. Test samples are never excluded.

**Syntax:**
```python
from n4m import roles
# Single filter
{"exclude": roles.YOutlierFilter(method="iqr", threshold=1.5)}

# Multiple filters with mode
{"exclude": [
    roles.YOutlierFilter(method="iqr"),
    roles.XOutlierFilter(method="mahalanobis"),
], "mode": "any"}
```

**Parameters:**

| Parameter | Values | Description |
|-----------|--------|-------------|
| `mode` | `"any"` (default) | Exclude sample if ANY filter flags it |
| `mode` | `"all"` | Exclude sample only if ALL filters flag it |

**Behavior:** Filters are evaluated and matching samples are removed from the training indexer. The actual data arrays are not modified -- samples are masked out via the indexer.

---

## `branch`

Creates parallel sub-pipelines. Two modes: **duplication** (same samples, different pipelines) and **separation** (disjoint sample subsets).

### Duplication Branches

All branches receive the same samples and process them independently.

**Syntax:**
```python
from n4m import roles
{"branch": [
    [roles.SNV(), PLSRegression(10)],
    [roles.MSC(), RandomForestRegressor()],
]}
```

### Separation Branches

Branches receive disjoint subsets of samples.

**By metadata column:**
```python
{"branch": {"by_metadata": "site", "steps": [roles.SNV()]}}
```

**By tag values:**
```python
{"branch": {"by_tag": "YOutlierFilter", "values": {
    "clean": False,
    "outliers": True,
}, "steps": [roles.SNV()]}}
```

**By source (multi-source datasets):**
```python
{"branch": {"by_source": True, "steps": {
    "source_0": [roles.SNV(), PLSRegression(10)],
    "source_1": [MinMaxScaler(), Ridge()],
}}}
```

**By filter:**
```python
{"branch": {"by_filter": roles.SpectralQualityFilter(min_variance=0.8), "steps": {
    "passing": [roles.SNV()],
    "failing": [StandardScaler()],
}}}
```

**Notes:**
- Duplication branches are typically followed by `{"merge": "predictions"}` for stacking.
- Separation branches are typically followed by `{"merge": "concat"}` to reassemble samples.
- A `by_metadata` model branch without a merge keeps one line of scores per group in `result.predictions`. `result.cv_best_score` and `result.best_score` cover the held-out rows of all groups, as after `{"merge": "concat"}`.
- A DAG-ML `by_metadata` model branch followed by `{"merge": "concat"}` can be exported as a `.n4a` bundle. Replaying it requires the same metadata column for every input row, for example `nirs4all.predict(bundle, {"X": X, "metadata": {"site": sites}}, engine="dag-ml")`; unseen partition values raise an error.
- A named duplication branch can also end the pipeline without a merge. With `engine="dag-ml"`, each branch model is trained and scored independently; prediction rows retain their `branch_name`.
- For a multi-source dataset, `by_source` model branches can end with `{"merge": "auto"}`. DAG-ML trains each source-local model on that source's features and reports its predictions separately. Source names in `steps` must match the dataset's source names: `source_0`, `source_1`, ... in the order of the sources. Your own names need a `MultimodalDataset`.

---

## `merge`

Combines outputs from preceding branches.

**Syntax:**
```python
# For duplication branches (stacking)
{"merge": "predictions"}   # Use OOF predictions as features for meta-model
{"merge": "features"}      # Use transformed features as input for next step
{"merge": "all"}           # Merge all available outputs

# For separation branches (reassembly)
{"merge": "concat"}        # Reassemble samples in original order

# For multi-source merging
{"merge": {"sources": "concat"}}

# Select only specific duplication-branch feature outputs
{"merge": {"features": [0, 1]}}
```

| Value | Use Case | Description |
|-------|----------|-------------|
| `"predictions"` | Duplication branches | Out-of-fold predictions become features for a meta-model |
| `"features"` | Duplication branches | Transformed feature matrices are concatenated horizontally |
| `"all"` | Duplication branches | All available outputs (features + predictions) |
| `"concat"` | Separation branches | Reassembles disjoint sample subsets in original order |

For duplication branches, `"auto"`, `True`, and `{"branch": "auto"}` select feature merging; `"concat"` also collects features in this context. A feature merge needs a downstream model. The indexed `{"features": [0, 1]}` form uses only those branch outputs, in the listed order. `"all"` combines branch features and branch-model predictions for a downstream model.

For `by_source` branches with one model per source, `"auto"`, `True`, and `{"branch": "auto"}` select source concatenation. When there is no downstream model, DAG-ML keeps the source-local model scores and prediction rows separate. Without a cross-validator, the models fit once on all training samples; `cv_best_score` is unavailable, and a test score is reported only when the dataset has a test partition.

---

## `sample_augmentation`

Applies data augmentation to training samples. Augmented samples are added to the training set but not to the test set.

**Syntax:**
```python
from n4m import roles

# One augmenter: one new row per training row
{"sample_augmentation": {
    "transformers": [roles.GaussianNoise(sigma=0.01)],
    "count": 1,
}}

# Several augmenters: each new row uses one of them
{"sample_augmentation": {
    "transformers": [
        roles.GaussianNoise(sigma=0.01),
        roles.WavelengthShift(shift_lo=-1.0, shift_hi=1.0),
    ],
    "count": 2,
}}
```

**Behavior:** The augmentation operator is applied to training data only. Augmented copies are appended to the training set. During prediction, this step is skipped.

**Notes:**
- Augmentation is only applied during training, never during prediction.
- See {doc}`../reference/augmentations` for all available augmentation operators.

---

## `feature_augmentation`

Creates multiple preprocessing views of the same data. Supports three action modes.

**Syntax:**
```python
from n4m.roles import Gaussian
from n4m import roles

# Add mode (default) - transform every active view, keep the earlier ones
{"feature_augmentation": [roles.SNV(), roles.SavitzkyGolay(window_length=11, polyorder=3, deriv=1, mode="interp")]}

# With explicit action mode
{"feature_augmentation": [roles.SNV(), Gaussian()], "action": "extend"}
{"feature_augmentation": [roles.SNV(), Gaussian()], "action": "add"}
{"feature_augmentation": [roles.SNV(), Gaussian()], "action": "replace"}
```

**Action Modes:**

| Action | Growth Pattern | Description |
|--------|---------------|-------------|
| `"add"` (default) | Multiplicative + originals | Each operator runs on every active view. Earlier views are kept, and the next steps transform them too. |
| `"extend"` | Linear | Each operator runs on the first view only. New views are added to the set. |
| `"replace"` | Multiplicative | Each operator runs on every active view. Earlier views stay in the model input, but the next steps no longer change them. |

**Example with `"extend"` (starting from raw_A):**
```
raw_A, SNV, SavitzkyGolay  (3 views)
```

**Example with `"add"` (starting from raw_A):**
```
raw_A, raw_A+SNV, raw_A+SavitzkyGolay  (3 views)
```

**Example with `"replace"` (starting from raw_A):**
```
raw_A, raw_A+SNV, raw_A+SavitzkyGolay  (3 views, raw_A is not changed by the next steps)
```

---

## `concat_transform`

Applies multiple transforms and concatenates the resulting features horizontally.

**Syntax:**
```python
from n4m import roles
{"concat_transform": [roles.SNV(), roles.SavitzkyGolay(window_length=11, polyorder=3, deriv=1, mode="interp"), roles.Detrend()]}
```

**Behavior:** Each transform is applied independently to the same input. The resulting feature matrices are concatenated along the feature axis, producing a wider feature matrix.

**Notes:**
- Different from `feature_augmentation` which creates separate preprocessing views.
- `concat_transform` produces a single 2D matrix with concatenated features.

---

## `rep_to_sources`

Converts repetition groups (multiple spectra per physical sample) into a multi-source format.

**Syntax:**
```python
{"rep_to_sources": "Sample_ID"}
```

**Behavior:** Groups spectra by the specified metadata column (e.g., `"Sample_ID"`). Each repetition becomes a separate source in the multi-source dataset.

---

## `rep_to_pp`

Converts repetition groups into separate preprocessing pipelines.

**Syntax:**
```python
{"rep_to_pp": "Sample_ID"}
```

**Behavior:** Groups spectra by the specified metadata column. Each repetition becomes a separate preprocessing view, enabling per-repetition processing.

---

## `name`

Names a model step.

**Syntax:**
```python
{"name": "PLS-10", "model": PLSRegression(n_components=10)}
```

**Behavior:** The step runs normally. The scores, the logs and the charts show the given name instead of the class name.

Serialization preserves descriptive strings under `name`, `description`, and the
reserved `metadata`, `_metadata_`, and `_tags_` fields, including dotted labels and
`n4m:` text, without resolving imports or constructing objects. This also applies
to bare mappings passed to the component serialization helpers. Constructor
arguments under `params`, `args`, `*_params`, `_grid_`, and `_zip_` retain reference
resolution, including nested argument dictionaries with a `name` key; descriptive
siblings of a string `class`, `function`, or `instance` declaration remain literal.
Literal containers are copied and still normalize class objects, arrays and
tuples. Live objects inside descriptive fields retain normal object serialization
and executable constructor-argument handling.

Keys chosen by the user are names, not fields: the branch names of
`{"branch": {"<name>": [...]}}`, the per-branch `steps` and `values` keys of a
separation branch (source names, partition values, group names) and the tag names
of `{"tag": {"<name>": filter}}`. Their bodies stay executable whatever the name
spells, including `metadata`, `name`, `description`, `params` or `class`. In a
duplication mapping, keys starting with `_` remain reserved, and a generator node
in any of these positions keeps its `_metadata_` and `_tags_` annotations literal.

The hash algorithm and inclusion policy are unchanged. Labels that previously
resolved to another canonical path can acquire different identities; labels that
previously failed resolution can now receive identities. Historical templates,
hashes and lineage records are not rewritten. Parameter-keyed `_or_` without an
argument path retains pipeline context: its reference strings resolve, while a
descriptive field in a dictionary alternative stays literal until that alternative
is placed under `params`, which can affect identity.

This correction does not add root-wrapper field support to `PipelineConfigs` and
does not make component serialization a security boundary. Repository admission
guards remain necessary. Alignment of optional-dependency checks in the nirs4all Python library is a separate
pending change; authorization can still refuse a dotted display label such as
`Plant.v2`. Studio and frontend migrations are outside this change.

---

## Combining Keywords

Multiple keywords can be combined in a single dict when they apply to the same step:

```python
from n4m import roles
# Exclude with mode
{"exclude": [roles.YOutlierFilter(), roles.XOutlierFilter()], "mode": "any"}

# Feature augmentation with action
{"feature_augmentation": [roles.SNV(), roles.Detrend()], "action": "extend"}

# Branch with steps
{"branch": {"by_source": True, "steps": {"source_0": [...], "source_1": [...]}}}
```

---

## See Also

- {doc}`../reference/generator_keywords` -- Generator syntax (`_or_`, `_range_`, `_grid_`, etc.)
- {doc}`../reference/transforms` -- Available transforms
- {doc}`../reference/augmentations` -- Available augmentation operators
- {doc}`../reference/filters` -- Available filters for `tag` and `exclude`
- {doc}`../reference/models` -- Available models
- {doc}`../reference/splitters` -- Available splitters
