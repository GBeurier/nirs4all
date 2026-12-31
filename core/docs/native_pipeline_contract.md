# Native pipeline JSON contract

Python `run`, R `nirs4all_run`, and `run` of JavaScript and MATLAB/Octave transport a public dataset plus a recipe to the native Core CLI. A recipe contains ordered `steps` (method_id, declared role, parameter map) and `candidates` (final model parameter maps). Native Methods resolves catalog identities and DAG executes fold training, OOF selection, full refit, and cold prediction. Transformer and selector state is fitted within each training fold.

The finite qualified CPU corpus starts with raw PLS and standard_scale→Ridge, including complete multiple targets and declared grouped folds. Native catalog classifier dispatch is available; classification corpus and browser generic pipelines are qualified separately. Integer classes outside exact f32 integer representation are refused by IO rather than rounded. Classes can also be [given by name](#classes-given-by-name).

## Recipes in the DAG-ML DSL

Branches, merges, choices and ranges need the DAG-ML DSL. Send this recipe in the
place of `steps` and `candidates`, through the same functions:

```json
{
  "schema": "dag-ml.pipeline-dsl.v1",
  "dsl": [
    {"branch": {
      "scatter": [{"class": "n4m:preprocessing.scatter.snv"}],
      "scale": [{"class": "n4m:preprocessing.scaling.standard_scale"}]
    }},
    {"merge": "features"},
    {"model": {
      "class": "n4m:models.pls.pls_regression",
      "params": {"n_components": {"_range_": [2, 6]}}
    }}
  ]
}
```

DAG-ML reads the recipe, and the bindings do not interpret it. See
[its rules and refusals](https://github.com/GBeurier/dag-ml/blob/main/docs/TRAINING_CONTRACTS.md#from-a-dsl-recipe-to-a-training-request).
Core adds these rules:

- An operator of Methods is written `n4m:<method_id>`. An operator of another library
  needs a [host](#operators-of-a-host-language); without one it is refused.
- A splitter is written `{"split": {"class": "n4m:splitters.kennard_stone",
  "params": {"test_size": 0.25}}}`, before every other step: it receives the raw spectra.
  The splitters of scikit-learn read no spectra, so they can come after other steps.
- `{"split": "kfold", "params": {"n_splits": 5}}` needs no library: DAG-ML makes the usual folds, whose
  words are in [Datasets and folds](datasets_and_folds.md#name-the-folds-in-a-recipe).
- The final model learns from every row that the folds name, also when a splitter gives
  one fold: with 40 rows and `test_size: 0.25`, the fold model learns from 30 rows and the
  final model from 40. `refit_scope: holdout_train` in `split_invocation` keeps the
  held-out rows of the one fold out of the final model.
- `fit_inputs` goes beside the operator or in its `params`, and
  `allow_training_rows_in_artifact` in its `params`. `{"fit_inputs": {"sample_weight":
  "weight"}}` reads the metadata column `weight`. An operand that no step reads is refused.
- `{"split": ..., "group_by": "batch"}` keeps the rows of each batch in one part of every
  fold, with every splitter. Several columns give one group for each combination of their
  values. A splitter that reads no groups receives one row for each group: the mean
  spectrum, and the mean target or the most frequent class. Example: Kennard-Stone with
  `test_size: 0.25` on 12 batches holds out 3 batches. The rows of a partition without a
  value in the column are one group, and a warning gives their number. `groups` names the
  groups of the dataset.
- `group_features` beside `group_by` changes the spectrum of a group: `mean`, `median` or
  `first`, its first row. `group_target` is `mean`, `mode` (the most frequent value) or `first`.
  Example: `{"split": ..., "group_by": "batch", "group_features": "median"}`.
- Without `group_by`, a splitter that reads groups receives those of the dataset. One that
  reads none, such as `KFold`, shares out the rows, and a warning says that the groups are not
  used. The scans of one sample still stay in one part.
- `train_params` beside a model changes the parameters of every fit, and `refit_params`
  those of the final fit only. Example: `"refit_params": {"max_iter": 5000}`.
- A method that requires `axis` reads the axis of the dataset when `fit_inputs` has none.
- A model of several blocks, such as `models.multiblock.mb_pls`, reads one block for each
  source, after the steps of this source. `{"fit_inputs": {"blocks": [50, 80]}}` gives the
  number of columns of each block instead. A transform of several blocks, such as
  `models.multiblock.on_pls`, needs `{"merge": {"sources": "concat"}}` before it, since a step
  reads each source alone.
- A step that fits against a second instrument names it by its position among the two sources of
  the dataset: `"fit_inputs": {"target_source": 1}`. The steps and the model read the other source.
  `source_id` and `reference` of the configuration keep both names, also in the `.n4a` file. New rows
  come from the first one: another source is refused by its name, and one source without a name is accepted.
- Every generated pipeline ends in a model for the task of the dataset. The
  dataset has one source.
- Variant `i` of the outcome is generated pipeline `i`. A tied score goes to the
  first one.

### Several views of the spectra

`feature_augmentation` adds views beside the columns that enter the step. This model reads
the raw spectra, their SNV, and the detrended scaled spectra, side by side:

```json
[
  {"feature_augmentation": [
    {"class": "n4m:preprocessing.scatter.snv"},
    [{"class": "n4m:preprocessing.scaling.standard_scale"}, {"class": "n4m:preprocessing.baselines.detrend"}]
  ]},
  {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 4}}}
]
```

`concat_transform` takes the same list and gives the views only. `{"_or_": [A, B, C], "pick": 2}`
in the place of the list tries every pair of views.

The next steps change each view alone, with a fit of their own, until a model or a merge
joins the views. An SNV after the step above normalizes each of the three spectra of a row,
and not one long spectrum. After a first `feature_augmentation`, the `action` of the next
one tells which views it reads:

| `action` | Each operator reads | The next steps change |
| --- | --- | --- |
| `add` (default) | every view | every view |
| `extend` | the first view | every view |
| `replace` | every view | the new views; the earlier ones reach the model as they are |

### Several filters in one `exclude`

`exclude` removes training rows, in each fold and before the final model. It never removes
a row to predict. With several filters, `mode` tells which rows go:

```json
{"exclude": [
  {"class": "n4m:filters.y_outlier", "params": {"method": "zscore", "threshold": 3.0}},
  {"class": "n4m:filters.high_leverage"}
], "mode": "any"}
```

`any`, the default, removes the rows that one filter flags, and `all` the rows that every
filter flags. All the filters learn from the rows that enter the step. Two `exclude` steps
in a row differ: the second filter learns from the rows that the first one kept.

### Copies of training rows

`sample_augmentation` adds changed copies of the training rows, in each fold and before the
final model. A row to validate, to test or to predict never gets one, and no score reads one.
This recipe adds two copies of each row, each from one of the two augmenters:

```json
{"sample_augmentation": {
  "transformers": [
    {"class": "n4m:augmentation.noise.gaussian_noise", "params": {"sigma": 0.01}},
    {"class": "n4m:augmentation.noise.multiplicative_noise", "params": {"sigma_gain": 0.02}}
  ],
  "count": 2, "selection": "random", "random_state": 42
}}
```

| Option | Meaning |
| --- | --- |
| `count` | Copies of each row, 1 by default |
| `selection` | `random`, the default, draws the augmenter of each copy. `all` takes them in turn: with `count: 2`, each row gets one copy of each |
| `random_state` | Seed of the step. Without it, the seed of the recipe, or 91 |
| `balance` | `y`, for classes or for intervals of a numeric target, or a text column of `metadata`. The small groups get copies, up to the size of the largest one in the fit; `count` is not read |
| `target_size`, `max_factor`, `ref_percentage` | One of them, with `balance`: the rows of each group, the largest growth of a group, or a part of the largest group |
| `bins`, `binning_strategy` | With `balance: y` and a numeric target: the number of intervals, 10 by default, of `equal_width` or by `quantile`. Methods computes them from the training rows of each fit |
| `variation_scope` | For each augmenter that does not write it: `sample` calls it for each row, with a seed of the row, `batch` once for all the rows. The value that an augmenter writes comes first, also for an operator of a host library. In one call, an augmenter with this parameter changes all the rows alike, and another one can still draw for each. Without the option, only an augmenter that reads several rows and an operator of a host library get one call |
| `bin_balancing` | `sample`, the default, shares the copies of an interval between its rows. `value` shares them between its distinct targets first |

Example: a fit with 7 rows of class A and 5 of class B gets 2 copies of class B with
`balance: y`.

- The draw of a copy depends on its sample name, on its number and on the place of the
  augmenter and of the step. The order of the rows and the fold do not change it. Two
  equal augmenters give two different copies. An augmenter has its own `seed` if its
  `params` give one.
- `fit_observation.origins` in the `lineage` of the outcome names the original of each copy.
- A second step copies the original rows, not the copies of the first one.
- An augmenter that reads several rows together, such as Mixup or a noise with
  `variation_scope: batch`, follows their order.
- An operator of a host library, such as a scikit-learn transformer, learns from the
  original rows of the fit and then changes a copy of them, once for each number of copy.
- Refused before any fit: `balance: y` with several targets, a balance column without a text for
  each row, a mixing augmenter such as Mixup beside another one or with `balance`, and `exclude`
  or a branch by filter, tag or metadata after a mixing augmenter: a mix follows neither of its
  two rows.
- After the other augmenters, `exclude`, `tag` and a branch by filter judge the original rows.
  A copy is removed with its row, and goes to the branch or to the group of its row.
- In `steps`, an augmenter with an `augmentation_policy` keeps its rule: one copy of each
  row, with one draw for all of them. Several of them can follow each other.

A dataset can have copies itself, made before the run. The record names the row that each row
copies in `copy_of`, beside `origin_ids`, with `null` for the measured rows:

```json
{"origin_ids": ["a", "b", "a"], "fold_ids": [null, null, null], "copy_of": [null, null, "a"]}
```

A copy is a training row with the target, the origin and the fold of its row. It trains in each fit that
its row trains, and nothing else reads it: no fold, splitter, filter, score or search. A filter
that removes a row removes its copies. In a branch by filter, tag or metadata, a copy goes with its row.

### Search pipelines and parameters

`tuning` beside `dsl` searches the generated pipelines, the steps and the parameters of
the operators together. Without `engine`, the optimiser of Methods proposes the trials:

```json
{
  "schema": "dag-ml.pipeline-dsl.v1",
  "dsl": [
    {"_or_": [null, {"class": "n4m:preprocessing.scaling.standard_scale"}]},
    {"model": {"_or_": [
      {"class": "n4m:models.regularized.ridge"},
      {"class": "n4m:models.pls.pls_regression"}
    ]}}
  ],
  "tuning": {
    "sampler": "tpe", "pruner": "median", "seed": 17, "n_trials": 40,
    "space": {
      "model.alpha": {"type": "float", "low": 0.01, "high": 10, "log": true},
      "model.n_components": [1, 2, 4, 8]
    }
  }
}
```

- A name of `space` is `model.<parameter>`, `<name>.<parameter>` for the step with this
  `name`, or the `name` of a step alone. Its value is a list, a range
  `{type, low, high, step, log}` of type `int` or `float`, or a short form such as
  `[int, 1, 7]`. A trial gives a value only to the parameters that its operators have. A
  parameter that no operator has is refused.
- The name of a step alone takes a list of operators. `passthrough` leaves the step out.
- `sampler` is `tpe` (default), `random`, `sobol`, `lhs`, `ternary`, `ga`, `pso`, `cmaes`,
  `gp_ei` or `grid`. `pruner` is `none` (default), `median`, `asha`, `hyperband` or
  `racing`. The default of `seed` is 0, and of `n_trials` 50.
- `grid` tries each combination once, in the order of the recipe. A range of type `float`
  needs a `step`. Without `n_trials`, the whole grid is tried.
- `engine: optuna` proposes with Optuna, in the Python SDK only. The folds and the scores
  stay those of this page. Another language refuses it.
- Every trial has the same folds. The rank is the mean of the fold scores, and a tie
  goes to the first trial. A failed or pruned trial never wins. Test rows are not read.
- `variant_records` of the outcome gives each trial: its steps, its values, its status
  and its score. `diagnostics.tuning` gives the winner. The score of the winner is
  optimistic, because the search chose it: use test rows for an independent score.
- `results.manifest.run.searches` gives the engine, the sampler, the pruner and the seed
  that the search used, its best parameters, and the parameters, the state, the score and
  the time of each trial.
- `search_checkpoint` beside `pipeline`, the option `checkpoint` of the Python `run`,
  names a file that keeps the finished trials of
  `tuning`. A run that finds the file does not fit these trials again and tries the rest of
  `n_trials`: it has the result of a run without a stop. Other data, folds, steps or options,
  even one more value in a list of `space`, are refused before any fit. `{"storage": <folder>, "study_name": <name>, "resume": true}` names the file by
  its study, and a search without `resume` starts the file again.
- A parameter of `space` has the name of its step, `ridge__alpha` or `ridge.alpha`, or is a
  parameter of the model, as `alpha`. The results keep the written name.
- `score_sample_ids` in `tuning` names the training rows that score the trials. No model
  learns from them, the final one included, and a notice of the run gives their number.
- `metric` in `tuning` can be a measure of the prediction intervals: `conformal_mean_width`,
  `conformal_median_width`, `conformal_mean_interval_score` (also `conformal_interval_score`),
  `conformal_abs_coverage_gap`, `conformal_missed_rate` or `conformal_observed_coverage`. It needs
  `calibration_sample_ids`, training rows from which no model learns. Each trial predicts them, takes
  from them the half width for `coverage` (0.9), and drops this calibrator. The rows of one sample or
  group give one score. The two widths need nothing else: the calibration rows then validate the only
  fold. The other metrics are measured on `score_sample_ids`, which are other training rows, and the
  calibration rows are in no score. The results keep the ordinary metrics.
- A search on the coverage gap, the missed rate or the observed coverage runs with a warning: every
  trial has the asked coverage by construction, so the metric ranks the draw of the score rows. Use
  `conformal_interval_score` or a width.
- A notice says which rows chose the parameters. They cannot calibrate the final intervals:
  `pipeline-calibrate` on them gives a warning and the guarantee `invalidated`. Give it other rows.
- `score_data` beside `pipeline` is a dataset with these rows, when they are not in the first
  one, `calibration_data` is the same for `calibration_sample_ids`, and `test_data` is a
  dataset with test rows. They have the sources of the first dataset
  and take its bands. IO joins them to it, and the run is that of the one dataset. A row with
  only a number gets another name, `score:s0` or `test:s0`, and `dataset:s0` in the first dataset when a new
  row has the name `s0`. A name in two datasets is refused, and so
  is a row that both take from one place of one dataset: `parent` of a record is `{"dataset", "rows"}`, the identity
  of the dataset that its rows come from and their places there. A record without it is its own dataset, which IO knows by
  its spectra and its targets.
- A retrain searches again on the new rows, with the same seed.
- A page searches too, and refuses `search_checkpoint`, which is a file. Each pipeline has one model:
  a stack is refused.

### Search the parameters inside each fold

`finetune_params` in the model step searches the parameters of this model once
for each fold, then once for the final model:

```json
{
  "schema": "dag-ml.pipeline-dsl.v1",
  "dsl": [
    {"class": "n4m:preprocessing.scatter.snv"},
    {
      "model": {"class": "n4m:models.pls.pls_regression"},
      "finetune_params": {
        "sampler": "sobol", "n_trials": 14,
        "model_params": {"n_components": {"type": "int", "low": 1, "high": 7}}
      }
    }
  ]
}
```

- The search of a fold uses only the training rows of this fold, which it splits again
  into inner folds. The fold is then fitted with its winner. Its held-out rows took no
  part in the choice, so the score of the run is not optimistic.
- A splitter makes the inner folds again, on the rows of the fold. With declared folds,
  the inner folds are the other declared folds: declare at least three. Without either,
  two inner folds alternate. Groups, repetitions and origins stay together.
- The final model has a search of its own, on all the training rows with the folds of the
  run. When a splitter gives one fold, the final model takes the winner of this fold.
- `model_params` has the names of the parameters without `model.`. The values and
  `engine`, `sampler`, `pruner`, `seed` and `n_trials` are those of `tuning`. `metric` is RMSE or
  balanced accuracy when it is absent. `eval_mode` joins the scores of the inner folds:
  `mean` (default) or `best`.
- `approach: single` ranks the trials on one part of 20 % of the training rows, drawn with
  the seed, in place of the inner folds (`grouped`, the default).
- `refit_params` beside `finetune_params` changes parameters of the final model only.
- `fold_searches` of the outcome gives each search: its fold, its winner in `params`, the
  score of the winner and every trial. The final model has no `fold_id`.
- With `_or_`, each pipeline has its own searches.
- Three folds and 50 trials make 450 fits for the searches: 2 inner folds for each of
  the 3 folds, and 3 for the final model.
- A retrain searches again on the new rows, with the same seed.
- Refused: a search on a step that is not a model (use `tuning`), a
  model in a branch or a stack, and `tuning` in the same recipe.

### Rows of a filter in their own branch

A branch by filter sends the rows that a filter keeps to one chain of steps, and the
rows that it flags to another. The merge puts every row back in its place:

```json
[
  {"branch": {
    "by_filter": {"class": "n4m:filters.spectral_quality", "params": {"max_value": 2.5}},
    "names": ["usual", "saturated"],
    "steps": {
      "usual": [{"class": "n4m:preprocessing.scatter.snv"}],
      "saturated": [{"class": "n4m:preprocessing.scatter.msc"}]
    }
  }},
  {"merge": "features"},
  {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 4}}}
]
```

`{"tag": {"high": F}}` followed by `{"branch": {"by_tag": "high", "values": {"usual": false,
"saturated": true}, "steps": ...}}` gives the same result.

- In each fold and in the refit, the filter and the steps of a branch learn from the
  training rows only. The filter then marks the validation, test and new rows from
  their spectra.
- When a branch gets no training row, its steps learn from all training rows. A
  warning of the outcome names the fits and gives their number of rows. There is no
  warning for steps that learn nothing from the rows, such as SNV.
- Both branches must give the same number of columns.
- A filter that needs `y`, or that has no stored state, cannot choose the branch of new
  rows and is refused: `filters.y_outlier`, `filters.x_outlier`, `filters.composite`. A
  `tag` without a branch accepts them. It changes no result, and the lineage of
  the outcome gives the number of flagged rows (`native_flagged_rows`).
- A stack after such a branch is refused.

### Rows of a metadata group in their own branch

A branch by metadata sends each row to the steps of its group: its text in one column
of the `metadata` of the dataset. The merge puts every row back in its place, and one
model learns from all of them:

```json
[
  {"branch": {"by_metadata": "site", "steps": [{"class": "n4m:preprocessing.scatter.msc"}]}},
  {"merge": "features"},
  {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 4}}}
]
```

The dataset gives one text to each sample: `"metadata": {"site": ["Lot 1", "Lot 2", ...]}`.
A number or a boolean is read as its text: `2` and `2.0` are the group `2`.
`steps` can also be an object with one list for each group, `{"Lot 1": [...], "Lot 2":
[...]}`. Its names must be exactly the groups of the training rows.

- The groups are those of the training rows. In each fold and in the refit, the steps of
  a group learn from the training rows of this group.
- When a fold has no training row of a group, the steps of this group learn from all
  training rows of the fold. A warning of the outcome names the fits, as for a filter.
- A prediction needs the column for the new rows: the key `metadata` of
  `predict`, with the same form as in the dataset. The other columns are
  accepted and not read. A recipe without this branch needs no metadata. In the SDKs it
  is the argument `metadata` of the prediction:
  - Python: `model.predict(X, sample_ids=ids, metadata={"site": [...]})`
  - R: `nirs4all_predict(model, nirs4all_dataset(X, sample_ids = ids, metadata = table))`
  - Octave: `model.predict(X, 'sample_ids', ids, 'metadata', struct('site', {{...}}))`
  - JavaScript: `model.predict(X, {sample_ids, metadata: {site: [...]}})`. In a web page,
    the prediction dataset carries its `metadata`.
- A row without a text, or of a group that has no training row, is refused with its name,
  in training and in prediction. A missing column is refused with the name of the column.
- Every group must give the same number of columns.
- A choice inside the branch is refused. Choices after the merge, or between complete
  recipes, run. A residual model can follow the merge.

### Steps for the spectra of another instrument

The training rows come from one instrument and the test rows from another one.
`auto_transfer_preproc` compares candidate steps, and the best ones take its place:

```yaml
pipeline:
  - auto_transfer_preproc:
      preprocessing_spec:
        - {class: "n4m:preprocessing.scatter.snv"}
        - [{class: "n4m:preprocessing.scatter.msc"}, {class: "n4m:preprocessing.scaling.standard_scale"}]
      top_k: 3
  - {model: {class: "n4m:models.pls.pls_regression", params: {n_components: 5}}}
```

| Option | Default | Meaning |
| --- | --- | --- |
| `preprocessing_spec` | a list of usual corrections | The candidates: steps, lists of steps, or a generator |
| `depth`, `keep` | 1, 5 | `depth: 2` also compares chains of two of the `keep` best candidates |
| `top_k` | 3 | The largest number of chains that go to the recipe, whose folds compare them. The folds see the errors of the model, and the measures of the spectra do not. With 1, the best chain runs alone. A chain that ranks after no step at all does not go to the recipe |
| `merge` | `false` | Give these `top_k` chains side by side to one model, in place of comparing them |
| `n_components` | 10 | The principal components of the measures |
| `weights` | `centroid` 0.4, `covariance` 0.3, `spread` 0.2, `evr` 0.1 | The part of each measure in the rank |

- Each candidate learns from the spectra of the training rows and transforms both sets.
  `utilities.transfer_metrics` of Methods then measures how far the two sets are from each
  other, before and after. No step at all is always a candidate.
- The choice reads spectra only, never a target. It is made once, before the folds, so it
  sees the spectra of all training rows, and those of the test rows. The scores of the folds
  do not repeat it.
- The model keeps the chosen steps: a later training on other rows does not choose again.
  `results.manifest.run.transfer_choice` gives the measures and the rank of each chain.
- Only plain steps can stand before it, and they are applied first. A candidate that needs
  the target is refused.
- The command `transfer-choice --input request.json --methods-library LIB` compares the
  candidates without a run. The request has `dataset` and `options`, and the answer also has
  `pipeline`, the steps to write in a recipe.

### One model for each group

A model at the end of the steps gives one model to each group, and the branch ends the
recipe. The predictions are joined; `{"merge": "concat"}` after the branch says the same:

```json
[
  {"branch": {"by_metadata": "site", "steps": [
    {"class": "n4m:preprocessing.scaling.standard_scale"},
    {"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": 1.0}}}
  ]}}
]
```

- In each fold and in the refit, the steps and the model of a group learn from the
  training rows of this group. A step before the branch, on X or on the target, learns
  from the rows of every group.
- The scores are those of the joined predictions, where each row is once. The outcome
  also holds the predictions and the scores of each group model.
- A new row gets the model of its group. The rules on the column and on unknown groups
  are those of the branch above.
- A fold without a training row of a group is refused before any fit, with the names of
  the group and of the fold: no model could predict these rows. Use folds that keep each
  group in training, or put one model after the merge.
- For classes, a group whose training rows miss a class gives it the probability zero.
- `steps` can be an object with one list for each group, each with its own model.
- Refused: several models for one group, a choice or a search of parameters in the branch,
  another model before it, and a training augmentation before it.

### Stacks and final models

A merge of predictions gives a model the predictions of earlier models. For each training row
they come from models that did not see the row:

```json
[
  {"branch": {
    "snv": [{"class": "n4m:preprocessing.scatter.snv"},
            {"model": "n4m:models.pls.pls_regression", "name": "PLS"},
            {"model": "n4m:models.regularized.ridge", "name": "Ridge"}],
    "msc": [{"class": "n4m:preprocessing.scatter.msc"}, {"model": "n4m:models.pls.pls_regression"}]
  }},
  {"merge": {"predictions": [{"branch": "snv", "select": "best"}, {"branch": "msc"}]}},
  {"model": "n4m:models.regularized.ridge"}
]
```

| Merge | What the next model reads |
| --- | --- |
| `"predictions"` | Every model of the branches, or every model before the merge without a branch |
| `{"predictions": [...]}` | The entries, in their order. `select` is `all`, `best`, `{"top_k": 2}` or a list of names; `{"names": [...], "strict": false}` leaves out the names that no model has, and `{"previous": {"exclude_classes": ["ridge"], "stacks": false}}` reads every model before the merge, or in the branch step before it, without these classes and stacks; `aggregate: mean` gives one column. An entry without `branch` names models of the whole recipe |
| `"all"` | The features of the branches, then the predictions |
| `"predictions"` with `include_original: true` | The features that enter the branch, then the predictions |
| `"mean"`, as the last step | No model: the result is the mean, or the class with the highest mean probability |

- `best` and `top_k` rank the models on the inner folds of each fit, by the `metric` of the
  entry, else that of the run, else RMSE or balanced accuracy. No validation or test row takes part.
- Classifiers always give their probabilities, never class numbers, which have no order.
- A model that no later step reads is a final model. `[PLS, Ridge]` has two, and each one has
  its own scores and rank. The best one is refitted, and is the model of the run.
- A model of the branch that the merge does not read is not trained, and a notice names it.
- Steps can stand between `"predictions"` and the models. They read the table of the predictions
  as features: `[..., {"merge": "predictions"}, scaler, model]`. A residual model can follow this
  merge too, and its base and its learner read the same table.
- New rows are read with the earlier models fitted on all the training rows. With
  `"test_aggregation"` in the merge, they are read with the models of the folds: `mean`,
  `weighted_mean` by their validation scores, or `best_fold` of each model. For example
  `{"merge": {"predictions": "all", "test_aggregation": "weighted_mean"}}`. The scores of the
  cross-validation do not change. The record and the `.n4a` file then hold these models too:
  each one is an entry of `refit_artifacts` and of the inspected state members with its `fold_id`.
- Refused: a step between `"all"` and the model, `exclude` or an augmentation after a merge of
  predictions, a mean weighted over all branches, a stack that reads a residual model, and
  `finetune_params` of a model that reads the predictions of other models.

### Classes given by name

A classification target can hold the names of the classes. Write them in the dataset as
they are. Do not sort or number them:

```json
"task_type": "classification",
"target_names": ["cereal"],
"y": {"dtype": "<U8", "shape": [4], "values": ["wheat", "Oat", "épeautre", "wheat"]}
```

The recipe is the same as for classes given as integers. The prediction holds the names:

- Python: `model = nirs4all.run(recipe, data)`, then
  `nirs4all.predict(model, X, sample_ids=ids).y_pred`
- R: `result <- nirs4all_run(recipe, data)`, then
  `nirs4all_predict(result, X, ids)$y_pred`. The classes can be a factor; the order
  of its levels is not used.
- Octave: `result = nirs4all.run(recipe, data);`, then
  `answer = nirs4all.predict(result, X, 'sample_ids', ids); answer.y_pred`
- JavaScript: `const result = await run(recipe, data)`, then
  `(await predict(result, X, { sample_ids: ids })).y_pred`
- Rust: `nirs4all::predict(&request, &library, "run:predict")?["labels"]`, or `class_labels`
  of the result of `predict_n4a_model`

A prediction of such a model has two more keys:

| Key | Content |
| --- | --- |
| `labels` | One name for each row, in the order of the samples of the answer |
| `class_labels` | The name of each class number, from 0. It is also the order of the probability columns |

The other values of the answer stay numbers: `1` is the second name of `class_labels`.
With several targets, `labels` has one list of names for each row, and `class_labels` one list
for each target. `class_names` of a result row has the same form.
When the classes are numbers, there is no `labels`, and `class_labels` has these numbers beside
the probabilities.
In the example, `class_labels` is `["Oat", "wheat", "épeautre"]`: the names of the
observed training rows, in the order of their code points. A name that only a test row has
is not a class of the model. See
[Text classes](https://github.com/GBeurier/nirs4all-io/blob/main/docs/DATASET_EXCHANGE.md#text-classes)
for the rules on names.

The model file holds the names, in `class_labels` of its output binding, so another language
reads them without the training data. A model without folds holds them in
`native_pipeline_class_labels` of its campaign metadata. A retrain takes the names of the
new rows. When `class_labels` of the binding is empty, the numbers are the classes.

Refused: an empty name that is not masked, `true` and `false` as classes, and a conformal
calibration of the model.

### Steps on the target

`y_processing` transforms the target that the model learns. Write it before the model:

```json
[
  {"y_processing": {"class": "n4m:preprocessing.scaling.standard_scale"}},
  {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 2, "scale_y": false}}}
]
```

- In each fold and for the final model, the step learns from the targets that the model is
  fitted on: the training rows of this fit, without the rows that `exclude` removed.
- Every prediction is in the original unit before it is scored or read by another step.
  This holds for the folds, the test rows, the final model and new rows.
- A list holds several operations. They are applied in sequence and inverted in reverse order.
- The operations are the ones of Methods with an exact inverse: `standard_scale`,
  `simple_scale`, `normalize` and `baseline` of `preprocessing.scaling`. Several targets are
  scaled one by one.
- A filter on the target (`exclude`, `tag`) judges the original values, before the step or
  after it.
- In a residual model, the base learns the transformed target. The learner fits differences
  in the original unit, without the step.

- One step without an inverse runs: `{"class":
  "n4m:preprocessing.resampling.range_discretizer", "params": {"edges": [10, 12]}}` cuts the
  target into classes at the points of the recipe, and the run is a classification. The
  classes are the numbers 0, 1 and 2, and a target of exactly 10 is in class 1. It is the
  only step on the target, before every model.

Refused before any fit: another step without inverse, a classification target, and a step
that no model follows. A classifier after `kbins_discretizer` is refused too: its intervals
are learned from the rows, so a class would have another meaning in each fold.

The model node stores the fitted steps beside its own state, as artifacts named
`<node>:<variant>:target:<number>:refit`. A model never predicts without one of them, and a
version of Core that does not know them refuses the file. A retrain runs the recipe again on
the new rows, so the steps are fitted again.

### Residual models

A second model can learn what the first one misses. The step is the last of the recipe:

```json
{"residual": {
  "base": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 3}},
  "learner": {"class": "n4m:models.regularized.ridge", "params": {"alpha": 1.0}},
  "gate": "auto"
}}
```

The prediction is `base + lam * gate * learner`, with `lam` 1 by default.

- The learner fits the target minus the prediction of the base. Two inner folds give
  these predictions, so no row is predicted by a base that was fitted on it. On few rows, a
  model of such a fold can have too few of them: `inner_cv` beside the steps makes more folds.
- After `merge: all`, both models read the features and the predictions of the branches.
- `gate: auto`, the default, computes the weight of the learner between 0 and 1 from
  out-of-fold corrections. With `gate: false` the weight is 1, and a number is taken
  as it is. `execution_bundle.metadata.residual_gates` lists the automatic weights.
- Both models are regressors of Methods. The steps before them prepare the spectra or
  the target. A classification dataset is refused.
- `oof_averages` holds one block for the base, one for the learner and one for the
  model. The output of the outcome names the node of the model.

The exported schema is `nirs4all.native-pipeline.v2`. Export, load, predict and
retrain are the same functions as below. `export --input <record> --destination
model.n4a` writes the run as a `.n4a` file (a name without a suffix gets `.n4a`, and `model.json`
gets the JSON record), and `load_model --archive model.n4a` gives
the record back, without the result rows. `inspect_n4a`, `n4a-predict` and `n4a-retrain`
read this file. The file has the recipe as the user wrote it (`recipe.json`), the scores
and one member for each fitted state. It has no row of the dataset, but it has the
predictions of the run. `n4a-retrain` runs the recipe again on the new rows, with its
folds and its selection. `--mode transfer` keeps the fitted steps before the model: see
[native n4a actions](n4a_native_actions.md).

### The fitted states of a record

The record of a run has version 2. Its field `states` has each fitted state once, by the SHA-256
of its bytes, and `training_outcome` and `package` name the states by this digest:

- In a JSON text or file, a state is base64.
- In Rust and Python, the states stay bytes beside the JSON. `run_states::beside` gives Core the
  states of the records in a request, and returns the ones of the records in the answer. A record
  then has `null` in place of each text. `NativePipeline` in Python does this itself, and
  `to_dict` gives the record with base64.
- In a `.n4a` file, a state is a binary member. The view that `inspect` gives names the states
  and does not repeat their bytes.

The signatures of the outcome and of the package cover the digest and the size of each state, and
Core checks the bytes against them when it reads a record.

## Several recipes and several datasets

One request runs each recipe on each dataset. It has `datasets` and `pipelines` in place of
`dataset` and `pipeline`, and goes to the same function (`run`) and the same command
(`run`):

```json
{
  "datasets": [{"dataset": {"schema": "nirs4all.dataset.v1"}}, {"dataset": {"schema": "nirs4all.dataset.v1"}}],
  "pipelines": [{"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"id": "ridge", "pipeline": []}}]
}
```

An item of `datasets` can also have `folds`, `refit_scope`, `aggregate`, `repetition` and `operands`. The answer is
`{"schema": "nirs4all.pipeline-runs.v1", "schema_version": 1, "runs": [...], "failed": [...], "warnings": [...]}`.
`runs` has the complete record of each pair, the recipes of the first dataset first. The run IDs are
the one of the request with the number of the pair: `.1`, `.2` and so on. When an operator fails in
the cross-validation of a pair, the other pairs go on. The pair is then in `failed`, with the places
`pipeline` and `dataset` of the request, the `error` of the operator with its fold, and the
`message` that names the step. `warnings` has one sentence for the user. The request stops when no
pair worked, or for any other error, such as a wrong recipe, and the error names the pair:
`pipelines[1] on datasets[0]: ...`. The rows of the results show the name of the dataset and the
`id` of the recipe as `dataset` and `pipeline`. A second dataset with the name `corn` is `corn_2`.

`results` accepts the `results` of one run, or the list of those of several runs:

| Request | Answer |
| --- | --- |
| `{"name": "query", "filters": {}}` | The rows that have every given value |
| `{"name": "top", "n": 5}` | The best rows by the validation score |
| `{"name": "best"}` | `final`, the refitted model that cross-validation selected over all the runs, and `cv`, the best model in cross-validation |
| `{"name": "report"}` | The table of the models |
| `{"name": "compare", "rows": [{"branch_name": "snv"}, {"branch_name": "msc"}]}` | For each pair of rows: their scores on the samples that both predict, `difference` (first minus second), `better`, `n_rows` and `n_units`, the number of independent samples |
| `{"name": "summary", "by": ["branch_name"], "metrics": ["rmse"]}` | For each group of rows: `count`, `mean`, `sd` (population), `min` and `max` of the scores over the single folds, and its `rank` |
| `{"name": "models"}` | Each model name, with its best score in cross-validation and its refitted model |
| `{"name": "validate"}` | Whether the predictions and scores hold a NaN or miss, and where |
| `{"name": "classes"}` | `classes` of the final model, names or numbers, in the order of its probabilities. A regression has none |
| `{"name": "notes"}` | `warnings`, `notices` and `failed`, of the runs and of the request |

`query` and `top` take `aggregate`, the member of [Repeated measurements](#repeated-measurements),
on a finished run too: they answer the rows by sample, with the scores of DAG-ML on them. A row
also has `branch_name` (for a branch by metadata, the group), `params` (those of its model, as
written), `best_params` (those that the search of its fold chose), `preprocessings`, `n_samples` and
`n_features`, and `query` filters by `branch_name`. `weights` of a `w_avg` row on the train or the
test rows gives the part of each fold, from its validation score. The other rows have none: on
the validation rows, one model predicts each row, so `w_avg` is `avg`.

In `compare`, each of `rows` has the filters of `query` and must name one row. Without `fold_id` it
is the average over the folds, or the final model when `partition` is `test`. `metric` is the
selection metric by default. A score on all common samples together can differ from the mean of
the scores of the folds. The answer has no confidence interval.

Errors on several datasets, such as an RMSE, have no common scale. `best`, `top`, `summary` and `report` then add
`rank_notice`, and `group_by: ["dataset"]` in `top` ranks inside each dataset. They also add it
when one recipe of a list has a splitter and another one uses the declared validation rows. The recipes with a splitter
rank first.

Recipes that do not predict the same rows of the ranked partition, whatever the reason, are ranked on the rows that all
of them predict and know the true value of, and `rank_notice` gives their number. `best`, `top`, `summary`, `report` and
the command `workspace-best` follow this rule, and `compare` reads the common rows of its two rows. Each row then has two scores: `rank_score` counts every row that its recipe
predicts, and `rank_score_common` counts the common rows. The second one gave the order, so a row can stand before
another one with a better `rank_score`. The other rankings have no `rank_score_common`.
A view that a workspace gives without arrays has in each row `scored_rows`, the fingerprint of its samples and their true
values. Recipes with the same ones rank as with the arrays, and the others are refused: read them with their arrays. `compare` always needs the arrays.

The test scores take no part in `best`. Runs with different selection metrics have no common
ranking: give `metric`, or the `dataset` to rank.

Runs on one dataset name compare when their target is the same: the same classes, the same cut points or
none, and the same true values for the samples that they share, on the partition that ranks. A target and its reading
as float32 are the same one: `target_dtype` in `manifest.run` says `float32` for a user who gave such numbers. Two float64
targets compare digit by digit, and a missing value is no other value. If not, `best` and `compare` refuse with the
reason, and `top` and `summary` give it in `rank_notice`. A target that one run cuts and that another one reads
as classes counts as two targets.

A request with `model`, the answer of `run`, in place of `results` reads the runs that it
holds, one or several. `notes` needs it. `model` takes the same `model`, and a `row` of
these answers, and gives the record of the model of that row. Without `row`, it is the best model. The record of a base
model of a stack keeps the complete recipe, and predicts with the base model.

In Python:

```python
import nirs4all

result = nirs4all.run([ridge, pls], [wheat, barley])
result.best_rmse
result.per_dataset["barley"].best_rmse
```

A recipe that is correct but that this version does not run has a refusal of its own kind:
`RunError::unsupported` in Rust, `UnsupportedRecipe` in Python.

## Workers, stop and resume

Four fields beside `pipeline`, or beside `datasets`, say how a run computes and where it
stays. They change no score, no selection and no signed result, and the results do not name
them.

- `n_jobs` is the number of workers of the cross-validation, from 1, and -1 is one for each
  processor. A worker computes one fold of one candidate, or one whole candidate when a step
  reads out-of-fold predictions, as in a stack. A `finetune_params` search runs in the worker
  of its fold. The refit and the trials of `tuning` have one worker.
- `checkpoint` names a file that keeps each finished fold, as lines of JSON. When a run
  stopped, by the caller or by a crash, the same call takes the finished folds from the file
  and computes the others. It gives the result of a run without a stop. Every pair of a call
  with several recipes and datasets has its part of the file.

- `workspace` is the folder of a [workspace](native_workspace.md), created when it is absent.
  It keeps each run of a DSL recipe with its results and its model when the run ends. A run
  that fails is kept with its error and its dates, and is listed as `failed`. A run that the
  caller stopped, or a recipe that this version does not run, is not listed.
- `results_path` is a folder that gets one experiment for each run, named by the run: its
  scores, its predictions and its model.

`run` in the manifest of the results has `recipe`, the recipe as it was given, and the dates
`started_at` and `completed_at` in UTC. WebAssembly has no clock and gives no date.

A checkpoint with another recipe, seed, dataset, set of folds or library version is refused, and
the message names the difference. A change in the code of an operator that has no version,
such as a class of your script, is not seen: take a new file. With `tuning`, the trials
need `search_checkpoint` too, and a run with `checkpoint` alone is refused.

A method of Methods runs in the threads of Core. A host gives each worker its own host with
`Host::worker`, or says that it takes several calls together. The Python host starts one
process for each worker, and sends it the operators with cloudpickle. An operator that
cannot be sent is refused with its reason. A worker keeps the thread settings of its
libraries, because another number of threads can change the last digits.

A binding can follow a run. It receives one record for each finished task: `node_id`,
`phase`, `variant_id`, `fold_id`, `elapsed_ns`, `folds_done`, `folds_total`, and `pair` in a
call with several recipes or datasets. It is `runs::watch` in Rust, `progress` in Python and
JavaScript, and `--progress stderr` on the command line, one line with `nirs4all-task` and
JSON for each task. `--trials stderr` writes the finished trials of a search after each new
one, in a line with `nirs4all-trials` and JSON, and the run stops when the file of
`--stop <file>` exists. In R, `nirs4all_run()` has `progress`, and `tuning` has
`progress_callback`, whose `FALSE` stops the search. JavaScript has the same options, with
`progress_callback`, also on a page, and Octave has those of R. An error of the `progress` function stops
the run, and Ctrl-C does so in Python. A stopped run is an error (`RunError::stopped`): there is no partial result.

`n_jobs` is `n_jobs` in JavaScript and Octave. The browser engine has one worker and no file.

## Operators of a host language

A recipe takes a transform, a regressor, a classifier, a splitter or a step on the target
from a library of a host language: `python:sklearn.linear_model.Ridge`. Core keeps the
folds, the selection, the refit and the scores, and calls the host of this language for
each fit, transform and prediction. A name without a language is of the first host of
the run, the one of the caller. One recipe can use several languages.

In Python:

```python
import nirs4all
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

model = nirs4all.run([StandardScaler(), Ridge(alpha=0.5)], data)
nirs4all.predict(model, new_rows)
```

In Rust, implement `nirs4all::methods::host::Host` and run inside `with_hosts`. One call
is one frame: JSON fields (action, operator, parameters, step, role, phase, variant, fold, seed,
sample names, groups, weights, metadata, axis) and blocks (`x`, `y`, the bytes of a model).

- An operator can be a regressor and a classifier, as a neural network: the task of the
  dataset gives the role of the step. One that reads parameters which it cannot list says
  `open_params`, and a search may then name any of them.
- Before the first fit, Core asks the host to describe each operator of each variant with its
  role and its parameters, and the host makes it. A name that does not exist, or a parameter
  that the class refuses, stops the run there, also in one choice of a generator.
- The host can say there how many columns a transformer gives: `columns` is `{"form": "exact"}` for as many as it
  receives, `{"form": "exact", "columns": 5}`, or `{"form": "at_most"}` with or without a number. Without `columns`,
  the number is unknown until the run. `pipeline_columns` shows them, see [the command line](command_line.md).
- An operator alone in a list of steps takes the step of the role that its host describes: a
  splitter makes the folds, and a regressor or a classifier is a model.
- A network that stops early declares `watched_training`. DAG-ML draws the rows that watch its
  training from the rows of the fit, for `validation_split` or `patience`: with the seed of
  the fit, by class for a classifier, and with the rows of one sample, origin or group on
  the same side. The host receives their positions as `watch`.
- The library checks the parameters. Its error stops the run with the step, the fold and
  the text of the library. Parameters that the data refuse take one variant out of a
  comparison, as with Methods.
- An operator with an empty `random_state` or `seed`, also inside a pipeline, receives a
  seed made from the seed of the run, the step, the variant and the fold. A value in the
  recipe does not change. A generator of the whole process (NumPy, Python, PyTorch) is
  seeded for the call, then put back. The `warnings` of the outcome give the seed of the
  last fit of each step, and `lineage` the seed of each fit in `host_seed`.
- The stored model, a record or a `.n4a` file, holds the bytes that the host gave for the
  refit, with their digest, the language, the operator, and the library with its version.
  It predicts and retrains with a host of this language only. Without one, the refusal names
  the operator, its library and the language, and the scores, the recipe and the inventory
  stay readable. Another major version of the library gives a warning with both versions.
- Python writes the bytes with `pickle`, and a pickle can run code when it loads: Core never
  loads one, only the Python host does, when you predict with the model. Open no file from a
  source that you do not trust.
- A new session retrains when the recipe has a text for each operator: a class, and
  parameters made of numbers, text, lists, tuples and other operators. For another object,
  such as `FunctionTransformer(np.tanh)`, pass the recipe again to `run`.
- `exclude`, `tag` and `sample_filter` take a filter of the host, and `sample_augmentation`
  a transformer of the host, whose output for a copy is the copy. A step on the target takes
  a transformer with an inverse.

## Several sources

A recipe in the DAG-ML DSL reads every source of the dataset, in its order. `source_id`
names one source instead.

- Each step prepares each source alone. A step that learns, such as a scaler or a PCA, has
  one fit for each source.
- A merge of features, a merge of sources or the model joins the columns.
- `{"merge": {"sources": "concat"}}` before a step gives it the whole row.
- `{"branch": {"by_source": true, "steps": [...]}}` gives the same steps to each source, and
  `"steps": {"nir": [...], "mir": []}` names those of each one. Every source needs its name.
- In a branch on all rows, each branch prepares each source. The columns come branch by
  branch, and source by source inside a branch.
- Every sample needs a row in every source, unless the recipe says what a missing row gives.

`missing_source_policy`, in the options of a merge of sources or beside `by_source`, says it:
`{"merge": {"sources": {"strategy": "concat", "missing_source_policy": "zero_with_indicator"}}}`.

| Value | Meaning |
| --- | --- |
| `error` | Default. The run stops, and names the source and its samples |
| `zero_with_indicator` | A step learns from the samples that have the source. A missing row gives zeros after the steps of its source. Each source gets one more column, `presence`, with 1 or 0, which goes to the model with the others |

A model of one source below a stack learns from the samples that have it. Its prediction for the
others is 0, beside one more column of 1 or 0 that the final model reads: `{"branch": {"by_source":
true, "missing_source_policy": "zero_with_indicator", "steps": [...]}}`, then `{"merge":
"predictions"}` and the final model. All the models below such a stack read one source each. A mean
of the models needs every source.

The setting holds for all the sources of the recipe, also when no training sample lacks one,
since a later prediction may have a sample without it. A warning counts the samples without
each source. A step that learns stops the run when no training sample of a fold has its
source. A dataset record gives these rows in its version 2, with a source whose
`presence_mask` or `sample_ids` leave the samples out.

A source can also be an image, a series with the same times for each sample, or a table with
words and empty cells. Methods reads rows of numbers, so an operator of the host reads these
sources, and gets them in their form: `(samples, height, width, channel)`, or a table of
objects. The new rows of a prediction bring their own words.

- In a branch by source, the first step of such a source is a transformer of the host:
  `{"branch": {"by_source": true, "steps": {"nir": [...], "image": [TensorPCA(8)]}}}`. Its
  output is a row of numbers, which any next step reads.
- A model of the host with the attribute `reads_sources`, such as `MultimodalRegressor` of the
  Python SDK, takes all the sources apart, by their names. A search names its parameters as
  those of any model: `model__alpha`, `transformers__image__n_components`. When the host answers
  `sources` for the operator of a step, the names of the sources that it reads, the run needs the
  rows of these ones only, and the model predicts from them alone. For a search, Core asks for
  each value of a list or of at most 8 whole numbers, and for the two ends of another range, and
  the run needs the sources of all these answers. It needs every source when one answer names
  none or is a refusal, and for lists of numbers. Of more than 1000 combinations, Core asks for
  1000 at most, and for each value of the parameters that they leave out, numbers first.
- A source of series of different lengths (`source_kind: ragged_series`) is read by
  `n4m:utilities.ragged_summary`, as the first step of the recipe or of the list of this source. It
  gives one row for each series: the statistics of each channel, and the number of observations.
- Another step refuses the source by its name.

A prediction takes `dataset` instead of `sample_ids` and `x`: a record with these sources by
their names, in any order. Core refuses a source that is absent.

### Bands of new rows

A dataset of new rows gives the model the columns of its training, in the order of the
training. This holds for a prediction, an explanation, a calibration, a robustness report and a
transfer, with a run or a `.n4a` file, for one source and for several.

- Core finds a column by its coordinate, or else by its name. `1000` and `1000.0` are the same
  band. Another order of the columns changes nothing.
- Columns that the training does not have are left out, and a warning counts and names them.
- A band of the training that the new rows lack is refused by its name.
- With as many columns and other numbers, a band may differ by less than half of the step to its
  neighbour, as between two files of one instrument. Core refuses a larger difference.
- Two declared units must agree: Core does not convert cm-1 to nm.
- For bands and targets, a default pandas DataFrame or an R table with `V1` through `Vn` in order
  shows column numbers. IO matches them by number when training labels are a complete permutation
  such as `1, 0`, `y1, y0` or `V2, V1`. After unnamed training, these labels on new rows also match by number.
- Other unnamed columns, including bare matrices and headerless files, keep their positions and
  need the training width. IO warns when training named the bands or numbered the targets out of order.

Example: a model of the bands 1000, 1100 and 1200 gets a file with the columns 1200, 1300, 1100
and 1000. It reads 1000, 1100 and 1200, and warns that it leaves out 1300. A file with 1000, 1200
and 1300 is refused, because it lacks 1100.

The command `training_columns --input request.json` gives these columns without a prediction. The
request holds `given`, the sources of the new rows without their values (`name`, `axes`, `shape`,
`feature_names`, optional `counted`, `axis_units`, `axis_coordinates`), and `model`, the record of a run, or
`trained`, the sources of a dataset. The answer holds `columns`, one list for each source, and
`warnings`. In Python: `nirs4all.training_columns(trained, data)`.

## New measured values of a cut target

A model whose `y_processing` cuts its target predicts classes. The command `scoring_targets --input
request.json` cuts new measured values at the points of the training, for a score. The request
holds `prediction`, the answer of the model with its `cut_points`, `values`, one number or null for
each row, or a list of them for several targets, and `validity_mask`, whose flags true or false
have the same shape. The answer holds `scoring`: `values`, the class numbers with null for a value
left out, `validity_mask` and `task_type`. `scoring` is null when the model cuts no target.
Example: with the points 10 and 20, the values 5, 10, null and 30 have the classes 0, 1, null and 2.

## Repeated measurements

`{"rep_to_sources": "specimen"}`, as the first step or just after the split, puts the
repetitions of a sample side by side: one row for each value of the metadata column
`specimen`. `rep_to_pp` gives the same matrix, with other names. Without a column
(`true`), the `independent_unit_ids` of the dataset name the samples. The next steps read each
repetition alone, as sources.

| Option | Meaning |
| --- | --- |
| `column` | The metadata column that names the sample |
| `on_unequal` | For samples with another number of repetitions: `error` (default), `drop` leaves them out, `truncate` keeps the first repetitions of all, `pad` is accepted when there is nothing to fill |
| `expected_reps` | The number of repetitions. Without it: the most common one of the training samples, or the smallest one with `truncate` |
| `source_names`, `pp_names` | A list, or a text with `{i}` |
| `aggregate_metadata` | `first` (default) keeps the metadata of the first repetition, `validate` refuses columns that differ, `drop` leaves them out |

- The folds, the splitter and the scores see samples only. The repetitions of a sample must
  agree on partition, fold and group.
- The target is the one of the first repetition. A warning counts the samples whose
  repetitions have different targets, and gives the largest distance.
- A prediction takes `dataset`, with one row for each repetition and the column of the sample.

### Independent units

`independent_unit_ids` of the dataset names the experimental unit of each row, for example
one plant with one to seven scans. Each unit then counts once, without another setting:

- In a fit, the n rows of a unit that enter this fit weigh 1/n each. Every step that learns
  from the rows gets these weights as its `sample_weight`.
- A cut of the target in `y_processing` learns its points from one target for each unit.
- A score takes the mean prediction of each unit first, or the majority class, and then one
  error for each unit. This holds for the folds, their averages, the test rows, the
  selection and the search.
- A unit is on one side of each fold and of the test. All its rows have one target value.

A step that learns from the rows and takes no weights is refused by its name, because a unit
of seven rows would count seven times. Choose one of these:

| Choice | Effect |
| --- | --- |
| A method that takes weights, such as `n4m:models.regularized.weighted_pls` | Each unit counts once |
| One row for each unit, made before the run as the mean of its rows | Each unit counts once, with any method |
| `rep_to_sources` or `rep_to_pp` | One row for each unit, with its repetitions side by side |
| `aggregate` | Every row counts in the fits and in the selection. The scores by unit are added |
| The units in `groups`, and no `independent_unit_ids` | Every row counts, and the folds keep the rows of a unit together |

Steps that learn nothing from the rows, such as SNV or a derivative, need no weights. When
only the test rows repeat a unit, the fits have nothing to weigh, and every method runs.

`results` keeps one prediction for each row. The manifest has `independent_units` with the
unit of each row, and a reader shows the scores by unit. `balance` and an augmentation that
mixes targets are refused with units, and so is a second `sample_weight`.

### Rows without the name of their sample

`repetition`, beside `dataset`, is the metadata column that gives the `origin_ids`. A row without
a name has an `origin_ids` value of its own, so it is one sample in the scores. As such rows can
be scans of one sample, the training rows without a name stay in one part of each fold, and a
warning gives their number. The `groups` of the dataset, or `group_by`, decide instead when
the run has them.

### Scores by sample

To train on the rows as they are and read the scores by sample, give `aggregate` beside
`dataset` and `pipeline`: `{"column": "specimen", "method": "mean", "exclude_outliers": false}`.
`method` is `mean`, `median` or `vote`. `results` then has a second row for each scored row,
with one prediction for each sample: its `fold_id` ends in `_agg`, and `aggregation` gives the
level, the method and the number of rows of each sample. The selection still reads the scores
by row. Python, Node and the browser have the option `aggregate`, and Octave `'aggregate'`.

## Which rows validate

A dataset can declare folds, in `fold_ids` or `folds`, and keep rows for the validation, with the
partition `val`. A DSL recipe can have a splitter. The first of these that a run has decides:

1. The splitter. The rows `val` are then test rows when the dataset has no other, and take no part
   in the run when it has some.
2. The rows `val`. They are one fold, and the final model does not learn from them.
3. The folds of the dataset.

Without any of them, two folds alternate over the training rows. Rows of one group, sample, unit
or origin stay in one fold, and a fold file or a splitter must keep them together too.

A recipe can also choose the test rows of a dataset that has none:

- With two splitters before its models. The first one must split once, as Kennard-Stone does, and
  reads the spectra after the steps before it. The rows that it holds out are the test rows. The
  second one makes the folds of the others.
- With a file or a list of one fold, when the recipe has no choice to make. The validation rows of
  this fold are the test rows, and the final model learns from the other ones. When the recipe has
  choices, they choose. With `refit: false` there is no final model: they validate the only fit.

These test rows reach no fit and no choice, and a notice gives their number. When the dataset has
its own test rows, the first of two splitters is not used, and a warning says so.

A warning gives the number of folds, and of rows `val`, that a run does not use. Each recipe of a
run is read apart. A model with `steps` and `candidates` reads no row of the partition `val`.

A run keeps the content identity of its dataset, also in the model file. The command
`trained_on`, `trained_on` in Rust and `NativePipeline.trained_on` in Python say whether a
dataset is the one that trained a model: the same samples, names, values, targets and partitions.

## Run transformations alone

To get prepared spectra, run a recipe of transformers and selectors alone, for example
`{"steps":[{"method_id":"preprocessing.scaling.standard_scale","role":"transformer"}],"candidates":[{}]}`.
The last entry of `blocks` gives the training `sample_ids` and `values`. When there are
rows in `val`, `test` or `predict`, `held_out` gives their IDs and values after applying
the same steps fitted on the training rows. Match by ID to restore the original order.
Read `feature_ids` and, when the output retains a spectral axis, `coordinates` and `unit`.
This operation produces no model to pass to `transform`. Turn off `save_artifacts` when
running it outside a web page. Read `run.blocks` in JavaScript and Octave or `run$blocks`
in R. In Python use
`operation, = nirs4all.run(recipe, data, save_artifacts=False)` and
`operation.to_dict()["blocks"][-1]`.

## Missing values in the features

A cell of a source can be `null` or NaN. This is a missing value, never a zero, and the model file,
the folds and the copies of a row keep it. An infinite value is refused.

- A host operator receives NaN: an imputer, `MissingIndicator`, or a model that reads missing
  values, such as `HistGradientBoostingRegressor`.
- A method of Methods is refused, unless it declares that it takes them (`max_nan_ratio`). The
  message names the step and the source and counts the rows and cells.
- `"na_policy": "replace"` beside a step puts `fill_value` (default 0) in the place of each missing
  value that this step reads, in the fits and in the predictions.
- `exclude` removes training rows only, so rows that validate still need an imputer.
- An explanation moves a missing cell as it moves the others, with the baseline `background` only.

## Folds as a list

The dataset holds one fold label per row (`fold_ids`), so it cannot describe a
repeated K-fold or a shuffle split. For these, leave `fold_ids` null and give the
optional member `folds` beside `dataset` and `pipeline`. It works with `steps` and
with a DSL recipe. Each fold has the form that DAG-ML uses in a `FoldSet`:

```json
{
  "dataset": {"schema": "nirs4all.dataset.v1", "...": "..."},
  "pipeline": {"steps": ["..."], "candidates": [{}]},
  "folds": [
    {"fold_id": "a", "train_sample_ids": ["s3", "s4"], "validation_sample_ids": ["s1", "s2"]},
    {"fold_id": "b", "train_sample_ids": ["s2", "s4"], "validation_sample_ids": ["s1", "s3"]}
  ]
}
```

| Host | Call |
| --- | --- |
| Python | `nirs4all.run(recipe, nirs4all.dataset(X, y, folds=folds))` |
| R | `nirs4all_run(recipe, nirs4all_dataset(X, y, folds = folds))` |
| MATLAB/Octave | `nirs4all.run(recipe, nirs4all.dataset(X, y, 'folds', folds))` |
| JavaScript | `await run(recipe, await dataset(X, y, { folds }))` |

- The out-of-fold value of a row is the mean over its validation visits. The score
  is computed on these means. A row without a visit has no value and no score.
- A training row that no fold names is left out of the final model as well. A
  warning of the outcome gives the number of these rows.
- `{"split": "folds.csv"}` in the recipe reads the folds from a file. The numbers are those
  of the rows of the dataset, from 0, test rows included. IO reads CSV, JSON, YAML and text. Up to
  one row in ten that the dataset does not have is left out with a warning; more are refused.
- One fold is accepted, for example a single shuffle split. Its validation rows
  rank the candidates, and the final model learns every row that the fold names. With
  `"refit_scope": "holdout_train"` beside `folds`, it learns only the training rows of this
  fold.
- The result names each fold with its `fold_id`.
- Core refuses an empty list, a fold without training or validation rows, a fold
  that trains on one of its validation rows, a repeated ID, an ID that is not a
  training row of the dataset, and a fold that separates rows of one group,
  independent unit or origin.
- A stack takes its folds from `fold_ids` and needs at least two.
- Core refuses `folds` together with `fold_ids` or with a stack.
- `retrain` does not take or repeat a fold list. Call `run` with the new
  dataset and its folds.

## Stacks

For a single-response stack, use `nirs4all.run(recipe, dataset)` in
Python. The other languages give the stack recipe to `run` as its pipeline. The stack recipe
contains `method_id`, ordered `bases`, `inner_folds` and `ridge_lambda`.
For example, the following recipe fits two native Ridge bases with distinct
penalties:

```json
{
  "method_id": "models.ensembles.moment_stack",
  "bases": [
    {"method_id": "models.regularized.ridge", "role": "regressor", "params": {"alpha": 0.25}},
    {"method_id": "models.regularized.ridge", "role": "regressor", "params": {"alpha": 16.0}}
  ],
  "inner_folds": 2,
  "ridge_lambda": 0.75
}
```

DAG builds the inner out-of-fold features within each outer training pool.
Methods fits the meta-model to those predictions and persists three refitted
states for this recipe. The resulting `nirs4all.native-stack.v1` JSON supports
the same `NativePipeline` export, load and predict operations. Supply any
recipe-specific fit inputs as `operands=` in Python, or in the `operands` of the dataset in
JavaScript and Octave. Retraining takes fresh operands when the recipe needs them.
Core refuses requests that supply a stack together with a linear
pipeline. The Core CLI validates the stack recipe and its fit inputs.

## Rows after the steps of a model

`transform` returns the rows after a fitted step. Here the model uses `StandardScaler`.

```python
[spectra] = model.transform(X, step="StandardScaler")
```

In JavaScript it is `await transform(model, X, 'StandardScaler')`, in Octave
`nirs4all.transform(model, X, 'StandardScaler')`, and on the command line `transform` takes `model`,
or `--archive`, and the rows as `predict`, with `step`. Without `step`, the answer has the rows as
each model of the pipeline reads them.

- `tables` has one table for a plain pipeline, one for each model of a stack, and one for each branch or
  source that has the step. A table has `node`, `name`, `branch`, `sample_ids` in the order of the request,
  and `values`.
- `sources` describes the columns, which stand side by side: `name`, `columns`, `feature_names`, `unit` and
  `coordinates`. They are null for columns that the steps made, such as the scores of a PCA, and `name` is
  null for the predictions that the last model of a stack reads.
- `step` is a name, or the `node` of a step. The request `{"name": "steps"}` of `results` lists the
  steps before the models, with their operators and parameters. A name of steps that follow each other in one
  chain is refused: give the `node`. A step on the target gives no rows.

## Explain a model

`explain` says how much each group of columns moves the prediction of a model, for
each row: SHAP values, or those of LIME or occlusion. Methods computes them (`diagnostics.explain`) from the predictions of the
complete pipeline, so every model has them, native or of a host language.

```python
model = nirs4all.run(recipe, data)
record = nirs4all.explain(model, X, group_width=10)
```

In JavaScript it is `await explain(model, X, { group_width: 10 })`, in Octave
`nirs4all.explain(model, X, 'group_width', 10)`, and in Rust and on the command line
`explain` takes `model` and the rows as `predict`, with `options`. The option
`--archive model.n4a` replaces `model`.

| Option | Default | Meaning |
| --- | --- | --- |
| `method` | `auto` | `linear` for a pipeline whose steps are all affine, else `permutation`. `kernel` and `exact` (16 groups at most) also give SHAP values. `lime` gives the coefficients of a local ridge model on random masks of the groups, and `occlusion` the change of the prediction when one group is hidden. For `vip`, `selectivity_ratio` and `coefficients`, see [Importance of a fitted regressor](#importance-of-a-fitted-regressor) |
| `baseline` | `background` | What replaces the hidden columns: the background rows, their `mean`, or a line between the visible neighbours (`interpolate`) |
| `n_background`, `background_indices` | 100 | The number of background rows, drawn with `seed` among all rows or among the ones that you name |
| `sample_indices` | all | The rows to explain |
| `group_width`, `group_ranges` | see below | The columns that move together |
| `n_permutations`, `n_coalitions`, `seed` | 10, automatic, 91 | The draws of `permutation` (`n_permutations`), `kernel` and `lime` (`n_coalitions`). Another method refuses them |
| `lime_kernel_width`, `lime_ridge` | automatic, 1 | The width of the kernel that weighs the masks of `lime` (0: `0.75 * sqrt(groups)`), and the penalty on its coefficients |
| `output` | the first | The target or the class that the summary is about, by its index or its name. Row explanations give values for all of them |

- The answer has the schema `nirs4all.explanation.v1`. The SHAP values of a row and its base
  value add up to its prediction. Those of `lime` and `occlusion` do not (`additive` is false),
  and the base value of `lime` is the intercept of its local model.
- `linear` is exact and gives one value for each column. The sampled methods read groups of 20
  columns when there are more than 20 columns, and a warning says so. A group never holds
  columns of two sources.
- A classifier is explained by the probability of a class. A target is explained in its unit.
- Explaining rows does not need their targets. The background comes from the given rows, so
  give enough of them, or rows like those of the training.

### Importance of a fitted regressor

Use `method="vip"`, `"selectivity_ratio"` or `"coefficients"` for a single native regression
chain. For example, `await explain(model, data, { method: 'vip' })` works on Node and on a page.
In R use `nirs4all_explain(model, data, method = "vip")` and in Octave use
`nirs4all.explain(model, data, 'method', 'vip')`. Give representative rows, usually the training
spectra. `sample_indices` selects the rows for the statistics. No target or background is needed.

| Method | Meaning of one value |
| --- | --- |
| `vip` | Variable importance in projection for a latent model such as PLS. Methods combines all targets even when `output` selects one. |
| `selectivity_ratio` | Ratio of explained to residual variation on the component for `output`, for example with PLS or Ridge. A perfectly reconstructed nonzero column gives positive infinity. |
| `coefficients` | Signed slope on each measured band for affine input steps, with the intercept in `settings.intercept`. For non-affine input steps, Methods gives the slope per sample standard deviation of each model input using at least two rows. See `settings.standardized`. |

Both kinds of coefficients use the original target unit after native affine `y_processing`.
When the target has no known native affine inverse, for example after a logarithm,
`output.space` is `transformed_target` and a warning says that the coefficients describe
the transformed target. This also applies to the intercept when present.

The record has `scope: "global"` and one entry of `values` per group. `group_width` and
`group_ranges` take the mean absolute value within each group. Without grouping, coefficients
keep their signs. `attribution_space` is `raw_input` for the measured slopes and `model_input`
otherwise. Model inputs keep measured names, bands and unit only if every step preserves
the column positions. After a projection the axis counts model features. `feature_names`
can name the columns of the profile. The `spectral` chart draws the profile directly, with
gaps at infinite ratios. JSON describes these entries in `settings.non_finite_meaning`.

A fitted profile has no per-sample attributions or base value. Use `auto` for a waterfall,
beeswarm, classifier, host model, stack, mean or a regressor without the requested structure.

## Data rules and export

Dependent origins and groups require explicitly declared folds, as `fold_ids` or as a list. Native IO/DAG validate identity and reject group or origin overlap. Prediction provides explicit fresh sample IDs and executes PREDICT from captured N4ME states without fitting.

Export writes an atomic, non-overwriting JSON file. Its schema is `nirs4all.native-pipeline.v1`, version 2, containing the config, native TrainingOutcome, portable Package V2 and fitted states. The config is checked against signed campaign recipe metadata; package fingerprints, refit artifact families and outcome links are native-validated before load/export/predict. R, Node and MATLAB preserve package JSON bytes so uint64 fingerprints are never rounded through host JSON numbers. This envelope has its own JSON transport; generic Archive V2/V3 export is a separate qualification profile.

The Node API currently requires a native CLI host; it refuses browser execution. Python, R and MATLAB bindings contain no numerical learning implementation. Arbitrary SDK Python estimators and arbitrary DL weights are outside this contract.

Explicit Methods library paths supplied at training or loading are retained by the in-memory CPU facades for prediction and retraining. A per-call path overrides that runtime. Exported native model JSON contains no host library path; a new host supplies its own runtime when loading.

The new [native n4a actions](n4a_native_actions.md) compose the typed pipeline
producer into canonical containers on a separate byte-facing path. Only that
producer adds reserved schema/relation metadata before owner fingerprinting.
For an admitted numeric IO-backed canonical record that mixes train and test
rows, the complete record is stored unchanged while training, folds, selection
and refit use only the train rows; held-out rows serve prediction only. This is
the admitted canonical contract; qualification stays per profile, operation,
artifact and platform. This transport path scopes the record by the same
contract or refuses it, and no further claim is made for it. See
[native n4a actions](n4a_native_actions.md).
The existing `nirs4all.native-pipeline.v1` request/transport path is retained;
byte-equivalence and runtime qualification remain explicit controller gates.
