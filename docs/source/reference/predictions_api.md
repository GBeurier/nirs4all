# Results and Predictions

A run gives **results**. Results have **models**, and a model has its scores and its **predictions**. These objects have the same
names in Python, R, JavaScript and Octave. {doc}`/user_guide/predictions/analyzing_results` shows how to use them.

```python
result = nirs4all.run(pipeline, dataset)

result.models.sort("cv.rmse").table()                 # all the models
result.best.score("test.rmse")                        # one score of the best one
result.best.predictions("cv").table()                 # its predictions
```

## Results

`nirs4all.run`, `nirs4all.retrain`, `nirs4all.open_results` and `workspace.results` return them.

| Member | Content |
| --- | --- |
| `best` | The [model](#model) that the run chose, by its cross-validation |
| `models` | All the [models](#models) |
| `runs`, `datasets` | Tables: one line for each run, one for each dataset |
| `failures` | The models and the folds that failed, with the reason |
| `searches` | One line for each trial of each parameter search |
| `choices` | What the methods chose inside their fit, such as the operator of AOM-PLS |
| `fold_samples` | The samples of each fold |
| `warnings`, `notices` | What nirs4all says about the run, and what it set because the recipe did not |
| `random_state` | The seed of the run |
| `transformed` | The rows after the steps, for a recipe without a model |
| `join(other)` | Several results as one |
| `add(predictions, name, partition, dataset)` | Put the predictions of another program beside the models |
| `validate(threshold, raise_on_failure)` | `valid`, and the `checks` that failed |
| `text()` | A summary to read |
| `save(path)` | Write a folder, a `.zip` file or an `.html` page |
| `predict`, `transform`, `explain`, `retrain`, `calibrate`, `robustness`, `export`, `export_model` | The same as those of `best` |
| `close()` | Frees the temporary files. `with nirs4all.run(...) as result:` does it at the end |

`best` belongs to one run. After `join`, and for a workspace with several runs, choose yourself: `result.models.top(1)[0]`.

## Models

`filter`, `sort`, `top`, `score_on` and `average_scans` give a new selection. Write them one after the other. The others answer.

| Member | Content |
| --- | --- |
| `filter(**conditions)` | Keep models: `filter(operator="PLSRegression", params={"n_components": {"max": 10}})` |
| `sort(by, descending)` | By a score or a field. Without an argument, by the score that chose, the best first |
| `top(n, by, each)` | The best `n`, or `n` for each dataset, branch, name… |
| `score_on(unit, target, output)` | Count each `"scan"` or each `"sample"`, or read one target or one class |
| `average_scans(by, method, exclude_outliers, outlier_level, weights)` | One prediction for each sample |
| `models[0]`, `len(models)`, `for model in models` | The models themselves. `get(id)` finds one by its name in the table |
| `table(columns, offset, limit)` | One line for each model |
| `predictions(partition, predictor)` | The predictions of all of them |
| `scores(each)` | All the scores, for each `"target"`, `"class"` or `"fold"`. By fold, `seed` is the one that the library received |
| `folds()` | One line for each fold of each model |
| `summary(each, scores, folds, level)` | The number, the mean and the spread of a score by group of models |
| `report(vocabulary)` | The usual table of a calibration, with the words `"nirs"` or `"ml"` |
| `compare(reference, score, test, adjust, group, level, random_state)` | Is the difference larger than chance? |
| `consensus(by, over, method)` | One rank over several datasets |
| `sample_errors(partition)` | The error of each sample over the models |
| `top_preprocessings(n, by, exclude)` | The best preprocessings, to write in the next recipe |
| `timings()`, `provenance()` | How long, and with which versions and data. After each model, `provenance` has a line for each earlier step that another library than `n4m` ran |
| `chart(name, file, **options)` | See {doc}`/user_guide/visualization/prediction_charts` |
| `save(path, what, caption, label, digits)` | Write a table: csv, parquet, md, tex, html or json |

## Model

| Member | Content |
| --- | --- |
| `name`, `operator`, `preprocessings`, `steps`, `branch`, `source` | What the model is |
| `params`, `refit_params` | Its parameters, and those of the final fit when they differ |
| `choices` | The choices of the recipe that made this variant |
| `dataset`, `run`, `targets`, `classes`, `task` | Where it comes from |
| `refitted`, `chosen`, `selected_by` | Has it a final model, was it chosen, and by which score |
| `state`, `error`, `seconds`, `n_features`, `n_train`, `n_excluded` | How the fit went |
| `search` | The parameter search of the final model |
| `inputs` | The base models of a stack |
| `score(score, partition)`, `scores(each)` | One [score](#the-names-of-the-scores), or all |
| `predictions(partition, predictor)`, `folds()`, `report()`, `chart(name, file)` | As for `Models` |
| `score_on(...)`, `average_scans(...)` | The same model, with scores counted in another way |
| `predict(data, sample_ids, predictor)` | [Predictions](#predictions) of new spectra |
| `transform`, `explain`, `calibrate`, `robustness` | See {doc}`/api/module_api` |
| `retrain(data, mode, new_model)` | Learn from new samples |
| `export(path, contents)` | Write the `.n4a` file: {doc}`/user_guide/predictions/exporting_models` |
| `export_model(path)` | Write the fitted estimator alone, in the format of its library |
| `fitted_step(step)` | The fitted Python object of a step |

`nirs4all.load_model("model.n4a")` opens the model of a file.

## Predictions

`predictions` of the models, `nirs4all.predict`, `nirs4all.predict_calibrated` and `nirs4all.predictions` return them.

| Member | Content |
| --- | --- |
| `sample_ids`, `scan_ids` | The names of the samples and of the scans |
| `measured`, `predicted`, `residuals` | One value for each row, or one column for each target. A residual is predicted minus measured |
| `probabilities`, `classes` | One column for each class |
| `targets`, `model`, `partition`, `fold`, `group`, `repetition`, `metadata` | Where each row comes from |
| `n_scans`, `n_excluded` | After `average_scans`: the scans of each sample, and those left out |
| `intervals`, `class_sets` | After `predict_calibrated`: a table with `coverage`, `lower` and `upper`, or with the classes of each set |
| `unpredicted`, `warnings` | The rows without a prediction, and why |
| `filter(sample_ids, fold, group, metadata)` | Keep rows |
| `average_scans(...)` | One prediction for each sample |
| `with_measured(values)` | Add the measured values that come later |
| `score(metric)`, `scores(each)` | The scores of these rows |
| `table(layout)` | `"long"`: one line for each row. `"wide"`: one column for each model |
| `chart(name, file)`, `save(path, layout, digits)` | Draw, or write a table |

`nirs4all.predictions(predicted, sample_ids, measured=...)` makes them from your own values: see
{doc}`/user_guide/predictions/analyzing_results`.

## The names of the scores

A score is `partition.metric`: `cv.rmse`, `test.r2`.

| Partition | Meaning |
| --- | --- |
| `cv` | Each training sample, predicted by the fold that did not learn from it |
| `test` | The test samples, predicted by the final model |
| `train` | The training samples, predicted by the model that learned from them |
| `validation` | The validation rows of the dataset, when the recipe has no splitter |
| `new` | New samples of `predict` with measured values |

`cv_mean.rmse` is the mean of the errors of the folds, `cv_min` and `cv_max` their limits. `test_average.rmse` is the error of the mean
of the models of the folds. {doc}`metrics` lists the metrics, and {doc}`/user_guide/predictions/custom_metrics` shows how to use yours.

## ExplainResult

`nirs4all.explain` returns it. {doc}`/user_guide/visualization/shap` explains how to read it.

| Member | Content |
| --- | --- |
| `values`, `shape` | One vector per row, or one vector for the model with `vip`, `selectivity_ratio` and `coefficients` |
| `feature_names`, `base_value` | The names, and the prediction that the values start from (`None` for a fitted profile) |
| `top_features`, `mean_abs_shap` | The most important features, and the mean size of their values |
| `get_feature_importance(top_n)`, `get_sample_explanation(i)`, `to_dataframe()` | Tables |
| `to_explanation_v1()` | The complete record, which every language reads |
| `visualizations` | The files of the figures |

`mean_abs_shap` and `get_sample_explanation(i)` require a row explanation. Use `get_feature_importance()` to rank a fitted profile.

## See Also

- {doc}`/api/module_api` - The functions
- {doc}`storage` - Workspaces
