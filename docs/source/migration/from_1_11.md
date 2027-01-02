# From 1.11 to this version

The results of a run have new objects, with the same names in Python, R, JavaScript and Octave. The former names are gone, and this
version does not read the workspaces, the saved results or the `.n4a` files of 1.11: run the recipes again, and keep the earlier
installation for the earlier files.

In short: a result has **models**, and a model has **scores** and **predictions**.

```python
result = nirs4all.run(pipeline, dataset)
result.models.sort("cv.rmse").table()
result.best.score("test.rmse")
result.best.predictions("cv").table()
```

{doc}`/user_guide/predictions/index` explains them, and {doc}`/reference/predictions_api` lists all their members.

**One point changes a number that you read.** `result.best_score` was the score on the test samples, and its name did not say so. Now
each score names its samples: `cv.rmse` for the cross-validation, `test.rmse` for the test samples.

## The results

| Old call | New call |
| --- | --- |
| `result.best`, `result.final`, `result.cv_best` (dictionaries) | `result.best`, a model |
| `result.best["model_name"]`, `["params"]`, `["preprocessings"]` | `result.best.name`, `.params`, `.preprocessings` |
| `result.cv_best_score` | `result.best.score("cv.rmse")`. `result.best.score()` gives the score that chose |
| `result.best_score`, `result.final_score`, `result.best_rmse` | `result.best.score("test.rmse")` |
| `result.best_r2`, `result.best_accuracy` | `result.best.score("test.r2")`, `result.best.score("test.accuracy")` |
| `result.top(5)` | `result.models.top(5)` |
| `result.top(5, rank_metric="r2")` | `result.models.top(5, by="cv.r2")` |
| `result.top(1, group_by="dataset")` | `result.models.top(1, each="dataset")` |
| `result.top(5, rank_partition="test")` | `result.models.sort("test.rmse")`. Do not choose with it |
| `result.filter(model_name="PLSRegression")` | `result.models.filter(operator="PLSRegression")`, or `filter(name=...)` for the name that you gave |
| `row["scores"]["val"]["rmse"]`, `row["val_score"]` | `model.score("cv.rmse")` |
| `row["scores"]["test"]["r2"]`, `row["test_score"]` | `model.score("test.r2")`, `model.score("test.rmse")` |
| Rows with `fold_id="fold0"` | `model.folds()` for the scores, `model.predictions("cv").filter(fold="fold0")` for the values |
| Rows with `fold_id="avg"` or `"w_avg"` on the test samples | `model.score("test_average.rmse")`, `model.score("test_weighted_average.rmse")` |
| Rows with `fold_id="final"` | `model.score("test.rmse")`, `model.predictions("test")` |
| `result.models["Ridge"]`, `result.get_models()` | `result.models.filter(name="Ridge")`, `result.models.summary(each="name")` |
| `result.per_dataset["corn"]`, `result.get_datasets()` | `result.models.filter(dataset="corn")`, `result.datasets` |
| `result.runs[0]`, `result.run_id` | `result.runs` is a table, `result.models.filter(run=...)`, `result.best.run` |
| `result.predictions.report()` | `result.models.report()` |
| `result.predictions.to_dataframe()`, `.to_dicts()` | `result.models.table()` |
| `result.predictions.score_summary(...)`, `.compare(...)` | `result.models.summary(each=...)`, `result.models.compare(...)` |
| `result.tuning_best_params`, `result.tuning_best_value` | `result.best.params`, `result.best.search` |
| `result.searches[0]["trials"]` | `result.searches`, a table with one line for each trial |
| `result.failed_recipes` | `result.failures` |
| `result.blocks` | `result.transformed` |
| `result.summary()` | `result.text()` |
| `result.num_predictions`, `.artifacts_path`, `.execution_engine` | `len(result.models)`, `result.notices` names the workspace, gone |
| `result.export(path, source=row)` | `model.export(path)` |
| `nirs4all.results(result, "choices")` | `result.choices`, a table |
| `save_experiment(result, folder)`, `open_experiment(folder)` | `result.save(folder)`, `nirs4all.open_results(folder)` |
| `nirs4all.model("model.n4a")`, `nirs4all.model(result, row)` | `nirs4all.load_model("model.n4a")`, `result.models[1]` |
| `NIRSPipeline.from_result(result, source=row)` | `NIRSPipeline.from_result(result, model)` |

## The predictions

| Old call | New call |
| --- | --- |
| `row["y_true"]`, `row["y_pred"]`, `row["y_proba"]` | `rows = model.predictions("test")`, then `rows.measured`, `rows.predicted`, `rows.probabilities` |
| `row["sample_ids"]`, `row["class_names"]` | `rows.sample_ids`, `rows.classes` |
| `prediction.y_pred`, `.values`, `.to_numpy()` | `prediction.predicted` |
| `prediction.to_list()`, `prediction.flatten()` | `prediction.predicted.tolist()`, `prediction.predicted.ravel()` |
| `prediction.y_proba`, `prediction.class_names` | `prediction.probabilities`, `prediction.classes` |
| `prediction.to_dataframe()` | `prediction.table()` |
| `prediction.interval(0.9).lower` | `prediction.intervals`, a table with the columns `coverage`, `lower` and `upper` |
| `prediction.conformal_guarantee_status` | The column `guarantee` of `prediction.intervals` |
| `nirs4all.scoring_targets(prediction, y)` | `prediction.with_measured(y).score("rmse")` |
| `nirs4all.diagnostics({"truth": y, "predicted": p, ...})` | `nirs4all.predictions(p, measured=y).scores()` |

## Repeated scans

| Old call | New call |
| --- | --- |
| `result.top(5, by_repetition="leaf")` | `result.models.average_scans("leaf").top(5)` |
| `repetition_method="median"`, `repetition_exclude_outliers=True` | `average_scans(method="median", exclude_outliers=True)` |
| `result.top(5, aggregated=True)` | `result.models.score_on(unit="sample").top(5)` |

## The charts

A chart of results is now a method of what it draws: `result.models.chart(...)`, `result.best.chart(...)`, `prediction.chart(...)`.
`nirs4all.chart` keeps the charts of a dataset, of an explanation and of `compare_preprocessings`.

| Old call | New call |
| --- | --- |
| `chart("top_models", result, k=5).save("a.svg")` | `result.models.chart("top_models", n=5, file="a.svg")` |
| `chart("observed_predicted", result)` | `result.best.chart("measured_predicted")` |
| `chart("score_heatmap", result, x="model", y="steps")` | `result.models.chart("score_heatmap", x="name", y="preprocessings")` |
| `metric="r2"`, `partition="test"` | `score="test.r2"` |
| `aggregate="mean"` of a heatmap | `cell="mean"` |
| `by_repetition="leaf"` | `result.models.average_scans("leaf").chart(...)` |

## The workspace

| Old call | New call |
| --- | --- |
| `workspace.find_runs()`, `workspace.runs()` | `workspace.results().runs`, a table |
| `workspace.predictions().top(5)` | `workspace.results().models.top(5)` |
| `workspace.experiment(run_id)`, `workspace.query_predictions(run_id)` | `workspace.results(run=run_id)` |
| `workspace.score_summaries(run_id)` | `workspace.results(run=run_id).models.table()` |
| `workspace.export_model(run_id, path)` | `workspace.results(run=run_id).best.export(path)` |
| `workspace.session(run_id).predict(X)` | `workspace.results(run=run_id).best.predict(X)` |
| `workspace(path, "append_prediction", ...)` | `workspace.save_predictions(prediction, name)` |

## The command line

| Old command | New command |
| --- | --- |
| `run ... --output run.json` | `run ... --destination results`, a folder |
| `export --input run.json --destination model.n4a` | `export --archive results --input request.json --destination model.n4a`, where the request can be `{}` |
| `save_experiment` | `run` writes the folder itself |
| `workspace-best` | `workspace-runs --order best` |
| `workspace-predictions`, `workspace-statistics`, `workspace-searches`, `results` | Open the folder or the workspace in a language. `save` writes a page to read: `--destination results.html` |
| `model`, `model-file` | `load_model --archive model.n4a` |

## The other languages

`nirs4all_results(result, "top", n = 5)` in R, `nirs4all.results(result, 'top', 'n', 5)` in Octave and `results(result, 'top', { n: 5 })` in
JavaScript are gone. The result has the same members as in Python:

| R | Octave | JavaScript |
| --- | --- | --- |
| `result$best$score("cv.rmse")` | `result.best.score('cv.rmse')` | `await result.best.score('cv.rmse')` |
| `result$models$top(5)$table()` | `result.models.top(5).table()` | `await result.models.top(5).table()` |
| `prediction$predicted` | `prediction.predicted` | `await prediction.predicted` |
| `result$export("model.n4a")` | `result.export('model.n4a')` | `await result.export('model.n4a')` |

{doc}`/guide/languages` has complete examples.

## New

- {doc}`/user_guide/predictions/custom_metrics`: a function of yours ranks, chooses and searches.
- {doc}`/user_guide/predictions/compare_models`: is a model really better than another one?
- {doc}`/user_guide/predictions/exporting_models`: a `.n4a` file holds no data of your laboratory by default, and `contents` decides the rest.
- {doc}`/user_guide/predictions/saving_results`: a result in a folder, in one `.zip` file, or as a page to read.
- {doc}`/user_guide/predictions/understanding_predictions`: `keep_predictions`, and `keep_models="all"` to predict with the models of the folds.
