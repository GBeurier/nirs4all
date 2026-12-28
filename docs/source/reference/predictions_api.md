# Results and Predictions

## RunResult

`nirs4all.run` and `nirs4all.retrain` return it.

| Member | Content |
| --- | --- |
| `best` | The row of the final model that cross-validation chose |
| `best_score`, `best_rmse`, `best_r2`, `best_accuracy` | Its scores on the test rows, `nan` without them |
| `cv_best`, `cv_best_score` | The best row of the cross-validation and its score |
| `final`, `final_score` | The row of the final model and its score |
| `top(n, ...)`, `filter(...)`, `report()` | See [Predictions](#predictions) |
| `predictions` | All rows |
| `models`, `get_models()`, `get_datasets()` | The best row of each model name, and the names |
| `per_dataset` | One result for each dataset, by name |
| `runs` | One result for each recipe on each dataset |
| `searches`, `tuning_best_params`, `tuning_best_value` | The searches and what they found |
| `random_state` | The seed of the run, and who set it |
| `warnings`, `notices` | What Core says about the run, and what it set because the recipe did not |
| `predict(X)`, `explain(X)`, `retrain(data)` | Use the best model |
| `export(path, source=row)` | Write the model of a row, or the best one, to a `.n4a` file |
| `summary()` | A text for people |
| `validate()` | Raises an error if a run has no predictions, or a score that is not a number |
| `close()` | Frees the memory. The files stay |

A run exported with `result.export("run.n4a")` keeps all its refitted models. For a recipe with
at least two variants and `refit={"top_k": 2}`, select the second one with a row from the same run.

```python
row = result.top(2)[1]
model = nirs4all.model("run.n4a", row)  # The file's bytes work too.
prediction = nirs4all.predict(model, X_new)
```

Without a row, the winner answers.

## Predictions

`result.predictions`, and `open_workspace(path).predictions()` for all runs of a workspace.

| Method | Content |
| --- | --- |
| `top(n, rank_metric, rank_partition, ...)` | The best rows, by the validation score unless you say otherwise |
| `filter_predictions(partition=..., fold_id=..., model_name=...)` | The rows with these values |
| `best()` | The rows `final` and `cv` of the best model |
| `report()` | One dictionary for each model, the best cross-validation score first |
| `to_dataframe()`, `to_dicts()` | All rows, for pandas or as dictionaries |
| `get_unique_values(field)` | The values of a field |

Options of `top`:

| Option | Meaning |
| --- | --- |
| `score_scope` | `"cv"` for the cross-validation (default), `"refit"` for the final models |
| `group_by` | A field, or several: `n` rows for each group |
| `aggregated` | Rank the sample scores already stored by a run with `aggregate` |
| `by_repetition` | Join scans using the declared repetitions (`True`) or a metadata column name. Omit or set to `False` to keep scans separate |
| `repetition_method` | With a join, use `"mean"`, `"median"` or `"vote"` |
| `repetition_exclude_outliers` | With a join, leave out outliers within each sample if `True` |
| `ascending` | The order, when the metric does not say it |

The same three repetition options work in `nirs4all.results` for `"top"`, `"best"`, `"query"` and `"compare"`,
and in `nirs4all.chart`. See {doc}`/user_guide/data/aggregation` for the defaults.

{doc}`/user_guide/predictions/analyzing_results` lists the fields of a row.

## PredictResult

`nirs4all.predict` returns it.

| Member | Content |
| --- | --- |
| `values`, `y_pred` | The predictions. `flatten()`, `to_list()`, `to_numpy()` and `to_dataframe()` give other forms |
| `shape`, `len(...)`, `is_multioutput` | Their size, and whether there are several targets |
| `sample_ids` | The names of the rows, if the data had them |
| `y_proba`, `class_names` | The probabilities of a classifier, one column for each trained class: `class_names[:y_proba.shape[1]]`. The other names are classes that only test rows have |
| `model_name`, `metadata` | The model, and the names of the targets |
| `intervals`, `interval(0.9)`, `interval_coverages` | The intervals of `nirs4all.predict_calibrated` |
| `conformal_guarantee_status` | Whether the coverage is promised, and why not |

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
