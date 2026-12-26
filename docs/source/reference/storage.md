# Workspace API Reference

A workspace is a folder that keeps runs, their predictions, their models and named recipes. The
program of Core writes and reads it, so Python, R, Octave, JavaScript and the command line open the
same folder. `nirs4all.workspace.Workspace` is the Python class over it.

```python
from nirs4all.workspace import create_workspace, open_workspace

create_workspace("trial").close()            # nirs4all.run(..., workspace_path="trial") creates it too
with open_workspace("trial") as workspace:
    for run in workspace.find_runs():
        print(run["name"], run["status"], run["completed_at"])
```

A handle reads the revision that was current when it was opened, also while another process writes.
After a write by another process, a read raises `revision_conflict`: open the workspace again.
`open_workspace(path, snapshot=True)` keeps reading its first revision.

## Read runs and predictions

```python
with open_workspace("trial") as workspace:
    predictions = workspace.predictions()                    # every finished run, or predictions(run_id)
    best = predictions.top(5)                                # ranked by the validation score of the runs
    table = predictions.report()                             # one row for each model, with its scores
    rows = predictions.filter_predictions(partition="test", fold_id="final")
    frame = predictions.to_dataframe()                       # metadata and scores, for pandas
```

| Method | Answer |
| --- | --- |
| `find_runs(dataset=None)` | The runs by date: `run_id`, `name`, `status`, `started_at`, `completed_at`, `datasets`, `models` and `metrics`. A run that failed has the status `failed` and its `error`, and no prediction. |
| `predictions(*run_ids)` | The scored rows of these runs, or of all of them, to rank, filter and report together. See [Predictions](predictions_api.md). |
| `query_predictions(run_id)` | The rows of one run as Core stores them. |
| `score_summaries(run_id)` | The mean of the folds and the final scores of each variant. |
| `experiment(run_id)` | The results, the scores and the saved model of one run. |
| `session(run_id)` | A session that predicts with the model of one run, for the models of Methods. |

The ranking uses validation scores. Scores of a test partition describe the chosen model and never
choose it. Compare runs on one dataset and one metric.

## Use a stored model

```python
with open_workspace("trial") as workspace:
    run_id = workspace.predictions().top(1)[0]["run_id"]
    workspace.export_model(run_id, "best.n4a")

prediction = nirs4all.predict("best.n4a", new_spectra)
```

Another language predicts with this file when the model comes from Methods. A model of scikit-learn
or Torch needs Python: open only the files of people you trust, because loading it can run code.

## Named recipes

A recipe has a name in the workspace, with an optional category, tags and a description.

```python
with open_workspace("trial") as workspace:
    workspace.save_recipe("snv-pls", [{"class": "n4m:preprocessing.scatter.snv"},
                                      {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 8}}}],
                          category="regression", tags=["nir"], description="The starting point of the lab")
    workspace.save_recipe("best", from_run=run_id)           # the recipe of a stored run
    names = [recipe["recipe_id"] for recipe in workspace.find_recipes(tags=["nir"])]
    recipe = workspace.recipe("snv-pls")["pipeline"]         # nirs4all_core.run_pipeline(data, recipe)
    workspace.remove_recipe("best")
```

`find_recipes` selects by `category`, by `tags` (one of them is enough) and by `text` in the name, the
description or the tags. `save_recipe` refuses a name that has another recipe: give `replace=True`.

## Merge, remove, copy

```python
with open_workspace("trial") as workspace:
    receipt = workspace.merge("trial-of-a-colleague")        # {"copied": {...}, "left_out": [...]}
    workspace.remove_run(run_id)
    workspace.backup("trial-small")                          # a copy without the files of removed runs
    workspace.export("trial.n4w")                            # one file for another computer
```

`merge` copies the runs, recipes and records that the workspace does not have. An entry with the same
name and another content stays out, and `left_out` says why. A removed run leaves the lists at once.
Its files stay for the readers that are still open, so only the copy is smaller.
`import_workspace("trial.n4w", "restored")` opens the file again.

## Other languages and the command line

The commands have the same words: `nirs4all workspace-runs`, `workspace-best`,
`workspace-predictions`, `workspace-recipes`, `workspace-export-model`, `workspace-merge`,
`workspace-remove-run`, `workspace-backup` and others. See [the command line](cli.md). Every operation is also
in `nirs4all_core.native_workspace(path, operation, **fields)`, and in the function of the same name in
the other languages.

## Publish and load standalone predictions

Use `nirs4all.save_workspace_predict_result(path, result, ...)` to append a
`PredictResult` and optional row-aligned `X`, `spectra` or an IO dataset. The
publisher checks sample identities and retains feature matrices in the typed
attachment. Result-level robustness provenance such as a
`predictor_bundle` locator belongs in `result_metadata`. Supplying the
locator alone does not supply replay inputs or verify a model.

Use `nirs4all.load_workspace_predict_result(path, prediction_id)` for a
specific standalone prediction or saved evaluation. The plural loader
`nirs4all.load_workspace_predict_results(path, dataset_name=...)` reads
point-bearing results at one revision.

## See Also

- [Workspace architecture and profiles](workspace.md)
- [Public SDK interfaces](public_interfaces.md)
- [Pipeline syntax](pipeline_syntax.md)
