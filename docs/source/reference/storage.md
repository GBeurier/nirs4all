# Workspace API Reference

A workspace is a folder that keeps runs, their predictions, their models and named recipes. The
program of Core writes and reads it, so Python, R, Octave, JavaScript and the command line open the
same folder. `nirs4all.Workspace` is the Python class over it.

```python
import nirs4all
from nirs4all import open_workspace

nirs4all.run(pipeline, data, workspace_path="trial")  # creates the workspace
with open_workspace("trial") as workspace:
    print(workspace.results().runs)                   # one line for each run
```

When another process writes in the workspace, open it again: a read of the old one raises `revision_conflict`.
`open_workspace(path, snapshot=True)` keeps reading its first state.

## Read the results

`workspace.results(...)` gives the same object as `nirs4all.run`, for one run or for all of them.

```python
with open_workspace("trial") as workspace:
    stored = workspace.results(started={"min": "2027-01-01"})
    stored.runs                                              # the date, the state and the best model of each run
    stored.models.sort("cv.rmse").table()                    # the models of all the runs
    best = stored.models.top(1)[0]
    best.predictions("test").table()
    best.predict(new_spectra).predicted
    best.export("best.n4a")
```

| Option of `results` | Keeps |
| --- | --- |
| `run` | One run, or a list: `results(run=run_id)`. The ids are in the table `runs` |
| `dataset` | The runs on this dataset |
| `project` | The runs of this project |
| `status` | `"finished"` or `"failed"`. A failed run has its error, and no model |
| `started` | The runs of a period: `{"min": "2027-01-01", "max": "2027-02-01"}` |

Choose by a `cv` score. The test scores tell what the chosen model does on new samples, and never choose it. Two errors on two
datasets have no common order: write `top(1, each="dataset")`. See {doc}`predictions_api` for all the members.

Only a model with a final fit predicts new rows. To keep the two best recipes of a search, give `run` the option
`refit={"top_k": 2}`.

Another language predicts with the exported file when the model comes from Methods. A model of scikit-learn
or Torch needs Python: open only the files of people you trust, because loading it can run code.

## Put runs in, and sort them

```python
with open_workspace("trial") as workspace:
    workspace.add(result, project="maize")                   # a result, or a folder of result.save(...)
    workspace.projects()
    workspace.set_project(run_id, "harvest-2027")
    workspace.save_predictions(prediction, "july")           # the answer of nirs4all.predict
    july = workspace.load_predictions("july")
    workspace.saved_predictions()
```

## Named recipes

A recipe has a name in the workspace, with an optional category, tags and a description. The workspace
writes Python objects in words, as in a file. An object without words, such as one whose settings are not in the
arguments of its class, is refused with the number of its step. `from_run` takes the recipe of a run.

```python
with open_workspace("trial") as workspace:
    workspace.save_recipe("snv-pls", [{"class": "n4m:preprocessing.scatter.snv"},
                                      {"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 8}}}],
                          category="regression", tags=["nir"], description="The starting point of the lab")
    workspace.save_recipe("best", from_run=run_id)           # the recipe of a stored run
    workspace.find_recipes(tags=["nir"])                     # a table, one line for each recipe
    recipe = workspace.recipe("snv-pls")["pipeline"]
    workspace.remove_recipe("best")

nirs4all.run(recipe, data)
```

`find_recipes` selects by `category`, by `tags` (one of them is enough) and by `text` in the name, the
description or the tags. `save_recipe` refuses a name that has another recipe: give `replace=True`.

## Merge, remove, copy

```python
with open_workspace("trial") as workspace:
    receipt = workspace.merge("trial-of-a-colleague")        # {"copied": {...}, "left_out": [...]}
    workspace.remove_predictions(run_id, models, dry_run=True)   # how many bytes: then without dry_run
    workspace.remove_run(run_id)
    workspace.backup("trial-small")                          # a copy without the files of removed runs
    workspace.export("trial.n4w")                            # one file for another computer
```

`merge` copies the runs, recipes and records that the workspace does not have. An entry with the same
name and another content stays out, and `left_out` says why. A removed run leaves the lists at once.
Its files stay for the readers that are still open, so only the copy is smaller. `remove_predictions` removes the predictions and the
model files of some models, given by their ids, and keeps their scores.
`import_workspace("trial.n4w", "restored")` opens the file again.

## Other languages and the command line

The other languages have the same object with the same members. The commands are `nirs4all workspace-runs`,
`workspace-recipes`, `workspace-export-model`, `workspace-merge`, `workspace-remove-run`, `workspace-backup` and others: see
[the command line](cli.md).

## See Also

- [U05: Workspace and Named Recipes](https://github.com/GBeurier/nirs4all/blob/main/examples/user/06_deployment/U05_workspace_and_recipes.py)
- [Command line](cli.md)
- [Pipeline syntax](pipeline_syntax.md)
