# Saving and Sharing Results

A model file holds one model. This page shows how to keep everything that a run gave, and how to put the predictions of another
program beside it.

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

pipeline = [KFold(3), {"_or_": [PLSRegression(3), PLSRegression(6), Ridge()]}]
result = nirs4all.run(pipeline, "sample_data/regression.yaml", random_state=1)
```

## Save, then open again

The end of the name decides the form.

```python
result.save("protein")          # a new folder
result.save("protein.zip")      # one file, for a mail or an archive
result.save("protein.html")     # a page to read, with the report and its charts

again = nirs4all.open_results("protein.zip")
again.models.table()
again.best.predict(X_new).predicted
```

`open_results` reads the folder and the `.zip` file, and gives the same object as the run: you can sort, draw, compare, predict and
export. The page `.html` is for a reader without nirs4all and cannot be opened again.

These files hold the names of your samples, their measured values and the predictions. To share a model without them, use
`export`: see {doc}`exporting_models`.

To write the folder during the run, give `results_path="protein"` to `nirs4all.run`.

## Put several results together

```python
other = nirs4all.run([KFold(3), PLSRegression(10)], "sample_data/regression.yaml", random_state=1)
both = result.join(other)
both.models.sort("cv.rmse").table()
both.models.top(1)[0].name
```

No run chose among all these models, so `both.best` is refused: take `models.top(1)[0]`.

## Results of another program

You have predictions from another program, a spreadsheet or an instrument? `nirs4all.predictions` scores and draws them.

```python
import numpy as np

mine = nirs4all.predictions(
    np.array([12.1, 11.4, 13.0]),
    ["leaf 1", "leaf 2", "leaf 3"],
    measured=[12.4, 11.9, 12.8],
    name="instrument",
)
mine.score("rmse")
mine.table()
mine.chart("measured_predicted", file="instrument.svg")
```

A name that comes back is a sample with several scans. For classes, give the classes as `predicted`, and the probabilities with
`probabilities=` and `classes=`. For several targets, give a table with one column for each, or a matrix and `targets=`.

To compare them with the models of a run, add them. They are joined by the names of the samples:

```python
test = result.best.predictions("test")
values = test.predicted + 0.1                                   # what the other program predicted
beside = result.add(nirs4all.predictions(values, test.sample_ids), name="instrument", partition="test")
beside.models.table(columns=["name", "test.rmse"])
```

You only have the scores of a publication? They take their place in the tables without predictions:

```python
beside = result.add(None, name="published model", scores={"test.rmse": 0.31})
```

Check that the other program never learned from the test samples. nirs4all cannot know it.

## The runs of a workspace

`nirs4all.run` also keeps each run in a workspace: the folder `workspace` of the current folder, or the one that you name with
`workspace_path`. `save_artifacts=False` keeps nothing.

```python
nirs4all.run(pipeline, "sample_data/regression.yaml", name="protein", workspace_path="trial", random_state=1)

with nirs4all.open_workspace("trial") as workspace:
    stored = workspace.results()                     # all the runs, as one result
    print(stored.runs)                               # one line for each run, with its best model
    stored.models.top(5, each="dataset").table()     # the five best of each dataset
    workspace.results(dataset="regression", status="finished")
```

`workspace.results` takes `run`, `dataset`, `status`, `project` and `started={"min": "2027-01-01"}`. The answer has the methods of
this guide: `models`, `compare`, `chart`, `save`.

Results that you saved elsewhere go into a workspace with `add`, and predictions of new samples with a name:

```python
with nirs4all.open_workspace("trial") as workspace:
    runs = workspace.add(result, project="protein of wheat")
    workspace.save_predictions(result.predict(X_new), "harvest 2027")
    workspace.load_predictions("harvest 2027").table()
```

{doc}`/reference/storage` has the other operations: projects, recipes, copies, and how to remove a run.

## Check a result before you publish it

```python
report = result.validate()
print(report["valid"], report["checks"])
```

`validate` finds missing predictions and scores that are no numbers. `raise_on_failure=True` stops a program instead.

## See Also

- {doc}`analyzing_results` - Read the scores and choose a model
- {doc}`exporting_models` - One model in one file
- {doc}`/reference/storage` - Every operation of a workspace
