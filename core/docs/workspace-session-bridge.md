# Open a workspace

A workspace is a folder that keeps the runs of a project: their scores, predictions and models, named recipes, and
predictions of new samples. Each language reads the workspaces of the others. To look at the scores, you need neither
the library of Methods nor the packages that fitted the models. To predict, the model needs the same program as in any
other use.

## Python

```python
from nirs4all import import_workspace, open_workspace

with open_workspace("project") as project:
    result = project.results(dataset="corn")
    print(result.runs)                                    # one line for each run
    best = result.models.top(1)[0]
    print(best.name, best.score("cv.rmse"))
    prediction = best.predict(X, sample_ids=names)
    project.save_predictions(prediction, "harvest 2027")
    project.export("project.n4w")

with import_workspace("project.n4w", "restored") as restored:
    print(restored.saved_predictions())
```

`results` gives the [results](https://github.com/GBeurier/nirs4all/blob/main/docs/source/reference/predictions_api.md) of
the runs that you choose, with `run`, `dataset`, `status`, `project` and `started`. Without an argument it has all of them.
Rank the models by a score of the cross-validation: a model chosen on the test rows looks better than it is.

## R

```r
workspace <- nirs4all_open_workspace("project")
result <- workspace$results(dataset = "corn")
result$runs
best <- result$models$top(1)[[1]]
prediction <- best$predict(unname(X), sample_ids = names)
workspace$export("project.n4w")
restored <- nirs4all_import_workspace("project.n4w", "restored")
```

## MATLAB and Octave

```matlab
project = nirs4all.open_workspace('project');
result = project.results('dataset', 'corn');
result.runs
models = result.models.top(1);
prediction = models(1).predict(X, 'sample_ids', names);
project.export('project.n4w');
restored = nirs4all.import_workspace('project.n4w', 'restored');
```

Core's MATLAB binding shares the Octave implementation. Licensed MATLAB requires separate qualification.

## JavaScript on Node.js

```js
import { open_workspace } from 'nirs4all';

const project = await open_workspace('project');
const result = await project.results({ dataset: 'corn' });
const [best] = await result.models.top(1).table();
await project.export('project.n4w');
```

A page has no folder: see [workspace and browser transport](WORKSPACE_BROWSER_TRANSPORT.md).

## Several programs at the same time

An opened workspace stays at the revision that it had. When another program writes, the next read fails with
`revision_conflict`: open the workspace again. `open_workspace(path, snapshot=True)` keeps the recipes, the records and the
saved predictions of the opened state. Results that you already have stay open.

Use one writable copy of a workspace. Two copies that both changed are not joined by themselves: `merge` adds what the
other one has.

## Records of another program

```python
with open_workspace("project") as project:
    for record in project.records("example.study.v1", limit=20):
        print(record["record_id"], record["payload_json"])
```

`record(profile, record_id)` gives one record, or `None`. `payload_json` is the exact text that the other program wrote.

The [native workspace contract](native_workspace.md) describes the operations that each language calls.
