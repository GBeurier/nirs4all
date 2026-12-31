# Move your work to another place

**Your goal:** give a colleague one model, or all your runs with their predictions.

To give **one model**, send the file `model.n4a` of {doc}`start`. Your colleague predicts with it in any language, as in {doc}`deployment`. To compare, send a few rows and your predictions: the names must be the same, and the values equal within a tolerance that you choose.

To give **all the runs**, send the workspace. A workspace is a folder that keeps each run: its recipe, scores, predictions and model. Here a run goes into the workspace `project`, the workspace goes into one file, and another folder receives it:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```python
import nirs4all
from nirs4all import import_workspace, open_workspace

nirs4all.run("ridge.recipe.json", "dataset.json", random_state=17, workspace_path="project")
with open_workspace("project") as project:
    project.export("project.n4w")

with import_workspace("project.n4w", "restored") as restored:
    run = restored.find_runs()[0]
    print(run["run_id"], run["status"])
    print(restored.predictions().top(1)[0]["val_score"])
    restored.export_model(run["run_id"], "stored.n4a")
print(nirs4all.predict("stored.n4a", "new.json").y_pred)
```

:::

:::{tab-item} R
:sync: r

```r
library(nirs4all)

nirs4all_run("ridge.recipe.json", "dataset.json", random_state = 17, workspace_path = "project")
nirs4all_workspace("project", "pack", destination = "project.n4w")

restored <- nirs4all_import_workspace("project.n4w", "restored")
run <- nirs4all_workspace(restored, "find_runs")[[1]]
cat(run$run_id, run$status, "\n")
print(nirs4all_results(restored, "top", n = 1)[[1]]$rank_score)
nirs4all_predict(nirs4all_model(restored, run$run_id), "new.json")
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

```matlab
nirs4all.run('ridge.recipe.json', 'dataset.json', 'random_state', 17, 'workspace_path', 'project');
nirs4all.workspace('project', 'pack', 'destination', 'project.n4w');

restored = nirs4all.import_workspace('project.n4w', 'restored');
runs = nirs4all.workspace(restored, 'find_runs');
disp(runs(1).status)
rows = nirs4all.results(restored, 'top', 'n', 1); disp(rows{1}.rank_score)
prediction = nirs4all.predict(nirs4all.model(restored, runs(1).run_id), 'new.json'); disp(prediction.y_pred)
```

:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
import { run, workspace, import_workspace, results, model, predict } from 'nirs4all';

await run('ridge.recipe.json', 'dataset.json', { random_state: 17, workspace_path: 'project' });
await workspace('project', 'pack', { destination: 'project.n4w' });

const restored = await import_workspace('project.n4w', 'restored');
const [first] = await workspace(restored, 'find_runs');
console.log(first.run_id, first.status);
console.log((await results(restored, 'top', { n: 1 }))[0].rank_score);
console.log((await predict(await model(restored, first.run_id), 'new.json')).y_pred);
```

:::

::::

**Expected result:** the RMSE of 0.589 and the six predictions of {doc}`start`, read from the new folder. Any language can open the file `project.n4w` of another one. The new folders must not exist before.

A web page cannot open a workspace. It opens the files of one experiment with `open_experiment`: see [workspace and browser transport](https://github.com/GBeurier/nirs4all/blob/main/core/docs/WORKSPACE_BROWSER_TRANSPORT.md). The [workspace reference](https://github.com/GBeurier/nirs4all/blob/main/core/docs/native_workspace.md) lists all the operations.

**Checkpoint:** say whether your colleague needs one model or the whole record, and predict once in the new place.
