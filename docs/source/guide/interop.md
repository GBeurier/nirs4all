# Move your work to another place

**Your goal:** give a colleague one model, one result, or all your runs with their predictions.

To give **one model**, send the file `model.n4a` of {doc}`start`. Your colleague predicts with it in any language, as in {doc}`deployment`. To compare, send a few rows and your predictions: the names must be the same, and the values equal within a tolerance that you choose.

To give **one result** with its scores and its predictions, write it with `result.save("wheat.zip")`. Your colleague opens it with `open_results("wheat.zip")`. The file `wheat.html` is a page to read in a browser.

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
    stored = restored.results()
    print(stored.runs[["name", "status"]])
    print(stored.best.score("cv.rmse"))
    print(stored.best.predict("new.json").predicted)
```

:::

:::{tab-item} R
:sync: r

```r
library(nirs4all)

nirs4all_run("ridge.recipe.json", "dataset.json", random_state = 17, workspace_path = "project")
nirs4all_open_workspace("project")$export("project.n4w")

restored <- nirs4all_import_workspace("project.n4w", "restored")
stored <- restored$results()
print(stored$runs[c("name", "status")])
print(stored$best$score("cv.rmse"))
stored$best$predict("new.json")$predicted
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

```matlab
nirs4all.run('ridge.recipe.json', 'dataset.json', 'random_state', 17, 'workspace_path', 'project');
project = nirs4all.open_workspace('project'); project.export('project.n4w');

restored = nirs4all.import_workspace('project.n4w', 'restored');
stored = restored.results(); stored.runs.status
disp(stored.best.score('cv.rmse'))
prediction = stored.best.predict('new.json'); disp(prediction.predicted)
```

:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
import { run, open_workspace, import_workspace } from 'nirs4all';

await run('ridge.recipe.json', 'dataset.json', { random_state: 17, workspace_path: 'project' });
await (await open_workspace('project')).export('project.n4w');

const restored = await import_workspace('project.n4w', 'restored');
const stored = await restored.results();
for (const line of await stored.runs) console.log(line.name, line.status);
console.log(await stored.best.score('cv.rmse'));
console.log(await (await stored.best.predict('new.json')).predicted);
```

:::

::::

**Expected result:** the RMSE of 0.589 and the six predictions of {doc}`start`, read from the new folder. Any language can open the file `project.n4w` of another one. The new folders must not exist before.

A web page cannot open a workspace. It opens the results of a run, saved in one `.zip` file, with `open_results`: see [workspace and browser transport](https://github.com/GBeurier/nirs4all/blob/main/core/docs/WORKSPACE_BROWSER_TRANSPORT.md). The [workspace reference](https://github.com/GBeurier/nirs4all/blob/main/core/docs/native_workspace.md) lists all the operations.

**Checkpoint:** say whether your colleague needs one model or the whole record, and predict once in the new place.
