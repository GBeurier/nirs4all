# 7. Read the result and keep a useful record

**Your goal:** find which recipe won, look at its predictions, and keep enough to explain the result later.

A result answers four questions: **What data? Which recipe? Which evaluation? Which model can I use?**

## Read the first experiment

Run this after step 3 of {doc}`start`, in the same program:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```python
import nirs4all

result = nirs4all.run("ridge.recipe.json", "dataset.json", random_state=17)
print(result.models.sort().table(columns=["name", "params.alpha", "cv.rmse"]))
rows = result.best.predictions("cv")
print(rows.table().head(3))
```

:::

:::{tab-item} R
:sync: r

```r
library(nirs4all)

result <- nirs4all_run("ridge.recipe.json", "dataset.json", random_state = 17)
result$models$sort()$table(columns = c("name", "params.alpha", "cv.rmse"))
rows <- result$best$predictions("cv")
head(as.data.frame(rows), 3)
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

```matlab
result = nirs4all.run('ridge.recipe.json', 'dataset.json', 'random_state', 17);
result.models.sort().table('columns', {'name', 'params.alpha', 'cv.rmse'})
rows = result.best.predictions('cv');
disp(rows.sample_ids(1:3)); disp([rows.measured(1:3), rows.predicted(1:3)])
```

:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
import { run } from 'nirs4all';

const result = await run('ridge.recipe.json', 'dataset.json', { random_state: 17 });
for (const line of await result.models.sort().table(['name', 'params.alpha', 'cv.rmse'])) console.log(line);
const rows = result.best.predictions('cv');
console.log((await rows.sample_ids).slice(0, 3), (await rows.measured).slice(0, 3), (await rows.predicted).slice(0, 3));
```

:::

::::

**Expected result:** two models, one for each `alpha`. The predictions of the best one are those of the cross-validation: each scan was predicted by a model that did not see its seed.

A result has the same members in each language, and {doc}`/reference/predictions_api` lists the others:

| Member | What it says | Check |
|---|---|---|
| `best` | The model that won the cross-validation | How many models were compared |
| `best.score("cv.rmse")` | The error of the folds | This score chose the recipe, so it is a little optimistic |
| `best.score("test.rmse")` | The error, on the test rows, of the model that learned on all the training rows | It is missing without test rows |
| `models` | All the models: sort, filter, compare, or ask for a table | Choose with a `cv` score, never with a `test` score |
| `warnings`, `notices` | What nirs4all says about the run, and what it set for you | Read them before the scores |

A missing test score is no failure: the data had no test rows.

## Use figures to ask a question

```{figure} /assets/guide/results.svg
:alt: Observed-versus-predicted values reveal agreement and residuals reveal systematic errors across the target range.

**Two figures that complete each other.** Points near the line have small errors. The residuals show a bias, or an error that grows with the concentration. The values are an example: measured `[5, 8, 11]`, predicted `[4.8, 8.2, 10.9]`, residuals `[-0.2, 0.2, -0.1]`, with an RMSE of 0.173.
```

| Figure | Look for | Write beside it |
|---|---|---|
| Predicted against measured | A shift, a wrong slope, poor extremes | Unit, rows, their number and the RMSE |
| Residuals against measured | An error that changes with the concentration | The sign of a residual |
| Residuals by batch or instrument | An error of one acquisition | The number of rows of each group |
| Scores of the folds | How much they vary | The size of the folds |
| Confusion matrix, for classes | Which classes are mixed up | The number of rows of each class |

`result.best.chart("measured_predicted", file="chart.svg")` draws the first one. {doc}`/user_guide/visualization/prediction_charts` lists the charts, which have the same names in each language.

## Keep the runs

Python, Octave and Node.js keep each run in a workspace: the folder `workspace` of the current folder, or the one that you name with `workspace_path`. In R, a run stays in memory unless you name a workspace. {doc}`interop` reads a workspace in each language, and {doc}`/reference/storage` describes it.

| You want to… | Keep… |
|---|---|
| Predict new samples | The model, `model.n4a` |
| Read one run again | The result, with `result.save("wheat.zip")` |
| Explain or compare the runs | The workspace |
| Run the work again | The data, the recipe, the seed and the versions |

## Write a report that others can read

| Field | Example |
|---|---|
| Question | Predict the moisture, in percent, of a new specimen |
| Data | NIR spectra and laboratory markers, with their campaign |
| Independent unit | The specimen: its three scans stay together |
| Evaluation | Three folds, and a later campaign as test |
| Search | SNV or MSC × 2, 4 or 6 components: eighteen fits |
| Choice | The smallest RMSE of the cross-validation |
| Result | The recipe that won, its test RMSE and the number of specimens |
| Model | The file, the order of its sources and the versions |

The name of a model and one score do not explain a comparison.

**Checkpoint:** write this report for the first experiment. Continue to {doc}`deployment`.
