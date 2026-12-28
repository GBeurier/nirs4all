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
for row in result.top(2):
    print(row["model_name"], row["params"]["alpha"], row["val_score"])
best = result.cv_best
print(best["sample_ids"][:3], best["y_true"][:3], best["y_pred"][:3])
```

:::

:::{tab-item} R
:sync: r

```r
library(nirs4all)

result <- nirs4all_run("ridge.recipe.json", "dataset.json", random_state = 17)
for (row in nirs4all_results(result, "top", n = 2))
  cat(row$model_name, row$params$alpha, row$rank_score, "\n")
best <- nirs4all_results(result, "top", n = 1)[[1]]
head(data.frame(sample = unlist(best$sample_ids), measured = unlist(best$y_true), predicted = unlist(best$y_pred)), 3)
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

```matlab
result = nirs4all.run('ridge.recipe.json', 'dataset.json', 'random_state', 17);
rows = nirs4all.results(result, 'top', 'n', 2);
for k = 1:2, fprintf('%s %g %g\n', rows{k}.model_name, rows{k}.params.alpha, rows{k}.rank_score); end
best = rows{1}; disp(best.sample_ids(1:3)); disp([best.y_true(1:3), best.y_pred(1:3)])
```

:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
import { run, results } from 'nirs4all';

const result = await run('ridge.recipe.json', 'dataset.json', { random_state: 17 });
const rows = await results(result, 'top', { n: 2 });
for (const row of rows) console.log(row.model_name, row.params.alpha, row.rank_score);
console.log(rows[0].sample_ids.slice(0, 3), rows[0].y_true.slice(0, 3), rows[0].y_pred.slice(0, 3));
```

:::

::::

**Expected result:** two rows, one for each `alpha`. The predictions of the best row are those of the cross-validation: each scan was predicted by a model that did not see its seed.

In Python, `result` has these members, and {doc}`/reference/predictions_api` lists the others:

| Member | What it says | Check |
|---|---|---|
| `cv_best`, `cv_best_score` | The candidate that won the cross-validation, and its score | This score chose the recipe, so it is a little optimistic |
| `final`, `final_score` | The model that learned on all the training rows, and its score on the test rows | It is `nan` without test rows |
| `top(n)` | The best rows, by the validation score | The metric, and what one row is |
| `warnings`, `notices` | What Core says about the run, and what it set for you | Read them before the scores |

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

{doc}`/user_guide/visualization/prediction_charts` draws them in Python. In the other languages, use `chart`: {doc}`languages`.

## Keep the runs

Python, Octave and Node.js keep each run in a workspace: the folder `workspace` of the current folder, or the one that you name with `workspace_path`. In R, a run stays in memory unless you name a workspace. {doc}`interop` reads a workspace in each language, and {doc}`/reference/storage` describes it.

| You want to… | Keep… |
|---|---|
| Predict new samples | The model, `model.n4a` |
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
