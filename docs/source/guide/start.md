# 1. Run your first complete experiment

**Your goal:** compare two Ridge models, save the better one, and use it on new spectra. Every language runs the same recipe, on the same files, and gives the same numbers.

Ridge is a linear regression: it learns how strongly each feature contributes to the target. Its parameter `alpha` shrinks large coefficients, which helps when features are correlated. You will compare `alpha` 0.1 and 1.0 after a standardization of each feature.

## Step 1 · Install

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

Python 3.11 or later. The package brings the program and the methods that it needs.

```bash
pip install nirs4all
```

:::

:::{tab-item} R
:sync: r

```r
install.packages("nirs4all", repos = c("https://gbeurier.r-universe.dev", "https://cloud.r-project.org"))
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

Download `nirs4all-matlab-octave-<version>.zip` from the [releases](https://github.com/GBeurier/nirs4all-core/releases), and add its folder `nirs4all` to the path. The tests run in Octave. MATLAB has the same files, and no test has run in it.

```matlab
addpath('/path/to/nirs4all')
```

:::

:::{tab-item} JavaScript
:sync: javascript

For Node.js. {doc}`languages` shows the same work in a web page.

```bash
npm install nirs4all
```

:::

::::

R, Octave and Node.js also need two files, the program of Core and the library of Methods: see {ref}`native-runtime-setup`.

## Step 2 · Download the files

Save these files in one folder, and work in this folder:

| File | Content |
|---|---|
| {download}`spectra.csv <../_downloads/guide/spectra.csv>` | 60 scans of 30 seeds: a name, the seed, 31 wavelengths and the measured protein |
| {download}`dataset.json <../_downloads/guide/dataset.json>` | What each column of `spectra.csv` is |
| {download}`new.csv <../_downloads/guide/new.csv>` and {download}`new.json <../_downloads/guide/new.json>` | 6 scans of 3 other seeds, without protein |
| {download}`ridge.recipe.json <../_downloads/guide/ridge.recipe.json>` | The recipe below |

The spectra are synthetic. They show how the work goes, and say nothing about a real instrument.

## Step 3 · Run the recipe

```{literalinclude} ../_downloads/guide/ridge.recipe.json
:language: json
:caption: ridge.recipe.json
```

1. `standard_scale` gives each wavelength a mean of 0 and a spread of 1.
2. `split` makes three folds. The two scans of a seed stay in the same fold, because `dataset.json` names the column `specimen` as `repetition`.
3. `ridge` predicts the protein. `_or_` asks for one candidate with each `alpha`. `scale_x: false` avoids a second standardization inside the model.

```{figure} /assets/guide/workflow.svg
:alt: Two candidate recipes are compared using held-out predictions; the winner is refitted and saved for new observations.

**What the run does.** Each candidate learns on two folds and predicts the third one. The candidate with the smaller error wins, and learns again on all the rows.
```

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```python
import nirs4all

result = nirs4all.run("ridge.recipe.json", "dataset.json", random_state=17)
for row in result.top(2):
    print("alpha", row["params"]["alpha"], "RMSE", row["val_score"])
result.export("model.n4a")
```

:::

:::{tab-item} R
:sync: r

```r
library(nirs4all)

result <- nirs4all_run("ridge.recipe.json", "dataset.json", random_state = 17)
for (row in nirs4all_results(result, "top", n = 2))
  cat("alpha", row$params$alpha, "RMSE", row$rank_score, "\n")
nirs4all_export(result, "model.n4a")
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

```matlab
result = nirs4all.run('ridge.recipe.json', 'dataset.json', 'random_state', 17);
rows = nirs4all.results(result, 'top', 'n', 2);
for k = 1:2, fprintf('alpha %g RMSE %g\n', rows{k}.params.alpha, rows{k}.rank_score); end
nirs4all.export(result, 'model.n4a');
```

:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
import { run, results, export as save } from 'nirs4all';

const result = await run('ridge.recipe.json', 'dataset.json', { random_state: 17 });
for (const row of await results(result, 'top', { n: 2 })) console.log('alpha', row.params.alpha, 'RMSE', row.rank_score);
await save(result, 'model.n4a');
```

:::

::::

**Expected result:** `alpha` 1 has an error (RMSE) of 0.589 % of protein, and `alpha` 0.1 of 0.592 %. The file `model.n4a` holds the standardization and the Ridge model that learned on the 60 scans.

## Step 4 · Reload and predict

Close the program, open a new one in the same folder, and predict:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```python
import nirs4all

prediction = nirs4all.predict("model.n4a", "new.json")
for name, value in zip(prediction.sample_ids, prediction.y_pred):
    print(name, value)
```

:::

:::{tab-item} R
:sync: r

```r
library(nirs4all)

prediction <- nirs4all_predict("model.n4a", "new.json")
as.data.frame(prediction)
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

```matlab
prediction = nirs4all.predict('model.n4a', 'new.json');
[prediction.sample_ids(:), num2cell(prediction.y_pred)]
```

:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
import { predict } from 'nirs4all';

const prediction = await predict('model.n4a', 'new.json');
prediction.sample_ids.forEach((name, row) => console.log(name, prediction.y_pred[row]));
```

:::

::::

**Expected result:** six values, from 13.72 for `scan60` to 15.02 for `scan65`. Nothing is learned here, and no protein is needed. Any of the four languages reads the file `model.n4a` of the others.

In Python, a recipe can also hold objects, such as the models of scikit-learn: {doc}`/getting_started/quickstart`.

**Checkpoint:** name the inputs, the target, the two candidates, the folds and the saved model. Continue to {doc}`principles` before you add steps.
