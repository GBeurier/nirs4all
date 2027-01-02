# 5. Build a pipeline you can explain

**Your goal:** know what each node does, compare a few candidates, then join views, models and sources. Add a step for a reason, and check what it changes.

## The clickable node map

Click a family to see its parameters, an example, an illustration and the expected output. The {doc}`complete node catalogue </reference/nodes/index>` lists individual operations.

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} 1 · Transform measurements
:link: /reference/nodes/preprocessing
:link-type: doc

SNV, scatter correction, smoothing, scaling and dimensionality reduction. What changes in X?
:::

:::{grid-item-card} 2 · Transform the target
:link: /reference/nodes/y_processing
:link-type: doc

Scale y for fitting; return predictions in original scientific units.
:::

:::{grid-item-card} 3 · Split and validate
:link: /reference/nodes/split
:link-type: doc

Choose training/validation membership, preserve groups and score held-out observations.
:::

:::{grid-item-card} 4 · Fit a model
:link: /reference/nodes/model
:link-type: doc

Regressors, classifiers, PLS, Ridge and training/search settings.
:::

:::{grid-item-card} 5 · Generate candidates
:link: /reference/nodes/generators
:link-type: doc

Enumerate alternatives, ranges, grids, paired choices and constrained combinations.
:::

:::{grid-item-card} 6 · Branch and merge
:link: /reference/nodes/branch
:link-type: doc

Send observations or sources through several paths, then join features or predictions.
:::

:::{grid-item-card} 7 · Tag and exclude rows
:link: /reference/nodes/tag
:link-type: doc

Identify observations with a tag; remove permitted training rows with an exclusion.
:::

:::{grid-item-card} 8 · Augment or concatenate
:link: /reference/nodes/sample_augmentation
:link-type: doc

Create derived training observations, extra feature views or concatenated transforms.
:::

:::{grid-item-card} 9 · Work with repeated measurements
:link: /reference/nodes/repetitions
:link-type: doc

Reshape repeated scans while retaining their specimen relationships.
:::
::::

Additional node pages: {doc}`merge </reference/nodes/merge>`, {doc}`exclude </reference/nodes/exclude>`, {doc}`concat_transform </reference/nodes/concat_transform>`, {doc}`charts </reference/nodes/charts>`, {doc}`auto-transfer </reference/nodes/auto_transfer_preproc>`, and {doc}`residual model </reference/nodes/residual>`.

## Read inputs and outputs before choosing a node

| Operation | Input | Expected result |
|---|---|---|
| SNV/MSC | Spectral rows | Corrected spectral rows; same dimensions |
| PCA or variable selection | Feature matrix | Fewer or selected feature columns |
| `y_processing` | Training targets | Transformed targets; predictions inversely transformed |
| Splitter | Observation/group identities | Training and validation memberships |
| Model | Prepared X and training y | Learned relation; one output per requested target |
| Generator | Recipe with alternatives | Several separate concrete recipes |
| `branch` | Shared rows or named sources | Several paths inside one recipe |
| `merge: features` | Aligned transformed feature blocks | More columns, same observation IDs |
| `merge: predictions` | Held-out base-model outputs | Prediction columns for a final learner |
| `tag` / `exclude` | Observations and a rule | An annotation / permitted removal from fitting |
| Augmentation | Training rows and perturbation | Derived rows or extra views, with origins retained |
## Run the recipes of this page

Sections 1 to 3 have a recipe file for the data of {doc}`start`. Save it in the same folder, and run it in any language as in {doc}`start`, with its name in place of `ridge.recipe.json`. The Python tab writes the same steps as objects. A recipe can also hold the models of scikit-learn in place of those of `n4m`: it then runs in Python.

## 1 · Compare two preprocessors and three model sizes

SNV normalizes each row with its own mean and spread. MSC compares each spectrum with a reference that it learns from the training spectra. Here they are alternatives. `n_components` is the number of directions that the PLS model uses.

```{figure} /assets/guide/generators.svg
:alt: Two preprocessing choices times three PLS component counts produce six separate candidate recipes.

**Count the candidates before you run.** SNV and MSC each go with 2, 4 and 6 components. Six candidates × three folds = eighteen fits, then the refit of the winner. This is a search, not an ensemble of six models.
```

::::{tab-set}

:::{tab-item} Recipe file

```{literalinclude} ../_downloads/guide/search.recipe.json
:language: json
:caption: search.recipe.json
```

{download}`Download <../_downloads/guide/search.recipe.json>`

:::

:::{tab-item} Python

```python
import nirs4all
from n4m import roles
from sklearn.model_selection import KFold

folds = KFold(n_splits=3, shuffle=True, random_state=17)
recipe = [
    {"_or_": [roles.SNV(), roles.MSC()]},
    folds,
    {"model": {"class": roles.PLSRegression, "params": {"n_components": {"_range_": [2, 6, 2]}}}},
]
result = nirs4all.run(recipe, "dataset.json", random_state=17)
for model in result.models.sort():
    print(model.preprocessings, model.params["n_components"], round(model.score("cv.rmse"), 3))
```

:::

::::

**Expected result:** six candidates on the same folds, with an RMSE from 0.688 to 0.722. Such small differences do not say that one is better. `nirs4all recipe-variants --input search.recipe.json` lists the candidates without a fit. `_range_: [2, 6, 2]` gives 2, 4 and 6. Keep the number of components below the number of rows of the smallest training fold.

| Need | Word |
|---|---|
| Try A or B | `_or_` |
| Try evenly spaced values, or values on a logarithmic scale | `_range_`, `_log_range_` |
| Combine the values of several parameters, or whole stages of steps | `_grid_`, `_cartesian_` |
| Keep matched values together | `_zip_` |
| Give alternatives in an order | `_chain_` |
| Draw some of them | `_sample_`, `_seed_` |
| Leave out pairs that do not go together | `_mutex_`, `_requires_`, `_exclude_` |

The {doc}`generator page </reference/nodes/generators>` shows each word, and {doc}`/reference/generator_keywords` its form.

## 2 · Keep two views inside one recipe

Now one model reads **both** the normalized and the smoothed spectra. Each path gives 31 columns, so `merge: features` gives 62 columns to Ridge.

```{figure} /assets/guide/fusion.svg
:alt: Feature fusion concatenates aligned source or branch feature columns; prediction fusion joins base predictions before a meta-model.

**Two ways to combine.** A merge of features joins columns before one model. Stacking joins the predictions of several models before a last model.
```

::::{tab-set}

:::{tab-item} Recipe file

```{literalinclude} ../_downloads/guide/views.recipe.json
:language: json
:caption: views.recipe.json
```

{download}`Download <../_downloads/guide/views.recipe.json>`

:::

:::{tab-item} Python

```python
recipe = [
    folds,
    {"branch": {
        "normalized": [roles.SNV()],
        "smoothed": [roles.SavitzkyGolay(window_length=7, polyorder=2, deriv=0, mode="interp")],
    }},
    {"merge": "features"},
    {"model": roles.Ridge(alpha=1.0)},
]
result = nirs4all.run(recipe, "dataset.json", random_state=17)
print(result.best.score("cv.rmse"))
```

:::

::::

**Expected result:** one candidate, with an RMSE of 0.740. The single Ridge of {doc}`start` has 0.589: more columns do not promise a smaller error.

## 3 · Combine models by stacking

A PLS model learns after SNV, and a Ridge model after MSC. Each one gives one prediction for each row, so the last Ridge reads **two** columns.

::::{tab-set}

:::{tab-item} Recipe file

```{literalinclude} ../_downloads/guide/stack.recipe.json
:language: json
:caption: stack.recipe.json
```

{download}`Download <../_downloads/guide/stack.recipe.json>`

:::

:::{tab-item} Python

```python
recipe = [
    folds,
    {"branch": {
        "pls": [roles.SNV(), {"model": roles.PLSRegression(n_components=3)}],
        "ridge": [roles.MSC(), {"model": roles.Ridge(alpha=1.0)}],
    }},
    {"merge": "predictions"},
    {"model": roles.Ridge(alpha=0.1)},
]
result = nirs4all.run(recipe, "dataset.json", random_state=17)
result.export("stack.n4a")
print(result.best.score("cv.rmse"), nirs4all.predict("stack.n4a", "new.json").predicted)
```

:::

::::

**Expected result:** an RMSE of 0.724, and one file that holds the two first models and the last one. The last model learns from predictions of rows that the first models did not see. Predictions of their own training rows would look too good. {doc}`/user_guide/pipelines/stacking` has more.

## 4 · Add a second source and a correction

The file `markers.csv` has two laboratory values for each scan, in another order. `sources.json` joins the two tables by `sample_id`. The spectra pass through SNV, the markers through a standardization, and the merge gives 33 columns. PLS makes a first estimate. Ridge then learns its errors, measured on rows that PLS did not see, and the prediction is the sum of both.

Download {download}`markers.csv <../_downloads/guide/markers.csv>`, {download}`sources.json <../_downloads/guide/sources.json>` and {download}`residual.recipe.json <../_downloads/guide/residual.recipe.json>`, and run the recipe on `sources.json`.

::::{tab-set}

:::{tab-item} Recipe file

```{literalinclude} ../_downloads/guide/residual.recipe.json
:language: json
:caption: residual.recipe.json
```

:::

:::{tab-item} Dataset file

```{literalinclude} ../_downloads/guide/sources.json
:language: json
:caption: sources.json
```

:::

:::{tab-item} Python

```python
from nirs4all.operators.models import ResidualModel

recipe = [
    folds,
    {"branch": {"by_source": True, "steps": {
        "spectra": [roles.SNV()],
        "markers": [roles.StandardScale()],
    }}},
    {"merge": {"sources": "concat"}},
    {"model": ResidualModel(base=roles.PLSRegression(n_components=3), learner=roles.Ridge(alpha=1.0), gate=False)},
]
result = nirs4all.run(recipe, "sources.json", random_state=17)
print(result.best.score("cv.rmse"))
```

:::

::::

**Expected result:** an RMSE of 0.493. The marker `ash` says something that the spectra do not hold. But look at the score of `pls_regression` in the report: PLS alone, with the same two sources, has 0.302. So this correction only adds noise. Keep a stage when it lowers the error. With `"gate": "auto"`, the run makes this comparison and gives a weight to the correction: here the RMSE is again 0.302. {doc}`/user_guide/pipelines/multi_source` has other ways to give several sources.

**Checkpoint:** explain why a generator makes separate candidates, a merge of features more columns, and stacking columns of predictions. Draw the inputs of the last model. Continue to {doc}`evaluation`.
