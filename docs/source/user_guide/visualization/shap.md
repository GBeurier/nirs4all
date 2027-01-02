# Explain a model

`nirs4all.explain` shows how much each part of a spectrum moves the prediction of a fitted
model. By default it gives SHAP values: for each row, they add up to the difference between the
prediction of this row and the mean prediction of a set of background rows.

```python
import nirs4all

result = nirs4all.run(pipeline, dataset)
explanation = nirs4all.explain(result, X_new)

explanation.values              # one row for each sample, one column for each group of wavelengths
explanation.base_value          # the mean prediction of the background
explanation.top_features[:5]
```

The model is a result of `nirs4all.run`, one of its models such as `result.models[1]`, or a `.n4a` file.
By default the explanation goes through the complete recipe, so it is about the columns of your data and
not about those of a transformed table. A regression is explained in the unit of its target, a
classifier by the probability of each class. Nothing is trained and no target is read.

## Importance of a fitted model

```python
profile = nirs4all.explain(result, X_train, method="vip", verbose=0)
print(profile.get_feature_importance(top_n=5))
nirs4all.chart("spectral", profile).save("vip.svg")
```

For one native regressor, `values` is a vector with one number per feature and `base_value`
is `None`. Use representative rows for these statistics. With `group_width` or `group_ranges`
each group gives the mean absolute value.

- `vip` combines all targets of a latent model such as PLS. It weights the components by their scores on the
  rows that you give: give the training rows for the textbook value. Other rows, above all a few of them, change it.
- `selectivity_ratio` uses the selected `output` of an affine model such as Ridge or PLS.
  A nonzero column reconstructed exactly has ratio `np.inf`.
- `coefficients` gives signed slopes for the selected target on the measured bands of an
  affine recipe. With non-affine preprocessing it gives standardized
  coefficients on the columns entering the model, using at least two rows.

VIP, selectivity ratios and standardized coefficients use the model inputs. The spectral chart
shows measured wavelengths only when the steps preserve band positions. After PCA it shows
component indices. Use a row explanation for `waterfall`, `beeswarm`, `summary` or `force`,
or to explain a host model, classifier, stack or mean.

## Methods

By default, Core computes the values with nirs4all-methods, in the same way for every language.

| `method` | For | Result |
| --- | --- | --- |
| `"auto"` | every model | `linear` if every step is affine, else `permutation` |
| `"linear"` | a recipe whose steps are all affine, such as a derivative and PLS | exact, one value for each column |
| `"permutation"` | every model | sampled. The values of a row still add up exactly |
| `"kernel"` | every model | sampled, or exact when its budget holds every combination |
| `"exact"` | every model with at most 16 groups | every combination of the groups |
| `"lime"` | every model | sampled. The coefficients of a local ridge model on hidden groups |
| `"occlusion"` | every model | the change of the prediction when one group is hidden |

The values of `lime` and `occlusion` do not add up to the prediction of a row.

SNV is not affine, because it divides a spectrum by its own standard deviation. A recipe with
SNV is therefore sampled. `method="linear"` is refused for it and names the step.

A sampled method hides columns and asks the model for new predictions. Two neighbouring
wavelengths hold nearly the same information, so with more than 20 columns it hides groups of
20 columns together. Choose the groups with `group_width=10`, or with
`group_ranges=[[0, 40], [40, 100]]`, where the end is not in the group.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `n_background` | 100 | Rows of the background, drawn from the data that you give |
| `background_indices` | all rows | The rows that the background is drawn from |
| `sample_indices` | all rows | The rows to explain |
| `baseline` | `"background"` | What replaces hidden columns: the background rows, their `"mean"`, or a line between the visible neighbours (`"interpolate"`) |
| `n_permutations`, `n_coalitions` | 10, automatic | The budget of `permutation` (`n_permutations`), `kernel` and `lime` (`n_coalitions`). A larger one is slower and more precise |
| `lime_kernel_width`, `lime_ridge` | automatic, 1 | For `lime`: the width of the kernel that weighs the draws, and the penalty on the coefficients |
| `random_state` | 91 | The seed of the draws. The same call gives the same values |
| `output` | the first | A target or a class, by its name or its number |
| `feature_names` | those of the data | Names of the columns |

### Large values after SNV or a derivative

A sampled method replaces the hidden columns by those of a background row. This makes a step at the two ends of the
hidden region, and SNV or a derivative turns the step into a large signal that no real spectrum has. The model then
answers far from its usual range. For a target between 0 and 80 and SNV, a derivative and PLS, the model gave -101 to 149
for such spectra. The values of one row still add up to its prediction exactly, but neighbouring regions can have large
values of opposite signs, larger than the target itself. The values are those of the definition of Shapley for this
question; the question is about spectra that do not exist. A warning gives the two ranges when they differ much.

Read neighbouring regions together, and compare several settings before you name a region. With `group_width=100` in
place of 20, the largest value after SNV and a derivative was divided by two to four on two simulated datasets; after SNV
alone it did not go down. `baseline="interpolate"` draws a line across the hidden region and makes no step. It halved the
values on one dataset and nearly doubled them on the other, because SNV divides by the standard deviation of a spectrum
that is then almost flat.

### Time

`permutation` predicts rows x background rows x (2 x `n_permutations` x (groups - 1) + 1) spectra. Ten rows of 2151
columns make 108 groups and, with these ten rows as the background, 214,100 predictions: 16 seconds for SNV, a derivative
and PLS.
The time follows each of these numbers. For a first look, explain a few rows, with `n_background=20`,
`group_width=50`, or a baseline that is one spectrum (`"mean"` or `"interpolate"`): there is then one background row.

A recipe whose steps are all affine (a derivative, a scaler, PLS, Ridge) needs no sampling. Its values are the slope of
each column multiplied by its distance to the background mean, and take a tenth of a second.

The background is part of the question. To ask why test rows differ from the training rows, give
both and name them:

```python
import numpy as np

rows = np.vstack([X_train, X_test])
explanation = nirs4all.explain(
    result, rows,
    background_indices=range(len(X_train)),
    sample_indices=range(len(X_train), len(rows)),
)
```

## The packages `shap` and `lime`

`engine="shap"` and `engine="lime"` use these Python packages in place of nirs4all-methods.
Install them with `pip install "nirs4all[explain]"`.

```python
nirs4all.explain(result, X_new, engine="shap", method="kernel")
nirs4all.explain(result, X_new, engine="lime")
```

They explain columns one by one and have no `linear` method, so they are slow on wide spectra.
`shap` has `permutation` (the default), `kernel` and `exact`. For a linear model, the three
engines find the slope of each column multiplied by its distance to the background mean; LIME
is a little lower, because its local model is a ridge regression.

## Figures

Figures are drawn when you name them. Core draws `spectral`, `waterfall` and `beeswarm`.
Only `force` and `summary` need the package `shap` from `nirs4all[explain]`.

```python
explanation = nirs4all.explain(
    result, X_new,
    visualizations=["spectral", "waterfall", "beeswarm"], include_rows=True,
    bin_size=20, bin_stride=10, bin_aggregation="sum",
    output_dir="explanations",
)
explanation.visualizations["spectral"]   # the path of the picture
nirs4all.chart("spectral", explanation, bin_size=10).save("regions.svg")
```

| Figure | What it shows |
| --- | --- |
| `"spectral"` | The mean spectrum with the importance of each region |
| `"summary"` | The values of the most important columns, for all rows |
| `"beeswarm"` | The same by region, with the measured value as the colour |
| `"waterfall"` | One row, from the base value to its prediction |
| `"force"` | One row, as an HTML page |

```{figure} ../../assets/shap_spectral.png
:align: center
:width: 80%
:alt: Mean spectrum with the importance of each wavelength region

The mean spectrum, with the importance of each region.
```

```{figure} ../../assets/shap_beeswarm.png
:align: center
:width: 80%
:alt: One point for each row and region, coloured by the measured value

`beeswarm`: one point for each row and region.
```

```{figure} ../../assets/shap_waterfall.png
:align: center
:width: 80%
:alt: Bars from the base value to the prediction of one row

`waterfall`: from the base value to the prediction of one row.
```

`bin_size`, `bin_stride` and `bin_aggregation` (`"sum"`, `"mean"`, `"sum_abs"` or `"mean_abs"`)
take one value, or a dictionary with one value for each figure. A size counts columns of the data,
and a bin holds whole groups of the explanation. The bins of a waterfall never share a column,
since its bars must add up to the prediction.

`output_dir` also receives `shap_values.csv`, `input_features.csv` and `explanation_v1.json`.
A fitted profile writes `importance.csv` in place of `shap_values.csv`.

## The complete record

`explanation.to_explanation_v1()` returns the record `nirs4all.explanation.v1`, which every
language reads. A fitted profile has `scope="global"` and one vector in `values`. A row explanation
holds the values of all targets or classes, the groups with their limits on the
wavelength axis, the explained rows, the background rows, the method with its budget and seed, the
version of nirs4all-methods, and the warnings.

`explanation.to_dataframe()` gives the values as a table, and
`explanation.get_feature_importance(top_n=10)` the mean absolute value of each group.

## Read the values with care

- A value says what the model uses, not what causes the property. Check that the regions make
  chemical sense.
- A value depends on the background. Rows that are all alike give a small background and small
  values.
- When neighbouring columns are correlated, the split between them is arbitrary, but the sum over a
  region is stable. Prefer groups to single wavelengths.

## See also

- {doc}`/examples/user/explainability`
