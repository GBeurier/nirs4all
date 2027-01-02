# `tag`: flag a sample and keep it

Use tagging when you want to investigate unusual observations before deciding whether they should influence calibration. A tag adds an explanation to a sample. It does **not** remove that sample or change its measured value.

For targets `[10, 11, 12, 13, 14, 50]`, the IQR rule below computes Q1 = 11.25, Q3 = 13.75 and IQR = 2.5. With threshold 1.5, acceptable values span **7.5–17.5**. Only the sixth target, 50, is flagged. All **six rows** remain available.

```{figure} /assets/guide/tag.svg
:alt: Six target values are retained; only target 50 is tagged beyond the IQR upper fence 17.5.

Educational IQR example using the actual filter percentile convention. Flagged means inspect, not prove invalid.
```

## Worked recipe

Download `dataset.json` from {doc}`/guide/start`. Save the JSON or YAML as a recipe for the nirs4all Python library, or define `pipeline` using the Python tab. The execution box below loads the same observations and runs the recipe.

::::{tab-set}
:sync-group: language

:::{tab-item} JSON
:sync: json

```json
{
  "pipeline": [
    {
      "tag": {
        "class": "n4m:filters.y_outlier",
        "params": {
          "method": "iqr",
          "threshold": 1.5
        }
      }
    }
  ]
}
```
:::

:::{tab-item} YAML
:sync: yaml

```yaml
pipeline:
- tag:
    class: n4m:filters.y_outlier
    params:
      method: iqr
      threshold: 1.5
```
:::

:::{tab-item} Python
:sync: python

```python
from n4m import roles

pipeline = [{"tag": roles.YOutlierFilter(method="iqr", threshold=1.5)}]
```
:::

::::

The JSON, YAML and Python examples here require the nirs4all Python library. See {doc}`/guide/languages` for the recipe format used in R, Octave and the browser. The pipeline node uses the Python library to track sample identity and fitting scope and to export results.

## Choices and controls

| Form/control | Effect |
|---|---|
| `tag` with one filter | Flag the rows for the branch `by_tag` that comes just after |
| `tag` with one named filter, `{"name": filter}` | Name the flag for the branch `by_tag` that comes just after. `run` refuses a name without this branch |
| Several `tag` steps | One flag for each filter |
| `tag` without a name | The flag takes the class name of the filter, such as `YOutlierFilter` |
| `YOutlierFilter` | Flag extreme known target values |
| `XOutlierFilter` | Flag spectral distance/density/reconstruction anomalies |
| `SpectralQualityFilter` | Flag NaN, infinity, zeros, flatness or saturation |
| `HighLeverageFilter` | Flag unusual influential feature positions |
| `MetadataFilter` | Apply a declared rule to a metadata column |

**Expected result:** six rows and a flag vector `[false, false, false, false, false, true]` for the educational example. A filter's `get_mask()` uses **True = keep**; the stored outlier tag inverts it to **True = flagged**.

**Try it:** tag first, then report model errors separately on flagged and unflagged samples. Are the rare targets inaccurate, or merely unusual?

**Common mistake:** treating a rare valid concentration as a faulty measurement. Also, a `YOutlierFilter` cannot classify new unlabeled spectra: it needs observed `y`.

## What the filter judges

A tag judges the original spectra and the target in its original unit, wherever the step stands. {doc}`exclude` can judge transformed spectra: its page gives the rule for each form. A tag after the last model has no effect and gives a warning.

## A tag is evidence, not a removal decision


The filter mask uses `True = keep`, and the tag uses `True = flagged`. Write one `tag` step for each filter: each gives its own flag.

A run gives the flags to a `by_tag` branch, and does not return them. To read them, ask the filter, with the positions `train` of the training rows: `flagged = ~rule.fit(X[train], y[train]).get_mask(X, y)`. A rule fitted on all rows takes its limits from the held-out rows too, and can miss them.

The filter learns from the training rows, then tags every row. A saved model keeps the fitted filter, so new rows are compared with the limits of the training.

`YOutlierFilter` requires known targets to evaluate an observation. Use it for training diagnostics; for unlabeled prediction routes, choose a criterion that uses available spectra or metadata. A metadata route also requires that column in every prediction request. Tags preserve observations, making them useful for reporting a model's error separately on flagged and unflagged cohorts.

**Worked source:** [sample filtering tutorial](https://github.com/GBeurier/nirs4all/blob/main/examples/user/05_cross_validation/U03_sample_filtering.py). Filter masks and thresholds are detailed in {doc}`/reference/filters`.

## Run the recipe

Take `dataset.json` and `spectra.csv` of {doc}`/guide/start`. After the Python tab of the worked recipe, run this block. A run also needs folds and a model.

```python
import nirs4all
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

result = nirs4all.run([*pipeline, KFold(n_splits=3), {"model": PLSRegression(n_components=2)}], "dataset.json", random_state=17)
print(result.best.score("cv.rmse"))
```

**Expected result:** the RMSE of the cross-validation.
