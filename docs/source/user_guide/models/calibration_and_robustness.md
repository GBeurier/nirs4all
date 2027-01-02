# Prediction intervals and robustness reports

A prediction interval says how far the measured value can be from the prediction. A robustness
report says how the errors change when the spectra change. Nirs4all Core computes both, and the
functions of this page give it your model and your rows.

## Intervals: calibrate, then predict

Keep some labelled samples that the model never saw. Their errors give the width of the intervals:

```python
import numpy as np
import nirs4all
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

rng = np.random.default_rng(0)
X = rng.normal(size=(200, 20))
y = X[:, 0] - X[:, 1] + 0.3 * rng.normal(size=200)
names = [f"leaf {row}" for row in range(200)]

result = nirs4all.run(
    [KFold(5), {"model": Ridge()}],
    {"X": X[:100], "y": y[:100], "metadata": {"sample_id": names[:100]}},
)
calibration = nirs4all.calibrate(result, (X[100:150], y[100:150], names[100:150]), coverages=[0.8, 0.9])

prediction = nirs4all.predict(result, {"X": X[150:], "sample_ids": names[150:]})
intervals = nirs4all.predict_calibrated(calibration, prediction)
table = intervals.intervals                     # sample_ids, target, coverage, lower, upper, guarantee
print(table[table["coverage"] == 0.9].head())
print(nirs4all.conformal_metrics(intervals, y[150:])[1]["unit_coverage"])
```

For a classifier, `class_sets` takes the place of `intervals`: one line for each class of the set of a sample.

Both functions accept a result of `run`, one of its models such as `result.models[1]`, a session that
has run, a transferred model, a `.n4a` file or a fitted estimator. `result.best.calibrate(...)` does the same as
`nirs4all.calibrate(result.best, ...)`. The model of a workspace is
`open_workspace("ws").results(run=run_id).best`. The rows are `(X, y, sample_ids, metadata)`, a dictionary with these names, or a
dataset. Both `calibrate` and `robustness` select rows before prediction. For example, with a `site`
column in the metadata of a tuple or dictionary, `selector={"site": "north"}` uses only the northern rows.
For a dataset with partitions, `selector={"partition": "test"}` uses only the test rows.

For a model fitted outside nirs4all, give the names of its training samples in both calls.

```python
model = Ridge().fit(X[:100], y[:100])
held = (X[100:150], y[100:150], names[100:150])
calibration = nirs4all.calibrate(model, held, training_ids=names[:100])
report = nirs4all.robustness(
    model, (X[150:], y[150:], names[150:]), training_ids=names[:100],
    scenarios=[{"kind": "spectral_slope", "severity": 0.1}],
    mode="matched_recalibration", calibration={"data": held},
)
```

An estimator can ask for `sample_ids`, `groups` and `metadata` in `predict` and `predict_proba`.
Supply these keys alongside `X` and `y`. The estimator gets one metadata dictionary per selected
row. For several targets return one column per target. To calibrate sets of classes, the
classifier needs `classes_` and `predict_proba`. Use `nirs4all.apply_calibration` with
the new probabilities in the same class order.

Rows without names have numbers that identify them only within their dataset. A name such
as `"s0"` that you supply can identify a sample across datasets. Give repeated scans the
same sample name or declare the repetition column. The largest error of the scans counts once.

A coverage of 0.9 means that the intervals hold the measured value of 90 % of the new samples, on
average over the possible calibration sets. This is true when three conditions hold:

- **The calibration samples did not train or choose the model.** Core compares their names with
  those that the run kept. `calibration["training_overlap"]` says how many it found, and the
  guarantee becomes `invalidated` when there are some. When the names cannot be compared, it says
  `not checked`, with a warning. Give the names in a `sample_id` column of the metadata, for the run
  and for the calibration. For an estimator, give `training_ids`.
- **The new samples resemble the calibration samples.** Another instrument, season or species can
  break this. A robustness report shows how much.
- **One score for each independent unit.** The scans of one leaf, or the leaves of one plot, resemble
  each other. Name the independent unit with `unit="plot"`, a column of the metadata: each plot
  then gives one score, the largest of its rows.

| Option of `calibrate` | Effect |
| --- | --- |
| `coverages=[0.8, 0.9]` | One interval for each coverage. |
| `unit="plot"` | One score for each plot. The coverage then counts whole plots. |
| `group_by="site"` | A width for each site, and the coverage is promised in each site. |
| `multi_target_policy="joint_max"` | One promise for all the targets together, where `"marginal"` makes one for each target. |
| `small_sample_policy="unbounded"` | Infinite intervals when there are too few samples: a coverage of 0.9 needs 9 units, and 0.95 needs 19. The default is an error. |
| `archive="calibrated.n4a"` | With the `.n4a` file of a model: a new file with the model and its calibration. `predict_calibrated("calibrated.n4a", ...)` reads it. |

When you only have predictions, `nirs4all.calibrate_predictions(measured, predicted, sample_ids)` calibrates
them. DataFrame columns match by name, so you can change their order between calibration and
prediction. With several targets and names on only one side, IO warns when it reads by position.
For a classifier, give one probability column per class. With a single observed class column,
the probability headings give the classes. Use `classes=` to declare their order for an array.

In a workspace, `save_workspace_calibrated_result("ws", calibration, conformal_id="leaves")` stores a
calibration, and `load_workspace_calibrated_result("ws", "leaves")` reads it.

To look for a model with narrow intervals, let the search rank by `mae`, then calibrate on rows that the search never used.
The width at 90 % rests on a few of the largest errors, so it ranks the candidates with more chance: in simulations with
normal and heavy-tailed errors, the models that it chose had on average slightly wider intervals than those that `mae` chose.
The coverage itself cannot rank models: a calibration gives every model the coverage that you ask for.

(planned-robustness-campaigns)=
## Robustness: change the spectra and measure again

```python
report = nirs4all.robustness(
    result,
    {"X": X[150:], "y": y[150:], "sample_ids": names[150:], "metadata": {"site": ["north", "south"] * 25}},
    scenarios=[
        {"kind": "spectral_noise", "severity": 0.05, "random_state": 1},
        {"kind": "spectral_offset", "severity": 0.1},
    ],
    slice_by="site",
)
print(nirs4all.robustness_rows(report)[["scenario", "site", "rmse"]])
```

The report holds the errors on the unchanged spectra (`reference`), then those of each scenario, for
all the rows and for each value of `slice_by`. `robustness_rows` gives a pandas table.
The command `nirs4all robustness_rows` writes the same table as a page: {doc}`/reference/cli`.

| Kind | Severity |
| --- | --- |
| `spectral_noise` | Random noise, as a part of the standard deviation of each spectrum. |
| `spectral_offset` | A constant that is added. |
| `spectral_slope` | A line from `-severity / 2` to `severity / 2`. |
| `spectral_scale` | A multiplication by `1 + severity`. |
| `spectral_shift` | A shift in columns, toward the last one. |
| `prediction_noise` | Random noise on the predictions, as a part of their standard deviation for each target. |
| `prediction_bias` | A constant that is added to the predictions. |

The last two change the predictions and leave the spectra as they are. They need a model that
predicts numbers and the mode `clean_frozen`.

A noise seed fixes the draws for the supplied rows in their order. Release 1.10 used
absolute noise and derived a seed for each scenario. To repeat an old measurement exactly,
give `robustness` the saved noisy spectra and read `reference`.

A scenario can also name an augmentation of Methods such as `{"operator": {"class": "n4m:augmentation...", "params": {...}}}`.

`mode` says what is fitted again before each measure:

| Mode | Meaning |
| --- | --- |
| `clean_frozen` | Nothing. The model and its intervals meet changed spectra, so the guarantee of the intervals is `invalidated`. |
| `matched_recalibration` | The intervals, on calibration rows with the same change. |
| `structural_refit` | The whole recipe, on `training` rows with the same change. It needs the result of a run. |

`calibration={"data": (X_cal, y_cal, cal_names), "coverages": [0.9]}` adds the coverage and the width of
the intervals to each line. When the calibration dataset has partitions, include
`"selector": {"partition": "test"}` in this mapping to choose its rows separately.
Use `save_workspace_robustness_report` to keep the report in a workspace.

[U06: Prediction Intervals and Robustness](https://github.com/GBeurier/nirs4all/blob/main/examples/user/06_deployment/U06_calibration_and_robustness.py)
shows both on synthetic spectra.

## Values and sources

The half width is the error of rank `ceil((n + 1) * coverage)` among the `n` sorted absolute errors of the
calibration units (Vovk, Gammerman and Shafer, *Algorithmic Learning in a Random World*, 2005; Lei and others, 2018,
[Distribution-Free Predictive Inference for Regression](https://www.stat.berkeley.edu/~ryantibs/papers/conformal-jasa.pdf), DOI `10.1080/01621459.2017.1307116`). The [migration
page](../../migration/python_1_11.md#prediction-intervals) gives the calls of release 1.10 and the new ones.
