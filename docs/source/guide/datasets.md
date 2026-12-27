# 4. Describe your measurements and align your sources

**Your goal:** know what one row is, tell the features from the target, and join several measurements of the same sample.

A **source** is one kind of measurement: a spectrum, an image, a series or a table. A **sample ID** names a row in all the files. A **repetition** names the sample of several scans, and a **group** the samples that must stay together in the folds, such as those of one field.

## Read a table

A dataset file says what each column is. This is the one of {doc}`start`:

```{literalinclude} ../_downloads/guide/dataset.json
:language: json
:caption: dataset.json
```

`features: "rest"` takes all the other columns. Their names are the wavelengths. `repetition` keeps the two scans of a seed together in the folds. In Python, `print` shows what is read:

```python
from nirs4all.data import DatasetConfigs

print(DatasetConfigs("dataset.json").get_dataset_at(0))
```

**Expected result:** 60 samples, one source of 31 columns, one target, and the metadata `sample_id` and `specimen`. For every language, the command `dataset-check --input dataset.json` lists the missing files and the words that nothing reads: {doc}`/reference/cli`.

Other forms are a folder, one table with its target, separate files for X and y, a file of an instrument, and the arrays of your language: {doc}`languages` shows arrays, {doc}`/user_guide/data/loading_data` the files, and {doc}`/reference/configuration` each field.

## Keep test rows

Test rows take no part in the folds, the choice and the final fit. Give them beside the training rows:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```python
import nirs4all
import numpy as np

rng = np.random.default_rng(17)
X = rng.normal(size=(80, 16))
y = 1.5 * X[:, 0] - 0.5 * X[:, 3] + rng.normal(scale=0.2, size=80)
data = {"train_x": X[:60], "train_y": y[:60], "test_x": X[60:], "test_y": y[60:]}

result = nirs4all.run([{"split": "kfold"}, {"model": {"class": "n4m:models.regularized.ridge"}}], data)
print(result.cv_best_score, result.final_score)
```

:::

:::{tab-item} R
:sync: r

```r
library(nirs4all)

set.seed(17)
X <- matrix(rnorm(80 * 16), 80)
y <- 1.5 * X[, 1] - 0.5 * X[, 4] + rnorm(80, sd = 0.2)
data <- list(X = X, y = y, partition = rep(c("train", "test"), c(60, 20)))

result <- nirs4all_run(list(list(split = "kfold"), list(model = "n4m:models.regularized.ridge")), data)
best <- nirs4all_results(result, "best")
print(c(best$cv$val_score, best$final$test_score))
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

```matlab
randn('state', 17); X = randn(80, 16);
y = 1.5 * X(:, 1) - 0.5 * X(:, 4) + 0.2 * randn(80, 1);
partition = [repmat({'train'}, 1, 60), repmat({'test'}, 1, 20)];
data = struct('X', X, 'y', y, 'partition', {partition});

result = nirs4all.run('[{"split": "kfold"}, {"model": "n4m:models.regularized.ridge"}]', data);
best = nirs4all.results(result, 'best'); disp([best.cv.val_score, best.final.test_score])
```

:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
import { run, results } from 'nirs4all';

const X = Array.from({ length: 80 }, (_, i) => Array.from({ length: 16 }, (_, j) => Math.sin(i * (j + 1) * 0.7)));
const y = X.map((row, i) => 1.5 * row[0] - 0.5 * row[3] + 0.2 * Math.sin(i * 9));
const partition = X.map((_, i) => (i < 60 ? 'train' : 'test'));

const result = await run([{ split: 'kfold' }, { model: 'n4m:models.regularized.ridge' }], { X, y, partition });
const best = await results(result, 'best');
console.log(best.cv.val_score, best.final.test_score);
```

:::

::::

**Expected result:** two scores, the one that chose the model and the one on the 20 test rows. In a real study, the test rows are another campaign, another field or another instrument, and not the last rows of a file.

## Join sources by name, not by position

```{figure} /assets/guide/datasets.svg
:alt: Source tables ordered differently are joined by sample IDs before their features are passed to encoders.

**Join by the sample ID.** The rows of the files can have different orders. The join gives them one order, so each row describes one sample.
```

The laboratory table `markers.csv` has the 60 scans of `spectra.csv` in another order. `sources.json` joins them: `"join": {"to": "spectra", "on": "sample_id", "how": "1:1"}`. A name that appears twice is refused. Section 4 of {doc}`pipelines` trains on these two sources.

Photos, series and tables with words are also sources: {doc}`/user_guide/data/multimodal`.

## Missing is not zero

| What is missing | What to do |
|---|---|
| The target of a sample | Keep the row, without a value. It is predicted, and no fit and no score uses it |
| Some wavelengths of a row | Choose an `na_policy`: {doc}`/reference/configuration` |
| A whole source of a sample | Choose a model that accepts it: {doc}`/user_guide/data/multimodal` |

A zero in place of a missing value is a measurement that nobody made.

## Check before you train

1. Say what one row is, and what the independent unit is.
2. Count the rows and the features, and see that the target is not a feature.
3. Compare the names after a join.
4. Keep the wavelengths and their unit.
5. Name the repetitions, the groups and the test rows.

**Checkpoint:** explain why row 1 of a photo table may not belong beside row 1 of the spectra. Continue to {doc}`pipelines`.
