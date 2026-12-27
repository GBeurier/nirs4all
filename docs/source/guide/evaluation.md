# 6. Measure whether your model answers the question

**Your goal:** choose the folds, compute the error, and tell the score that chose the recipe from the score of the final model.

Ask first: **what will the next unknown sample be?** Another scan of a known seed, a new seed, a new batch, a new instrument? The folds must look like that.

[Scientific guarantees of a run](https://github.com/GBeurier/nirs4all-core/blob/main/docs/SCIENTIFIC_GUARANTEES.md) says which rows fit each step, how the winner is chosen, and what the library cannot check for you.

## Know the use of each group of rows

| Rows | Use them to | Do not |
|---|---|---|
| Training | Fit the steps and the model | Read their error as the error on new samples |
| Validation, in the folds | Compare the candidates | Fit a step on them |
| Test | Measure the final model, once | Choose between candidates |
| Calibration | Compute intervals | Train or choose the model |

## Choose the folds

| The next sample is | Folds | Check |
|---|---|---|
| An independent sample of the same kind | `kfold`, with `shuffle` when the file has an order | Are the samples really independent? |
| A new specimen, with several scans | Any, with the column of the specimen as `repetition` | Does this column name the specimen? |
| A new field, farmer or batch | `group_kfold` or `leave_one_group_out`, with this column as `groups` | Are there enough groups? |
| One of several classes, some of them rare | `stratified_kfold` | Has each fold enough samples of each class? |
| A later measurement | A test set of the last dates, or `TimeSeriesSplit` of scikit-learn | Does nothing of the future enter the training? |

Core makes the folds of the words `kfold` to `leave_one_group_out` in every language. {doc}`/reference/splitters` lists the splitters of `n4m` and of scikit-learn, and {doc}`/user_guide/data/aggregation` explains the repetitions.

```{figure} /assets/guide/evaluation.svg
:alt: Repeated scans of the same specimen stay together in a fold so validation tests new specimens.

**The folds follow the question.** All the scans of specimen B are in the validation, and those of A and C in the training. The score is then about a new specimen.
```

## Compute an error by hand

A residual is `prediction - truth`. RMSE is the square root of the mean of the squared residuals. MAE is the mean of their absolute values: a large error weighs less in it. Both have the unit of the target. R² compares the residuals with the spread of the target, and can be negative. A good R² does not say that the error is small enough for you.

| Fold | Residuals | Sum of the squares | RMSE of the fold |
|---|---|---:|---:|
| 0 | 1, 1 | 2 | 1 |
| 1 | 3, 3 | 18 | 3 |
| Both | 1, 1, 3, 3 | 20 | √(20 / 4) ≈ 2.236 |

```{figure} /assets/guide/pooled_rmse.svg
:alt: Fold RMSEs of 1 and 3 average to 2, while pooling their four residuals gives RMSECV of approximately 2.236.

The error of all the rows together (2.236) is not the mean of the errors of the folds (2). The values are an example.
```

nirs4all ranks the candidates by the error of all the validation rows together. The same calculation in your language:

::::{tab-set}
:sync-group: language

:::{tab-item} Python
:sync: python

```python
import numpy as np

truth = np.array([10, 12, 14, 16])
prediction = np.array([11, 13, 17, 19])
residual = prediction - truth
print("RMSE:", np.sqrt(np.mean(residual**2)))
print("MAE:", np.mean(np.abs(residual)))
```

:::

:::{tab-item} R
:sync: r

```r
truth <- c(10, 12, 14, 16)
prediction <- c(11, 13, 17, 19)
residual <- prediction - truth
print(sqrt(mean(residual^2)))
print(mean(abs(residual)))
```

:::

:::{tab-item} Octave / MATLAB
:sync: matlab

```matlab
truth = [10, 12, 14, 16];
prediction = [11, 13, 17, 19];
residual = prediction - truth;
disp(sqrt(mean(residual.^2)));
disp(mean(abs(residual)));
```

:::

:::{tab-item} JavaScript
:sync: javascript

```javascript
const truth = [10, 12, 14, 16];
const prediction = [11, 13, 17, 19];
const residual = prediction.map((value, i) => value - truth[i]);
const mean = (values) => values.reduce((sum, value) => sum + value, 0) / values.length;
console.log(Math.sqrt(mean(residual.map((r) => r * r))));
console.log(mean(residual.map(Math.abs)));
```

:::

::::

**Expected result:** an RMSE of 2.236 and an MAE of 2.

## Separate the choice from the final score

The score of the cross-validation chose the winner. After many candidates it is a little too good. The score of the final model needs test rows that took no part in the choice. Declare them in the dataset: {doc}`datasets` shows how. {doc}`/user_guide/scoring_and_refit` defines each score.

For classes, one accuracy can hide a rare class that is always wrong. Look at the balanced accuracy and at the confusion matrix. For several targets, read the score of each one: {doc}`/reference/metrics`.

## Add intervals to the predictions

An interval says how far the measured value can be from the prediction. Its width comes from the errors on **calibration rows**, that did not train or choose the model. When the calibration gives 2 units at a coverage of 0.9, a prediction of 10 has the interval 8 to 12, and such intervals hold the measured value of 90 % of new samples on average. This is a promise about many samples like those of the calibration, not about each one, nor about another instrument.

{doc}`/user_guide/models/calibration_and_robustness` computes them, measures their coverage, and measures the effect of changed spectra on the errors.

**Checkpoint:** explain why three scans of one seed in both the training and the validation give a score that is too good. Say which score chose your recipe, and whether you have test rows. Continue to {doc}`results`.
