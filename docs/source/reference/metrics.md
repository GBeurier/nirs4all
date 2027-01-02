# Metrics Reference

This page documents all evaluation metrics available in NIRS4ALL.

## Overview

Each model has every metric of this page for its task: `model.score("cv.mae")`, `model.scores()`. Each of them can
rank the models with `result.models.sort("cv.mae")`, and choose the model of a run with
`nirs4all.run(..., selection={"metric": "r2"})`. ROC AUC and log loss need a model that gives
probabilities. A metric can have no value, as a correlation with constant predictions.
The model decides the task, see [Task Type](../user_guide/data/loading_data.md#task-type).

| Task Type | Default Metric | Direction |
|-----------|----------------|-----------|
| Regression | RMSE | Lower is better ↓ |
| Binary Classification | Balanced Accuracy | Higher is better ↑ |
| Multiclass Classification | Balanced Accuracy | Higher is better ↑ |

## Regression Metrics

### Core Metrics

| Metric | Abbreviation | Formula | Range | Direction |
|--------|--------------|---------|-------|-----------|
| **MSE** | MSE | $\frac{1}{n}\sum(y_{true} - y_{pred})^2$ | [0, ∞) | ↓ |
| **RMSE** | RMSE | $\sqrt{MSE}$ | [0, ∞) | ↓ |
| **MAE** | MAE | $\frac{1}{n}\sum\|y_{true} - y_{pred}\|$ | [0, ∞) | ↓ |
| **R²** | R² | $1 - \frac{SS_{res}}{SS_{tot}}$ | (-∞, 1] | ↑ |
| **MAPE** | MAPE | $\frac{1}{n}\sum\|\frac{y_{true} - y_{pred}}{y_{true}}\|$ | [0, ∞) | ↓ |

The R² of rows with one true value for a target is 1 for an exact prediction and 0 for another one,
as in scikit-learn. A validation fold with such rows has no R², and a run that selects by the R² of
its folds is refused.

The score of several targets is the mean of the scores of each target. When the targets have different units or sizes, read
`rmse_scaled`: the RMSE of each target is divided by the standard deviation of its measured values before the mean. This
score chooses the model when there are several targets.
`model.scores(each="target")` and `model.score_on(target="protein")` give the scores of one target.

MAPE is a fraction, as in scikit-learn: 0.10 means 10%. A true value of zero makes it
very large.

### NIRS-Specific Metrics

| Metric | Abbreviation | Description | Range | Direction |
|--------|--------------|-------------|-------|-----------|
| **Bias** | Bias | Mean error: $\bar{y_{pred} - y_{true}}$ | (-∞, ∞) | → 0 |
| **SEP** | SEP | Standard Error of Prediction | [0, ∞) | ↓ |
| **RPD** | RPD | Ratio of Performance to Deviation: $\frac{SD(y_{true})}{SEP}$ | [0, ∞) | ↑ |
| **Consistency** | Cons | $1 - \frac{RMSE}{SD(y_{true})}$ | (-∞, 1] | ↑ |

### Additional Metrics

| Metric | Abbreviation | Description | Range | Direction |
|--------|--------------|-------------|-------|-----------|
| **Explained Variance** | ExpVar | Proportion of variance explained | (-∞, 1] | ↑ |
| **Max Error** | MaxErr | Maximum absolute error | [0, ∞) | ↓ |
| **Median AE** | MedAE | Median absolute error | [0, ∞) | ↓ |
| **NRMSE** | NRMSE | RMSE / (max - min) | [0, ∞) | ↓ |
| **NMSE** | NMSE | MSE / variance | [0, ∞) | ↓ |
| **NMAE** | NMAE | MAE / (max - min) | [0, ∞) | ↓ |
| **Pearson R** | Pearson | Pearson correlation coefficient | [-1, 1] | ↑ |
| **Spearman R** | Spearman | Spearman rank correlation | [-1, 1] | ↑ |

### Metric Descriptions

#### MSE (Mean Squared Error)
Measures the average squared difference between predictions and true values. Penalizes large errors more than small ones.

#### RMSE (Root Mean Squared Error)
Square root of MSE, in the same units as the target variable. Most commonly used regression metric.

```python
# Default ranking metric for regression
result.models.top(5)  # Ranks by the RMSE of the cross-validation
```

#### R² (Coefficient of Determination)
Proportion of variance in the target explained by the model. R² = 1 is perfect, R² = 0 means no better than mean.

```python
result.models.top(5, by="cv.r2")
```

#### RPD (Ratio of Performance to Deviation)
Common in NIRS literature. Indicates model quality:

| RPD Value | Interpretation |
|-----------|----------------|
| < 1.5 | Not usable |
| 1.5 - 2.0 | Rough screening |
| 2.0 - 2.5 | Good screening |
| 2.5 - 3.0 | Good quantification |
| > 3.0 | Excellent quantification |

#### SEP (Standard Error of Prediction)
Standard deviation of the prediction errors, with the divisor $n$. It shows the spread of
the errors around the bias. Software that divides by $n - 1$ gives a slightly larger value.

#### Bias
Mean error. Positive bias means model over-predicts on average.

---

## Classification Metrics

### Core Metrics

| Metric | Abbreviation | Description | Range | Direction |
|--------|--------------|-------------|-------|-----------|
| **Accuracy** | Acc | Correct predictions / total | [0, 1] | ↑ |
| **Balanced Accuracy** | BalAcc | Mean recall per class | [0, 1] | ↑ |
| **Precision** | Prec | TP / (TP + FP), weighted | [0, 1] | ↑ |
| **Recall** | Rec | TP / (TP + FN), weighted | [0, 1] | ↑ |
| **F1 Score** | F1 | Harmonic mean of precision & recall | [0, 1] | ↑ |
| **Specificity** | Spec | TN / (TN + FP), unweighted mean over the classes | [0, 1] | ↑ |

### Advanced Metrics

| Metric | Abbreviation | Description | Range | Direction |
|--------|--------------|-------------|-------|-----------|
| **ROC AUC** | AUC | Area under ROC curve | [0, 1] | ↑ |
| **MCC** | MCC | Matthews correlation coefficient | [-1, 1] | ↑ |
| **Cohen's Kappa** | Kappa | Agreement adjusted for chance | [-1, 1] | ↑ |
| **Log Loss** | LogLoss | Cross-entropy loss | [0, ∞) | ↓ |
| **Jaccard** | Jaccard | Intersection over union | [0, 1] | ↑ |
| **Hamming Loss** | Hamming | Fraction of wrong labels | [0, 1] | ↓ |

### Averaging Methods

For multiclass problems, metrics use different averaging:

| Suffix | Method | Description |
|--------|--------|-------------|
| (none) | Weighted | Weighted by class frequency (default) |
| `_micro` | Micro | Global TP, FP, FN counts |
| `_macro` | Macro | Unweighted mean per class |
| `balanced_*` | Macro | Same as macro average |

`specificity` has no suffix, but it is the unweighted mean over the classes. With two
classes, it is the specificity of the second class, the positive one.

### Metric Descriptions

#### Balanced Accuracy
Mean of recall for each class. Handles imbalanced datasets better than accuracy.

```python
# Default for classification
result.models.top(5)  # Uses balanced_accuracy
```

#### MCC (Matthews Correlation Coefficient)
Correlation between predicted and true classes. Considers all four confusion matrix quadrants. Recommended for imbalanced datasets.

| MCC Value | Interpretation |
|-----------|----------------|
| +1 | Perfect prediction |
| 0 | Random prediction |
| -1 | Inverse prediction |

#### ROC AUC
Area under the Receiver Operating Characteristic curve. Measures discrimination ability across all classification thresholds.

---

## Using Metrics in Code

### Accessing Metrics in Results

```python
import nirs4all
from sklearn.preprocessing import MinMaxScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit

result = nirs4all.run(pipeline, dataset)

result.models.table(columns=["name", "cv.rmse", "cv.r2", "cv.mae", "test.rmse"])
result.best.scores()                 # every metric of every partition
```

### Ranking by Different Metrics

```python
by_r2 = result.models.sort("cv.r2")          # the largest first
by_mae = result.models.top(5, by="cv.mae")   # the smallest first
```

`bias` has no best direction, as 0 is its best value. Say the order: `result.models.sort("cv.bias", descending=False)`.
It cannot choose a model.

### Selecting by Another Metric

```python
# The model with the best pooled R² in cross-validation gets the refit
result = nirs4all.run(pipeline, dataset, selection={"metric": "r2"})
```

### Your Own Metric

Give a function of the measured and of the predicted values, and its direction:

```python
import numpy as np


def large_errors(measured, predicted):
    """The error that 90 % of the samples do not exceed."""
    return np.quantile(np.abs(predicted - measured), 0.9)


result.best.score(large_errors, "cv")
result = nirs4all.run(pipeline, dataset, selection={"metric": large_errors, "direction": "minimize"})
```

See {doc}`/user_guide/predictions/custom_metrics`.

### Values without a Run

`nirs4all.predictions` takes the values of any program:

```python
import nirs4all

paper = nirs4all.predictions([12.1, 9.8, 15.2], measured=[12.4, 9.5, 14.9])
paper.score("sep")
paper.scores()
```

For a classifier, give the probabilities and the classes in the order of the columns. The first of two classes is the negative one
of the specificity:

```python
paper = nirs4all.predictions(["good", "bad"], measured=["good", "good"], probabilities=[[0.2, 0.8], [0.7, 0.3]], classes=["bad", "good"])
paper.score("balanced_accuracy")
```

---

## Metric Selection Guidelines

### For Regression

| Scenario | Recommended Metrics |
|----------|---------------------|
| General purpose | RMSE, R², MAE |
| NIRS literature | RMSE, R², RPD, SEP |
| Outlier-sensitive | MAE, Median AE |
| Relative errors | MAPE, NRMSE |
| Correlation focus | Pearson R, Spearman R |

### For Classification

| Scenario | Recommended Metrics |
|----------|---------------------|
| Balanced classes | Accuracy, F1 |
| Imbalanced classes | Balanced Accuracy, MCC, ROC AUC |
| Cost-sensitive | Precision or Recall (depending on cost) |
| Binary problems | Accuracy, AUC, F1 |
| Multiclass problems | Balanced Accuracy, F1 Macro |

---

## Complete Example

```python
import nirs4all

# Run pipeline
result = nirs4all.run(
    pipeline=[
        MinMaxScaler(),
        ShuffleSplit(n_splits=5, random_state=42),
        {"model": PLSRegression(n_components=10)}
    ],
    dataset="sample_data/regression.yaml",
    verbose=1
)

# The usual table of a calibration
print(result.models.report())

# Every metric of the best model
print(result.best.scores())
```

## See Also

- {doc}`/user_guide/models/training` - Model training basics
- {doc}`/reference/predictions_api` - Working with prediction results
- {doc}`/user_guide/visualization/prediction_charts` - Visualizing metrics
