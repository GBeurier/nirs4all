# Metrics Reference

This page documents all evaluation metrics available in NIRS4ALL.

## Overview

Each row of a result has every metric of this page for its task, in `scores`. Each of them can
rank the rows with `result.top(rank_metric=...)`, and select the model of a run with
`nirs4all.run(..., selection={"metric": "r2"})`. ROC AUC and log loss need a model that gives
probabilities. A metric without a value is absent, as a correlation with constant predictions.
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

The score of several targets is the mean of the scores of each target. Only the RMSECV of
`result.predictions.report()` differs: it counts all the values of all the targets together.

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
result.top(n=5)  # Ranks by RMSE
```

#### R² (Coefficient of Determination)
Proportion of variance in the target explained by the model. R² = 1 is perfect, R² = 0 means no better than mean.

```python
result.top(n=5, rank_metric="r2")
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
result.top(n=5)  # Uses balanced_accuracy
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

for pred in result.top(n=5):
    print(f"RMSE: {pred['scores']['val']['rmse']:.4f}, R²: {pred['scores']['val']['r2']:.4f}, MAE: {pred['scores']['val']['mae']:.4f}")
```

These are validation metrics. `scores` also has the partitions `train` and `test` for the rows
that have them.

### Ranking by Different Metrics

```python
# Rank by RMSE (default for regression)
top_by_rmse = result.top(n=5, rank_metric='rmse')

# Rank by R²
top_by_r2 = result.top(n=5, rank_metric='r2')

# Rank by MAE
top_by_mae = result.top(n=5, rank_metric='mae')
```

`bias` has no best direction, as 0 is its best value. Say the order: `result.top(rank_metric="bias",
ascending=True)`. It cannot select a model.

### Selecting by Another Metric

```python
# The model with the best pooled R² in cross-validation gets the refit
result = nirs4all.run(pipeline, dataset, selection={"metric": "r2"})
```

### Values without a Run

`regression_diagnostics` and `classification_diagnostics` compute the metrics of measured and
predicted values that do not come from a run:

```python
from nirs4all_core import regression_diagnostics

metrics = regression_diagnostics(measured, predicted)
print(metrics["sep"], metrics["rpd"], metrics["bias"])
```

For probabilities, write `classification_diagnostics(y_true, y_proba, prediction_kind="probabilities")`.
Give the classes in the order of the columns, `class_labels=[0, 1]`, when the rows can miss one of them. The first
of two classes is the negative one of the specificity.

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

# View multiple metrics
print("📊 Top 5 Models by RMSE:")
for pred in result.top(n=5):
    print(f"  {pred['model_name']}:")
    print(f"    RMSE: {pred['scores']['val']['rmse']:.4f}")
    print(f"    R²: {pred['scores']['val']['r2']:.4f}")
    print(f"    MAE: {pred['scores']['val']['mae']:.4f}")

print("\n📈 All Regression Metrics:")
for metric, value in result.cv_best["scores"]["val"].items():
    print(f"  {metric}: {value:.4f}")
```

## See Also

- {doc}`/user_guide/models/training` - Model training basics
- {doc}`/reference/predictions_api` - Working with prediction results
- {doc}`/user_guide/visualization/prediction_charts` - Visualizing metrics
