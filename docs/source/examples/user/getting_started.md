# Getting Started Examples

This section introduces the fundamentals of NIRS4ALL through a series of progressive examples. Each example builds upon the previous one, guiding you from your first pipeline to advanced visualization techniques.

```{contents} On this page
:local:
:depth: 2
```

## Overview

| Example | Topic | Difficulty | Duration |
|---------|-------|------------|----------|
| [U01](#u01-hello-world) | Hello World | ★☆☆☆☆ | ~1 min |
| [U02](#u02-basic-regression) | Basic Regression | ★★☆☆☆ | ~3 min |
| [U03](#u03-basic-classification) | Basic Classification | ★★☆☆☆ | ~2 min |
| [U04](#u04-visualization) | Visualization | ★★☆☆☆ | ~3 min |

---

## U01: Hello World

**Your first NIRS4ALL pipeline in about 20 lines of code.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U01_hello_world.py)

### What You'll Learn

- Using `nirs4all.run()` to train a pipeline
- The structure of a minimal pipeline
- Reading the models, their scores and their predictions

### Key Concepts

A pipeline in NIRS4ALL is simply a **list of processing steps**:

```python
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import MinMaxScaler

import nirs4all

# Sample files of the examples folder (or use your own dataset path)
dataset = "sample_data/regression.yaml"

# Run with one simple call
result = nirs4all.run(
    pipeline=[
        MinMaxScaler(),                              # Feature scaling
        {"y_processing": MinMaxScaler()},            # Target scaling
        ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),    # Cross-validation
        {"model": PLSRegression(n_components=10)}    # Model
    ],
    dataset=dataset,
    name="HelloWorld",
    verbose=1
)

# The model that the cross-validation chose
best = result.best
print(f"{best.name}: RMSECV {best.score('cv.rmse'):.4f}, test RMSE {best.score('test.rmse'):.4f}")

# All the models
result.models.table()
```

### Read the Results

| Member | Description |
|----------|-------------|
| `result.models` | All the models: `sort`, `top`, `filter`, `table` |
| `result.best` | The model that the cross-validation chose |
| `best.score("cv.rmse")` | The error of the cross-validation |
| `best.score("test.rmse")` | The error on the test samples |
| `best.scores()` | All the metrics, such as R² and bias |
| `best.predictions("cv")` | The measured and the predicted value of each sample |
| `best.name`, `best.preprocessings`, `best.params` | What the model is |

```python
for model in result.models.top(3):
    print(model.name, model.preprocessings, model.score("cv.rmse"), model.score("cv.r2"))

best.predictions("test").table()
best.chart("measured_predicted", file="best.svg")
```

### Tips for Beginners

1. **Start simple**: Begin with a basic pipeline and add complexity gradually
2. **Use verbose=1**: See what's happening during training
3. **Compare the models**: Use `result.models.sort().table()`
4. **Choose by the cross-validation**: read the test error once, for the model that you chose

---

## U02: Basic Regression

**A complete regression pipeline with NIRS-specific preprocessing and visualization.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U02_basic_regression.py)

### What You'll Learn

- NIRS-specific preprocessing (SNV, Detrend, Derivatives, Gaussian)
- Feature augmentation to explore preprocessing combinations
- Charts of the results
- Comparing models with different `n_components`

### NIRS Preprocessing Options

NIRS4ALL provides specialized transforms for spectral data:

| Transform | Purpose | When to Use |
|-----------|---------|-------------|
| `roles.SNV` | Scatter correction | Path length variations |
| `roles.MSC` | Scatter correction | Reference-based correction |
| `Detrend` | Baseline correction | Polynomial drift removal |
| `FirstDerivative` | Enhance peaks, remove baseline | Constant baseline issues |
| `roles.SavitzkyGolay` | Smoothing + derivatives | Noisy data |
| `Gaussian` | Smoothing | Noise reduction |
| `Haar` | Wavelet transform | Multi-resolution analysis |

### Feature Augmentation

Instead of manually defining multiple pipelines, use **feature augmentation** to explore combinations:

```python
from n4m.roles import Detrend, FirstDerivative, Gaussian, Haar
from n4m import roles

pipeline = [
    MinMaxScaler(),
    {"y_processing": MinMaxScaler()},

    # Generate 3 preprocessing combinations from 5 options
    {
        "feature_augmentation": {
            "_or_": [Detrend, FirstDerivative, Gaussian, roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"), Haar],
            "pick": 2,      # Pick 2 at a time
            "count": 3      # Generate 3 combinations
        }
    },

    ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),
    {"model": PLSRegression(n_components=10)}
]
```

### Visualization

```python
# The best models side by side
result.models.chart("top_models", n=3, file="top_models.svg")

# Models and preprocessings
result.models.chart("score_heatmap", x="name", y="preprocessings", file="heatmap.svg")

# The scores of the folds
result.models.chart("score_distribution", folds=True, file="scores.svg")
```

---

## U03: Basic Classification

**Classification pipeline with Random Forest, XGBoost, and confusion matrix visualization.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U03_basic_classification.py)

### What You'll Learn

- Setting up a classification pipeline
- Using multiple classifiers (Random Forest, XGBoost)
- Confusion matrix visualization
- Classification metrics (accuracy, macro recall)

### Classification Pipeline Structure

```python
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from n4m.roles import MSC, FirstDerivative, Haar
from n4m import roles

pipeline = [
    # Feature augmentation with preprocessing options
    {"feature_augmentation": [
        FirstDerivative,
        roles.SNV,
        Haar,
        MSC
    ]},

    StandardScaler(),
    ShuffleSplit(n_splits=3, test_size=0.25, random_state=42),

    {"model": RandomForestClassifier(n_estimators=50, max_depth=8)}
]
```

### Classification Metrics

| Metric | Description | Use Case |
|--------|-------------|----------|
| `accuracy` | Overall correct predictions | Balanced classes |
| `recall_macro` | Average recall per class | Imbalanced classes |
| `balanced_accuracy` | Average accuracy per class | Class imbalance |

### Confusion Matrix Visualization

```python
classes = nirs4all.run(pipeline, "sample_data/classification")
classes.best.chart("confusion_matrix", partition="test", file="confusion.svg")
```

---

## U04: Visualization

**A comprehensive tour of all visualization options in NIRS4ALL.**

[📄 View source code](https://github.com/GBeurier/nirs4all/blob/main/examples/user/01_getting_started/U04_visualization.py)

### What You'll Learn

- The charts of a run and their options
- Heatmaps, candlestick charts, score distributions
- Comparison of the best models
- The score that ranks and the samples that are shown

### Available Visualizations

#### Best Models

```python
# The three best models, by the score that chose
result.models.chart("top_models", n=3)

# The three best models by R²
result.models.top(3, by="cv.r2").chart("top_models")
```

#### Heatmaps

Create 2D comparisons between any two variables:

```python
# Model and preprocessing
result.models.chart("score_heatmap", x="name", y="preprocessings")

# Model and fold
result.models.chart("score_heatmap", x="fold", y="name")
```

#### Score Distributions

```python
result.models.chart("score_distribution")
result.models.chart("score_distribution", score="cv.r2", folds=True)
```

### What Is Ranked and Shown

| To | Write |
|-----------|---------|
| Keep some models | `result.models.filter(...)` or `top(...)` before `chart` |
| Show other samples | `partition="test"` |
| Show another score | `score="cv.r2"` |
| Say how a cell of a heatmap joins several models | `cell="mean"`, `"median"`, `"best"` or `"worst"` |

```python
# The best models of the cross-validation, drawn with their test samples
result.models.top(3).chart("top_models", partition="test")
```

---

## Running These Examples

```bash
cd examples

# Run all getting started examples
./run.sh -n "U0*.py" -c user

# Run a specific example
python user/01_getting_started/U01_hello_world.py

# Enable plots
python user/01_getting_started/U02_basic_regression.py --plots --show
```

## Next Steps

After completing these examples:

- **Data Handling**: Learn different input formats and multi-dataset analysis
- **Preprocessing**: Deep dive into NIRS-specific transformations
- **Models**: Compare multiple models and hyperparameter tuning
