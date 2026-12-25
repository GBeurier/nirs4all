<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/horizontal-dark.svg">
  <img src="assets/brand/horizontal.svg" width="380" alt="nirs4all">
</picture>
<br><br>
<img src="docs/source/assets/logo-cirad-en.jpg" width="260" alt="CIRAD Logo">

# NIRS4ALL

**A comprehensive Python library for Near-Infrared Spectroscopy data analysis**

[![PyPI version](https://img.shields.io/pypi/v/nirs4all.svg)](https://pypi.org/project/nirs4all/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: AGPL-3.0-or-later](https://img.shields.io/badge/license-AGPL--3.0--or--later-blue.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

[Documentation](https://GBeurier.github.io/nirs4all/) •
[Legacy Python documentation](https://GBeurier.github.io/nirs4all/legacy/index.html) •
[Installation](#installation) •
[Quick Start](#quick-start) •
[Examples](examples/) •
[Contributing](CONTRIBUTING.md) •
[Coding agent instructions](AGENT_OPERATIONS.md)

</div>

---

## Which nirs4all do you need?

nirs4all comes in two flavors — pick the one that fits your workflow:

| | **nirs4all Studio** (Desktop App) | **nirs4all** (Python Library) |
|---|---|---|
| **Best for** | Researchers, technicians, and anyone who prefers a visual interface | Developers, data scientists, and anyone who writes Python scripts |
| **What it is** | A Rust-owned desktop control plane with drag-and-drop pipelines, interactive charts, and bounded native training; CPython is embedded over stdio only for explicit libraries/plugins | A `pip install` Python package with a declarative API for building NIRS pipelines in code |
| **Install** | [Download the installer](https://github.com/GBeurier/nirs4all-studio/releases/latest) | `pip install nirs4all` |
| **Repository** | [GBeurier/nirs4all-studio](https://github.com/GBeurier/nirs4all-studio) | **You are here** |

> **Not sure?** If you've never written Python code, start with **nirs4all Studio**.
> Studio exposes a deliberately bounded product surface; it does not mirror every
> Python-library capability or run a Python HTTP control plane.

---

## Overview

NIRS4ALL bridges the gap between spectroscopic data and machine learning by providing a unified framework for **data loading**, **preprocessing**, **model training**, and **evaluation**. Built for researchers and practitioners working with Near-Infrared Spectroscopy data.

<div align="center">
<img src="docs/source/assets/pipeline.jpg" width="400" alt="Pipeline Overview">
</div>

### Key Features

- **NIRS-Specific Preprocessing** — SNV, MSC, Savitzky-Golay, Norris-Williams, wavelet denoise, OSC/EPO, and 30+ spectral transforms
- **Advanced PLS Models** — AOM-PLS, POP-PLS, OPLS, DiPLS, MBPLS, and 15+ PLS variants with automatic operator selection
- **Multi-Backend ML** — Seamless integration with scikit-learn, TensorFlow, PyTorch, and JAX
- **Declarative Pipelines** — Define complex workflows with simple, readable syntax
- **Parallel Execution** — Several cores for the scikit-learn models that accept `n_jobs`
- **Hyperparameter Tuning** — Built-in Optuna integration for automated optimization
- **Rich Visualizations** — Performance heatmaps, candlestick plots, SHAP explanations
- **Model Deployment** — Export trained pipelines as portable `.n4a` bundles
- **sklearn Compatible** — `NIRSPipeline` wrapper for SHAP, cross-validation, and more
- **Versioned contracts** — Check the changelog for Python API changes and the workspace guide for supported storage formats

<div align="center">
<img src="docs/source/assets/heatmap.png" width="400" alt="Performance Heatmap">
<img src="docs/source/assets/candlestick.png" width="400" alt="Performance Distribution">
<img src="docs/source/assets/stacking.png" width="400" alt="Regression Scatter Plot">
<br><em>Advanced visualization capabilities for model performance analysis</em>
</div>

---

## Installation

### Basic Installation

```bash
pip install nirs4all
```

This installs the Python library, scikit-learn, DAG-ML, Core and Methods runtimes.
The historical `[native]` extra remains accepted but is no longer required for
portable execution. Deep learning frameworks are optional.

For `nirs4all.run_multimodal`, set the Methods library path in the active
environment. The Core wheel runs this profile in process. To create a shared
Core project for a supported workflow, see the
[workspace guide](docs/source/reference/workspace.md#native-project-training).
Mixed Python/R training also needs two external executables.
See [native runtime setup](https://GBeurier.github.io/nirs4all/guide/interfaces.html#native-runtime-setup).

### With ML Backends

```bash
# TensorFlow
pip install nirs4all[tensorflow]

# PyTorch
pip install nirs4all[torch]

# JAX
pip install nirs4all[jax]

# All frameworks
pip install nirs4all[all]

# All frameworks with GPU support
pip install nirs4all[all-gpu]
```

### Docker

```bash
docker pull ghcr.io/gbeurier/nirs4all:latest
docker run --rm -v "$(pwd):/workspace" ghcr.io/gbeurier/nirs4all my_script.py
```

### Development Installation

```bash
git clone https://github.com/GBeurier/nirs4all.git
cd nirs4all
pip install -e ".[dev]"
```

### Verify Installation

```bash
nirs4all --test-install      # Check dependencies
nirs4all --test-integration  # Run integration tests
nirs4all --version           # Check version
```

---

## Quick Start

### Simple API (Recommended)

```python
import nirs4all
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import ShuffleSplit
from sklearn.cross_decomposition import PLSRegression

# Define your pipeline
pipeline = [
    MinMaxScaler(),
    {"y_processing": MinMaxScaler()},
    ShuffleSplit(n_splits=3, test_size=0.25),
    {"model": PLSRegression(n_components=10)}
]

# Train and evaluate
result = nirs4all.run(
    pipeline=pipeline,
    dataset="path/to/your/data",
    name="MyPipeline",
    verbose=1
)

# Access results
print(f"Validation RMSE: {result.cv_best_score:.4f}")
print(f"Test RMSE: {result.best_rmse:.4f}")
print(f"Test R²: {result.best_r2:.4f}")

# Export for deployment
result.export("exports/best_model.n4a")
```

`best_rmse` and `best_r2` are measured on the test rows of the dataset. Without test rows, they are `nan`: use
`cv_best_score`. Files are read with `;` between columns, a decimal point and a header line. For another format, see
[loading data](docs/source/user_guide/data/loading_data.md).

### Session for Multiple Runs

```python
import nirs4all
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import KFold
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor

with nirs4all.session(verbose=1, save_artifacts=True) as s:
    # Compare models with shared configuration
    pls_result = nirs4all.run(
        pipeline=[MinMaxScaler(), KFold(5), PLSRegression(n_components=10)],
        dataset="data/wheat",
        name="PLS",
        session=s
    )

    rf_result = nirs4all.run(
        pipeline=[MinMaxScaler(), KFold(5), RandomForestRegressor(n_estimators=100)],
        dataset="data/wheat",
        name="RandomForest",
        session=s
    )

    print(f"PLS: {pls_result.cv_best_score:.4f} | RF: {rf_result.cv_best_score:.4f}")
```

### sklearn Integration with SHAP

```python
import nirs4all
from nirs4all.sklearn import NIRSPipeline
import shap

# Train with nirs4all
result = nirs4all.run(pipeline, dataset)

# Wrap for sklearn compatibility
pipe = NIRSPipeline.from_result(result)

# Use with SHAP. X_background and X_test are arrays of spectra
explainer = shap.Explainer(pipe.predict, X_background)
shap_values = explainer(X_test, max_evals=2 * X_test.shape[1] + 1)
shap.summary_plot(shap_values)
```

---

## Public API

| Call | Purpose |
|------|---------|
| `nirs4all.run(pipeline, dataset, verbose=1)` | Train, cross-validate and select |
| `nirs4all.predict("model.n4a", X_new)` | Predict with an exported model |
| `nirs4all.explain("model.n4a", X_new)` | Compute SHAP values |
| `nirs4all.retrain("model.n4a", dataset, mode="transfer")` | Fit a saved pipeline on new samples and targets |
| `nirs4all.session(...)`, `nirs4all.load_session(path)` | Share options between runs, or reopen a saved session |
| `nirs4all.generate(n_samples=500, complexity="realistic")` | Create synthetic spectra |

**Result objects**: `RunResult`, `PredictResult`, `ExplainResult` — expose `best_score`, `best_rmse`, `best_r2`, `best_accuracy`, `top(n)`, `export()`, `filter(**kwargs)`, `get_datasets()`, `get_models()`.

---

## Pipeline Syntax

NIRS4ALL uses a declarative syntax for defining pipelines:

```python
from nirs4all.operators.models.pytorch.nicon import nicon  # needs torch
from n4m import roles

pipeline = [
    # Preprocessing
    roles.SNV(),
    roles.SavitzkyGolay(window_length=11, polyorder=2, mode="interp"),
    MinMaxScaler(),

    # Target scaling
    {"y_processing": MinMaxScaler()},

    # Cross-validation
    ShuffleSplit(n_splits=5, test_size=0.2),

    # Models to compare
    {"model": PLSRegression(n_components=10)},
    {"model": RandomForestRegressor(n_estimators=100)},

    # Neural network with training parameters
    {
        "model": nicon,
        "name": "NICON-CNN",
        "train_params": {"epochs": 100}
    }
]
```

### Advanced Features

Each block below is one step, or a few consecutive steps, of a pipeline.

```python
from n4m.roles import FirstDerivative, MSC
from n4m import roles
from sklearn.linear_model import Ridge

# Feature augmentation: try 3 random pairs of views
{
    "feature_augmentation": {
        "_or_": [roles.SNV, FirstDerivative, roles.SavitzkyGolay(window_length=11, polyorder=3, mode="interp"), MSC],
        "pick": 2,
        "count": 3
    }
}

# Hyperparameter optimization
{
    "model": PLSRegression(),
    "finetune_params": {
        "n_trials": 50,
        "model_params": {"n_components": ("int", 1, 30)}
    }
}

# Stacking: two branches, then a model fitted on their out-of-fold predictions
[
    {
        "branch": [
            [roles.SNV(), PLSRegression(n_components=10)],
            [MSC(), RandomForestRegressor()]
        ]
    },
    {"merge": "predictions"},
    {"model": Ridge()}
]
```

---

## Available Transforms

### NIRS-Specific Preprocessing

| Transform | Description |
|-----------|-------------|
| `roles.SNV` | Standard Normal Variate normalization |
| `roles.RNV` | Robust normal variate, less sensitive to outliers |
| `roles.MSC` | Multiplicative scatter correction |
| `roles.SavitzkyGolay` | Smoothing and derivatives |
| `roles.FirstDerivative` / `roles.SecondDerivative` | Spectral derivatives |
| `roles.NorrisWilliams` | Gap derivative with segment smoothing |
| `roles.WaveletDenoise` | Wavelet denoising |
| `roles.OSC` | Orthogonal signal correction |
| `roles.EPO` | External parameter orthogonalization |
| `roles.Detrend` | Remove a linear or polynomial trend |
| `roles.Gaussian` | Gaussian smoothing |
| `roles.Haar` | Haar approximation and detail coefficients |

Import the names that start with `roles.` with `from n4m import roles`.

### Signal Processing

| Transform | Description |
|-----------|-------------|
| `roles.BaselineCenter` | Subtract training column means |
| `roles.AsLS` / `roles.AirPLS` | Estimate and remove a spectral baseline |
| `roles.ToAbsorbance` / `roles.FromAbsorbance` | Convert reflectance to absorbance and back |
| `roles.KubelkaMunk` | Kubelka-Munk transform |
| `roles.Resampler` | Interpolate to other wavelengths |
| `roles.CARS` / `roles.UVE` | Wavelength selection |

### Built-in NIRS Models

| Model | Description |
|-------|-------------|
| `AOMPLSRegressor` | Adaptive Operator-Mixture PLS — auto-selects best preprocessing |
| `POPPLSRegressor` | Per-Operator-Per-component PLS |
| `FCKPLS` | Fractional Convolution Kernel PLS |
| `roles.PLSDA` / `roles.OPLSDA` | PLS and orthogonal PLS discriminant analysis |
| `roles.OPLS` | Orthogonal PLS |
| `roles.MBPLS` | Multi-block PLS |
| `roles.RobustPLS` | PLS that gives less weight to outliers |

`AOMPLSRegressor` and `POPPLSRegressor` come from `n4m.model_selection.aom_search`,
`FCKPLS` from `nirs4all.operators.models`.

### Splitting Methods

| Splitter | Description |
|----------|-------------|
| `roles.KennardStone` | Kennard-Stone algorithm |
| `roles.SPXY` | Kennard-Stone on X and y together |
| `roles.SPXYFold` / `roles.SPXYGroupFold` | SPXY-based K-fold cross-validation, without or with groups |
| `roles.KMeans` | K-means clustering based split |
| `roles.KBinsStratified` | Stratification by bins of a continuous target |

See [Preprocessing Guide](docs/source/user_guide/preprocessing/) for complete reference.

---

## Examples

The `examples/` directory is organized by topic:

### User Examples (`examples/user/`)

| Category | Examples |
|----------|----------|
| **Getting Started** | Hello world, basic regression, classification, visualization |
| **Data Handling** | Multi-source, data loading, metadata |
| **Preprocessing** | SNV, MSC, derivatives, custom transforms |
| **Models** | Multi-model, hyperparameter tuning, stacking, PLS variants |
| **Cross-Validation** | KFold, group splits, nested CV |
| **Deployment** | Export, prediction, workspace management |
| **Explainability** | SHAP basics, sklearn integration, feature selection |

### Reference Examples (`examples/reference/`)

Complete syntax reference and advanced pipeline patterns.

Run examples:

```bash
cd examples
./run.sh              # Run all
./run.sh -i 1         # Run by index
./run.sh -n "U01*"    # Run by pattern
```

---

## Documentation

| Section | Description |
|---------|-------------|
| [**User Guide**](docs/source/user_guide/) | Data, preprocessing, pipelines, models, deployment |
| [**API Reference**](docs/source/api/) | Module-level API, sklearn integration, data handling |
| [**Reference**](docs/source/reference/) | Pipeline syntax, operators, configuration, metrics |
| [**Concepts**](docs/source/concepts/) | How pipelines, folds and results work |

Common user and developer guide: [documentation](https://GBeurier.github.io/nirs4all/).
The previous Python guides and detailed references are under [Legacy — Python](https://GBeurier.github.io/nirs4all/legacy/index.html).

---

## Research Applications

NIRS4ALL has been used in published research:

> **Houngbo, M. E., et al. (2024).** *Convolutional neural network allows amylose content prediction in yam (Dioscorea alata L.) flour using near infrared spectroscopy.* **Journal of the Science of Food and Agriculture, 104(8), 4915-4921.** John Wiley & Sons, Ltd.

---

## Citation

If you use NIRS4ALL in your research, please cite:

```bibtex
@software{beurier2025nirs4all,
  author = {Gregory Beurier and Denis Cornet and Lauriane Rouan},
  title = {NIRS4ALL: Open spectroscopy for everyone},
  url = {https://github.com/GBeurier/nirs4all},
  version = {1.11.0},
  year = {2026},
}
```

---

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

- [Report bugs](https://github.com/GBeurier/nirs4all/issues)
- [Request features](https://github.com/GBeurier/nirs4all/issues)
- [Improve documentation](docs/)

---

## License

`nirs4all` is dual-licensed open-source — **`CeCILL-2.1 OR AGPL-3.0-or-later`** (your choice) —
with an optional **commercial license** for closed-source / SaaS use. For any commercial use,
contact <nirs4all-admin@cirad.fr>. See [`LICENSING.md`](LICENSING.md), the full texts bundled
under [`LICENSES/`](LICENSES/), and third-party attributions in
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

---

## Acknowledgments

- [CIRAD](https://www.cirad.fr/) for supporting this research
- The open-source scientific Python community

<div align="center">
<br>
<strong>Made for the spectroscopy community</strong>
</div>
