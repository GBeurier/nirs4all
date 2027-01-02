<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/brand/horizontal-dark.svg">
  <img src="assets/brand/horizontal.svg" width="380" alt="nirs4all">
</picture>
<br><br>
<img src="docs/source/assets/logo-cirad-en.jpg" width="260" alt="CIRAD Logo">

# NIRS4ALL

**Near-infrared spectroscopy in Python, R, Rust, JavaScript and MATLAB/Octave**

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

## Packages in this repository

| Language | Install or start here | Source |
| --- | --- | --- |
| Python | `pip install nirs4all` | [SDK](nirs4all/) and [compiled dependency](core/bindings/python/) |
| R | [R-universe and native runtime](r/README.md) | [R package](r/) |
| JavaScript and WebAssembly | `npm install nirs4all` | [Browser and Node.js](core/bindings/wasm/) |
| Rust | `cargo add nirs4all` | [Crate and CLI](core/bindings/rust/nirs4all/) |
| MATLAB and Octave | [Installation](core/bindings/matlab/README.md) | [Package](core/bindings/matlab/) |

The [shared engine](core/README.md) runs recipes and manages files.
See [language coverage](core/docs/SDK_COMPARISON.md), [shared tests](core/conformance/)
and [independent releases](RELEASING.md). Each distribution retains its own license and version.

## Which nirs4all do you need?

nirs4all comes in two forms. Pick the one that fits your work:

| | **nirs4all Studio** (Desktop App) | **nirs4all** (Python Library) |
|---|---|---|
| **Best for** | Researchers, technicians, and anyone who prefers a visual interface | Developers, data scientists, and anyone who writes Python scripts |
| **What it is** | A desktop application with drag-and-drop pipelines and interactive charts | A `pip install` Python package with a declarative API for building NIRS pipelines in code |
| **Install** | [Download the installer](https://github.com/GBeurier/nirs4all-studio/releases/latest) | `pip install nirs4all` |
| **Repository** | [GBeurier/nirs4all-studio](https://github.com/GBeurier/nirs4all-studio) | **You are here** |

> **Not sure?** If you've never written Python code, start with **nirs4all Studio**.
> Studio does not have every function of the Python library.

---

## Overview

NIRS4ALL bridges the gap between spectroscopic data and machine learning by providing a unified framework for **data loading**, **preprocessing**, **model training**, and **evaluation**. Built for researchers and practitioners working with Near-Infrared Spectroscopy data.

<div align="center">
<img src="docs/source/assets/pipeline.jpg" width="400" alt="Pipeline Overview">
</div>

### Key Features

- **NIRS-Specific Preprocessing**: SNV, MSC, Savitzky-Golay, Norris-Williams, wavelet denoise, OSC/EPO, and 30+ spectral transforms
- **Advanced PLS Models**: AOM-PLS, POP-PLS, OPLS, DiPLS, MBPLS, and 15+ PLS variants with automatic operator selection
- **Multi-Backend ML**: Seamless integration with scikit-learn, TensorFlow, PyTorch, and JAX
- **Declarative Pipelines**: Define complex workflows with simple, readable syntax
- **Parallel Execution**: Several folds at the same time, with `n_jobs` in `nirs4all.run`
- **Hyperparameter Tuning**: A search inside each training fold, with the same trials in every language
- **Rich Visualizations**: Performance heatmaps, distributions, SHAP explanations
- **Model Deployment**: Export trained pipelines as portable `.n4a` bundles
- **sklearn Compatible**: `NIRSPipeline` gives a trained model to the tools that call `predict` and `score`
- **Several languages**: A model of the package `n4m` predicts in Python, R, JavaScript, Octave and Rust with the same file

<div align="center">
<img src="docs/source/assets/score_heatmap.png" width="400" alt="Performance Heatmap">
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
Deep learning frameworks are optional.

### With ML Backends

```bash
# TensorFlow
pip install nirs4all[tensorflow]

# PyTorch
pip install nirs4all[torch]

# JAX
pip install nirs4all[jax]

# TensorFlow, PyTorch, Keras, JAX, Optuna, ONNX, SHAP and LIME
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

### Train, read the errors, save

```python
import nirs4all
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

pipeline = [
    roles.SNV(),                                                  # Correct the scatter of each spectrum
    roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1),  # First derivative
    KFold(n_splits=5, shuffle=True, random_state=1),              # Five folds to measure the error
    PLSRegression(n_components=10),                               # The model
]

result = nirs4all.run(pipeline, "sample_data/regression.yaml", random_state=1)

best = result.best  # the model that the cross-validation chose
print(f"Cross-validation: RMSE {best.score('cv.rmse'):.2f}")
print(f"Test rows: RMSE {best.score('test.rmse'):.2f}, R2 {best.score('test.r2'):.2f}")

result.export("model.n4a")
```

`sample_data/` is in the folder [`examples/`](examples/): run the script there, or give the path of your data. `run`
takes a folder of files, a YAML file that describes them, or two arrays `(X, y)`. By default, a file has `;` between the
columns, a decimal point and a header line. For another format, see
[loading data](docs/source/user_guide/data/loading_data.md).

`cv.rmse` is measured on the rows that each fold left out, and it chooses the model. `test.rmse` is measured on the test
rows, which take no part in this choice. Without test rows it is `nan`, with a warning.

### Predict new spectra

```python
prediction = nirs4all.predict("model.n4a", X_new)  # one row for each sample, the raw spectra
prediction.predicted
```

### Compare several recipes

```python
pipeline = [
    {"_or_": [roles.SNV(), roles.MSC(), None]},                  # Three corrections. None means no correction
    roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1),
    KFold(n_splits=5, shuffle=True, random_state=1),
    {"_range_": [5, 15, 5], "param": "n_components", "model": PLSRegression},
]
result = nirs4all.run(pipeline, "sample_data/regression.yaml", random_state=1)
for model in result.models.top(3):
    print(model.params["n_components"], model.preprocessings, model.score("cv.rmse"))
```

### Explain the model with SHAP

```python
explanation = nirs4all.explain("model.n4a", X_new)
print(explanation.top_features[:5])
```

`nirs4all.sklearn.NIRSPipeline.from_result(result)` gives an estimator of scikit-learn, with `predict` and `score`, for
other tools.

---

## Public API

| Call | Purpose |
|------|---------|
| `nirs4all.run(pipeline, dataset, verbose=1)` | Train, cross-validate and select |
| `nirs4all.predict("model.n4a", X_new)` | Predict with an exported model |
| `nirs4all.explain("model.n4a", X_new)` | Compute SHAP values |
| `nirs4all.retrain("model.n4a", dataset, mode="transfer")` | Fit a saved pipeline on new samples and targets |
| `nirs4all.calibrate("model.n4a", labelled)`, `nirs4all.predict_calibrated(...)` | Give an interval around each prediction |
| `nirs4all.robustness("model.n4a", labelled)` | Measure the errors on changed spectra |
| `nirs4all.session(...)`, `nirs4all.load_session("model.n4a")` | Share options between runs, or open a model to predict and train again |

`run` gives a `Results`. `result.best` is the chosen model and `result.models` has them all, with `top`, `filter`, `table`,
`compare` and `chart`. A `Model` has `score`, `predictions`, `predict` and `export`, and `predict` gives a `Predictions` with
`predicted`, `sample_ids` and `probabilities`. See [the results of a run](docs/source/reference/predictions_api.md). An
`ExplainResult` has `values`, `top_features` and `to_dataframe()`.

---

## Pipeline Syntax

NIRS4ALL uses a declarative syntax for defining pipelines:

```python
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import StandardScaler

from nirs4all.operators.models.pytorch.nicon import nicon  # needs torch

pipeline = [
    # Steps on the spectra: first those that correct each spectrum, then those that scale the columns
    roles.SNV(),
    roles.SavitzkyGolay(window_length=11, polyorder=2),
    StandardScaler(),

    # Scale the target. The predictions are in its own unit
    {"y_processing": StandardScaler()},

    # Folds
    ShuffleSplit(n_splits=5, test_size=0.2, random_state=1),

    # Three models to compare
    PLSRegression(n_components=10),
    RandomForestRegressor(n_estimators=100),
    {"model": nicon, "name": "NICON-CNN", "train_params": {"epochs": 100}},
]
```

### Advanced Features

Each block below is one step, or a few consecutive steps, of a pipeline.

```python
from sklearn.linear_model import Ridge

# Feature augmentation: try 3 random pairs of views
{
    "feature_augmentation": {
        "_or_": [roles.SNV(), roles.MSC(), roles.FirstDerivative(), roles.SavitzkyGolay(window_length=11, polyorder=3)],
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
            [roles.MSC(), RandomForestRegressor()]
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
| `roles.AOMPLS` | PLS that chooses its preprocessing |
| `roles.POPPLS` | PLS that chooses a preprocessing for each component |
| `roles.PLSDA` / `roles.OPLSDA` | PLS and orthogonal PLS discriminant analysis |
| `roles.OPLS` | Orthogonal PLS |
| `roles.MBPLS` | Multi-block PLS |
| `roles.RobustPLS` | PLS that gives less weight to outliers |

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
The previous Python guides and detailed references are under [Legacy: Python](https://GBeurier.github.io/nirs4all/legacy/index.html).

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
  version = {1.11.1},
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

`nirs4all` is dual-licensed open source, **`CeCILL-2.1 OR AGPL-3.0-or-later`** (your choice),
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
