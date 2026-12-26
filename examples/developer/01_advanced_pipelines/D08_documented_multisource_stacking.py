"""
D08 - Feature Fusion, Stacking and Residual Learning
=====================================================

The three recipes of docs/source/guide/pipelines.md, on numbers made here:

* two preparations of the same spectra, joined for one model
* two models, whose predictions train a third one
* two sources, each with its own preparation, and a model that learns what the first one misses

The scores show how the recipes work, and not a scientific result.

Duration: ~1 minute
Difficulty: ★★★★☆
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models import ResidualModel

parser = argparse.ArgumentParser(description="D08 Fusion, Stacking and Residual Learning")
parser.add_argument("--plots", action="store_true", help="(unused)")
parser.add_argument("--show", action="store_true", help="(unused)")
args = parser.parse_args()

rng = np.random.default_rng(17)
spectra, markers = rng.normal(size=(48, 31)), rng.normal(size=(48, 3))
y = 2 * spectra[:, 10] - spectra[:, 20] + rng.normal(scale=0.1, size=48)
folds = KFold(n_splits=3, shuffle=True, random_state=17)

# The first 40 samples train the models, and the last 8 test them.
one_source = (spectra, y, {"train": 40})

print("1. Two preparations, one model")
fusion = [
    folds,
    {"branch": {
        "normalized": [roles.SNV()],
        "smoothed": [roles.SavitzkyGolay(window_length=7, polyorder=2, deriv=0, mode="interp")],
    }},
    {"merge": "features"},
    {"model": Ridge(alpha=1.0)},
]
result = nirs4all.run(fusion, one_source, name="fusion", verbose=0)
print(f"   test RMSE {result.best_rmse:.3f}")

print("2. Two models, and a third one that learns from their predictions")
stacking = [
    folds,
    {"branch": {
        "pls": [roles.SNV(), {"model": PLSRegression(n_components=3)}],
        "ridge": [roles.MSC(), {"model": Ridge(alpha=1.0)}],
    }},
    {"merge": "predictions"},
    {"model": Ridge(alpha=0.1)},
]
result = nirs4all.run(stacking, one_source, name="stacking", verbose=0)
with tempfile.TemporaryDirectory() as folder:
    prediction = nirs4all.predict(result.export(Path(folder) / "stacked.n4a"), spectra[40:])
print(f"   test RMSE {result.best_rmse:.3f}, {len(prediction.y_pred)} predictions from the file")

print("3. Two sources, and a model of the residuals")
two_sources = SpectroDataset("spectra_and_markers")
two_sources.add_samples([spectra[:40], markers[:40]], {"partition": "train"})
two_sources.add_samples([spectra[40:], markers[40:]], {"partition": "test"})
two_sources.add_targets((y + markers[:, 0]).reshape(-1, 1))
residual = [
    folds,
    {"branch": {"by_source": True, "steps": {"source_0": [roles.SNV()], "source_1": [StandardScaler()]}}},
    {"merge": {"sources": "concat"}},
    {"model": ResidualModel(base=PLSRegression(n_components=3), learner=Ridge(alpha=1.0), gate=False)},
]
# Core does not write the file of a model on several sources yet: predict while the result is open.
result = nirs4all.run(residual, two_sources, name="residual", save_artifacts=False, verbose=0)
new_samples = SpectroDataset("new_samples")
new_samples.add_samples([spectra[40:], markers[40:]], {"partition": "test"})
prediction = nirs4all.predict(result, new_samples)
print(f"   test RMSE {result.best_rmse:.3f}, {len(prediction.y_pred)} predictions")
