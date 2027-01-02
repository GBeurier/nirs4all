"""
U05 - Sources of Several Kinds: spectra, photos and soil values
================================================================

Train one model on the spectrum, the photo and the soil values of each leaf.

This tutorial covers:

* Joining sources by the name of the sample, in any order
* Turning a photo into columns with ``TensorPCA``
* One model on all the columns, or one model for each source
* Samples without a photo

Prerequisites
-------------
Complete :ref:`U03_multi_source` first.

Next Steps
----------
See the guide :doc:`/user_guide/data/multimodal`.

Duration: ~1 minute
Difficulty: ★★★☆☆
"""

import warnings

import numpy as np
from n4m import roles
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.models import MultimodalRegressor, TensorPCA

# =============================================================================
# Section 1: The measurements
# =============================================================================
# The value to predict has two parts: the spectrum and the soil show the first one, the photo shows the second one.
rng = np.random.default_rng(0)
leaves = [f"leaf-{number:02d}" for number in range(90)]
water, sugar = rng.normal(size=90), rng.normal(size=90)

bands = np.linspace(0, 1, 100)
spectra = 1 + 0.1 * water[:, None] * np.exp(-(((bands - 0.3) / 0.08) ** 2)) + rng.normal(0, 0.01, (90, 100))
row, column = np.mgrid[0:16, 0:16] / 15
spot = np.exp(-((row - 0.5) ** 2 + (column - 0.5) ** 2) / 0.05)
photos = 0.5 + 0.1 * sugar[:, None, None, None] * spot[..., None] + rng.normal(0, 0.05, (90, 16, 16, 3))
soil = np.column_stack([0.3 * water + 0.1 * rng.normal(size=90), rng.normal(size=90)])
y = water + sugar + 0.1 * rng.normal(size=90)


def dataset(photographed: list[int], alignment: str = "strict") -> MultimodalDataset:
    """The leaves with their sources. The soil values come in another order: the names join them."""
    return MultimodalDataset(
        {
            "nir": TensorSource(spectra, leaves, representation_id="tabular_numeric"),
            "photo": TensorSource(photos[photographed], [leaves[at] for at in photographed], representation_id="rgb_image"),
            "soil": TensorSource(soil[::-1], leaves[::-1], representation_id="tabular_numeric"),
        },
        sample_ids=leaves,
        y=y,
        target_names=["quality"],
        task_type="regression",
        partitions=["train"] * 70 + ["test"] * 20,
        source_alignment=alignment,
    )


everything = dataset(list(range(90)))
folds = KFold(n_splits=5, shuffle=True, random_state=1)


def show(name: str, result: nirs4all.Results) -> None:
    """Print the two errors of a result."""
    print(f"  {name:<36} cross-validation RMSE {result.best.score('cv.rmse'):.2f}   test RMSE {result.best.score('test.rmse'):.2f}")


# =============================================================================
# Section 2: One source, then all of them
# =============================================================================
print("One source, then all of them:")
alone = nirs4all.run([roles.SNV(), folds, PLSRegression(3)], {"X": spectra[:70], "y": y[:70], "X_test": spectra[70:], "y_test": y[70:]}, random_state=1, verbose=0)
show("spectra alone", alone)

# The steps of each source, then one model on their columns side by side.
together = nirs4all.run(
    [
        folds,
        {"branch": {"by_source": True, "steps": {
            "nir": [roles.SNV(), StandardScaler()],
            "photo": [TensorPCA(4)],
            "soil": [StandardScaler()],
        }}},
        {"merge": {"sources": "concat"}},
        Ridge(),
    ],
    everything,
    random_state=1,
    verbose=0,
)
show("one model on all the columns", together)

# The same idea in one object, here without SNV.
model = MultimodalRegressor({"nir": StandardScaler(), "photo": TensorPCA(4), "soil": StandardScaler()}, Ridge())
show("MultimodalRegressor", nirs4all.run([folds, model], everything, random_state=1, verbose=0))

# One model for each source, then a last one on their predictions.
stack = nirs4all.run(
    [
        folds,
        {"branch": {"by_source": True, "steps": {
            "nir": [roles.SNV(), PLSRegression(3)],
            "photo": [TensorPCA(4), Ridge()],
            "soil": [Ridge()],
        }}},
        {"merge": "predictions"},
        {"model": Ridge()},
    ],
    everything,
    random_state=1,
    verbose=0,
)
show("one model per source, then a stack", stack)

# =============================================================================
# Section 3: Some leaves have no photo
# =============================================================================
print("\nOne leaf in six has no photo:")
incomplete = dataset([at for at in range(90) if at % 6], alignment="left")
recipe = [
    folds,
    {"branch": {"by_source": True, "steps": {"nir": [roles.SNV(), StandardScaler()], "photo": [TensorPCA(4)], "soil": [StandardScaler()]}}},
    {"merge": {"sources": {"strategy": "concat", "missing_source_policy": "zero_with_indicator"}}},
    Ridge(),
]
with warnings.catch_warnings():
    warnings.simplefilter("ignore")  # the warning is printed below
    result = nirs4all.run(recipe, incomplete, random_state=1, verbose=0)
show("zeros and a column of presence", result)
print(f"  {result.warnings[0]}")

print("\nThe error grows, because the photo is the only source that shows the second part.")
