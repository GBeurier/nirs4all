"""
U09 - Models of R: two languages in one recipe
===============================================

Compare models of R packages with a model of scikit-learn, on the same folds.

This tutorial covers:

* Naming a model of R in a recipe of Python
* Comparing it with a model of Python
* Seeing which operator ran each step
* Saving the R model and predicting with it

Prerequisites
-------------
Complete :ref:`U01_multi_model` first. An R with the packages ``nirs4all``, ``pls`` and ``ranger``, and the path of its
``Rscript`` in the variable ``NIRS4ALL_HOST_R``::

    NIRS4ALL_HOST_R=/usr/bin/Rscript python user/04_models/U09_models_of_r.py

Next Steps
----------
See the guide :doc:`/user_guide/pipelines/other_languages`.

Duration: ~1 minute
Difficulty: ★★☆☆☆
"""

import os
import sys
import tempfile
from pathlib import Path

from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all

if not os.environ.get("NIRS4ALL_HOST_R"):
    print("This example needs R. Give the path of its Rscript: NIRS4ALL_HOST_R=/usr/bin/Rscript")
    sys.exit()

data = "sample_data/regression.yaml"

# =============================================================================
# Section 1: Three models, two languages
# =============================================================================
# The parameters of a model of R have the names of R.
models = [
    {"name": "PLS of scikit-learn", "model": PLSRegression(n_components=10, scale=False)},
    {"name": "PLS of R", "model": {"class": "r:pls::plsr", "params": {"ncomp": 10}}},
    {"name": "Forest of R", "model": {"class": "r:ranger::ranger", "params": {"num.trees": 200}}},
]
pipeline = [
    roles.SNV(),
    roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1),
    KFold(n_splits=5, shuffle=True, random_state=1),
    {"_or_": models},
]
result = nirs4all.run(pipeline, data, random_state=1, verbose=0)

print("The errors in cross-validation, on the same folds:")
for model in result.models.sort():
    print(f"  {model.name:<20} RMSE {model.score('cv.rmse'):.3f}")
print("The two PLS give the same numbers: it is the same method in two languages.")

# =============================================================================
# Section 2: Keep the model of R
# =============================================================================
forest = nirs4all.run([*pipeline[:3], models[2]], data, random_state=1, verbose=0)

print("\nWhat ran the steps:")
for step in forest.best.steps:
    print(f"  {step['name']}: {step['operator']}")

with tempfile.TemporaryDirectory() as folder:
    file = forest.export(Path(folder) / "forest.n4a")
    # The file holds the fitted R model. Predicting with it starts the same R.
    prediction = nirs4all.predict(file, data)
    print(f"\n{len(prediction)} predictions from the saved forest, the first one: {prediction.predicted[0]:.2f}")
