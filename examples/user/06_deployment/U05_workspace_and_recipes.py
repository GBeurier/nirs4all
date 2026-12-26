"""
U05 - Workspace and Named Recipes
==================================

Keep the runs and the recipes of a project in one folder, and find them again later.

This tutorial covers:

* Writing runs into a workspace of your choice
* Finding the best run, its scores and its model
* Giving a name to a recipe, and running it on other data
* Making one file of the workspace for a colleague

Prerequisites
-------------
Complete :ref:`U03_workspace_management` first.

Next Steps
----------
See the reference page :doc:`/reference/storage`.

Duration: ~1 minute
Difficulty: ★★☆☆☆
"""

import tempfile
from pathlib import Path

from n4m import roles
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.workspace import import_workspace, open_workspace

project = Path(tempfile.mkdtemp(prefix="wheat_"))  # take a folder of your project here
folder = project / "workspace"

# =============================================================================
# Section 1: Three runs in one workspace
# =============================================================================
folds = KFold(n_splits=5, shuffle=True, random_state=1)
for name, steps in {
    "raw": [],
    "snv": [roles.SNV()],
    "derivative": [roles.SNV(), roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=1)],
}.items():
    nirs4all.run([*steps, folds, roles.PLSRegression(n_components=10)], "sample_data/regression.yaml", name=name, workspace_path=folder, random_state=1, verbose=0)

# =============================================================================
# Section 2: Find the best one
# =============================================================================
with open_workspace(folder) as workspace:
    print("The runs:")
    for run in workspace.find_runs():
        print(f"  {run['name']:<12} {run['status']:<10} {run['datasets']}")

    best = workspace.predictions().top(1)[0]
    print(f"\nThe best one: {best['preprocessings']}, cross-validation RMSE {best['val_score']:.2f}")
    model = workspace.export_model(best["run_id"], project / "best.n4a")

    # Give a name to its recipe.
    workspace.save_recipe("wheat", from_run=best["run_id"], category="regression", tags=["nir"], description="SNV, first derivative and PLS")
    print("The named recipes:", [recipe["recipe_id"] for recipe in workspace.find_recipes(tags=["nir"])])

print(f"The first prediction of the saved model: {nirs4all.predict(project / 'best.n4a', 'sample_data/regression.yaml').y_pred[0]:.2f}")

# =============================================================================
# Section 3: Run a named recipe on other data
# =============================================================================
with open_workspace(folder) as workspace:
    recipe = workspace.recipe("wheat")["pipeline"]["dsl"]
again = nirs4all.run(recipe, "sample_data/regression_2", name="other data", workspace_path=folder, random_state=1, verbose=0)
print(f"\nThe same recipe on other data: cross-validation RMSE {again.cv_best_score:.2f}")

# =============================================================================
# Section 4: One file for a colleague
# =============================================================================
with open_workspace(folder) as workspace:
    workspace.export(project / "wheat.n4w")
with import_workspace(project / "wheat.n4w", project / "copy") as copy:
    print(f"\nThe copy has {len(copy.find_runs())} runs and {len(copy.find_recipes())} recipe")
