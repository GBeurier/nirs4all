"""Print the expected rows of native.workspace.rows from independent Ridge fits."""

from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import Ridge

path = Path(__file__).resolve().parents[1] / "scenarios/native.workspace.rows.yaml"
recipe = yaml.safe_load(path.read_text())["recipe"]
x, y = recipe["query"]["x"], np.asarray(recipe["query"]["y"])
for name, target in recipe["targets"].items():
    for model in recipe["pipeline"][-1]["model"]["_or_"]:
        alpha = model["params"]["alpha"]
        prediction = Ridge(alpha).fit(recipe["x"], target).predict(x)
        errors = prediction - y
        radius = sorted(abs(errors))[3]  # ceil((6 + 1) * 0.5)
        again = Ridge(alpha).fit(x, y).predict(x)
        values = [prediction[0]] * 3 + [radius, np.mean(errors**2)**0.5, again[0]]
        print(f"    {name}{alpha:g}: {list(map(float, values))}")
