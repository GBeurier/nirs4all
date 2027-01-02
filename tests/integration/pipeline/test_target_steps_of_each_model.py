"""Each model of a recipe learns and predicts through the target steps before it, fitted on the training rows of the fold."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PowerTransformer, StandardScaler

import nirs4all
from tests._core_reads import lines

pytestmark = pytest.mark.sklearn


def test_target_paths_follow_each_model_and_training_scope(tmp_path: Path) -> None:
    rng = np.random.default_rng(744)
    x = rng.normal(size=(36, 5))
    y = np.exp(0.65 * x[:, 0].astype(float)) + 0.1 * rng.normal(size=36)
    splitter = KFold(3, shuffle=True, random_state=5)
    recipe = [
        splitter,
        {"y_processing": StandardScaler()},
        {"model": Ridge(), "name": "linear"},
        {"y_processing": PowerTransformer(standardize=False)},
        {"model": Ridge(), "name": "nonlinear"},
    ]
    with nirs4all.run(
        recipe, (x, y), workspace_path=tmp_path / "workspace", save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        rows = lines(result)
    for fold, (train, validation) in enumerate(splitter.split(x)):
        observed = [row for row in rows if row["partition"] == "cv" and row["fold"] == f"fold{fold}"]
        assert sorted(row["name"] for row in observed) == ["linear", "nonlinear"]
        outputs = {}
        for row in observed:
            ids = np.asarray(row["positions"])
            np.testing.assert_array_equal(np.sort(ids), validation)
            path = [StandardScaler()]
            if row["name"] == "nonlinear":
                path.append(PowerTransformer(standardize=False))
            oracle = TransformedTargetRegressor(regressor=Ridge(), transformer=make_pipeline(*path)).fit(x[train], y[train])
            raw = oracle.regressor_.predict(x[ids]).astype(np.float64).reshape(-1, 1)
            expected = oracle.transformer_.inverse_transform(raw).ravel()
            np.testing.assert_allclose(np.ravel(row["predicted"]), expected, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(np.ravel(row["measured"]), y[ids])
            assert row["score"] == pytest.approx(np.sqrt(np.mean((y[ids] - expected) ** 2)), abs=1e-12)
            outputs[row["name"]] = expected[np.argsort(ids)]
        assert np.max(np.abs(outputs["linear"] - outputs["nonlinear"])) > 1e-2
