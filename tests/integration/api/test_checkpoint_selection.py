"""A held-out measurement cannot choose a sequential checkpoint for export."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from n4m import roles
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

import nirs4all
from nirs4all.pipeline.dagml.full_train import NoSplitEvaluationWarning


@pytest.mark.parametrize("with_holdout", [True, False])
def test_augmentation_checkpoint_keeps_the_declared_terminal(tmp_path: Path, with_holdout: bool) -> None:
    train = np.linspace(-2, 2, 12, dtype=np.float32).reshape(-1, 1)
    heldout = np.array([[3.0], [4.0], [5.0]], dtype=np.float32)
    data: dict[str, Any] = {"x_train": train, "y_train": 2 * train[:, 0]}
    targets = [2 * heldout[:, 0], np.zeros(3, dtype=np.float32)] if with_holdout else [None]
    exports, checkpoints, measured = [], [], []
    for index, values in enumerate(targets):
        if values is not None:
            data.update(x_test=heldout, y_test=values)
        pipeline = [
            {"model": LinearRegression()},
            {"sample_augmentation": {"transformers": [roles.GaussianNoise(sigma=0.01)],
                                     "count": 1, "selection": "all", "random_state": 42}},
            {"model": DummyRegressor()},
        ]
        with pytest.warns(NoSplitEvaluationWarning, match="last declared checkpoint"), nirs4all.run(
            pipeline, data, engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            assert np.isnan(result.cv_best_score)
            partition = "test" if with_holdout else "train"
            rows = {r["model_name"]: r for r in result.predictions.to_dicts() if r["partition"] == partition}
            assert rows.keys() == {"LinearRegression", "DummyRegressor"}
            checkpoints.append({name: row["y_pred"] for name, row in rows.items()})
            selected = result.best_final
            assert result.best["model_name"] == selected["model_name"] == "DummyRegressor"
            assert selected["partition"] == partition
            scope = selected["result_metadata"]["evaluation"]
            assert scope["selection"] == "declared_terminal"
            assert scope["terminal_producer_node"] == selected["result_metadata"]["dagml_projection"]["producer_node"]
            assert scope["ranked"] is scope["test_used_for_selection"] is False
            if with_holdout:
                measured.append({name: row["test_score"] for name, row in rows.items()})
                assert result.best_score == measured[-1]["DummyRegressor"]
            else:
                assert np.isnan(result.best_score)
            archive = result.export(tmp_path / f"checkpoint-{index}.n4a")
            exports.append(np.ravel(nirs4all.predict(archive, heldout).y_pred))
            np.testing.assert_allclose(exports[-1], 0, atol=1e-6)
    if with_holdout:
        assert measured[0]["LinearRegression"] < measured[0]["DummyRegressor"]
        assert measured[1]["DummyRegressor"] < measured[1]["LinearRegression"]
        for model in checkpoints[0]:
            np.testing.assert_array_equal(checkpoints[0][model], checkpoints[1][model])
        np.testing.assert_array_equal(exports[0], exports[1])
