"""The name given to a meta model identifies its rows, whatever the shape of the stack."""

from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.operators.models import MetaModel

_LIST = [[PLSRegression(2)], [Ridge(alpha=10.0)]]
_NAMED = {"pls": [{"model": PLSRegression(2)}], "ridge": [{"model": Ridge(alpha=10.0)}]}
_BRANCH_FEATURES = {"merge": {"predictions": [{"branch": index, "select": "best", "metric": "rmse"} for index in range(2)], "output_as": "features"}}


def _run(tmp_path: Any, *steps: Any) -> tuple[set[str], np.ndarray]:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(48, 8))
    y = x[:, 0] - 2 * x[:, 3] + 0.1 * rng.normal(size=48)
    result = nirs4all.run([KFold(3), *steps], (x, y, {"train": 36}), engine="dag-ml", workspace_path=tmp_path,
                          save_artifacts=False, save_charts=False, verbose=0)
    try:
        rows = result.predictions.filter_predictions(load_arrays=True)
        names = {row["model_name"] for row in rows}
        assert set(result.get_models()) == names
        return names, np.sort(np.concatenate([np.ravel(row["y_pred"]) for row in rows if row["partition"] == "test"]))
    finally:
        result.close()


@pytest.mark.parametrize("branches", [_LIST, _NAMED], ids=["list", "named"])
@pytest.mark.parametrize(("step", "expected"), [
    ({"model": MetaModel(Ridge(alpha=1.0), name="Blend")}, "Blend"),
    ({"name": "FromStep", "model": Ridge(alpha=1.0)}, "FromStep"),
    ({"name": "FromStep", "model": MetaModel(Ridge(alpha=1.0), name="Blend")}, "FromStep"),
], ids=["operator", "step", "step-first"])
def test_the_given_name_is_reported_and_changes_no_prediction(tmp_path, branches, step, expected) -> None:
    names, predictions = _run(tmp_path / "given", {"branch": branches}, {"merge": "predictions"}, step)
    unnamed = MetaModel(Ridge(alpha=1.0)) if isinstance(step["model"], MetaModel) else Ridge(alpha=1.0)
    default_names, default_predictions = _run(tmp_path / "default", {"branch": branches}, {"merge": "predictions"}, {"model": unnamed})
    assert expected in names
    assert expected not in default_names
    assert names - {expected} <= default_names
    np.testing.assert_allclose(predictions, default_predictions, rtol=0, atol=1e-12)


def test_a_meta_model_inside_every_branch_and_the_final_model_keep_their_names(tmp_path) -> None:
    names, _ = _run(
        tmp_path, {"branch": _NAMED}, {"model": MetaModel(Ridge(alpha=1.0), name="BranchBlend")},
        _BRANCH_FEATURES, {"name": "Top", "model": Ridge(alpha=0.1)},
    )
    assert names == {"PLSRegression", "Ridge", "BranchBlend", "Top"}
