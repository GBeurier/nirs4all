"""DAG consumes actual explicitly declared regression measurements, not label codes."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

from tests._core_reads import lines


@pytest.mark.parametrize("with_cv", [False, True])
def test_integer_regression_keeps_measurements_metrics_and_replay(tmp_path, monkeypatch, with_cv):
    import nirs4all
    from nirs4all.data import DatasetConfigs

    rng = np.random.default_rng(631)
    X = rng.normal(size=(24, 4))
    y = np.arange(101., 125.)
    configs = DatasetConfigs({"train_x": X, "train_y": y}, task_type="regression")
    dataset = configs.get_dataset_at(0)
    np.testing.assert_array_equal(dataset.y({}).ravel(), y)
    pipeline = [KFold(3), Ridge()] if with_cv else [Ridge()]
    result = nirs4all.run(pipeline, dataset, save_artifacts=False)
    assert all(row["model"].task == "regression" for row in lines(result))
    assert all(row["score"] == pytest.approx(np.sqrt(np.mean((row["measured"] - row["predicted"]) ** 2)), abs=1e-10) for row in lines(result))
    final = lines(result, fold="refit", partition="train")[0]
    np.testing.assert_array_equal(np.sort(final["measured"].ravel()), y)
    expected = Ridge().fit(X, y).predict(X)
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("export/replay fitted"))
    archive = result.export(tmp_path / "regression.n4a")
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, X).predicted), expected, atol=1e-10)
    result.close()
