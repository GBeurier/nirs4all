"""Run a declared validation split through the public host and the owner FoldSet."""

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.models.meta import MetaModel
from nirs4all.operators.models.residual import ResidualModel
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.workspace.store import WorkspaceStore


def _measurements():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(36, 5)).astype(np.float32)
    y = x @ np.arange(1., 6.) + rng.normal(0, .1, 36)
    return x, y


def _fit(x, y, alpha, stop=24):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x[:stop], y[:stop])


@pytest.mark.parametrize("test_favors", [1., 100.])
def test_declared_validation_selects_once_and_never_uses_retained_test(tmp_path: Path, test_favors: float):
    x, y = _measurements()
    predictions = {alpha: _fit(x, y, alpha).predict(x) for alpha in (1., 100.)}
    # A test-based selector would change winners. A train + validation refit
    # would produce different test points even when it picked the same alpha.
    y[30:] = predictions[test_favors][30:]
    scores = {alpha: np.sqrt(np.mean((points[24:30] - y[24:30]) ** 2)) for alpha, points in predictions.items()}
    assert scores[1.] < scores[100.]
    assert np.max(np.abs(_fit(x, y, 1., 30).predict(x[30:]) - predictions[1.][30:])) > .01
    data = {"train_x": x[:24], "train_y": y[:24], "val_x": x[24:30], "val_y": y[24:30], "test_x": x[30:], "test_y": y[30:]}
    pipeline = [StandardScaler(), {"model": Ridge, "_grid_": {"alpha": [1., 100.]}}]
    with nirs4all.run(pipeline, data, workspace_path=tmp_path, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(scores[1.], abs=2e-6)
        assert [meta["refit_scope"] for meta in result.per_dataset.values()] == ["holdout_train"]
        live = result.predictions.to_dicts()
    with WorkspaceStore.open_readonly(tmp_path) as store:
        saved = list(store.iter_prediction_records())
    for rows in (live, saved):
        folds = [row for row in rows if row["partition"] == "val" and str(row["fold_id"]) == "0"]
        assert len(folds) == 2
        for alpha, row in zip((1., 100.), sorted(folds, key=lambda row: row["val_score"]), strict=True):
            ids = np.asarray(row["sample_indices"])
            assert sorted(ids) == list(range(24, 30))
            np.testing.assert_array_equal(np.ravel(row["y_true"]), y[ids])
            np.testing.assert_allclose(np.ravel(row["y_pred"]), predictions[alpha][ids], atol=2e-6, rtol=0)
            assert row["val_score"] == pytest.approx(scores[alpha], abs=2e-6)
        finals = [row for row in rows if row["fold_id"] == "final"]
        assert sorted(row["partition"] for row in finals) == ["test", "train"]
        for row in finals:
            assert row["best_params"] == {"alpha": 1.}
            ids = np.asarray(row["sample_indices"])
            assert sorted(ids) == list(range(24) if row["partition"] == "train" else range(30, 36))
            np.testing.assert_array_equal(np.ravel(row["y_true"]), y[ids])
            np.testing.assert_allclose(np.ravel(row["y_pred"]), predictions[1.][ids], atol=2e-6, rtol=0)


def test_tuple_with_validation_alone_does_not_infer_test_or_force_refit(tmp_path: Path):
    x, y = _measurements()
    validation = [27, 24, 25]
    data = (x, y, {"train": 24, "val": validation})
    with nirs4all.run([Ridge()], data, refit=False, workspace_path=tmp_path, verbose=0) as result:
        rows = result.predictions.to_dicts()
    assert {row["partition"] for row in rows} == {"train", "val"}
    assert all(row["fold_id"] != "final" for row in rows)
    row, = [row for row in rows if row["partition"] == "val" and str(row["fold_id"]) == "0"]
    original = np.asarray(validation)[np.asarray(row["sample_indices"]) - 24]
    assert sorted(original) == sorted(validation)
    np.testing.assert_array_equal(np.ravel(row["y_true"]), y[original])
    np.testing.assert_allclose(np.ravel(row["y_pred"]), Ridge().fit(x[:24], y[:24]).predict(x[original]), atol=2e-6, rtol=0)


@pytest.mark.parametrize("model", [Ridge(), {"model": Ridge, "alpha": {"_or_": [1., 100.]}}], ids=["concrete", "deferred"])
def test_refit_envelope_excludes_validation_even_when_selected_in_a_separate_phase(tmp_path: Path, model):
    x, y = _measurements()
    data = x, y, {"train": 24, "val": [*range(24, 30)], "test": [*range(30, 36)]}
    expected = _fit(x, y, 1.).predict(x)
    with nirs4all.run([StandardScaler(), model], data, workspace_path=tmp_path, verbose=0) as result:
        rows = result.predictions.to_dicts()
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((expected[24:30] - y[24:30]) ** 2)), abs=2e-6)
        assert len([row for row in rows if row["partition"] == "val" and str(row["fold_id"]) == "0"]) == (2 if isinstance(model, dict) else 1)
    with WorkspaceStore.open_readonly(tmp_path) as store:
        final = [row for row in store.iter_prediction_records() if row["fold_id"] == "final"]
    assert sorted(row["partition"] for row in final) == ["test", "train"]
    for row in final:
        ids = np.asarray(row["sample_indices"])
        assert sorted(ids) == list(range(24) if row["partition"] == "train" else range(30, 36))
        np.testing.assert_allclose(np.ravel(row["y_pred"]), expected[ids], atol=2e-6, rtol=0)


@pytest.mark.parametrize("model", [MetaModel(Ridge()), ResidualModel(base=Ridge(), learner=Ridge())])
def test_declared_validation_cannot_be_consumed_as_stacking_input(tmp_path, model):
    x, y = _measurements()
    with pytest.raises(RtError, match=r"run/unsupported_shape.*inner folds independent"):
        nirs4all.run([{"model": model}], (x, y, {"train": 24, "val": [24, 25]}), workspace_path=tmp_path, verbose=0)


@pytest.mark.parametrize(("split", "steps", "reason"), [
    ({"train": 24, "val": [23, 24]}, [Ridge()], "disjoint"),
    ({"train": 24, "val": []}, [Ridge()], "nonempty"),
    ({"train": 24, "val": [27, 28]}, [KFold(2), Ridge()], "second outer splitter"),
])
def test_declared_holdout_conflicts_fail_before_fit(monkeypatch, tmp_path, split, steps, reason):
    x, y = _measurements()
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("fitted a conflicting holdout"))
    with pytest.raises(ValueError, match=reason):
        nirs4all.run(steps, (x, y, split), workspace_path=tmp_path, verbose=0)
