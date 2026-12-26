"""Independent residual checkpoints and unsupported downstream dependency."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all
from nirs4all.operators.models import MetaModel
from nirs4all.operators.models.residual import ResidualModel


@pytest.mark.parity
def test_native_residual_checkpoint_is_independent_of_preceding_meta(tmp_path) -> None:
    rng = np.random.default_rng(44)
    features = rng.normal(size=(24, 5))
    targets = features[:, 0] * 2 + features[:, 1] + rng.normal(scale=0.1, size=24)
    snapshots = []
    for alpha in (0.1, 100.0):
        pipeline = [
            KFold(2, shuffle=True, random_state=1),
            Ridge(),
            {"model": MetaModel(model=Ridge(alpha=alpha))},
            {"model": ResidualModel(base=Ridge(), learner=Ridge(), gate=False)},
        ]
        with nirs4all.run(
            pipeline, (features, targets), refit=False,
            workspace_path=tmp_path / f"native_{alpha}", save_artifacts=False,
            save_charts=False, verbose=0,
        ) as result:
            rows = result.predictions.filter_predictions(partition="val", fold_id="avg")
            (meta_row,) = [row for row in rows if row["model_name"] == "MetaModel_Ridge"]
            (residual_row,) = [row for row in rows if row["model_name"].endswith("residual_fusion")]
            ids = residual_row["sample_indices"]
            assert len(ids) == len(features) and set(ids) == set(range(len(features)))
            meta_ids = meta_row["sample_indices"]
            assert len(meta_ids) == len(ids) and set(meta_ids) == set(ids)
            residual_points = np.asarray(residual_row["y_pred"])
            meta_points = np.asarray(meta_row["y_pred"])
            assert residual_points.shape == meta_points.shape == targets.shape
            assert np.isfinite(residual_points).all() and np.isfinite(meta_points).all()
            assert np.isfinite(residual_row["val_score"])
            snapshots.append((ids, residual_row["val_score"], residual_points.copy(), meta_points.copy(), meta_ids))

    left, right = snapshots
    assert list(left[0]) == list(right[0])
    assert left[1] == pytest.approx(right[1], abs=1e-12)
    np.testing.assert_allclose(left[2], right[2], atol=1e-12, rtol=0)
    assert list(left[4]) == list(right[4])
    assert not np.allclose(left[3], right[3])


@pytest.mark.parity
@pytest.mark.parametrize("residual_keyword", [False, True])
def test_sequential_meta_then_residual_runs_with_native_nested_oof(tmp_path, residual_keyword: bool) -> None:

    rng = np.random.default_rng(44)
    features = rng.normal(size=(24, 5))
    targets = features[:, 0] * 2 + features[:, 1] + rng.normal(scale=0.1, size=24)
    pipeline = [
        KFold(2, shuffle=True, random_state=1),
        Ridge(),
        {"model": MetaModel(model=Ridge())},
        {"residual" if residual_keyword else "model": ResidualModel(base=Ridge(), learner=Ridge(), gate=False)},
    ]
    native = nirs4all.run(
        pipeline, (features, targets), refit=True,
        workspace_path=tmp_path / "native", save_artifacts=False, save_charts=False, verbose=0,
    )
    rows = native.predictions.filter_predictions(partition="val", fold_id="avg")
    assert {"Ridge", "MetaModel_Ridge"} < {row["model_name"] for row in rows}
    assert np.isfinite([row["val_score"] for row in rows]).all()
    assert np.isfinite(native.cv_best_score)
    assert np.all(np.isfinite(nirs4all.predict(native.export(tmp_path / "meta_residual.n4a"), features).y_pred))
    native.close()
