"""Public mixed stacking must fit each outer fold without its validation targets."""

from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all


def test_mixed_merge_predictions_do_not_depend_on_outer_validation_targets(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(48, 4)).astype(np.float32)
    y = (2 * x[:, 0] - x[:, 2] + rng.normal(scale=0.1, size=len(x))).astype(np.float32)
    splitter = KFold(3, shuffle=True, random_state=17)
    _, validation = list(splitter.split(x))[2]
    changed = y.copy()
    changed[validation] += np.linspace(20, 50, len(validation), dtype=np.float32)

    pipeline = [
        splitter,
        {"branch": [[{"model": Ridge(alpha=0.1)}, {"model": Ridge(alpha=100)}], [PCA(n_components=2)]]},
        {"merge": {"predictions": [{"branch": 0, "select": "best", "metric": "rmse"}], "features": [1]}},
        {"model": Ridge(alpha=1.0)},
    ]

    def fold_predictions(targets: np.ndarray, workspace: Path) -> np.ndarray:
        result = nirs4all.run(
            pipeline, (x, targets), engine="dag-ml", refit=False, save_artifacts=False, save_charts=False,
            workspace_path=workspace, verbose=0,
        )
        try:
            row, = result.predictions.filter_predictions(partition="val", fold_id="2", load_arrays=True)
            assert row["result_metadata"]["dagml_projection"]["producer_node"] == "model:mixed"
            assert row["n_features"] == 3  # One selected prediction and two fitted PCA features.
            np.testing.assert_array_equal(row["sample_indices"], validation)
            np.testing.assert_array_equal(row["y_true"], targets[validation])
            assert np.all(np.isfinite(row["y_pred"]))
            return np.asarray(row["y_pred"])
        finally:
            result.close()

    baseline = fold_predictions(y, tmp_path / "baseline")
    perturbed = fold_predictions(changed, tmp_path / "changed")
    np.testing.assert_allclose(perturbed, baseline, atol=1e-10, rtol=1e-10)
