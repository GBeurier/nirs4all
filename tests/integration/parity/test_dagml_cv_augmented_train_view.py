"""Public oracle for synthetic observations in CV in-sample predictions."""

from __future__ import annotations

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold

import nirs4all

from ._dagml_cli import dagml_cli_path
from ._datasets import dataset_path
from ._float32_targets import assert_float64_targets, float32_target_copy


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["pyo3", "cli"])
def test_cv_train_predictions_include_only_fitted_augmentation_children(mechanism, monkeypatch, cv_training_reference, tmp_path):
    """Train is the fitted augmented cohort; validation and train_pool remain base-grain."""
    if mechanism == "cli":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "pyo3" else "0")

    pipeline = [
        {"sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1, "selection": "all", "random_state": 42,
        }},
        {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]},
        KFold(n_splits=3, shuffle=True, random_state=42),
        {"model": PLSRegression(n_components=3)},
    ]
    # SDK 1.10.0 measured float32-rounded targets; the source run keeps float64.
    source = dataset_path("regression")
    path = float32_target_copy(source, tmp_path)
    reference = cv_training_reference["augmentation"]
    native = nirs4all.run(pipeline, path, engine="dag-ml", save_artifacts=False, verbose=0)
    assert native.execution_engine == "dag-ml"
    assert native.cv_best_score == pytest.approx(reference["cv_best_score"], abs=1e-8)
    assert native.best_rmse == pytest.approx(reference["best_rmse"], abs=1e-8)

    native_rows = native.predictions.filter_predictions()
    base_pool_count = sum(len(next(row for row in native_rows if row["partition"] == "val"
                                   and str(row["fold_id"]) == str(fold_id))["y_pred"])
                          for fold_id in range(3))
    from nirs4all.data.config import DatasetConfigs

    dataset = DatasetConfigs(path).get_dataset_at(0)
    X = dataset.x({"partition": "train"}, layout="2d")
    y = dataset.y({"partition": "train"}).ravel()
    assert base_pool_count == len(y)
    for fold_id, (train, validation) in enumerate(KFold(3, shuffle=True, random_state=42).split(X)):
        native_train = next(row for row in native_rows if row["partition"] == "train"
                            and str(row["fold_id"]) == str(fold_id))
        reference_train = reference["train"][str(fold_id)]
        native_val = next(row for row in native_rows if row["partition"] == "val"
                          and str(row["fold_id"]) == str(fold_id))
        assert len(native_train["y_pred"]) == len(reference_train["y_pred"])
        assert len(native_val["y_pred"]) == len(validation)
        filt = roles.YOutlierFilter(method="iqr", threshold=1.0).fit(X[train], y[train])
        assert len(native_train["y_pred"]) == 2 * np.count_nonzero(filt.get_mask(X[train], y[train]))
        np.testing.assert_allclose(np.asarray(native_train["y_true"]).ravel(),
                                   np.asarray(reference_train["y_true"], dtype=np.float32).ravel())
        np.testing.assert_allclose(np.asarray(native_train["y_pred"]).ravel(),
                                   np.asarray(reference_train["y_pred"]).ravel(), atol=1e-8)
        pool = next((row for row in native_rows if row["partition"] == "train_pool"
                     and str(row["fold_id"]) == str(fold_id)), None)
        if pool is not None:
            assert len(pool["y_pred"]) == base_pool_count
    assert_float64_targets(nirs4all.run(pipeline, source, engine="dag-ml", save_artifacts=False, verbose=0), source)
