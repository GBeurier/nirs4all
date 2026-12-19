"""Verify SPXY geometry, fold-only fit, and cold replay in Core projects."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from n4m.model_selection.splitters import SPXY as ProceduralSPXY
from n4m.roles import SNV, SPXY
from nirs4all_core import native_workspace
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.pipeline.dagml.dataset import _materialize_dataset
from nirs4all.pipeline.dagml.identity import mint_identity


def _spxy_reference(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Choose calibration rows by joint Euclidean maximin distance in NumPy."""
    dx = np.linalg.norm(x[:, None] - x[None, :], axis=2)
    dy = np.abs(y[:, None] - y[None, :])
    distance = dx / dx.max() + dy / dy.max()
    train = list(np.unravel_index(distance.argmax(), distance.shape))
    available = np.ones(len(x), dtype=bool)
    available[train] = False
    while len(train) < len(x) - int(np.ceil(0.3 * len(x))):
        remaining = np.flatnonzero(available)
        next_row = remaining[distance[np.ix_(train, remaining)].min(axis=0).argmax()]
        train.append(next_row)
        available[next_row] = False
    return np.asarray(train), np.flatnonzero(available)


@pytest.mark.parametrize("procedural", [False, True], ids=["role", "procedural"])
@pytest.mark.parametrize("position", ["before-scaler", "after-scaler", "between-snv-and-scaler"])
def test_host_workspace_spxy_split_position(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, position: str, procedural: bool) -> None:
    """Keep calibration design separate from learning and replay from the committed state."""
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    project = tmp_path / "source"
    created = native_workspace(project, "create", project_id="split-placement")
    x = np.random.default_rng(42).standard_normal((29, 7)).astype(np.float32)
    y = x[:, 0] + x[:, 3] ** 2
    dataset = (x, y, {"train": 24})
    row_ids = mint_identity(_materialize_dataset(dataset)).observation_ids()
    calibration, test = np.arange(24), np.arange(24, 29)

    split = ProceduralSPXY(test_size=0.3) if procedural else SPXY(test_size=0.3)
    matrix = x.astype(np.float64)
    if position == "between-snv-and-scaler":
        steps = [SNV(), split, StandardScaler()]
        features = (matrix - matrix.mean(axis=1, keepdims=True)) / matrix.std(axis=1, keepdims=True)
    elif position == "after-scaler":
        steps = [StandardScaler(), split]
        features = matrix
    else:
        steps = [split, StandardScaler()]
        features = matrix
    calibration_scaled = StandardScaler().fit_transform(features[calibration])
    geometry = calibration_scaled if position == "after-scaler" else features[calibration]
    misplaced = features[calibration] if position == "after-scaler" else calibration_scaled
    train, valid = _spxy_reference(geometry, y[calibration].astype(np.float64))
    _, wrong_valid = _spxy_reference(misplaced, y[calibration].astype(np.float64))
    assert set(valid) != set(wrong_valid)
    if position == "between-snv-and-scaler":
        _, raw_valid = _spxy_reference(matrix[calibration], y[calibration].astype(np.float64))
        assert set(valid) != set(raw_valid)

    fold_scaler = StandardScaler().fit(features[train])
    fold_x = fold_scaler.transform(features[train])
    assert not np.allclose(fold_x, calibration_scaled[train])
    fold_model = PLSRegression(2).fit(fold_x, y[train])
    expected_validation = fold_model.predict(fold_scaler.transform(features[valid]))
    refit_scaler = StandardScaler().fit(features[calibration])
    refit_model = PLSRegression(2).fit(calibration_scaled, y[calibration])
    expected_test = refit_model.predict(refit_scaler.transform(features[test]))

    fitted_cohorts: list[tuple[np.ndarray, np.ndarray]] = []
    fit = PLSRegression.fit

    def track_fit(model: PLSRegression, fit_x: np.ndarray, fit_y: np.ndarray) -> PLSRegression:
        fitted_cohorts.append((np.asarray(fit_x).copy(), np.asarray(fit_y).ravel().copy()))
        return fit(model, fit_x, fit_y)

    monkeypatch.setattr(PLSRegression, "fit", track_fit)
    result = nirs4all.run(
        [*steps, PLSRegression(2)], dataset, engine="dag-ml",
        workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    )
    assert isinstance(result, nirs4all.RunResult)
    with result:
        metadata, = result.per_dataset.values()
        assert metadata["workspace_id"] == created["workspace_id"]
        assert metadata["workspace_revision"] == 1
        run_id = metadata["run_id"]

    (cv_x, cv_y), (refit_x, refit_y) = fitted_cohorts
    np.testing.assert_array_equal(cv_y, y[train])
    np.testing.assert_allclose(cv_x, fold_x, atol=1e-6)
    np.testing.assert_array_equal(refit_y, y[calibration])
    np.testing.assert_allclose(refit_x, calibration_scaled, atol=1e-6)

    restored = tmp_path / "restored"
    native_workspace(project, "backup", destination=str(restored))
    shutil.rmtree(project)
    query = native_workspace(restored, "query", run_id=run_id, read_only=True)["result"]
    variant = query["manifest"]["selected_variant_id"]
    assert variant == "variant:base"
    producer = query["manifest"]["host_refit"]["requirement"]["node"]

    def check_rows(partition: str, fold: str, indices: np.ndarray) -> list[float]:
        (row,) = [row for row in query["predictions"] if (row["partition"], row["fold_id"]) == (partition, fold)]
        assert row["variant_id"] == variant
        assert row["sample_indices"] == indices.tolist()
        assert row["sample_ids"] == [row_ids[i] for i in indices]
        np.testing.assert_array_equal(row["y_true"], y[indices])
        return list(row["y_pred"])

    check_rows("train", "0", train)
    np.testing.assert_allclose(check_rows("val", "0", valid), expected_validation, atol=1e-6)
    np.testing.assert_allclose(check_rows("test", "final", test), expected_test, atol=1e-6)
    assert {report["producer_node"] for report in query["score_set"]["reports"]} == {producer}

    order = np.array([3, 0, 4, 1, 2])
    np.save(tmp_path / "x.npy", x[test[order]])
    script = """
import sys
from unittest.mock import patch
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
import nirs4all

def forbidden(*args, **kwargs):
    raise AssertionError("fit or run during cold prediction")

with patch.object(PLSRegression, "fit", forbidden), patch.object(StandardScaler, "fit", forbidden), patch.object(nirs4all, "run", forbidden):
    result = nirs4all.predict(chain_id=sys.argv[1], workspace_path="restored", data=np.load("x.npy"),
                              engine="dag-ml", trust_host_state=True)
np.save("prediction.npy", result.y_pred)
"""
    subprocess.run([sys.executable, "-B", "-c", script, run_id], cwd=tmp_path, check=True, timeout=120)
    np.testing.assert_allclose(np.load(tmp_path / "prediction.npy").ravel(), expected_test[order], atol=1e-6)
    assert native_workspace(restored, "list", read_only=True)["revision"] == 1
