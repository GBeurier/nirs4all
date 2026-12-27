from __future__ import annotations

import hashlib
import json
import subprocess
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import ShuffleSplit

import nirs4all
from nirs4all.data.config import DatasetConfigs
from nirs4all.sklearn import NIRSPipeline
from nirs4all.workspace import open_workspace
from tests._core_reads import predict_stored
from tests.integration.parity._datasets import dataset_path

PIPELINE_DESCRIPTOR = {
    "schema_version": "n4a.e2e.saved_pipeline/v1",
    "name": "paper repository refit parity smoke",
    "pipeline": [
        {
            "role": "transform",
            "class": "n4m:preprocessing.scatter.snv",
            "params": {},
        },
        {
            "role": "split",
            "class": "sklearn.model_selection.ShuffleSplit",
            "params": {"n_splits": 2, "test_size": 0.25, "random_state": 42},
        },
        {
            "role": "model",
            "class": "sklearn.cross_decomposition.PLSRegression",
            "params": {"n_components": 5},
        },
    ],
}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _vector(value: Any) -> np.ndarray:
    return np.asarray(value, dtype=float).reshape(-1)


def _load_saved_pipeline(path: Path) -> list[Any]:
    descriptor = json.loads(path.read_text(encoding="utf-8"))
    if descriptor.get("schema_version") != PIPELINE_DESCRIPTOR["schema_version"]:
        raise AssertionError(f"unexpected saved pipeline schema: {descriptor.get('schema_version')!r}")
    reopened: list[Any] = []
    for step in descriptor["pipeline"]:
        class_name = step["class"]
        params = dict(step.get("params") or {})
        if class_name == "n4m:preprocessing.scatter.snv":
            reopened.append(roles.SNV(**params))
        elif class_name == "sklearn.model_selection.ShuffleSplit":
            reopened.append(ShuffleSplit(**params))
        elif class_name == "sklearn.cross_decomposition.PLSRegression":
            reopened.append({"model": PLSRegression(**params), "name": "PLS_repository_refit"})
        else:
            raise AssertionError(f"unsupported saved pipeline class: {class_name}")
    return reopened


def test_native_paper_recipe_reopens_and_replays_held_out_by_id(tmp_path, monkeypatch) -> None:
    saved_pipeline = tmp_path / "saved-pipeline.json"
    _write_json(saved_pipeline, PIPELINE_DESCRIPTOR)
    dataset = DatasetConfigs(dataset_path("regression"), task_type="regression").get_dataset_at(0)
    x_train = dataset.x({"partition": "train"}, include_augmented=False, layout="2d")
    x_test = dataset.x({"partition": "test"}, include_augmented=False, layout="2d")
    train_ids = dataset.index_column("sample", {"partition": "train"})
    test_ids = dataset.index_column("sample", {"partition": "test"})
    assert len(set(train_ids)) == len(x_train) and len(set(test_ids)) == len(x_test)
    assert set(train_ids).isdisjoint(test_ids)
    assert x_train.dtype == x_test.dtype == np.float64

    def snv(values: np.ndarray) -> np.ndarray:
        return (values - values.mean(axis=1, keepdims=True)) / values.std(axis=1, keepdims=True)

    y_train = dataset.y({"partition": "train"})
    y_test = _vector(dataset.y({"partition": "test"}))
    model = PLSRegression(n_components=5).fit(snv(x_train), y_train)
    expected_test = _vector(model.predict(snv(x_test)))
    project = tmp_path / "project"
    with nirs4all.run(
        _load_saved_pipeline(saved_pipeline), dataset, random_state=42, refit=True,
        workspace_path=project, save_charts=False, verbose=0,
    ) as result:
        final = result.final
        assert final is not None
        assert (final["partition"], final["fold_id"]) == ("test", "final")
        np.testing.assert_array_equal(final["sample_indices"], test_ids)
        np.testing.assert_array_equal(_vector(final["y_true"]), y_test)
        np.testing.assert_allclose(_vector(final["y_pred"]), expected_test, rtol=0, atol=1e-8)
        rmse = np.sqrt(np.mean((expected_test - y_test) ** 2))
        np.testing.assert_allclose(final["test_score"], rmse, rtol=0, atol=1e-9)
        archive = result.export(tmp_path / "retained-paper-refit.n4a")
        run_id = result.run_id

    def unexpected_fit(*args, **kwargs):
        raise AssertionError("Cold paper archive replay fitted a model")

    monkeypatch.setattr(PLSRegression, "fit", unexpected_fit)
    with open_workspace(project) as workspace:
        (stored,) = workspace.predictions(run_id).filter_predictions(partition="test", fold_id="final")
    assert stored["sample_ids"] == final["sample_ids"]
    np.testing.assert_array_equal(stored["sample_indices"], test_ids)
    np.testing.assert_array_equal(_vector(stored["y_true"]), y_test)
    np.testing.assert_allclose(_vector(stored["y_pred"]), expected_test, rtol=0, atol=1e-8)
    cold = predict_stored(project, run_id, {"X": x_test[::-1], "sample_ids": stored["sample_ids"][::-1]})
    assert cold.sample_ids == stored["sample_ids"][::-1]
    np.testing.assert_allclose(_vector(cold.y_pred), expected_test[::-1], rtol=0, atol=1e-8)
    for matrix, expected, ids in ((x_test, expected_test, test_ids), (x_train, _vector(model.predict(snv(x_train))), train_ids)):
        replay_ids = [f"sample.{index}" for index in reversed(ids)]
        replay = nirs4all.predict(archive, {"X": matrix[::-1], "sample_ids": replay_ids})
        assert replay.sample_ids == replay_ids
        np.testing.assert_allclose(_vector(replay.y_pred), expected[::-1], rtol=0, atol=1e-8)
