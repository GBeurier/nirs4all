"""A Core recipe that learned text classes gives the names back in the Python answers."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nirs4all_core import produce_n4a_native

import nirs4all
from nirs4all.pipeline.dagml.core_archive_replay import _resolve_methods_library_identity

NAMES = np.array(["Avoine", "blé", "épeautre"])
RECIPE = {"steps": [{"method_id": "models.classification.pls_logistic", "role": "classifier", "params": {"n_components": 2}}], "candidates": [{}]}


def _record(x: np.ndarray, classes: np.ndarray | None) -> dict[str, Any]:
    """Training rows with folds, or new rows without a class."""
    ids = [f"{'new' if classes is None else 's'}{row:02d}" for row in range(len(x))]
    source = {
        "name": "spectra", "sample_ids": ids, "representation_id": "tabular_numeric", "axes": ["sample", "feature"],
        "feature_names": [f"x{column}" for column in range(x.shape[1])], "axis_units": {}, "axis_coordinates": {},
        "array": {"dtype": "float64", "shape": list(x.shape), "values": x.tolist()},
    }
    dataset = {
        "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "cereals", "task_type": "classification",
        "sample_ids": ids, "sources": [source], "target_names": ["cereal"], "groups": None,
        "y": None if classes is None else {"dtype": classes.dtype.str if classes.dtype.kind == "U" else "int64", "shape": [len(ids)], "values": classes.tolist()},
        "partitions": {"dtype": "<U5", "shape": [len(ids)], "values": ["test" if classes is None else "train"] * len(ids)},
    }
    folds = [None if classes is None else f"f{row // 3 % 3}" for row in range(len(ids))]
    return {"schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids, "fold_ids": folds, "dataset": dataset}


@pytest.mark.parametrize("file", [False, True], ids=["result", "file"])
def test_a_model_of_text_classes_gives_names(tmp_path: Path, file: bool) -> None:
    rng = np.random.default_rng(2)
    codes = np.tile([2, 0, 1], 12)
    x = rng.normal(size=(36, 6)) + codes[:, None] * np.array([1, 0.5, 0, -0.5, 0, 0])
    query = _record(rng.normal(size=(5, 6)), None)
    answers = []
    for classes in (codes, NAMES[codes]):
        record = _record(x, classes)
        if file:
            # Another language wrote this file: it holds no Python object.
            path, digest = _resolve_methods_library_identity(None)
            made = produce_n4a_native(
                json.dumps(record).encode(), "spectra", json.dumps(RECIPE), run_id="run:text", container_id="container:text",
                methods_library_path=path, methods_library_sha256=digest,
            )
            (tmp_path / "model.n4a").write_bytes(made["archive_bytes"])
            answers.append(nirs4all.predict(tmp_path / "model.n4a", {"record": json.dumps(query).encode(), "partition": "test"}))
        else:
            result = nirs4all.run(RECIPE, record, engine="native")
            source = query["dataset"]["sources"][0]
            answers.append(nirs4all.predict(result, {"X": source["array"]["values"], "sample_ids": source["sample_ids"]}, engine="native"))
    numbers, named = answers
    assert numbers.class_names == [0, 1, 2]
    assert named.class_names == NAMES.tolist()
    np.testing.assert_array_equal(named.y_pred, NAMES[numbers.y_pred.astype(int)])
    np.testing.assert_array_equal(named.y_pred.ravel(), NAMES[named.y_proba.argmax(axis=1)])
    np.testing.assert_array_equal(named.y_proba, numbers.y_proba)
