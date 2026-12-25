"""Reproduce the exact input rows of the SDK 1.10.0 archive comparisons."""

import hashlib
import json
from pathlib import Path

import numpy as np

from nirs4all.data import DatasetConfigs

from ._datasets import dataset_path


def holdout_test_x(dataset_key: str) -> tuple[list[int], np.ndarray]:
    """The held-out sample IDs and spectra, in their stored order."""
    base = DatasetConfigs(dataset_path(dataset_key)).get_dataset_at(0)
    ids = [int(s) for s in base.index_column("sample", {"partition": "test"})]
    return ids, np.asarray(base.x_rows(ids, layout="2d"))


def historical_points(case_name: str, ids: list[int], x_test: np.ndarray) -> np.ndarray:
    """Read the recorded prediction vector only for the matching ordered inputs, which 1.10.0 stored as float32."""
    fixture = Path(__file__).with_name("fixtures") / "historical_n4a_roundtrip.json"
    reference = json.loads(fixture.read_text(encoding="utf-8"))
    holdout = reference["holdout"]
    assert ids == holdout["sample_ids"]
    x_test = x_test.astype(holdout["x_dtype"])
    assert list(x_test.shape) == holdout["x_shape"]
    assert hashlib.sha256(x_test.tobytes(order="C")).hexdigest() == holdout["x_sha256"]
    (reader, points), = reference["predictions"][case_name].items()
    assert reader in {"legacy_predict", "bundle_loader"}
    values = np.asarray(points, dtype=np.float64)
    assert values.shape == (len(ids),) and np.isfinite(values).all()
    return values
