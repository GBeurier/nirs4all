"""Raw source branches feed identity-aligned, native nested OOF stacking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nirs4all_io import MultimodalDataset, TensorSource
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import nirs4all
from nirs4all.operators.models.multimodal import TensorPCA


def _cohort(*, poison: list[int] | None = None, prediction: bool = False) -> MultimodalDataset:
    rng = np.random.default_rng(403 if prediction else 401)
    size = 7 if prediction else 30
    ids = tuple(f"{'new' if prediction else 'sample'}-{index:02d}" for index in range(size))
    latent = rng.normal(size=(size, 3))
    nir = latent[:, :1] + rng.normal(scale=0.2, size=(size, 4))
    images = latent[:, 1, None, None, None] + rng.normal(scale=0.2, size=(size, 2, 2, 3))
    series = latent[:, 2, None, None] + rng.normal(scale=0.2, size=(size, 5, 2))
    # Exact row sentinels let the test inspect the real encoder fit scopes.
    images[:, 0, 0, 0] = np.arange(size)
    series[:, 0, 0] = np.arange(size)
    metadata = np.asarray([[float(index), "new" if prediction else "a" if index % 2 else "b"] for index in range(size)], dtype=object)
    permutation = rng.permutation(size)
    sources = {
        "nir": TensorSource(nir, ids, representation_id="signal_1d", axis_units={"wavelength": "nm"}, axis_coordinates={"wavelength": [900, 1000, 1100, 1200]}),
        "image": TensorSource(images[permutation], [ids[index] for index in permutation], representation_id="rgb_image"),
        "series": TensorSource(series, ids, representation_id="series_mv", axis_units={"time": "s"}, axis_coordinates={"time": [0, 1, 2, 3, 4]}),
        "metadata": TensorSource(metadata, ids, representation_id="tabular_mixed", feature_names=["age", "cultivar"]),
    }
    y = latent @ [2.0, 3.0, -1.5] + np.arange(size) * 0.01
    if poison is not None:
        y[poison] += 100_000
    groups = [f"plant-{group}" for group in np.repeat(np.arange(12), [1, 2, 3, 4, 1, 2, 3, 4, 1, 3, 3, 3])]
    return MultimodalDataset(
        sources, sample_ids=ids, y=None if prediction else y,
        groups=None if prediction else groups,
        partitions=["predict"] * size if prediction else ["train"] * 24 + ["test"] * 6,
        name="new-late-fusion-inputs" if prediction else "raw-late-fusion",
    )


def _pipeline() -> list[Any]:
    # Source declaration order deliberately differs from the cohort order.
    branches = {
        "series": [TensorPCA(n_components=2), Ridge(alpha=0.3)],
        "metadata": [ColumnTransformer([
            ("numeric", StandardScaler(), [0]),
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [1]),
        ]), Ridge(alpha=0.4)],
        "image": [TensorPCA(n_components=2), Ridge(alpha=0.2)],
        "nir": [StandardScaler(), Ridge(alpha=0.1)],
    }
    return [GroupKFold(3), {"branch": {"by_source": True, "steps": branches}}, {"merge": "predictions"}, Ridge(alpha=0.5)]


def _run(cohort: MultimodalDataset, workspace: Path) -> Any:
    return nirs4all.run(
        _pipeline(), cohort, engine="dag-ml", refit=True, save_artifacts=True,
        save_charts=False, verbose=0, random_state=17, workspace_path=workspace,
    )


def test_late_fusion_requires_enough_outer_training_groups_before_fitting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    original = _cohort()
    cohort = MultimodalDataset(
        original.sources, sample_ids=original.sample_ids, y=original.y,
        partitions=original.partitions, groups=["first"] * 12 + ["second"] * 12 + ["test"] * 6,
    )
    pipeline = _pipeline()
    pipeline[0] = GroupKFold(2)
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("invalid group plan reached fitting"))
    monkeypatch.setattr(TensorPCA, "fit", lambda *args, **kwargs: pytest.fail("invalid group plan reached encoding"))
    with pytest.raises(Exception, match="has only one group"):
        nirs4all.run(pipeline, cohort, engine="dag-ml", workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)


def test_late_fusion_rejects_wrong_source_names_before_fit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pipeline = _pipeline()
    branches = pipeline[1]["branch"]["steps"]
    branches["wrong-source"] = branches.pop("nir")
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("invalid source binding reached fitting"))
    with pytest.raises(ValueError, match="the names of the branch must be the sources of the dataset"):
        nirs4all.run(pipeline, _cohort(), engine="dag-ml", workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)
