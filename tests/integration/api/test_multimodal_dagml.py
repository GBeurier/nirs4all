"""Public four-modality training and captured replay through real DAG-ML."""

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
from nirs4all.operators.models.multimodal import MultimodalRegressor, TensorPCA


def _cohort(*, prediction: bool = False, unequal_groups: bool = False) -> MultimodalDataset:
    rng = np.random.default_rng(181 if prediction else 79)
    rows = 5 if prediction else 16
    ids = [f"{'new' if prediction else 'train'}-{index:02d}" for index in range(rows)]
    latent = rng.normal(size=rows)
    nir = latent[:, None] + rng.normal(scale=0.2, size=(rows, 6))
    image = latent[:, None, None, None] + rng.normal(scale=0.1, size=(rows, 2, 2, 3))
    series = latent[:, None, None] + rng.normal(scale=0.15, size=(rows, 5, 2))
    # These exact sentinels identify the raw rows actually delivered to fit.
    image[:, 0, 0, 0] = np.arange(rows)
    series[:, 0, 0] = np.arange(rows)
    metadata = np.array([[float(index) / rows, "new" if prediction else "a" if index % 2 else "b"] for index in range(rows)], dtype=object)
    permutation = rng.permutation(rows)
    sources = {
        "nir": TensorSource(nir, ids, representation_id="signal_1d", axis_units={"wavelength": "nm"}, axis_coordinates={"wavelength": np.linspace(900, 1700, 6)}),
        "image": TensorSource(image[permutation], [ids[index] for index in permutation], representation_id="rgb_image"),
        "series": TensorSource(series, ids, representation_id="series_mv", axis_units={"time": "s"}, axis_coordinates={"time": np.arange(5)}),
        "metadata": TensorSource(metadata, ids, representation_id="tabular_mixed", feature_names=["age", "batch"]),
    }
    group_indices = list(np.repeat(np.arange(6), [1, 2, 3, 1, 2, 3])) + [6, 6, 7, 7] if unequal_groups else [index // 2 for index in range(rows)]
    return MultimodalDataset(
        sources, sample_ids=ids,
        y=None if prediction else 2.1 * latent + np.arange(rows) * 0.03,
        groups=None if prediction else [f"plant-{index}" for index in group_indices],
        partitions=["predict"] * rows if prediction else ["train"] * 12 + ["test"] * 4,
        name="new-raw-inputs" if prediction else "four-modality-training",
    )


def _model() -> MultimodalRegressor:
    return MultimodalRegressor(
        {
            "nir": StandardScaler(),
            "image": TensorPCA(n_components=2, random_state=19),
            "series": TensorPCA(n_components=2, random_state=19),
            "metadata": ColumnTransformer([
                ("numeric", StandardScaler(), [0]),
                ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [1]),
            ]),
        },
        model=Ridge(alpha=0.2),
        source_weights={"image": 0.7},
    )


def _run(cohort: MultimodalDataset, workspace: Path, *, model: MultimodalRegressor | None = None, grid: dict[str, list[Any]] | None = None) -> Any:
    step: dict[str, Any] = {"model": _model() if model is None else model}
    if grid is not None:
        step["_grid_"] = grid
    return nirs4all.run(
        [GroupKFold(3), step], cohort,
        engine="dag-ml", refit=True, save_artifacts=True, save_charts=False,
        verbose=0, random_state=19, workspace_path=workspace,
    )


def test_published_io_source_values_signature_remains_supported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The IO 0.2.0 method lacks ``source_names`` but remains a valid floor."""
    source_values = MultimodalDataset.source_values

    def published_signature(self: MultimodalDataset, row_indices: Any = None) -> Any:
        return source_values(self, row_indices)

    monkeypatch.setattr(MultimodalDataset, "source_values", published_signature)
    result = _run(_cohort(), tmp_path / "published-io")
    try:
        assert np.isfinite(result.best_rmse)
    finally:
        result.close()


@pytest.mark.parametrize("corruption", ["missing_source", "changed_image_shape", "changed_units", "changed_coordinates", "changed_feature_names"])
def test_public_replay_refuses_incompatible_raw_sources(corruption: str, tmp_path: Path) -> None:
    trained = _run(_cohort(), tmp_path / "workspace")
    archive = trained.export(tmp_path / "multimodal.n4a")
    prediction = _cohort(prediction=True)
    sources = dict(prediction.sources)
    if corruption == "missing_source":
        del sources["image"]
    elif corruption == "changed_image_shape":
        image = sources["image"]
        sources["image"] = TensorSource(image.values[:, :1], image.sample_ids, representation_id="rgb_image")
    elif corruption in {"changed_units", "changed_coordinates"}:
        nir = sources["nir"]
        sources["nir"] = TensorSource(
            nir.values, nir.sample_ids, representation_id="signal_1d",
            axis_units={"wavelength": "um" if corruption == "changed_units" else "nm"},
            axis_coordinates={"wavelength": np.linspace(901 if corruption == "changed_coordinates" else 900, 1700, 6)},
        )
    else:
        metadata = sources["metadata"]
        sources["metadata"] = TensorSource(metadata.values, metadata.sample_ids, representation_id="tabular_mixed", feature_names=["different_age", "batch"])
    invalid = MultimodalDataset(sources, sample_ids=prediction.sample_ids, partitions=["predict"] * len(prediction))
    with pytest.raises(Exception, match="(?i)(source|shape|schema mismatch)"):
        nirs4all.predict(model=archive, data=invalid)
