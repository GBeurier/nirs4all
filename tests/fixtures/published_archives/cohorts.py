"""The samples of two examples of 1.10, whose models `multimodal_early_fusion.n4a` and `torch_late_fusion.n4a` hold."""

from __future__ import annotations

from typing import Any

import numpy as np
from nirs4all_io import MultimodalDataset, TensorSource


def four_modalities(seed: int = 17, *, prediction: bool = False) -> MultimodalDataset:
    """Create unequal repetitions of independent units, aligned by observation ID."""
    rng = np.random.default_rng(seed)
    n_groups = 24 if not prediction else 6
    group_rows = np.repeat(np.arange(n_groups), 1 + np.arange(n_groups) % 3)
    latent = rng.normal(size=(n_groups, 3))[group_rows]
    n = len(group_rows)
    ids = [f"{'new' if prediction else 'sample'}.{seed}.{i}" for i in range(n)]
    wavelengths = np.linspace(900, 1700, 24)
    spectral_basis = np.stack([np.sin(wavelengths / 170), np.cos(wavelengths / 240), wavelengths / 1700])
    nir = latent @ spectral_basis + rng.normal(0, 0.03, (n, 24))
    pixels = np.linspace(-1, 1, 8)
    image_basis = np.stack(np.broadcast_arrays(pixels[:, None], pixels[None, :], np.ones((8, 8))), axis=-1)
    images = latent[:, None, None, :] * image_basis + rng.normal(0, 0.04, (n, 8, 8, 3))
    time = np.linspace(0, 2 * np.pi, 16)
    series = np.stack([latent[:, 0, None] * np.sin(time), latent[:, 1, None] * np.cos(time)], axis=-1)
    series += rng.normal(0, 0.03, series.shape)
    metadata = np.column_stack([latent[:, 2] + rng.normal(0, 0.05, n), np.where(group_rows % 2, "B", "A")])
    y = latent @ np.array([1.2, -0.8, 0.5]) + rng.normal(0, 0.04, n)
    raw = {"nir": (nir, "signal_1d"), "image": (images, "rgb_image"),
           "series": (series, "series_mv"), "metadata": (metadata, "tabular_mixed")}
    sources = {}
    axes: dict[str, dict[str, Any]] = {
        "nir": {"axis_units": {"wavelength": "nm"}, "axis_coordinates": {"wavelength": wavelengths}},
        "image": {"axis_units": {"height": "px", "width": "px"}, "axis_coordinates": {"channel": ["R", "G", "B"]}},
        "series": {"axis_units": {"time": "s"}, "axis_coordinates": {"time": time, "variable": ["sensor_a", "sensor_b"]}},
        "metadata": {"feature_names": ["measurement", "category"]},
    }
    for name, (values, representation) in raw.items():
        order = rng.permutation(n)
        sources[name] = TensorSource(values[order], [ids[i] for i in order], representation_id=representation, **axes[name])
    return MultimodalDataset(
        sources, sample_ids=ids, y=None if prediction else y,
        groups=[f"unit.{seed}.{g}" for g in group_rows],
        partitions=["predict" if prediction else "train" if g < 18 else "test" for g in group_rows],
        name="four_modalities",
    )


def four_small_sources(seed: int = 17, *, prediction: bool = False, train_only: bool = False, target_name: str = "y") -> Any:
    """Declare four complete aligned numeric matrices for software validation."""
    rng = np.random.default_rng(seed)
    count = 9 if prediction else 42
    ids = [f"{'new' if prediction else 'sample'}_{i}" for i in range(count)]
    sources = {}
    for index, name in enumerate(("nir", "image", "series", "metadata")):
        width = (4, 3, 2, 2)[index]
        values = rng.normal(size=(count, width)).astype(np.float64)
        sources[name] = TensorSource(values, ids, representation_id="tabular_numeric", axes=("sample", "feature"),
                                     feature_names=[f"{name}:{i}" for i in range(width)])
    targets = 1.2 * sources["nir"].values[:, 0] - 0.6 * sources["image"].values[:, 1] + 0.2 * sources["series"].values[:, 0]
    return MultimodalDataset(sources, sample_ids=ids, y=None if prediction else targets,
        target_names=(target_name,), task_type="regression", groups=[f"group_{i // 3}" for i in range(count)],
        partitions=["train" if train_only or i < 36 else "test" for i in range(count)], name="torch-structural-fixture")

