"""Opt-in retention of the physical matrix presented to a Python host run."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def capture_inputs(dataset: Any) -> bytes:
    """Freeze the materialized rows before a controller can transform them."""
    from nirs4all_io import Dataset

    from nirs4all.data._features.axis import recorded_axis
    from nirs4all.data.multimodal import MultimodalSpectroDataset

    from .identity import mint_identity

    if isinstance(dataset, MultimodalSpectroDataset) or dataset.n_sources != 1 or len(dataset.features_processings(0)) != 1:
        raise ValueError("retain_inputs requires one dense SpectroDataset source with one processing")
    identity = mint_identity(dataset)
    if any(row.augmented for row in identity.identities):
        raise ValueError("retain_inputs requires original observations without augmentation")
    features = dataset.x_rows([row.sample_int for row in identity.identities], layout="2d")
    if np.ma.isMaskedArray(features) or not isinstance(features, np.ndarray) or features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("retain_inputs requires a complete finite dense input matrix")
    headers = dataset.headers(0)
    options: dict[str, Any] = {}
    if headers is not None:
        options["feature_names"] = {"X": [str(header) for header in headers]}
        axis = recorded_axis(dataset, features.shape[1])
        if axis["unit"] is not None:
            # IO names the signal_1d dimension "wavelength" in both
            # coordinate systems. Keep measured values in their source unit.
            options["representations"] = {"X": "signal_1d"}
            options["axis_coordinates"] = {"X": {"wavelength": axis["values"]}}
            options["axis_units"] = {"X": {"wavelength": axis["unit"]}}
    data = Dataset.from_sources({"X": features}, sample_ids=identity.observation_ids(), **options)
    return json.dumps(data.to_dict(), separators=(",", ":"), allow_nan=False).encode()


def attach_inputs(fields: dict[str, Any], directory: Path, inputs: bytes) -> None:
    """Stage an IO dataset for the same Core transaction as its experiment."""
    path = directory / "inputs.json"
    path.write_bytes(inputs)
    digest = hashlib.sha256(inputs).hexdigest()
    fields["companion"]["references"].append({
        "kind": "dataset", "dataset_id": f"inputs:{digest}", "sha256": digest, "artifact": str(path),
    })
