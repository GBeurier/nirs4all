"""Opt-in retention of physical inputs presented to a Python host run."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from nirs4all_core import Workspace
    from nirs4all_io import Dataset

INPUT_SOURCES = ("X", "spectra")


def capture_inputs(dataset: Any) -> bytes:
    """Freeze the materialized rows before a controller can transform them."""
    from nirs4all_io import Dataset, MultimodalDataset

    from nirs4all.data._features.axis import recorded_axis
    from nirs4all.data.multimodal import MultimodalSpectroDataset

    from .identity import mint_identity

    if isinstance(dataset, MultimodalSpectroDataset):
        # Keep IO's original source representations and masks. Target values
        # belong to the run's measured predictions, never to its inputs.
        cohort = dataset.cohort
        features_only = MultimodalDataset(
            cohort.sources, sample_ids=cohort.sample_ids, source_alignment=cohort.source_alignment,
            groups=cohort.groups, independent_unit_ids=cohort.independent_unit_ids,
            repetition_ids=cohort.repetition_ids, partitions=cohort.partitions, name=cohort.name,
        )
        return json.dumps(Dataset(features_only).to_dict(), separators=(",", ":"), allow_nan=False).encode()
    if dataset.n_sources != 1 or len(dataset.features_processings(0)) != 1:
        raise ValueError("retain_inputs requires one dense SpectroDataset source with one processing")
    # Augmented rows are products of the recipe, not inputs.
    originals = [row for row in mint_identity(dataset).identities if not row.augmented]
    features = dataset.x_rows([row.sample_int for row in originals], layout="2d")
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
    data = Dataset.from_sources({"X": features}, sample_ids=[row.observation_id for row in originals], **options)
    return json.dumps(data.to_dict(), separators=(",", ":"), allow_nan=False).encode()


def attach_inputs(fields: dict[str, Any], directory: Path, inputs: bytes) -> None:
    """Stage an IO dataset for the same Core transaction as its experiment."""
    path = directory / "inputs.json"
    path.write_bytes(inputs)
    digest = hashlib.sha256(inputs).hexdigest()
    fields["companion"]["references"].append({
        "kind": "dataset", "dataset_id": f"inputs:{digest}", "sha256": digest, "artifact": str(path),
    })


def input_arrays(dataset: Dataset, row_ids: Sequence[str] | None, row_count: int) -> dict[str, np.ndarray]:
    """Expose complete dense SDK inputs by role without sorting their IO rows."""
    from nirs4all_io import TensorSource

    ids = tuple(dataset.sample_ids)
    if len(ids) != row_count or (row_ids is not None and ids != tuple(row_ids)):
        raise ValueError("IO input_dataset sample_ids must match the prediction row count and exact order")
    sources = dataset.multimodal.sources
    if not sources or sources.keys() - set(INPUT_SOURCES):
        raise ValueError("IO input_dataset supports only named X and spectra sources")
    result = {}
    for name in INPUT_SOURCES:
        if name not in sources:
            continue
        source = sources[name]
        if not isinstance(source, TensorSource) or source.values.ndim != 2 or tuple(source.sample_ids) != ids or not np.all(source.presence_mask):
            raise ValueError(f"IO input_dataset {name} must be a complete row-aligned dense matrix")
        result[name] = source.values
    return result


@dataclass(frozen=True)
class RetainedInputs:
    """One IO input read per run, indexed by physical observation ID."""

    reference: dict[str, str]
    values: np.ndarray | Dataset
    positions: dict[str, int]
    augmented: bool = False

    @classmethod
    def open(cls, project: Workspace, run_id: str) -> RetainedInputs | None:
        from nirs4all_core import native_workspace
        from nirs4all_io import Dataset

        from nirs4all.workspace._project import snapshot_pin

        from .workspace_record import PROFILE

        record = project.record(PROFILE, run_id)
        if record is None:
            raise ValueError("Missing workspace experiment companion")
        references = [ref for ref in record["references"] if ref["kind"] == "dataset"]
        if not references:
            return None
        reference, = references
        with TemporaryDirectory(prefix="n4a-input-") as directory:
            path = Path(directory) / "dataset.json"
            receipt = native_workspace(
                project.path, "export_dataset", read_only=True, dataset_id=reference["dataset_id"], destination=str(path),
                **snapshot_pin(project.workspace_id, project.revision),
            )
            if receipt["result"]["sha256"] != reference["sha256"]:
                raise ValueError("Retained dataset differs from the experiment reference")
            data = Dataset.from_dict(json.loads(path.read_bytes()))
        ids = data.sample_ids
        positions = {key: i for i, key in enumerate(ids)}
        described = json.loads(record["payload_json"])["dataset"]
        augmented = described.get("augmented_rows", False)
        if described.get("input_format") == "io_multimodal":
            return cls(reference, data, positions, augmented)
        arrays = input_arrays(data, None, len(ids))
        if set(arrays) != {"X"} or len(positions) != len(ids):
            raise ValueError("Retained input requires one dense X matrix with unique observation IDs")
        return cls(reference, arrays["X"], positions, augmented)

    def select(self, sample_ids: Sequence[str], partition: str) -> dict[str, Any]:
        """Gather in prediction order. Positions in a prediction are never join keys.

        A training prediction that holds augmented rows has no complete input.
        """
        if self.augmented and partition == "train" and not self.positions.keys() >= set(sample_ids):
            return {}
        if not isinstance(self.values, np.ndarray):
            return {"input_dataset": self.values.take(sample_ids)}
        try:
            indices = [self.positions[key] for key in sample_ids]
        except KeyError as exc:
            raise ValueError("Retained input is missing a prediction observation ID") from exc
        return {"X": self.values[indices]}
