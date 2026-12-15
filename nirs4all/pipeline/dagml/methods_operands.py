"""Transport SpectroDataset columns and declarations to Core before scheduling."""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


def requires_blocks(model: Any) -> bool:
    """Whether a generated regressor requires block boundaries at fit time."""
    from n4m import roles

    return isinstance(model, roles.NativeRegressor) and model.input_requirements()["blocks"] == "required"


def fit_encoded_blocks(model: Any, blocks: list[np.ndarray], y: Any, **options: Any) -> Any:
    """Bind the host encoders' training outputs and widths to one Core recipe."""
    from n4m import roles
    from nirs4all_core import N4mRolePipeline

    from .methods_lane import native_params

    if not requires_blocks(model):
        model.fit(blocks, y, **options)
        return model
    step = {"class": f"n4m:{model._method_id}", "params": native_params(model)}
    fitted = N4mRolePipeline.fit_recipe({"pipeline": [step]}, np.hstack(blocks), y,
                                        blocks=[block.shape[1] for block in blocks], **options)
    ((_, state, _),) = fitted.pipeline.export_states()
    USED_METHODS_STEP.set(True)
    return roles.NativeEstimator.from_n4me(state)


def descending_grid(coordinates: np.ndarray, targets: Any) -> bool:
    """Check the host wavelength grid and report the required column order."""
    delta = np.diff(coordinates)
    descending = bool(np.all(delta < 0))
    if not descending and not np.all(delta > 0):
        raise ValueError("Source wavelengths must be strictly monotone")
    low, high = (coordinates[-1], coordinates[0]) if descending else (coordinates[0], coordinates[-1])
    if targets is not None and len(targets) and (np.max(targets) < low or np.min(targets) > high):
        raise ValueError("No overlap between source and requested wavelengths")
    return descending


def dataset_operands(dataset: Any, identity: Any, sample_ids: list[str], width: int, roles: list[Any], declarations: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Bind source observations once. Core projects them onto each fitted view."""
    from nirs4all.controllers.models.base_model import _methods_fit_requirements, methods_metadata_column

    ids = [identity.to_int(key) for key in sample_ids]
    columns = [f"x{i}" for i in range(width)]
    metadata: dict[str, Any] = {}
    data: dict[str, Any] = {"feature_ids": columns, "metadata": metadata}
    bindings = []
    for role, declared in zip(roles, declarations, strict=True):
        if not isinstance(declared, Mapping):
            raise ValueError("Methods fit_inputs must be a mapping")
        spec = dict(declared)
        bindings.append(spec)
        if role is None:
            continue
        needs = _methods_fit_requirements(role)
        if needs.get("axis", "none") != "none" and "axis" not in spec and dataset.n_sources == 1 and dataset.headers(0):
            unit = dataset.header_unit(0)
            if unit in ("nm", "cm-1"):
                requested = getattr(role, "axis_unit", None)
                if "axis" not in data:
                    coordinates = dataset.float_headers(0)
                    if requested in ("nm", "cm-1") and requested != unit:
                        coordinates = dataset.wavelengths_cm1(0) if requested == "cm-1" else dataset.wavelengths_nm(0)
                        unit = requested
                    if hasattr(role, "target_wavelengths"):
                        descending_grid(coordinates, role.target_wavelengths)
                    data["axis"] = {"unit": unit, "coordinates": dict(zip(columns, coordinates.tolist(), strict=True))}
                spec["axis"] = {"source": True}
        if needs.get("blocks", "none") != "none" and "blocks" not in spec and dataset.n_sources > 1:
            spec["blocks"] = [count * len(dataset.features_processings(i)) for i, count in enumerate(dataset.num_features)]
        for name, value in list(spec.items()):
            if name in {"y", "labels"} and isinstance(value, str):
                spec[name] = {"target": value}
            if name in {"groups", "external_parameter", "sample_weight", "fold_ids", "feature_groups"}:
                if isinstance(value, str) and value == "pipeline" and name == "fold_ids":
                    raise ValueError("Use identified inner_cv or folds for fold-local pipeline fold_ids")
                if isinstance(value, str):
                    value = {"metadata": value}
                    spec[name] = value
                if isinstance(value, Mapping) and "metadata" in value:
                    key = value["metadata"]
                    values = methods_metadata_column(dataset, ids, name, key)
                    if name == "feature_groups":
                        if values.ndim != 2 or not np.all(values == values[0]):
                            raise ValueError("feature_groups need one shared feature assignment")
                        spec[name] = {"features": dict(zip(columns, values[0].tolist(), strict=True))}
                    else:
                        metadata[key] = dict(zip(sample_ids, values.tolist(), strict=True))
                elif isinstance(value, (list, np.ndarray)):
                    if name == "feature_groups":
                        spec[name] = {"features": dict(zip(columns, list(value), strict=True))}
                    else:
                        raise ValueError(f"Declare {name} by sample identity or metadata column")
    return data, bindings


# PLAN, filter and augmentation controllers can run outside the model
# graph. Track actual participation within the enclosing DAG run.
USED_METHODS_STEP = ContextVar("used_methods_step", default=False)


def _run_step(step: dict[str, Any], dataset: Any) -> Any:
    from nirs4all_io import Dataset

    from nirs4all.api.catalog import CatalogSession

    session = CatalogSession({"steps": [step], "candidates": [{}]})
    record = session.run(Dataset(dataset).to_dict()).record
    USED_METHODS_STEP.set(True)
    return record


def plan_split(role: Any, x: np.ndarray, y: np.ndarray, ids: list[str], groups: Any) -> list[tuple[Any, Any]]:
    """Submit the identified physical population to Core's PLAN controller."""
    from nirs4all_io import MultimodalDataset, TensorSource

    from .methods_lane import native_params

    # Core canonicalizes both IDs and group labels lexically. Preserve the
    # splitter input order (including s2 before s10) and the ordinal order
    # of integer group codes. These keys are private to the PLAN request.
    width = len(str(len(ids)))
    ids = [f"{i:0{width}d}.{key}" for i, key in enumerate(ids)]
    if groups is not None:
        _, codes = np.unique(groups, return_inverse=True)
        groups = [f"g{code:0{width}d}" for code in codes]
    source = TensorSource(x, ids, representation_id="signal_1d", axes=["sample", "wavelength"])
    dataset = MultimodalDataset({"spectra": source}, sample_ids=ids, y=y if y.size else None, groups=groups, partitions=["train"] * len(ids))
    step: dict[str, Any] = {"role": "splitter", "method_id": role._method_id, "params": native_params(role)}
    if groups is not None:
        step["fit_inputs"] = {"groups": {"relations": True}}
    record = _run_step(step, dataset)
    index = {key: i for i, key in enumerate(ids)}
    return [([index[key] for key in fold["train_sample_ids"]], [index[key] for key in fold["validation_sample_ids"]]) for fold in record["split"]["fold_set"]["folds"]]


def augment_rows(role: Any, x: np.ndarray, wavelengths: Any) -> np.ndarray:
    """Apply a seeded draw to the rows selected by the sample augmentation controller."""
    from nirs4all_io import MultimodalDataset, TensorSource

    from .methods_lane import native_params

    # These are transient row keys for a single call, preserving the input order
    # even when the owner sorts its training population by identity.
    ids = [f"row-{i:0{len(str(len(x)))}d}" for i in range(len(x))]
    step: dict[str, Any] = {
        "role": "augmenter",
        "method_id": role._method_id,
        "params": native_params(role),
        "augmentation_policy": {"sample_scope": "none", "feature_scope": "train_only"},
    }
    axes: dict[str, Any] = {}
    if wavelengths is not None:
        axes = {"axis_coordinates": {"wavelength": wavelengths}, "axis_units": {"wavelength": "nm"}}
        step["fit_inputs"] = {"axis": {"source": True, "unit": "nm"}}
    source = TensorSource(x, ids, representation_id="signal_1d", axes=["sample", "wavelength"], **axes)
    dataset = MultimodalDataset({"spectra": source}, sample_ids=ids, partitions=["train"] * len(ids))
    (block,) = _run_step(step, dataset)["blocks"]
    if block["sample_ids"] != ids:
        raise ValueError("Methods augmentation changed the input population")
    return np.asarray(block["values"], dtype=np.float64)


def filter_mask(role: Any, x: np.ndarray, y: np.ndarray | None, pool: list[int]) -> np.ndarray:
    """Compute a training mask for metadata tags or combined filter policies."""
    from nirs4all_core import N4mRolePipeline

    from .methods_lane import native_params

    # A retention recipe returns one flag per input row, in input order.
    # Keep raw evidence (including NaN and infinity) for the owner's checks.
    ids = [str(key) for key in pool]
    step = {"class": f"n4m:{role._method_id}", "params": native_params(role)}
    targets = y if role.input_requirements()["y"] != "none" else None
    fitted = N4mRolePipeline.fit_recipe({"pipeline": [step]}, np.asarray(x, dtype=np.float64), targets, sample_ids=ids)
    USED_METHODS_STEP.set(True)
    return np.asarray(fitted.pipeline.fit_keep_mask_, dtype=bool)


class PreprocessingPipeline(TransformerMixin, BaseEstimator):
    """Bind a named host branch to Core's reusable Methods pipeline."""

    def __init__(self, name: str, steps: list[Any]) -> None:
        self.name = name
        self.steps = steps

    @property
    def signature(self) -> str:
        """Stable AOM branch identity."""
        return self.name

    def fit(self, X: np.ndarray, y=None) -> PreprocessingPipeline:
        from nirs4all_core import N4mRolePipeline

        self.fitted_ = N4mRolePipeline.fit_recipe({"pipeline": self.steps}, X, y)
        USED_METHODS_STEP.set(True)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self.fitted_.transform(X), dtype=float)


def bind_branch_transform(step: Any, *, feature_union: bool = False) -> Any:
    """Bind self-contained Methods recipes in a host branch or feature union.

    DAG owns the enclosing task and its training view. Core owns the native
    recipe and replay. Additional operands need a Methods data edge.
    """
    from nirs4all.pipeline.config.component_serialization import _methods_descriptor

    from .methods_lane import _role, native_params

    role = _role(step)
    if role is None:
        return step
    from .steps import _needs_wavelength_injection

    # Source-local DAG tasks supply their own axis to Core at fit time.
    if _needs_wavelength_injection(role):
        return step
    descriptor = _methods_descriptor(role)
    if (not descriptor or descriptor["roles"] != ["transformer"] or "serializable" not in descriptor["capabilities"]
            or any(value == "required" for value in role.input_requirements().values())
            or (not feature_union and "column_aligned" not in descriptor["capabilities"])):
        raise ValueError("Nested feature branches require serializable Methods transforms with no additional required operands and aligned columns")
    recipe = [{"class": f"n4m:{role._method_id}", "params": native_params(role)}]
    return PreprocessingPipeline(role._method_id, recipe)
