"""Transport SpectroDataset columns and declarations to Core before scheduling."""

from __future__ import annotations

from collections.abc import Mapping
from contextvars import ContextVar
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


def requires_blocks(model: Any) -> bool:
    """Whether a generated regressor takes the source boundaries at fit time."""
    from n4m import roles

    return isinstance(model, roles.NativeRegressor) and model.input_requirements()["blocks"] != "none"


def runs_as_python_step(role: Any) -> bool:
    """Whether a Python step can fit this Methods role with X and y alone and store it without training rows."""
    from n4m import roles

    from nirs4all.pipeline.config.component_serialization import _methods_descriptor

    if not isinstance(role, (roles.NativeSelector, roles.NativeTransformer, roles.NativeRegressor, roles.NativeClassifier)):
        return False
    required = {name for name, need in role.input_requirements().items() if need == "required"}
    keeps_rows = "retains_training_rows" in (_methods_descriptor(role) or {}).get("capabilities", ())
    return requires_blocks(role) or required <= {"y", "labels", "axis"} and not keeps_rows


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


def bind_reference_source(pipeline: list[Any], spectro: Any) -> Any:
    """Move the source that a Methods step fits against out of the feature table.

    A paired reference holds the same samples measured in another domain. It is a
    fit input: neither the model nor a new prediction receives it. Other
    pipelines get their dataset back unchanged.
    """
    import copy

    from .methods_lane import _leaves, _role

    declared = []
    for step in _leaves(pipeline):
        spec = (step.get("fit_inputs") or {}) if isinstance(step, dict) else {}
        role = _role(step)
        if role is not None and _uses_reference(role, spec) and "target_partition" not in spec:
            declared.append(spec)
    if not declared or spectro.n_sources == 1:
        return spectro
    sources = {spec.get("target_source", 1) for spec in declared}
    if spectro.n_sources != 2 or len(sources) != 1 or not all(type(source) is int and source in (0, 1) for source in sources):
        raise ValueError("A paired Methods reference needs exactly two sources and one target_source, 0 or 1")
    (reference,) = sources
    bound = copy.deepcopy(spectro)
    bound.keep_sources(1 - reference)
    bound._dagml_reference = spectro, reference  # noqa: SLF001 - read by _reference_domain in this run only
    return bound


def _uses_reference(role: Any, spec: Mapping[str, Any]) -> bool:
    need = role.input_requirements()["X_target"]
    return need == "required" or need == "optional" and not {"target_source", "target_partition"}.isdisjoint(spec)


def _reference_domain(dataset: Any, identity: Any, sample_ids: list[str], columns: list[str], spec: dict[str, Any]) -> dict[str, Any]:
    """The paired or independent reference rows of one step, in the form that Core reads."""
    from nirs4all.controllers.splitters.split import split_identities

    source = spec.pop("target_source", None)
    partition = spec.pop("target_partition", None)
    if partition is None:
        if not hasattr(dataset, "_dagml_reference"):
            raise ValueError("A paired Methods reference needs a second aligned source, or declare target_partition")
        owner, source = dataset._dagml_reference  # noqa: SLF001
        ids, mode = [identity.to_int(key) for key in sample_ids], "paired"
        if not set(ids) <= set(owner.index_column("sample", {})):
            raise ValueError("Synthetic rows have no paired Methods reference")
    else:
        if partition in {"train", "test", "all", "val", "validation"}:
            raise ValueError("Methods needs a separate target reference partition")
        owner, mode = dataset, "independent"
        ids = dataset.index_column("sample", {"partition": partition})
        if not ids or source not in (None, 0) or dataset.n_sources != 1:
            raise ValueError(f"No rows of a single source are available in the reference partition {partition!r}")
        used = dataset.index_column("sample", {"partition": ["train", "test", "val", "validation"]})
        _, keys = split_identities(dataset, [*ids, *used])
        if not set(keys[:len(ids)]).isdisjoint(keys[len(ids):]):
            raise ValueError("The target reference partition overlaps fitting or evaluation samples")
    values = owner.x_rows(ids, layout="2d", concat_source=False)
    rows = np.asarray(values[source or 0] if isinstance(values, list) else values, dtype=np.float64)
    features = columns if rows.shape[1] == len(columns) else [f"r{i}" for i in range(rows.shape[1])]
    # Core orders independent rows by key.
    names = sample_ids if partition is None else [f"reference:{i:012d}" for i in range(len(ids))]
    return {"mode": mode, "feature_ids": features, "rows": dict(zip(names, rows.tolist(), strict=True))}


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
        if _uses_reference(role, spec):
            name = str(spec.get("target_partition", "paired source"))
            domain = _reference_domain(dataset, identity, sample_ids, columns, spec)
            data.setdefault("domains", {})[name] = domain
            spec["target_domain"] = name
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


def plan_split(role: Any, x: np.ndarray, y: np.ndarray, ids: list[str], groups: Any) -> list[tuple[Any, Any]]:
    """Folds of a Methods splitter as positions in ``ids``, in the order that it returns."""
    from n4m import N4MError

    if len(ids) != len(x):
        raise ValueError("A splitter needs one identity for each row")
    needs = role.input_requirements()
    USED_METHODS_STEP.set(True)
    if groups is not None:
        _, groups = np.unique(groups, return_inverse=True)
    try:
        folds = list(role.split(x, y if y.size and needs["y"] != "none" else None, groups if needs["groups"] != "none" else None))
    except (N4MError, ValueError) as error:
        raise ValueError(f"{role._method_id}: {error}") from error
    return [(train.tolist(), validation.tolist()) for train, validation in folds]


def augment_rows(role: Any, x: np.ndarray, wavelengths: Any) -> np.ndarray:
    """Apply a seeded draw to the rows selected by the sample augmentation controller."""
    from n4m import N4MError

    USED_METHODS_STEP.set(True)
    try:
        return np.asarray(role.augment(x, axis=wavelengths), dtype=np.float64)
    except N4MError as error:
        # INVALID_ARGUMENT is written InvalidArgument, as in the messages of 1.10.0.
        status = error.status_name.title().replace("_", "")
        raise ValueError(f"libn4m {status}: {error}") from error


READS_A_TABLE = (
    "An n4m filter, or an n4m model that keeps its training rows, reads a table of numbers, and this source has images, series or words. "
    "Use another filter or model"
)


def filter_mask(role: Any, x: np.ndarray, y: np.ndarray | None, pool: list[int]) -> np.ndarray:
    """Compute a training mask for metadata tags or combined filter policies."""
    from nirs4all_core import N4mRolePipeline

    from .errors import DagMlUnsupported
    from .methods_lane import native_params

    if x.ndim != 2 or x.dtype == object:
        raise DagMlUnsupported(READS_A_TABLE)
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
        from .node_runner import _refuse_spread_values

        values = np.asarray(self.fitted_.transform(X), dtype=np.float64)
        _refuse_spread_values(" + ".join(step["class"] for step in self.steps), np.asarray(X), values)
        return values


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
