"""Node runner — execute one dag-ml ``NodeTask`` with real nirs4all operators + data.

This is the heart of the host-controller side of the migration: it replaces the shipped
conformance adapter's hash-synthesized features with the **real** ``SpectroDataset`` rows
(via :class:`MaterializationResolver`) and the **real** operator (via ``route_graph_node``),
mirroring the dag-ml ``NodeTask``/``NodeResult`` JSON contract exactly (verified against
``dag-ml/examples/adapters/sklearn_process_controller.py``).

Frame contract (per phase): ``data_views`` is keyed by ``data:<input>`` with a
``partition`` — FIT_CV gets ``fold_train`` + a sibling ``…:validation`` (``fold_validation``)
and predicts the validation samples (``partition: validation``); REFIT gets ``full_train``,
fits, persists a model artifact, predicts the train samples (``partition: final``); PREDICT
reloads the artifact and predicts the ``predict`` view. The ``NodeTask`` carries ``node_plan``
(params, kind) but **not** the operator class, so the runner takes a ``node_lookup`` that maps
``node_id`` → the compiled graph node (which carries the operator) — both produced nirs4all
side by ``build_dagml_plan``.

Only ``model``/``tuner`` nodes produce predictions. Bound ``transform`` nodes fit their
operators on the native data view and pass fitted chains through data-edge handles;
unbound transforms use the legacy reconstructed chain at the model node.
The model callback fits its own ordered target input path on the training cohort.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import warnings
from collections.abc import Callable, Mapping, MutableMapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import make_pipeline
from sklearn.utils.metaestimators import available_if

from nirs4all.core.exceptions import RunRefusal
from nirs4all.pipeline.dagml_bridge import _META_MODEL_CONTROLLER_ID, _RESIDUAL_LEARNER_CONTROLLER_ID
from nirs4all.utils.transform_output import SpectralTransform, dense_transform, normalize_transform_output

from .cv_weight_transfer import CVWeightTransferStore, TransferIdentity, TransferInputContract, WarmStartRequest, validate_transfer_input
from .diagram_trace import active_diagram_trace
from .generated_views import GeneratedTaskViews
from .operator_failure import call_operator, fail_operator, is_operator_failure, non_finite_predictions, restore_generators, start_variant
from .operator_routing import route_graph_node
from .source_steps import by_source, joins_sources

if TYPE_CHECKING:
    from .resolver import MaterializationResolver

_PREDICTION_PARTITION = {"FIT_CV": "validation", "REFIT": "final", "PREDICT": "final", "EXPLAIN": "final"}
_CV_WEIGHT_TRANSFER_STORE_KEY = ("cv_weight_transfer_store",)
# Rows of a float32 classifier sum to one only in float32. DAG-ML uses the same limit.
_PROBABILITY_SUM_TOLERANCE = float(np.sqrt(np.finfo(np.float32).eps))


def clear_cv_weight_transfers(model_store: MutableMapping[Any, Any]) -> None:
    """Dispose run/candidate snapshots without removing persisted REFIT artifacts."""
    store = model_store.pop(_CV_WEIGHT_TRANSFER_STORE_KEY, None)
    if store is not None:
        store.close()


def _cv_weight_transfer_store(model_store: MutableMapping[Any, Any], identity: TransferIdentity) -> CVWeightTransferStore:
    store = model_store.get(_CV_WEIGHT_TRANSFER_STORE_KEY)
    if store is None:
        store = CVWeightTransferStore(identity.run_id)
        model_store[_CV_WEIGHT_TRANSFER_STORE_KEY] = store
    if not isinstance(store, CVWeightTransferStore) or store.run_id != identity.run_id:
        raise ValueError("CV-weight transfer store belongs to another run or candidate")
    return store


def _cv_weight_transfer_task_request(
    task: dict[str, Any], resolver: MaterializationResolver, graph_node: dict[str, Any],
    model_store: MutableMapping[Any, Any], edges: list[dict[str, Any]] | None,
    target_nodes: Sequence[dict[str, Any]], generated_views: GeneratedTaskViews | None,
) -> WarmStartRequest | None:
    """Refuse unsupported task representations before any model or local HPO fit."""
    if task["phase"] == "PREDICT":
        return None
    from .training_controls import cv_weight_transfer_request

    metadata = graph_node.get("metadata") or {}
    request = cv_weight_transfer_request(metadata)
    if request is None:
        return None
    node_plan = task["node_plan"]
    if task["phase"] not in {"FIT_CV", "REFIT"}:
        raise NotImplementedError("CV-weight transfer supports native FIT_CV and REFIT tasks only")
    if (node_plan["kind"] != "model"
            or node_plan["controller_id"] in {_META_MODEL_CONTROLLER_ID, _RESIDUAL_LEARNER_CONTROLLER_ID}
            or metadata.get("nirs4all_finetune_params") is not None
            or _source_index(graph_node) is not None
            or _source_concat_chains(graph_node) is not None
            or _branch_selector(task) is not None):
        raise NotImplementedError("CV-weight transfer requires a plain model without local tuning, source branches, residuals or meta-models")
    if (resolver.is_multi_source() or resolver._dataset.is_classification
            or generated_views is not None or getattr(resolver._dataset, "_generated_view_store", None) is not None
            or resolver._augmented_observation_ids or resolver._fold_children or resolver._fold_feature_views
            or target_nodes or _upstream_x_chain(node_plan["node_id"], edges)
            or _fitted_input_chain(task, model_store) is not None):
        raise NotImplementedError("CV-weight transfer requires an unchanged single numeric source and regression target without preprocessing or augmentation")
    return request


def _cv_weight_input_contract(
    task: dict[str, Any], resolver: MaterializationResolver, X: np.ndarray, y: np.ndarray, target_block: dict[str, Any],
) -> TransferInputContract:
    from .envelope import source_order

    axes = _feature_axes(task)
    headers = axes[0] if axes and axes[0] is not None else resolver._dataset.headers(0)
    feature_names = tuple(str(name) for name in headers) if headers is not None else tuple(f"feature_{index}" for index in range(X.shape[1]))
    targets = target_block.get("target_names") or (["y"] if y.ndim == 1 or y.shape[1] == 1 else [f"y{index}" for index in range(y.shape[1])])
    contract = TransferInputContract(tuple(source_order(resolver._dataset)), feature_names, tuple(targets), X.dtype.str, y.dtype.str)
    validate_transfer_input(X, y, contract)
    return contract


class _DagmlSelectedFoldEstimator:
    """Host estimator container using fold choices or weights computed by DAG-ML."""

    def __init__(self, fold_estimators: dict[str, Any], selected_fold: str | None = None,
                 weights: dict[str, float] | None = None) -> None:
        if selected_fold is not None and selected_fold not in fold_estimators:
            raise ValueError(f"selected stacking fold {selected_fold!r} has no captured estimator")
        if (selected_fold is None) == (weights is None):
            raise ValueError("stacking fold replay requires exactly one choice or weight vector")
        if weights is not None and (set(weights) != set(fold_estimators) or not np.isclose(sum(weights.values()), 1.0)):
            raise ValueError("stacking fold replay weights must cover every captured fold and sum to one")
        self.fold_estimators = dict(fold_estimators)
        self.selected_fold = selected_fold
        self.weights = dict(weights) if weights is not None else None

    def _predict(self, method: str, X: Any, kwargs: dict[str, Any]) -> Any:
        if self.selected_fold is not None:
            return getattr(self.fold_estimators[self.selected_fold], method)(X, **kwargs)
        assert self.weights is not None
        return sum(float(weight) * np.asarray(getattr(self.fold_estimators[fold], method)(X, **kwargs), dtype=float)
                   for fold, weight in self.weights.items())

    def predict(self, X: Any, **kwargs: Any) -> Any:
        return self._predict("predict", X, kwargs)

    def predict_proba(self, X: Any, **kwargs: Any) -> Any:
        return self._predict("predict_proba", X, kwargs)

    @property
    def classes_(self) -> Any:
        return self.fold_estimators[self.selected_fold or next(iter(self.fold_estimators))].classes_


class _FrozenTransform(TransformerMixin, BaseEstimator):
    """Keep a transform fitted by its own native task when the model fits."""

    def __init__(self, transformer: Any, fit_sample_ids: list[str] | None = None) -> None:
        self.transformer = transformer
        self.fit_sample_ids = fit_sample_ids
        self.fitted_ = True

    def fit(self, X: Any, y: Any = None, sample_weight: Any = None) -> _FrozenTransform:  # noqa: ARG002 - fitted upstream
        if sample_weight is not None:
            chain = self.transformer
            steps = [step for source in chain.source_steps for step in source] if chain.source_steps is not None else chain.steps
            if not steps or any(
                getattr(step, "_nirs4all_fit_influence", {}).get("fit_sample_ids") != self.fit_sample_ids
                or not np.array_equal(np.asarray(getattr(step, "_nirs4all_fit_influence", {}).get("row_weights")), sample_weight)
                for step in steps
            ):
                raise ValueError("frozen encoder does not attest the model's actual native weighted fit scope")
        return self

    def transform(self, X: Any) -> Any:
        return self.transformer.transform(X)


def _refuse_spread_values(name: str, X: np.ndarray, transformed: np.ndarray | None = None) -> None:
    """Refuse missing or infinite values that an n4m step spreads over a whole spectrum or to complete rows.

    A filter with a window keeps them near their place, and a later imputer can fill them. Savitzky-Golay is never refused,
    as in SDK 1.10.0: it can empty a spectrum with many gaps. A spectrum that was empty before the step loses nothing.
    An infinite value can also turn the others into zeros, as in an area normalization, so it is always refused.
    """
    if X.dtype == object:  # Numbers beside encoded words.
        X = X.astype(float)
    missing = ~np.isfinite(X).all(axis=1)
    if missing.any() and name != "n4m:preprocessing.derivatives.savitzky_golay":
        after = np.ones((len(X), 1), dtype=bool) if transformed is None else ~np.isfinite(transformed)
        if np.isinf(X).any() or after[np.isfinite(X).any(axis=1)].all(axis=1).any() or after[~missing].any():
            kind = "missing" if np.isnan(X).any() else "infinite"
            raise ValueError(
                f"{int(missing.sum())} of {len(X)} rows have {kind} values, and the step {name!r} spreads them over whole spectra. "
                "Put an imputer before this step, or use na_policy in DatasetConfigs."
            )


def transform_step(operator: Any, X: Any) -> np.ndarray:
    """The values of one fitted step. An n4m step refuses the missing values that it spreads."""
    values = np.asarray(operator.transform(X))
    if method := getattr(operator, "_method_id", None):
        _refuse_spread_values(f"n4m:{method}", np.asarray(X), values)
    return values


class _CoordinateTransform(TransformerMixin, BaseEstimator):
    """Adapt source-local cm⁻¹ coordinates to a host operator's fit units."""

    def __init__(self, transformer: Any, coordinates: tuple[str, ...], source_index: int = 0) -> None:
        self.transformer = transformer
        self.coordinates = coordinates
        self.source_index = source_index

    def fit(self, X: Any, y: Any = None) -> _CoordinateTransform:
        from n4m import roles

        from nirs4all.operators.transforms.concat import FeatureConcat

        from .steps import _needs_wavelength_injection

        needs_axis = _needs_wavelength_injection(self.transformer)
        if needs_axis and np.asarray(X).shape[1] != len(self.coordinates):
            raise ValueError("feature-axis coordinates no longer match the transformed feature width")
        targets = getattr(self.transformer, "target_wavelengths", None)
        if isinstance(targets, (list, tuple)) and targets and isinstance(targets[0], (list, tuple, np.ndarray)):
            if self.source_index >= len(targets):
                raise ValueError("Resampler target_wavelengths is missing a source grid")
            self.transformer.set_params(target_wavelengths=np.asarray(targets[self.source_index], dtype=float))
        wavelengths = np.asarray(self.coordinates, dtype=float)
        if getattr(self.transformer, "_requires_wavelengths", False) is True and not isinstance(self.transformer, FeatureConcat):
            # FeatureConcat passes cm⁻¹ to child wrappers, which choose their
            # own units. Strict physical operators use nm exactly once.
            wavelengths = 1e7 / wavelengths
        if isinstance(self.transformer, (roles.NativeTransformer, roles.NativeSelector)):
            from nirs4all_core import N4mRolePipeline

            from .methods_lane import native_params
            from .methods_operands import USED_METHODS_STEP, descending_grid

            unit = getattr(self.transformer, "axis_unit", None)
            if needs_axis and unit == "nm":
                wavelengths = 1e7 / wavelengths
            elif needs_axis and unit not in (None, "cm-1"):
                raise ValueError(f"Unsupported wavelength unit {unit!r}")
            self.n4m_step_ = f"n4m:{self.transformer._method_id}"
            step = {"class": self.n4m_step_, "params": native_params(self.transformer)}
            grid = getattr(self.transformer, "target_wavelengths", None)
            self.descending_ = grid is not None and descending_grid(wavelengths, grid)
            if self.descending_:
                X, wavelengths = X[:, ::-1], wavelengths[::-1]
            try:
                pipeline = N4mRolePipeline.fit_recipe({"pipeline": [step]}, X, y, axis=wavelengths if needs_axis else None)
                ((_, state, _),) = pipeline.pipeline.export_states()
                self.transformer = roles.NativeEstimator.from_n4me(state)
            except Exception:
                _refuse_spread_values(self.n4m_step_, X)
                raise
            USED_METHODS_STEP.set(True)
        else:
            from nirs4all.operators.base import SpectraTransformerMixin

            if isinstance(self.transformer, SpectraTransformerMixin):
                # A custom fit can consume the axis without storing it.
                self.wavelengths_ = wavelengths
            self.transformer.fit(X, y, wavelengths=wavelengths)
        return self

    def transform(self, X: Any) -> Any:
        if getattr(self, "descending_", False):
            X = X[:, ::-1]
        if hasattr(self, "wavelengths_"):
            return self.transformer.transform(X, wavelengths=self.wavelengths_)
        if not hasattr(self, "n4m_step_"):
            return self.transformer.transform(X)
        try:
            transformed = self.transformer.transform(X)
        except Exception:
            _refuse_spread_values(self.n4m_step_, X)
            raise
        _refuse_spread_values(self.n4m_step_, X, transformed)
        return transformed


def _feature_axes(task: dict[str, Any]) -> list[tuple[str, ...] | None] | None:
    """Read the core-attested source-axis contract in materialization order."""
    view = next((value for value in task.get("data_views", {}).values() if value.get("extra", {}).get("feature_axes")), None)
    if view is None:
        return None
    axes = view["extra"]["feature_axes"]
    source_index = view["extra"].get("source_index")
    if source_index:
        sources = [source for source, _ in sorted(source_index.items(), key=lambda item: item[1])]
    else:
        sources = list(axes)
    return [tuple(axes[source]) if source in axes else None for source in sources]


def _coordinate_chain(steps: list[Any], axes: list[tuple[str, ...] | None] | None, source_index: int = 0) -> list[Any]:
    """Prepare a source's required-coordinate transforms in pipeline order."""
    from n4m import roles

    from .methods_lane import _role
    from .steps import _needs_wavelength_injection

    if not axes:
        if any(_needs_wavelength_injection(step) for step in steps):
            raise ValueError("wavelength-aware transform requires feature-axis coordinates in the DAG-ML data binding")
        axes = [None] * (source_index + 1)
    if source_index >= len(axes):
        raise ValueError("feature-axis contract is missing a source")
    current = axes[source_index]
    prepared = []
    for step in steps:
        if current is None and _needs_wavelength_injection(step):
            raise ValueError(f"wavelength-aware transform requires coordinates for source {source_index}")
        role = _role(step)
        if _needs_wavelength_injection(step) or isinstance(role, (roles.NativeSelector, roles.NativeTransformer)):
            prepared.append(_CoordinateTransform(role if role is not None else step, current or (), source_index))
        else:
            prepared.append(step)
        current = _axis_after_step(step, current, source_index)
    return prepared


def _axis_after_step(step: Any, current: tuple[str, ...] | None, source_index: int) -> tuple[str, ...] | None:
    """Carry the owner's output coordinates in the host's canonical cm⁻¹ unit."""
    from n4m import roles

    if current is None or not isinstance(step, (roles.NativeTransformer, roles.NativeSelector)):
        return current

    from nirs4all.pipeline.config.component_serialization import _methods_descriptor

    # A fitted grid takes precedence. While preparing an unfitted chain
    # only an explicit output grid can supply coordinates for the next step.
    result = step.fit_result_ if hasattr(step, "n_features_in_") and step.input_requirements().get("axis") == "required" else {}
    targets = result.get("axis")
    if targets is None:
        targets = getattr(step, "target_wavelengths", None)
        if isinstance(targets, (list, tuple)) and targets and isinstance(targets[0], (list, tuple, np.ndarray)):
            targets = targets[source_index]
    if targets is not None and len(targets):
        grid = np.asarray(targets, dtype=float).ravel()
        if getattr(step, "axis_unit", None) == "nm":
            grid = 1e7 / grid
        return tuple(str(value) for value in grid)
    if isinstance(step, roles.NativeSelector) and getattr(step, "n_features_in_", None) == len(current):
        return tuple(current[index] for index in step.get_support(indices=True))
    descriptor = _methods_descriptor(step)
    return current if descriptor and "column_aligned" in descriptor["capabilities"] else None


def _fixed_block_width(block: Any) -> int:
    """Return the existing dense width or the fixed channel width of a ragged block."""
    shape = np.shape(block)
    if len(shape) < 2:
        raise ValueError(f"feature block requires a sample and feature axis, got {shape}")
    if shape[1] is not None:
        return int(shape[1])
    fixed_axes = [size for size in shape[2:] if size is not None]
    if not fixed_axes:
        raise ValueError(f"ragged feature block requires at least one fixed non-sample axis, got {shape}")
    return int(np.prod(fixed_axes))


class _FittedXChain:
    """Host-owned state behind the transform node's native data output handle."""

    def __init__(
        self, steps: list[Any] | None = None, *,
        source_steps: list[list[Any]] | None = None,
        source_widths: tuple[int, ...] | None = None,
        feature_axes: list[tuple[str, ...] | None] | None = None,
    ) -> None:
        self.steps = steps or []
        self.source_steps = source_steps
        self.source_widths = source_widths
        self.feature_axes = feature_axes

    def for_source(self, index: int) -> _FittedXChain:
        if self.source_steps is None:
            raise ValueError("fitted X chain has no source-scoped operators")
        return _FittedXChain(list(self.source_steps[index]), feature_axes=[self.feature_axes[index]] if self.feature_axes else None)

    def transform_blocks(self, blocks: list[Any]) -> list[np.ndarray]:
        if self.source_steps is None or len(blocks) != len(self.source_steps):
            raise ValueError("fitted X chain received an incompatible source layout")
        transformed = []
        for block, steps in zip(blocks, self.source_steps, strict=True):
            out = block
            for transformer in steps:
                out = np.asarray(dense_transform(transformer, out))
            transformed.append(np.asarray(out))
        return transformed

    def transform(self, X: Any) -> Any:
        if self.source_steps is not None and len(self.source_steps) == 1:
            return self.transform_blocks([X])[0]
        if self.source_steps is not None:
            raw = np.asarray(X)
            widths = self.source_widths
            if widths is None or raw.ndim != 2 or raw.shape[1] != sum(widths):
                raise ValueError("fitted X chain requires its original source layout")
            blocks = list(np.split(raw, np.cumsum(widths)[:-1], axis=1))
            return np.hstack(self.transform_blocks(blocks))
        for transformer in self.steps:
            X = dense_transform(transformer, X)
        return X


class _PartitionedXChain:
    """Fitted branch payload behind a native feature-join data handle."""

    def __init__(self, branches: list[tuple[dict[str, Any], _FittedXChain]]) -> None:
        if not branches:
            raise ValueError("partition feature join requires a fitted branch")
        self.branches = branches

    def metadata_key(self) -> str:
        keys = {key for selector, _ in self.branches for key in (selector.get("metadata") or {})}
        if len(keys) != 1 or any(set(selector.get("metadata") or {}) != keys for selector, _ in self.branches):
            raise ValueError("feature-join replay requires one shared metadata partition key")
        return cast(str, next(iter(keys)))

    def transform_ids(
        self, X: np.ndarray, sample_ids: list[str], sample_metadata: dict[str, dict[str, Any]],
    ) -> np.ndarray:
        """Restore branch rows in requested sample-id order without positional joining."""
        X = np.asarray(X)
        if X.ndim != 2 or len(X) != len(sample_ids) or len(set(sample_ids)) != len(sample_ids):
            raise ValueError("partition feature join requires a 2D matrix with unique sample IDs")
        output: np.ndarray | None = None
        assigned = np.zeros(len(sample_ids), dtype=bool)
        for selector, chain in self.branches:
            positions = [index for index, sample_id in enumerate(sample_ids) if _branch_view_keep(sample_id, selector, sample_metadata)]
            if not positions:
                continue
            if np.any(assigned[positions]):
                raise ValueError("partition feature join assigned a sample to multiple branches")
            values = np.asarray(chain.transform(X[positions]))
            if values.ndim != 2 or len(values) != len(positions):
                raise ValueError("partition feature join branch changed its sample count")
            if output is None:
                output = np.empty((len(sample_ids), values.shape[1]), dtype=values.dtype)
            elif values.shape[1] != output.shape[1]:
                raise ValueError("partition feature join branches produced different feature widths")
            elif not np.can_cast(values.dtype, output.dtype):
                output = output.astype(np.result_type(values, output))
            output[positions] = values
            assigned[positions] = True
        if not np.all(assigned):
            missing = [sample_ids[index] for index in np.flatnonzero(~assigned)]
            raise ValueError(f"partition feature join has no branch for sample IDs {missing!r}")
        assert output is not None
        return output


class _DuplicatedXChain:
    """Fitted full-sample branch transforms joined in native input-port order."""

    def __init__(self, branches: list[_FittedXChain]) -> None:
        if len(branches) < 2:
            raise ValueError("duplication feature join requires at least two fitted branches")
        self.branches = branches

    def transform_ids(
        self, X: np.ndarray, sample_ids: list[str], sample_metadata: dict[str, dict[str, Any]] | None = None,
    ) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 2 or len(X) != len(sample_ids) or len(set(sample_ids)) != len(sample_ids):
            raise ValueError("duplication feature join requires a 2D matrix with unique sample IDs")
        blocks = [np.asarray(branch.transform(X)) for branch in self.branches]
        if any(block.ndim != 2 or len(block) != len(sample_ids) for block in blocks):
            raise ValueError("duplication feature join branch changed its sample count")
        return np.hstack(blocks)


class _FixedWidthBranch:
    """Reserve component slots separately for each source at a mixed feature port."""

    def __init__(self, chain: _FittedXChain, width: int) -> None:
        self.chain = chain
        self.width = width

    def transform(self, X: Any) -> np.ndarray:
        if self.chain.source_steps is None:
            blocks = [self.chain.transform(X)]
        else:
            widths = self.chain.source_widths
            if widths is None or X.shape[1] != sum(widths):
                raise ValueError("Mixed feature branch requires its fitted source layout")
            blocks = self.chain.transform_blocks(list(np.split(X, np.cumsum(widths)[:-1], axis=1)))
        if any(block.shape[1] > self.width for block in blocks):
            raise ValueError("Mixed feature branch exceeds its declared per-source width")
        return np.hstack([np.pad(block, ((0, 0), (0, self.width - block.shape[1]))) for block in blocks])


class _PredictionFeatureChain:
    """Opaque data-edge payload for a native, identity-keyed prediction matrix."""

    # Existing serialized joins place prediction columns first.
    features_first = False

    def __init__(self, primary: dict[str, Any], off_fold: dict[str, Any] | None = None) -> None:
        self.branches: list[Any] = []
        self.feature_steps: list[dict[str, Any]] = []
        self.columns = tuple(primary["columns"])
        self.rows: dict[str, np.ndarray] = {}
        for matrix in (primary, off_fold):
            if matrix is None:
                continue
            if tuple(matrix["columns"]) != self.columns:
                raise ValueError("prediction feature join changed column order between fit and predict")
            values = np.asarray(matrix["values"], dtype=float)
            ids = matrix["sample_ids"]
            if values.ndim != 2 or values.shape != (len(ids), len(self.columns)):
                raise ValueError("prediction feature join received a malformed native matrix")
            for sample_id, row in zip(ids, values, strict=True):
                if sample_id in self.rows:
                    raise ValueError(f"prediction feature join repeated sample {sample_id!r}")
                self.rows[sample_id] = row

    def with_features(self, branches: list[Any]) -> _PredictionFeatureChain:
        """Return the same prediction columns after the columns of these fitted branches."""
        joined = copy.copy(self)
        joined.branches, joined.features_first = branches, True
        return joined

    def fit_features(self, X: np.ndarray, y: np.ndarray, widths: list[int] | None = None) -> _PredictionFeatureChain:
        """Learn the declared branch features on the training rows of one model fit, for each source of these widths."""
        from .run_paths import DuplicationBranchMergeTransformer

        features: Any = DuplicationBranchMergeTransformer(self.feature_steps)
        if widths is not None:
            (features,) = by_source([features], widths)
        return self.with_features([features.fit(X, y)])

    def transform_ids(
        self, X: np.ndarray, sample_ids: list[str], sample_metadata: dict[str, dict[str, Any]] | None = None,
    ) -> np.ndarray:
        if len(X) != len(sample_ids) or len(set(sample_ids)) != len(sample_ids):
            raise ValueError("prediction feature join requires unique aligned sample IDs")
        try:
            predictions = np.stack([self.rows[sample_id] for sample_id in sample_ids])
        except KeyError as error:
            raise ValueError(f"prediction feature join has no attested row for {error.args[0]!r}") from error
        if not self.branches:
            return predictions
        features = [chain.transform(X) for chain in self.branches]
        return np.hstack([*features, predictions] if self.features_first else [predictions, *features])


class _PartitionJoinedEstimator:
    """Archive-safe fitted model whose feature routing requires metadata."""

    def __init__(self, estimator: Any, chain: _PartitionedXChain, metadata_key: str) -> None:
        self.estimator = estimator
        self.chain = chain
        self.metadata_key = metadata_key

    def __sklearn_tags__(self) -> Any:
        """Expose the fitted task through metadata-based routing."""
        from sklearn.utils import get_tags

        return get_tags(self.estimator)

    def predict(self, X: Any) -> np.ndarray:
        raise ValueError(f"metadata column {self.metadata_key!r} is required for feature-join replay")

    def predict_with_metadata(self, X: Any, metadata: dict[str, Any]) -> np.ndarray:
        values = metadata.get(self.metadata_key)
        if values is None or len(values) != len(X):
            raise ValueError(f"feature-join replay requires {self.metadata_key!r} for every input row")
        sample_ids = [f"replay:{index}" for index in range(len(X))]
        by_sample = {sample_id: {self.metadata_key: str(value)} for sample_id, value in zip(sample_ids, values, strict=True)}
        return np.asarray(self.estimator.predict(self.chain.transform_ids(np.asarray(X), sample_ids, by_sample)))

    def predict_with_ids(self, X: Any, sample_ids: list[str], sample_metadata: dict[str, dict[str, Any]]) -> np.ndarray:
        return np.asarray(self.estimator.predict(self.chain.transform_ids(np.asarray(X), sample_ids, sample_metadata)))


class _DuplicationJoinedEstimator:
    """Archive-safe estimator with the exact fitted native branch feature join."""

    def __init__(self, estimator: Any, chain: _DuplicatedXChain) -> None:
        self.estimator = estimator
        self.chain = chain

    def __sklearn_tags__(self) -> Any:
        """Expose the fitted task through the duplicated feature join."""
        from sklearn.utils import get_tags

        return get_tags(self.estimator)

    def predict(self, X: Any) -> np.ndarray:
        X = np.asarray(X)
        ids = [f"replay:{index}" for index in range(len(X))]
        return np.asarray(self.estimator.predict(self.chain.transform_ids(X, ids)))


def _fitted_x_path(handle: int) -> Path | None:
    directory = os.environ.get("N4A_DAGML_FITTED_X_DIR")
    return Path(directory) / f"{handle}.joblib" if directory else None


def _persist_fitted_x(handle: int, chain: _FittedXChain | _PartitionedXChain | _DuplicatedXChain | _PredictionFeatureChain) -> None:
    """Transfer a fitted data-edge payload between controller-specific CLI workers."""
    path = _fitted_x_path(handle)
    if path is None:
        return
    import joblib

    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f"{handle}.", suffix=".joblib", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(chain, temporary_path, compress=3)
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _framework_name(estimator: Any) -> str | None:
    """Return the optional accelerator framework used by an estimator."""

    if hasattr(estimator, "steps") and estimator.steps:
        estimator = estimator.steps[-1][1]
    declared = str(getattr(estimator, "framework", "")).lower()
    if declared in {"torch", "pytorch", "tensorflow", "keras", "jax"}:
        return "pytorch" if declared == "torch" else "tensorflow" if declared == "keras" else declared
    modules = {
        str(getattr(base, "__module__", "")).lower()
        for base in getattr(type(estimator), "__mro__", (type(estimator),))
    }
    if any(module == "torch" or module.startswith("torch.") for module in modules):
        return "pytorch"
    if any(module in {"tensorflow", "keras"} or module.startswith(("tensorflow.", "keras.")) for module in modules):
        return "tensorflow"
    if any(module == "jax" or module.startswith(("jax.", "flax.")) for module in modules):
        return "jax"
    return None


@contextmanager
def _gpu_device_scope(task: dict[str, Any], estimator: Any):
    """Bind framework work to the CUDA device allocated on this ``NodeTask``."""

    devices = ((task.get("resources") or {}).get("gpu_devices") or [])
    if not devices:
        yield
        return
    if len(devices) != 1:
        raise ValueError("nirs4all host model tasks currently require exactly one gpu_devices entry")
    device = devices[0]
    if not isinstance(device, str) or not device.startswith("cuda:") or not device[5:].isdigit():
        raise ValueError("nirs4all host model tasks require a CUDA device such as 'cuda:0'")
    device_index = int(device[5:])
    framework = _framework_name(estimator)
    if framework == "pytorch":
        import torch

        if not torch.cuda.is_available() or device_index >= torch.cuda.device_count():
            raise RuntimeError(f"requested DAG-ML GPU {device!r} is unavailable to PyTorch")
        torch.cuda.set_device(device_index)
        with torch.cuda.device(device_index):
            yield
        return
    if framework == "tensorflow":
        import tensorflow as tf

        gpus = tf.config.list_logical_devices("GPU")
        if device_index >= len(gpus):
            raise RuntimeError(f"requested DAG-ML GPU {device!r} is unavailable to TensorFlow")
        with tf.device(f"/GPU:{device_index}"):
            yield
        return
    if framework == "jax":
        import jax

        gpus = jax.devices("gpu")
        if device_index >= len(gpus):
            raise RuntimeError(f"requested DAG-ML GPU {device!r} is unavailable to JAX")
        with jax.default_device(gpus[device_index]):
            yield
        return
    yield


def _is_multi_block_model(model: Any) -> bool:
    """Check the host model type or the generated block operand contract."""
    from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor

    from .methods_operands import requires_blocks

    return isinstance(model, (MultimodalRegressor, MultimodalClassifier)) or requires_blocks(model)


class _MultiBlockEstimator:
    """Fit a multi-block model on a LIST of per-source blocks, applying the X-chain PER BLOCK (S5).

    INTERMEDIATE fusion = each source's per-block preprocessing runs first, then the multi-block model
    fuses the transformed blocks. The upstream X-transform chain (e.g. SNV) is a stateful sklearn
    transformer; for early fusion (concat) one chain fits the whole matrix, but for intermediate fusion
    each block gets its OWN cloned chain fit on THAT block's fold-train rows — a block's train statistics
    never touch another block (and never its own validation rows, since the chain is fit inside the
    fold's train materialization, exactly like the single-block estimator). The fitted per-block chains
    + the fitted model travel together through the REFIT→PREDICT artifact handle.

    LEAKAGE: identical fold/holdout discipline as the single-block path — every per-block transform is
    a per-fold fit on fold-train only; block alignment across sources stays identity-keyed (the resolver
    delivers sample-aligned blocks). The model's own block weights are part of the fitted artifact.
    """

    def __init__(
        self, model: Any, chain_template: list[Any], source_names: tuple[str, ...] | None = None,
        source_chain_templates: list[list[Any]] | None = None,
    ) -> None:
        self._model = model
        self.source_names = source_names
        # The routed upstream X-transform operators in furthest-upstream-first order. One independent
        # clone of every step is fit per block at fit time (the block count is only known then). Applied
        # as a bare transform sequence (NOT a sklearn Pipeline): a transforms-only Pipeline has no final
        # estimator, so its ``check_is_fitted`` would reject ``transform`` for a stateless transformer
        # like SNV — applying the steps directly matches the operator's own fit/transform contract.
        self._chain_template = chain_template
        self._source_chain_templates = source_chain_templates
        self._block_chains: list[list[Any]] = []

    @property
    def _estimator_type(self) -> str | None:
        """Expose model identity to sklearn's attribute-based estimator checks."""
        return cast(str | None, getattr(self._model, "_estimator_type", None))

    def __sklearn_tags__(self) -> Any:
        """Preserve classifier/regressor identity through the runtime wrapper."""
        from sklearn.utils import get_tags

        return get_tags(self._model)

    def _fit_transform_block(self, steps: list[Any], block: Any, y: Any, sample_weight: Any = None) -> Any:
        from nirs4all.controllers.transforms.transformer import TransformerMixinController

        out = block
        for step in steps:
            target = (y,) if TransformerMixinController._uses_y(step) else ()
            if sample_weight is None:
                out = np.asarray(normalize_transform_output(step.fit_transform(out, *target), type(step).__name__))
            else:
                from .experimental_units import weighted_fit_kwargs

                step.fit(out, *target, **weighted_fit_kwargs(step, sample_weight))
                out = np.asarray(dense_transform(step, out))
        return out

    @staticmethod
    def _transform_block(steps: list[Any], block: Any) -> Any:
        out = block
        for step in steps:
            out = np.asarray(dense_transform(step, out))
        return out

    def _source_options(self, source_masks: dict[str, np.ndarray] | None) -> dict[str, Any]:
        if source_masks is None:
            return {}
        if self.source_names is None or self._chain_template or self._source_chain_templates:
            raise ValueError("partial modalities require encoders inside a multimodal model with an explicit missing_source_policy")
        return {"source_masks": source_masks}

    def fit(
        self, blocks: list[Any], y: Any, *, target_mask: np.ndarray | None = None,
        source_masks: dict[str, np.ndarray] | None = None, sample_weight: Any = None,
    ) -> _MultiBlockEstimator:
        from sklearn.base import clone

        options = self._source_options(source_masks)
        if target_mask is not None:
            options["target_mask"] = target_mask
        if sample_weight is not None:
            options["sample_weight"] = sample_weight
        self._source_widths = tuple(_fixed_block_width(block) for block in blocks)
        templates = self._source_chain_templates or [self._chain_template for _ in blocks]
        self._block_chains = [[clone(step) for step in chain] for chain in templates]
        if sample_weight is not None and np.asarray(sample_weight).ndim != 1 and any(self._block_chains):
            raise ValueError("per-target weighted encoders must live inside the public multimodal model")
        transformed = [self._fit_transform_block(steps, block, y, sample_weight) for steps, block in zip(self._block_chains, blocks, strict=True)]
        from .methods_operands import fit_encoded_blocks

        self._model = fit_encoded_blocks(self._model, transformed, y, **options)
        return self

    def _restore_blocks(self, blocks: list[Any] | np.ndarray) -> list[Any]:
        widths = getattr(self, "_source_widths", None)
        if isinstance(blocks, list) and len(blocks) == 1 and widths is not None and len(widths) > 1:
            blocks = np.asarray(blocks[0])
        if isinstance(blocks, np.ndarray):
            if widths is None or blocks.ndim != 2 or blocks.shape[1] != sum(widths):
                raise ValueError("multi-block replay requires the fitted source layout and matching feature count")
            return list(np.split(blocks, np.cumsum(widths)[:-1], axis=1))
        if widths is not None and len(blocks) != len(widths):
            raise ValueError("multi-block replay received an incompatible source count")
        return blocks

    def predict(self, blocks: list[Any] | np.ndarray, *, source_masks: dict[str, np.ndarray] | None = None) -> np.ndarray:
        options = self._source_options(source_masks)
        blocks = self._restore_blocks(blocks)
        transformed = [self._transform_block(steps, block) for steps, block in zip(self._block_chains, blocks, strict=True)]
        from .methods_operands import requires_blocks

        values = np.hstack(transformed) if requires_blocks(self._model) else transformed
        return np.asarray(self._model.predict(values, **options))

    @property
    def classes_(self) -> np.ndarray:
        """Expose the fitted classifier's probability-column order."""
        return np.asarray(self._model.classes_)

    @available_if(lambda self: hasattr(self._model, "predict_proba"))
    def predict_proba(self, blocks: list[Any] | np.ndarray, *, source_masks: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Apply the same captured source transforms before probability inference."""
        options = self._source_options(source_masks)
        blocks = self._restore_blocks(blocks)
        transformed = [self._transform_block(steps, block) for steps, block in zip(self._block_chains, blocks, strict=True)]
        from .methods_operands import requires_blocks

        values = np.hstack(transformed) if requires_blocks(self._model) else transformed
        return np.asarray(self._model.predict_proba(values, **options))


class _SourceConcatEstimator:
    """Fit per-source transform chains, hstack their outputs, then fit one model.

    This represents legacy ``by_source`` preprocessing + ``merge: concat`` for both supported forms:
    a shared X-chain cloned once per source, or distinct per-source chains carried by model metadata.
    """

    def __init__(
        self,
        model: Any,
        source_chain_templates: list[list[Any]] | None = None,
        *,
        shared_chain_template: list[Any] | None = None,
        preserve_legacy_sources_after_merge: bool = False,
    ) -> None:
        if source_chain_templates is None and shared_chain_template is None:
            raise ValueError("source concat requires either per-source chains or a shared chain template")
        self._model = model
        self._source_chain_templates = source_chain_templates
        self._shared_chain_template = shared_chain_template
        self._preserve_legacy_sources_after_merge = preserve_legacy_sources_after_merge
        self._source_chains: list[list[Any]] = []

    def __sklearn_tags__(self) -> Any:
        """Expose the fitted task through source concatenation."""
        from sklearn.utils import get_tags

        return get_tags(self._model)

    @staticmethod
    def _fit_transform_chain(steps: list[Any], block: Any, y: Any) -> np.ndarray:
        out = block
        for step in steps:
            out = np.asarray(SpectralTransform(step).fit_transform(out, y))
        return np.asarray(out)

    @staticmethod
    def _transform_chain(steps: list[Any], block: Any) -> np.ndarray:
        out = block
        for step in steps:
            out = np.asarray(dense_transform(step, out))
        return np.asarray(out)

    @staticmethod
    def _hstack(blocks: list[np.ndarray]) -> np.ndarray:
        if not blocks:
            raise ValueError("by_source concat received no source blocks")
        return np.hstack([np.asarray(block) for block in blocks])

    def _templates_for(self, blocks: list[Any]) -> list[list[Any]]:
        if self._source_chain_templates is not None:
            return self._source_chain_templates
        return [list(self._shared_chain_template or []) for _block in blocks]

    def _assemble_blocks(self, blocks: list[np.ndarray]) -> np.ndarray:
        merged = self._hstack(blocks)
        if not self._preserve_legacy_sources_after_merge:
            return merged
        # Historical archives can retain the old source-duplication layout.
        # New source-concat runs keep only the merged source and leave this flag false.
        return self._hstack([merged, *blocks[1:]])

    def fit(self, blocks: list[Any], y: Any) -> _SourceConcatEstimator:
        from sklearn.base import clone

        source_chain_templates = self._templates_for(blocks)
        if len(blocks) != len(source_chain_templates):
            raise ValueError(f"by_source concat received {len(blocks)} blocks for {len(source_chain_templates)} source chain(s)")
        self._source_widths = tuple(_fixed_block_width(block) for block in blocks)
        self._source_chains = [[clone(step) for step in chain] for chain in source_chain_templates]
        transformed = [self._fit_transform_chain(steps, block, y) for steps, block in zip(self._source_chains, blocks, strict=True)]
        self._model.fit(self._assemble_blocks(transformed), y)
        return self

    def _joined(self, blocks: list[Any] | np.ndarray) -> np.ndarray:
        """Apply the fitted source chains and join their outputs."""
        if isinstance(blocks, np.ndarray):
            # General archive replay supplies the original sources in one flat matrix.
            # Restore only the layout captured at fit time; never guess equal widths.
            widths = getattr(self, "_source_widths", None)
            if widths is None or blocks.ndim != 2 or blocks.shape[1] != sum(widths):
                raise ValueError("by_source concat replay requires the fitted source layout and matching feature count")
            blocks = list(np.split(blocks, np.cumsum(widths)[:-1], axis=1))
        if len(blocks) != len(self._source_chains):
            raise ValueError(f"by_source concat predict received {len(blocks)} blocks for {len(self._source_chains)} fitted source chain(s)")
        return self._assemble_blocks([self._transform_chain(steps, block) for steps, block in zip(self._source_chains, blocks, strict=True)])

    def predict(self, blocks: list[Any] | np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict(self._joined(blocks)))

    @property
    def classes_(self) -> np.ndarray:
        """Expose the fitted classifier's probability-column order."""
        return np.asarray(self._model.classes_)

    @available_if(lambda self: hasattr(self._model, "predict_proba"))
    def predict_proba(self, blocks: list[Any] | np.ndarray) -> np.ndarray:
        """Return the model's class probabilities on the joined sources."""
        return np.asarray(self._model.predict_proba(self._joined(blocks)))


def _source_index(node: dict[str, Any]) -> int | None:
    """The ``source_index`` a by_source branch model is bound to (S4), or ``None`` for any other node.

    A by_source separation branch fans out one model node PER SOURCE, each carrying
    ``metadata.source_index`` so the node materializes only that ONE source's feature block (a
    feature-axis selection, all samples) instead of the early-fusion concat — late fusion by source.
    Read from the compiled graph node (available in every phase, so PREDICT selects the same source
    its REFIT model was fit on). Absent for single-source / duplication / separation-by-metadata nodes.
    """
    value = (node.get("metadata") or {}).get("source_index")
    return int(value) if value is not None else None


def _source_concat_chains(node: dict[str, Any]) -> list[list[Any]] | None:
    """Per-source preprocessing chains carried by a distinct-preproc concat model node."""
    spec = (node.get("metadata") or {}).get("source_concat_preprocessing")
    if spec is None:
        return None
    sources = spec.get("sources") if isinstance(spec, dict) else None
    if not isinstance(sources, list):
        raise ValueError("source_concat_preprocessing metadata is missing sources")
    chains: list[list[Any]] = []
    for expected_index, source in enumerate(sources):
        if not isinstance(source, dict):
            raise ValueError("source_concat_preprocessing source entry is not a dict")
        source_index = int(source.get("source_index", expected_index))
        if source_index != expected_index:
            raise ValueError(
                f"source_concat_preprocessing source_index {source_index} is out of order; expected {expected_index}"
            )
        steps = source.get("steps") or []
        if not isinstance(steps, list):
            raise ValueError("source_concat_preprocessing source steps are not a list")
        chains.append([route_graph_node(step) for step in steps])
    return chains


def _source_concat_preserve_legacy_sources(node: dict[str, Any]) -> bool:
    """Whether source-concat should preserve non-zero sources after replacing source 0."""
    spec = (node.get("metadata") or {}).get("source_concat_preprocessing")
    return isinstance(spec, dict) and bool(spec.get("preserve_legacy_sources_after_merge"))


def _view_by_partition(task: dict[str, Any], partition: str) -> dict[str, Any] | None:
    for view in task.get("data_views", {}).values():
        if view.get("partition") == partition:
            return cast("dict[str, Any]", view)
    return None


def _sample_ids(view: dict[str, Any] | None, *, allow_empty: bool = False) -> list[str]:
    if view is None:
        raise ValueError("data view is missing")
    ids = view.get("sample_ids")
    if not ids and not allow_empty:
        raise ValueError("data view is missing sample_ids")
    return list(ids or [])


def _branch_view_keep(sample_id: str, selector: dict[str, Any], sample_metadata: dict[str, dict[str, Any]]) -> bool:
    """Whether ``sample_id`` matches a branch view selector (by_metadata equality / by_tag membership)."""
    meta = sample_metadata.get(sample_id, {})
    for key, value in (selector.get("metadata") or {}).items():
        if meta.get(key) != value:
            return False
    tags = selector.get("tags") or []
    return not (tags and not (set(tags) & set(meta.get("__tags__", []))))


def _filter_by_branch_view(view: dict[str, Any] | None, sample_metadata: dict[str, dict[str, Any]] | None) -> None:
    """Restrict a data view's ``sample_ids`` to those matching its ``branch_view`` selector, in place.

    A separation-branch fan-out gives each per-partition model node a ``branch_view`` selector
    (``{"metadata": {key: value}}`` / ``{"tags": [...]}``), but the runtime delivers the FULL
    fold's sample_ids — the host data provider is expected to apply the selector. The process
    adapter applies it here, using a ``sample_id → metadata`` map, so each branch model fits and
    predicts ONLY its partition (else every branch covers the full fold → the native concat-merge
    handler rejects the overlap). A no-op when the view carries no ``branch_view``.
    """
    if view is None or sample_metadata is None:
        return
    branch_view = view.get("branch_view")
    if not branch_view:
        return
    selector = branch_view.get("selector") or {}
    view["sample_ids"] = [sample_id for sample_id in (view.get("sample_ids") or []) if _branch_view_keep(sample_id, selector, sample_metadata)]


def _branch_selector(task: dict[str, Any]) -> dict[str, Any] | None:
    """The branch_view selector shared by this task's data views (None for a non-branch node)."""
    for view in task.get("data_views", {}).values():
        branch_view = view.get("branch_view")
        if branch_view:
            return cast("dict[str, Any]", branch_view.get("selector") or {})
    return None


def _variant_overrides(task: dict[str, Any], node_id: str) -> dict[str, Any]:
    """Collect per-node generated param overrides from the task's variant, if any."""
    overrides: dict[str, Any] = {}
    variant = task.get("variant")
    if variant is None:
        return overrides
    for choice in variant.get("choices", {}).values():
        for override in choice.get("param_overrides", []):
            if override.get("node_id") == node_id:
                overrides.update(override.get("params", {}))
    return overrides


def _refit_model_params(task: dict[str, Any], node_id: str, selected: dict[str, Any]) -> dict[str, Any]:
    """Keep the variant and model choices applied to this specific REFIT."""
    from .host_finetune import split_trial_fit_overrides
    from .operator_parameters import encode_constructor_value

    variant, _ = split_trial_fit_overrides(_variant_overrides(task, node_id))
    # Variant values are already encoded by the compiler adapter. The
    # optimizer returns constructor values, including NumPy scalar types.
    return {**variant, **{key: encode_constructor_value(value) for key, value in selected.items()}}


def _train_predict_ids(task: dict[str, Any], sample_metadata: dict[str, dict[str, Any]] | None = None) -> tuple[list[str], list[str]]:
    """(train_sample_ids, predict_sample_ids) for the task's phase, by partition.

    Each view's sample_ids are first restricted to its ``branch_view`` selector (a no-op for a
    non-branch node), so a separation-branch model fits/predicts only its partition.
    """
    phase = task["phase"]
    # A branch (fanned) node carries a branch_view: after filtering, a partition can be empty for a
    # given fold (e.g. a small group has no validation sample in one fold), which is legitimate — emit
    # empty predictions for that scope. A non-branch node with an empty fold is a real error.
    is_branch = _branch_selector(task) is not None
    if phase == "FIT_CV":
        train_view, val_view = _view_by_partition(task, "fold_train"), _view_by_partition(task, "fold_validation")
        _filter_by_branch_view(train_view, sample_metadata)
        _filter_by_branch_view(val_view, sample_metadata)
        return _sample_ids(train_view, allow_empty=is_branch), _sample_ids(val_view, allow_empty=is_branch)
    if phase == "REFIT":
        train_view = _view_by_partition(task, "full_train")
        _filter_by_branch_view(train_view, sample_metadata)
        train = _sample_ids(train_view, allow_empty=is_branch)
        return train, train
    if phase == "PREDICT":
        predict_view = _view_by_partition(task, "predict")
        _filter_by_branch_view(predict_view, sample_metadata)
        return [], _sample_ids(predict_view)
    raise ValueError(f"unsupported phase {phase!r}")


def _artifact_id(node_id: str, variant_label: str) -> str:
    return f"artifact:{node_id}:nirs4all:refit:{variant_label}"


def _upstream_x_chain(node_id: str, edges: list[dict[str, Any]] | None) -> list[str]:
    """Resolve the model's linear feature input path in the compiled graph."""
    incoming = {
        edge["target"]["node_id"]: edge["source"]["node_id"] for edge in edges or []
        if edge["target"]["port_name"] in {"x", "x_original"} and edge["contract"]["kind"] == "data"
    }
    return _ordered_sources(node_id, incoming)


def _ordered_sources(node_id: str, incoming: dict[str, str]) -> list[str]:
    """Read an acyclic chain of input ports, starting at its first operator."""
    chain: list[str] = []
    current = incoming.get(node_id)
    while current is not None:
        chain.append(current)
        current = incoming.get(current)
    chain.reverse()
    return chain


def bind_target_inputs(
    nodes: dict[str, dict[str, Any]], graph: Mapping[str, Any],
) -> Callable[[dict[str, Any]], tuple[dict[str, Any], ...]]:
    """Bind the compiled target input of each controller once per graph."""
    incoming: dict[str, str] = {}
    for edge in graph.get("edges", []):
        if edge["target"]["port_name"] != "y" or edge["contract"]["kind"] != "target":
            continue
        destination, source = edge["target"]["node_id"], edge["source"]["node_id"]
        if destination in incoming or nodes[source]["kind"] != "y_transform":
            raise ValueError("A model target requires a single upstream path of target transformers")
        incoming[destination] = source
    paths = {
        key: tuple(nodes[source] for source in _ordered_sources(key, incoming))
        for key in incoming if nodes[key]["kind"] in {"model", "tuner"}
    }
    return lambda task: paths.get(task["node_plan"]["node_id"], ())


def _target_operators(task: dict[str, Any], nodes: Sequence[dict[str, Any]]) -> list[Any]:
    """Bind the concrete operators selected by DAG for this model and variant."""
    if not nodes:
        return []
    steps = [route_graph_node(node, variant_overrides=_variant_overrides(task, node["id"])) for node in nodes]
    if len(steps) > 1:
        from .errors import DagMlUnsupported
        from .target_capture import has_categorical_target_output

        for step in steps:
            if has_categorical_target_output(step) or not callable(getattr(step, "inverse_transform", None)):
                raise DagMlUnsupported("A composed target path requires invertible numeric transformers")
    return steps


def _stable_handle(value: str) -> int:
    return int.from_bytes(hashlib.blake2b(value.encode(), digest_size=8).digest(), "big") & 0x7FFFFFFFFFFFFFFF


def _output_handles(task: dict[str, Any], handle: int) -> dict[str, Any]:
    """Output port handles by node kind (model→out+oof, join→out+prediction, else out+x_out)."""
    controller_id = task["node_plan"]["controller_id"]
    kind = task["node_plan"].get("kind")
    outputs = {"out": {"handle": handle, "kind": "data", "owner_controller": controller_id}}
    if kind in ("model", "tuner"):
        outputs["oof"] = {"handle": handle, "kind": "prediction", "owner_controller": controller_id}
    elif kind == "prediction_join" and task.get("prediction_feature_matrix") is not None:
        outputs["x_out"] = {"handle": handle, "kind": "data", "owner_controller": controller_id}
    elif kind == "prediction_join":
        outputs["prediction"] = {"handle": handle, "kind": "prediction", "owner_controller": controller_id}
    else:
        outputs["x_out"] = {"handle": handle, "kind": "data", "owner_controller": controller_id}
    return outputs


def _build_result(task: dict[str, Any], predictions: list[dict[str, Any]], artifacts: list[dict[str, Any]], artifact_handles: dict[str, Any], regression_targets: list[dict[str, Any]] | None = None, classification_probabilities: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Assemble the schema-complete ``NodeResult`` the runtime validates (outputs + full lineage).

    ``regression_targets`` (the real ``y_true`` for the predicted samples) lets dag-ml score the
    predictions natively into the bundle's ScoreSet — emitted only when we predict labelled samples.
    """
    node_plan = task["node_plan"]
    node_id = node_plan["node_id"]
    phase = task["phase"]
    variant_label = task.get("variant_id") or "base"
    fold_label = task.get("fold_id") or "nofold"
    lineage_id = f"lineage:{node_id}:{phase}:{variant_label}:{fold_label}"
    if len(lineage_id.encode("utf-8")) > 128:
        # Keep complete signed identities in the lineage fields; only its
        # opaque record key must fit the native identifier byte limit.
        identity = json.dumps([task["run_id"], node_id, phase, variant_label, fold_label], separators=(",", ":"))
        lineage_id = "lineage:" + hashlib.sha256(identity.encode("utf-8")).hexdigest()
    metrics = {"nirs4all_adapter": 1.0}
    if predictions and predictions[0]["values"]:
        flat = [row[0] for row in predictions[0]["values"]]
        metrics["prediction_mean"] = float(sum(flat) / len(flat))
    unsafe_flags = sorted({
        flag
        for view in task.get("data_views", {}).values()
        for flag in (view.get("extra", {}).get("unsafe_flags") or [])
    })
    outputs = _output_handles(task, _stable_handle(f"{node_id}:{phase}:{variant_label}:{fold_label}"))
    if any(block.get("producer_port") == "proba" for block in predictions):
        outputs["proba"] = {"handle": _stable_handle(f"{node_id}:{phase}:{variant_label}:{fold_label}:proba"),
                            "kind": "prediction", "owner_controller": node_plan["controller_id"]}
        for block in classification_probabilities or []:
            block.setdefault("producer_port", "oof")
    return {
        "node_id": node_id,
        "outputs": outputs,
        "predictions": predictions,
        "classification_probabilities": classification_probabilities or [],
        "shape_deltas": [],
        "artifacts": artifacts,
        "artifact_handles": artifact_handles,
        "regression_targets": regression_targets or [],
        "lineage": {
            "record_id": lineage_id,
            "run_id": task["run_id"],
            "node_id": node_id,
            "phase": phase,
            "controller_id": node_plan["controller_id"],
            "controller_version": node_plan["controller_version"],
            "variant_id": task.get("variant_id"),
            "fold_id": task.get("fold_id"),
            "branch_path": task.get("branch_path", []),
            "input_lineage": [],
            "artifact_refs": artifacts,
            "params_fingerprint": node_plan["params_fingerprint"],
            "data_model_shape_fingerprint": None,
            "aggregation_policy_fingerprint": None,
            "seed": task.get("seed"),
            "unsafe_flags": unsafe_flags,
            "metrics": metrics,
        },
    }


def _fitted_payload(handle: int, model_store: MutableMapping[Any, Any]) -> _FittedXChain | _PartitionedXChain | _DuplicatedXChain | _PredictionFeatureChain | None:
    payload = model_store.get(handle)
    if payload is None:
        path = _fitted_x_path(handle)
        if path is not None and path.is_file():
            import joblib

            payload = joblib.load(path)  # noqa: S301 - written by this run's own transform worker
            model_store[handle] = payload
    return payload if isinstance(payload, (_FittedXChain, _PartitionedXChain, _DuplicatedXChain, _PredictionFeatureChain)) else None


def _fitted_input_chain(task: dict[str, Any], model_store: MutableMapping[Any, Any]) -> _FittedXChain | _PartitionedXChain | _DuplicatedXChain | _PredictionFeatureChain | None:
    """Resolve a predecessor transform through the native data-edge handle."""
    chains = []
    seen: set[int] = set()
    for reference in task.get("input_handles", {}).values():
        if not isinstance(reference, dict) or reference.get("kind") != "data":
            continue
        handle = reference.get("handle")
        if not isinstance(handle, int) or handle in seen:
            continue
        seen.add(handle)
        chain = _fitted_payload(handle, model_store)
        if chain is not None:
            chains.append(chain)
    if len(chains) > 1:
        raise ValueError("fitted transform node has multiple predecessor X chains")
    return chains[0] if chains else None


def _run_feature_join_node(
    task: dict[str, Any], model_store: MutableMapping[Any, Any],
    node_lookup: Callable[[str], dict[str, Any]], edges: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Capture native incoming branch handles for a sample-keyed feature concat."""
    if task["phase"] not in ("FIT_CV", "REFIT"):
        return _build_result(task, [], [], {})
    branches: list[tuple[dict[str, Any], _FittedXChain]] = []
    modes: set[str] = set()
    input_sources = {
        edge["target"]["port_name"]: edge["source"]["node_id"]
        for edge in edges or [] if edge["target"]["node_id"] == task["node_plan"]["node_id"]
        and edge["contract"]["kind"] == "data"
    }
    input_names = [item["input_name"] for item in
                   (node_lookup(task["node_plan"]["node_id"]).get("metadata") or {}).get("branch_data_inputs", [])]
    for input_name in input_names:
        key = f"data:{input_name}"
        branch_view = (task.get("data_views", {}).get(key) or {}).get("branch_view") or {}
        reference = task.get("input_handles", {}).get(key)
        if not isinstance(reference, dict) or not isinstance(reference.get("handle"), int):
            raise ValueError(f"partition feature join is missing native data input {key!r}")
        payload = _fitted_payload(reference["handle"], model_store)
        if not isinstance(payload, _FittedXChain):
            raise ValueError(f"partition feature join input {key!r} is not a fitted X branch")
        source_id = input_sources.get(input_name)
        if source_id is not None:
            modes.add((node_lookup(source_id).get("metadata") or {}).get("dsl_branch_mode", "separation"))
        branches.append((branch_view.get("selector") or {}, payload))
    if len(modes) > 1:
        raise ValueError("feature join cannot mix duplicated and partitioned branches")
    joined = _DuplicatedXChain([chain for _, chain in branches]) if modes == {"duplication"} else _PartitionedXChain(branches)
    result = _build_result(task, [], [], {})
    handle = result["outputs"]["x_out"]["handle"]
    model_store[handle] = joined
    _persist_fitted_x(handle, joined)
    return result


def _run_prediction_feature_join_node(
    task: dict[str, Any], model_store: MutableMapping[Any, Any], metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Bind the native prediction matrix and any processed feature ports by sample ID."""
    metadata = metadata or {}
    if task["node_plan"]["kind"] == "mixed_join" and not metadata.get("branch_data_inputs"):
        raise ValueError("Mixed join requires at least one processed feature port")
    primary = task.get("prediction_feature_matrix")
    if not isinstance(primary, dict):
        raise ValueError("prediction feature join is missing its native sample-keyed matrix")
    joined = _PredictionFeatureChain(primary, task.get("prediction_feature_off_fold_matrix"))
    if metadata.get("nirs4all_features_first"):
        joined.features_first = True
    joined.feature_steps = metadata.get("nirs4all_branch_features", [])
    for port in metadata.get("branch_data_inputs", []):
        name = port["input_name"]
        reference = task["input_handles"].get(f"data:{name}")
        chain = _fitted_payload(reference["handle"], model_store) if reference else None
        if not isinstance(chain, _FittedXChain):
            raise ValueError(f"Mixed join is missing its fitted feature branch {name!r}")
        widths = metadata.get("nirs4all_feature_widths")
        joined.branches.append(_FixedWidthBranch(chain, widths[len(joined.branches)]) if widths else chain)
    result = _build_result(task, [], [], {})
    handle = result["outputs"]["x_out"]["handle"]
    model_store[handle] = joined
    _persist_fitted_x(handle, joined)
    return result


def _mixed_training_ids(ids: list[str], resolver: MaterializationResolver, metadata: dict[str, Any] | None,
                        store: MutableMapping[Any, Any]) -> list[str]:
    """Apply the shared training filter once per native training population."""
    declarations = (metadata or {}).get("nirs4all_mixed_exclusions")
    if not declarations:
        return ids
    from nirs4all.pipeline.config.component_serialization import deserialize_component

    from .exclude import _sequential_exclusion

    key = ("mixed_exclusions", frozenset(ids))
    if key not in store:
        steps = [{"exclude": deserialize_component(item)} for item in declarations]
        pool = [resolver._identity.to_int(sample) for sample in ids]
        dropped = _sequential_exclusion(steps, resolver._dataset, pool, False, {})
        store[key] = {resolver._identity.to_wire(sample) for sample in dropped}
    return [sample for sample in ids if sample not in store[key]]


def warn_fit_on_all_has_no_effect(operator: Any) -> None:
    """Say once in a run why a step with ``fit_on_all`` learns from the training rows only. Beside an augmentation, each fold comes here."""
    from .native_workspace_projection import RUN_ATTEMPT

    named = (RUN_ATTEMPT.get() or {}).setdefault("fit_on_all_without_effect", set())
    if type(operator) in named:
        return
    named.add(type(operator))
    warnings.warn(f"The `fit` of {type(operator).__name__} reads the targets, so `fit_on_all` has no effect: it learns from the training rows only. "
                  "If it does not learn from `y`, do not read `y` in `fit`.", stacklevel=3)


def _run_fitted_transform_node(
    task: dict[str, Any], resolver: MaterializationResolver,
    node_lookup: Callable[[str], dict[str, Any]], model_store: MutableMapping[Any, Any],
    sample_metadata: dict[str, dict[str, Any]] | None = None,
    generated_views: GeneratedTaskViews | None = None,
    graph_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit one X operator on the scope chosen by its native data view."""
    if task["phase"] not in ("FIT_CV", "REFIT"):
        return _build_result(task, [], [], {})
    view = next(
        (view for view in task.get("data_views", {}).values()
         if view.get("partition") in ("fold_train", "full_train", "all_observations")),
        None,
    )
    if view is None:
        raise ValueError("fitted transform node has no native fit data view")
    if generated_views is not None and (
        resolver.is_multi_source() or view["partition"] not in ("fold_train", "full_train")
    ):
        raise ValueError("generated fitted transform requires one source and a native train view")
    metadata = node_lookup(task["node_plan"]["node_id"]).get("metadata") or {}
    fold_ids = list(view.get("sample_ids") or [])
    _filter_by_branch_view(view, sample_metadata)
    if fold_ids and not view["sample_ids"]:
        from nirs4all.controllers.transforms.transformer import TransformerMixinController

        # The group has nothing to learn from here. Its rows use the transform of all training rows, as in SDK 1.10.0.
        # The folds inside a stack or a residual model are drawn automatically, so a refusal could not be avoided.
        operator = route_graph_node(node_lookup(task["node_plan"]["node_id"]), variant_overrides=_variant_overrides(task, task["node_plan"]["node_id"]))
        if not TransformerMixinController._is_stateless(operator):
            group = " and ".join(f"{key}={value!r}" for key, value in ((_branch_selector(task) or {}).get("metadata") or {}).items())
            warnings.warn(
                f"{type(operator).__name__} learns from the training rows of each group. Where a fit has none for {group or 'one branch'}, "
                "it learns from all training rows for that group.", stacklevel=2,
            )
        view["sample_ids"] = fold_ids
    fit_on_all = view["partition"] == "all_observations" or (task["phase"] == "REFIT" and metadata.get("nirs4all_fit_on_all"))
    if fit_on_all:
        from nirs4all.controllers.transforms.transformer import TransformerMixinController

        # Test targets never reach a fit. A transform that learns from y fits on
        # the training rows, any other transform fits on all rows without y.
        operator = route_graph_node(node_lookup(task["node_plan"]["node_id"]), variant_overrides=_variant_overrides(task, task["node_plan"]["node_id"]))
        learns_from_y = not metadata.get("nirs4all_auto_transfer_preproc") and TransformerMixinController._uses_y(operator)
        dataset = resolver._dataset  # noqa: SLF001 - host data provider owns the all-observation cohort
        samples = [int(sample) for sample in dataset.index_column("sample", {})]
        origins = [int(origin) for origin in dataset.index_column("origin", {})]
        excluded = {int(sample) for sample in dataset.index_column("sample", {"excluded": True})}
        bases = [sample for sample, origin in zip(samples, origins, strict=True) if sample == origin and sample not in excluded]
        if learns_from_y:
            training = {int(sample) for sample in dataset.index_column("sample", {"partition": "train"})}
            warn_fit_on_all_has_no_effect(operator)
            bases = [sample for sample in bases if sample in training]
        ids = [resolver._identity.to_wire(sample) for sample in bases]  # noqa: SLF001 - host wire identity
        if view.get("include_augmented"):
            train_samples = {int(sample) for sample in dataset.index_column("sample", {"partition": "train"})}
            train_ids = [resolver._identity.to_wire(sample) for sample in bases if sample in train_samples]  # noqa: SLF001
            expanded = resolver.expand_with_augmented_children(train_ids, task.get("fold_id") or "refit")
            ids.extend(child for child in expanded[len(train_ids):] if resolver._identity.to_int(child) not in excluded)  # noqa: SLF001
    else:
        ids = _sample_ids(view)
        if view.get("include_augmented"):
            ids = resolver.expand_with_augmented_children(ids, task.get("fold_id") or "refit")
        if metadata.get("nirs4all_auto_transfer_preproc"):
            # Transfer selection declares a separate target domain. Its source
            # is still restricted to the native fold training view.
            for target in task["data_views"].values():
                if target.get("partition") == "predict":
                    ids.extend(_sample_ids(target))
    ids = _mixed_training_ids(ids, resolver, graph_metadata, model_store)
    if not ids:
        raise ValueError("fitted transform node received an empty fit cohort")
    if generated_views is not None and resolver.expand_with_augmented_children(ids, task.get("fold_id") or "refit") != ids:
        raise ValueError("generated fitted transform cannot consume augmented children")

    preceding = cast(_FittedXChain | None, _fitted_input_chain(task, model_store))
    if preceding is None and any(key.startswith("transform:") for key in task.get("input_handles", {})):
        raise ValueError("fitted transform node is missing its predecessor data-edge artifact")
    transfer_masks: dict[str, np.ndarray] = {}
    target_rows = ids
    if metadata.get("nirs4all_auto_transfer_preproc"):
        dataset = resolver._dataset  # noqa: SLF001 -- host provider maps native sample IDs to partitions
        identity = resolver._identity  # noqa: SLF001 -- host wire identity
        for partition in ("train", "test"):
            partition_ids = {
                identity.to_wire(sample)
                for sample in dataset.index_column("sample", {"partition": partition})
            }
            transfer_masks[partition] = np.asarray([sample_id in partition_ids for sample_id in ids], dtype=bool)
        target_rows = [sample_id for sample_id, training in zip(ids, transfer_masks["train"], strict=True) if training]
    y_fit = None
    if target_rows and (not fit_on_all or learns_from_y or metadata.get("nirs4all_auto_transfer_preproc")):
        target_ids = resolver.target_sample_ids(target_rows)
        y_fit = np.asarray(resolver.resolve_targets(target_ids)["values"])
        if y_fit.ndim > 1 and y_fit.shape[1] == 1:
            y_fit = y_fit[:, 0]
    node_id = task["node_plan"]["node_id"]
    current_axes = preceding.feature_axes if preceding is not None else _feature_axes(task)

    def partitioned_views(x_fit: Any) -> dict[str, tuple[Any, np.ndarray | None]]:
        if not transfer_masks:
            raise ValueError("partition-aware transform requires declared source and target views")
        views: dict[str, tuple[Any, np.ndarray | None]] = {}
        for partition, mask in transfer_masks.items():
            selected = x_fit.take_rows(mask) if hasattr(x_fit, "take_rows") else x_fit[mask]
            views[partition] = (selected, y_fit if partition == "train" else None)
        return views

    def fit_transformer(transformer: Any, x_fit: Any) -> None:
        from .experimental_units import native_fit_weights, weighted_fit_kwargs

        weights = native_fit_weights(task, resolver._dataset, resolver._identity, ids)
        fit_with_views = getattr(transformer, "fit_with_views", None)
        if generated_views is not None:
            if callable(fit_with_views):
                raise ValueError("generated fitted transform does not support all-observation fit_with_views")
            generated_views.record_model_call(
                "fit", "x", view["partition"], ids, x_fit, targets=y_fit,
            )
        if callable(fit_with_views):
            if weights is not None:
                raise ValueError("experimental-unit weights cannot be consumed by partition-aware fit_with_views")
            call_operator(task, model_store, fit_with_views, partitioned_views(x_fit))
        else:
            call_operator(task, model_store, transformer.fit, x_fit, y_fit, **weighted_fit_kwargs(transformer, weights))
            if weights is not None:
                transformer._nirs4all_fit_influence = copy.deepcopy(task["fit_influence"])

    from nirs4all.data.multimodal import MultimodalSpectroDataset

    # Source-subset recipes explicitly operate on the signed full concatenated
    # input. Ordinary multi-source transforms retain their per-source chains.
    dense_concat = (node_lookup(node_id).get("metadata") or {}).get("nirs4all_structural_dense_concat") is True
    # A step that joins the sources gives one chain, and the steps after it read the joined row.
    joined = not dense_concat and resolver.is_multi_source() and (
        preceding is not None and preceding.source_steps is None or joins_sources(route_graph_node(node_lookup(node_id)))
    )
    # Generated single-source tasks must read their validated native view below.
    if not dense_concat and not joined and (resolver.is_multi_source() or (
        generated_views is None and isinstance(raw := getattr(resolver, "_dataset", None), MultimodalSpectroDataset) and not raw.is_table
    )):
        resolved = resolver.resolve_feature_blocks(
            ids, include_augmented=bool(view.get("include_augmented")), fold_label=task.get("fold_id") or "refit",
        )
        if "source_masks" in resolved:
            raise ValueError("source-scoped preprocessing requires complete feature sources")
        raw_blocks = resolved["blocks"]
        widths = tuple(_fixed_block_width(block) for block in raw_blocks)
        if preceding is not None:
            if preceding.source_widths != widths:
                raise ValueError("fitted X chain source widths changed between data-edge nodes")
            fit_blocks = call_operator(task, model_store, preceding.transform_blocks, raw_blocks)
            previous_steps = preceding.source_steps
            assert previous_steps is not None
        else:
            fit_blocks = raw_blocks
            previous_steps = [[] for _ in raw_blocks]
        source_steps = []
        shared = route_graph_node(node_lookup(node_id), variant_overrides=_variant_overrides(task, node_id))
        select_with_views = getattr(shared, "select_with_views", None)
        if callable(select_with_views):
            if getattr(resolver._dataset, "independent_unit_ids", None) is not None:
                raise ValueError("experimental-unit weights cannot be consumed by transfer selection")
            # Legacy transfer selection sees all feature sources concatenated,
            # then applies the selected preprocessing independently per source.
            call_operator(task, model_store, select_with_views, partitioned_views(np.hstack(fit_blocks)))
        next_axes = list(current_axes) if current_axes else None
        for source_index, (block, steps) in enumerate(zip(fit_blocks, previous_steps, strict=True)):
            transformer = route_graph_node(node_lookup(node_id), variant_overrides=_variant_overrides(task, node_id))
            transformer = _coordinate_chain([transformer], current_axes, source_index)[0]
            fit_selected = getattr(transformer, "fit_selected", None)
            if callable(select_with_views) and callable(fit_selected):
                call_operator(task, model_store, fit_selected, cast(Any, shared).recommendation_, partitioned_views(block)["train"][0])
            else:
                fit_transformer(transformer, block)
            source_steps.append([*steps, transformer])
            if next_axes is not None:
                next_axes[source_index] = _axis_after_step(
                    transformer.transformer if isinstance(transformer, _CoordinateTransform) else transformer,
                    next_axes[source_index], source_index,
                )
        chain = _FittedXChain(source_steps=source_steps, source_widths=widths, feature_axes=next_axes)
    else:
        if generated_views is not None:
            resolved = generated_views.feature_blocks("x", view["partition"], ids)
            if len(resolved["blocks"]) != 1 or "source_masks" in resolved:
                raise ValueError("generated fitted transform requires one complete source")
            x_fit = np.asarray(resolved["blocks"][0])
        else:
            x_fit = np.asarray(resolver.resolve_features(ids, include_augmented=bool(view.get("include_augmented")))["values"])
        steps = list(preceding.steps) if preceding is not None else []
        if joined:
            blocks = resolver.resolve_feature_blocks(ids[:1], fold_label=task.get("fold_id") or "refit")["blocks"]
            if preceding is not None and preceding.source_steps is not None:
                steps, blocks = [preceding], preceding.transform_blocks(blocks)
        channel_widths = None
        if (node_lookup(node_id).get("metadata") or {}).get("nirs4all_upstream_processing_channels"):
            from nirs4all.operators.transforms.concat import FeatureConcat

            if not steps or not isinstance(steps[-1], FeatureConcat):
                raise ValueError("auto_transfer_preproc is missing its preceding feature-augmentation channels")
            before_concat = x_fit
            for prior in steps[:-1]:
                before_concat = np.asarray(call_operator(task, model_store, dense_transform, prior, before_concat))
            channel_widths = steps[-1].channel_widths(before_concat)
        for transformer in steps:
            x_fit = np.asarray(call_operator(task, model_store, dense_transform, transformer, x_fit))
        transformer = route_graph_node(node_lookup(node_id), variant_overrides=_variant_overrides(task, node_id))
        if joined:
            if joins_sources(transformer):
                transformer = next(iter(by_source([transformer], [_fixed_block_width(block) for block in blocks], current_axes)), transformer)
            current_axes = None
        transformer = _coordinate_chain([transformer], current_axes)[0]
        if channel_widths is not None:
            cast(Any, transformer).set_input_channels(channel_widths)
        fit_transformer(transformer, x_fit)
        next_axes = [
            _axis_after_step(
                transformer.transformer if isinstance(transformer, _CoordinateTransform) else transformer,
                current_axes[0], 0,
            )
        ] if current_axes else None
        chain = _FittedXChain([*steps, transformer], feature_axes=next_axes)
    variant_label = task.get("variant_id") or "base"
    fold_label = task.get("fold_id") or "nofold"
    handle = _stable_handle(f"{node_id}:{task['phase']}:{variant_label}:{fold_label}")
    model_store[handle] = chain
    _persist_fitted_x(handle, chain)
    result = _build_result(task, [], [], {})
    if generated_views is not None:
        result["consumed_data_views"] = generated_views.consumed_data_views()
    return result


def _ordered_finetune_params(metadata: dict[str, Any]) -> dict[str, Any]:
    """Rebuild finetune_params with legacy model_params insertion order."""
    from .operator_parameters import decode_constructor_value

    finetune_params = dict(decode_constructor_value(metadata.get("nirs4all_finetune_params") or {}))
    model_params = finetune_params.get("model_params")
    order = metadata.get("nirs4all_finetune_model_param_order")
    if isinstance(model_params, dict) and isinstance(order, list):
        ordered = {key: model_params[key] for key in order if key in model_params}
        ordered.update({key: value for key, value in model_params.items() if key not in ordered})
        finetune_params["model_params"] = ordered
    return finetune_params


def collect_cv_searches(store: MutableMapping[Any, Any]) -> list[dict[str, Any]]:
    """Return the candidate's fold-local search receipts without its estimators or caches."""
    return [
        evidence for key, evidence in store.items()
        if isinstance(key, tuple) and len(key) == 5 and key[0] == "host_hpo_evidence" and key[3] == "FIT_CV"
    ]


def _attach_search_evidence(estimator: Any, store: MutableMapping[Any, Any], node_id: str, variant: str, task: dict[str, Any]) -> None:
    prefix = ("host_hpo_evidence", node_id, variant)
    key = (*prefix, task["phase"], task.get("fold_id"))
    if key in store:
        estimator._nirs4all_host_hpo = store[key]
        if task["phase"] == "REFIT":
            estimator._nirs4all_host_hpo_history = [
                evidence for scope, evidence in store.items()
                if isinstance(scope, tuple) and len(scope) == 5 and scope[:3] == prefix
            ]


def _declared_operator(node: dict[str, Any], overrides: dict[str, Any] | None) -> Any:
    """Build the unfitted operator of a transform node, a Methods one included."""
    reference = node["operator"].get("ref") if isinstance(node["operator"], dict) else None
    if reference is None:
        return route_graph_node(node, variant_overrides=overrides)
    from nirs4all.pipeline.config.component_serialization import deserialize_component

    params = {**(node.get("params") or {}), **(overrides or {})}
    return deserialize_component({"class": reference, "params": {key: value for key, value in params.items() if key != "method_id"}})


def _resolve_finetune_best_params(
    *,
    graph_node: dict[str, Any],
    node_id: str,
    variant_label: str,
    model: Any,
    resolver: MaterializationResolver,
    model_store: MutableMapping[Any, Any],
    task: dict[str, Any],
    train_ids: list[str],
    node_lookup: Callable[[str], dict[str, Any]],
    edges: list[dict[str, Any]] | None = None,
    target_nodes: Sequence[dict[str, Any]] = (),
    binary_indicators: bool = False,
) -> dict[str, Any]:
    """Tune only the native task's train scope, with separate evidence per fold."""
    metadata = graph_node.get("metadata") or {}
    if not metadata.get("nirs4all_finetune_params"):
        return {}
    finetune_params = _ordered_finetune_params(metadata)
    import dag_ml

    from .host_finetune import _content_fingerprint, run_scoped_finetune, scoped_inner_cv
    from .training_controls import effective_training_controls

    if resolver.expand_with_augmented_children(train_ids, task.get("fold_id") or "refit") != train_ids:
        raise ValueError("Local HPO does not support augmented training views")
    # In a graph with Methods steps the model gets their rows. A search starts from the source and fits them again.
    ancestor_ids = _upstream_x_chain(node_id, edges or getattr(resolver, "search_edges", None))
    ancestor_nodes = [node_lookup(identifier) for identifier in ancestor_ids]
    if any(node["kind"] != "transform" for node in ancestor_nodes):
        raise ValueError("Local HPO requires a linear preprocessing recipe without feature or prediction joins")
    if any((node.get("metadata") or {}).get("nirs4all_fit_on_all") for node in ancestor_nodes):
        raise ValueError("Local HPO does not support preprocessing fitted on all observations")
    source_index = _source_index(graph_node)
    inner_nodes = ancestor_nodes
    source_contract = (metadata.get("nirs4all_source_stacking") or {}).get("source")
    if source_index is None and isinstance(source_contract, dict) and "column_start" in source_contract:
        from sklearn.compose import ColumnTransformer

        # Dense source stacking declares a column selector over the full
        # outer matrix. The local dataset contains the bound raw source, so
        # consume precisely that declared selector instead of selecting again.
        if not ancestor_nodes:
            raise ValueError("Local source HPO is missing its declared source selector")
        selector = route_graph_node(ancestor_nodes[0], variant_overrides=_variant_overrides(task, ancestor_nodes[0]["id"]))
        start = source_contract["column_start"]
        columns = list(range(start, start + source_contract["column_count"]))
        if (not isinstance(selector, ColumnTransformer) or selector.remainder != "drop" or len(selector.transformers) != 1
                or selector.transformers[0][0] != "source" or selector.transformers[0][1] != "passthrough"
                or list(selector.transformers[0][2]) != columns):
            raise ValueError("Local source HPO requires the unchanged declared source selector")
        source_index = int(source_contract["source_index"])
        inner_nodes = ancestor_nodes[1:]
    # Reconstruct declarations, never a fitted outer handle. Native inner
    # transform tasks fit this recipe independently for each candidate/fold.
    inner_upstream = [_declared_operator(node, _variant_overrides(task, node["id"])) for node in inner_nodes]
    residual_targets = task.get("residual_targets")
    if isinstance(residual_targets, dict):
        by_sample = dict(zip(residual_targets["sample_ids"], residual_targets["values"], strict=True))
        if set(by_sample) != set(train_ids):
            raise ValueError("residual finetune targets must exactly cover the learner train scope")
        y_train = np.asarray([by_sample[sample_id] for sample_id in train_ids], dtype=float)
    else:
        y_train = np.asarray(resolver.resolve_targets(train_ids)["values"], dtype=float)
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.data.multimodal import MultimodalSpectroDataset

    scoped_dataset: SpectroDataset
    inner_source_index = None
    dataset = resolver._dataset  # noqa: SLF001 -- resolver owns the immutable source cohort
    if isinstance(dataset, MultimodalSpectroDataset):
        from nirs4all_io import MultimodalDataset

        rows = [resolver._identity.to_int(identifier) for identifier in train_ids]  # noqa: SLF001
        cohort = dataset.cohort.take([dataset.sample_ids[row] for row in rows])
        if not cohort.target_mask.all() or any(not mask.all() for mask in cohort.source_presence().values()):
            raise ValueError("Local HPO requires complete targets and current source coverage")
        names = list(cohort.sources)
        if source_index is not None:
            names = [names[source_index]]
            inner_source_index = 0
        scoped_dataset = MultimodalSpectroDataset(MultimodalDataset(
            {name: cohort.sources[name] for name in names}, sample_ids=cohort.sample_ids,
            y=y_train, target_names=cohort.target_names, task_type=cohort.task_type,
            groups=cohort.groups, partitions=["train"] * len(train_ids), name=cohort.name,
        ))
        data_fingerprint = scoped_dataset.content_hash()
    else:
        from .envelope import source_order

        indexes = [source_index] if source_index is not None else list(range(dataset.features_sources()))
        names = [source_order(dataset)[index] for index in indexes]
        blocks = [np.asarray(resolver.resolve_source_block(train_ids, index, include_augmented=False)["values"]) for index in indexes]
        headers = [dataset.headers(index) for index in indexes]
        units = [dataset.header_unit(index) for index in indexes]
        scoped_dataset = SpectroDataset(name="host_hpo_inner")
        if dataset.task_type is not None:
            scoped_dataset.set_task_type(dataset.task_type)
        # The accessor preserves missing headers per source as well as real
        # spectral units; its public annotation omits that supported None case.
        scoped_dataset.add_samples(blocks, indexes={"partition": "train"}, headers=cast(list[list[str]], headers), header_unit=units)
        scoped_dataset.add_targets(y_train)
        inner_source_index = 0 if source_index is not None else None
        data_fingerprint = hashlib.sha256(json.dumps([
            {"source": name, "values": _content_fingerprint(block), "headers": axis, "unit": unit}
            for name, block, axis, unit in zip(names, blocks, headers, units, strict=True)
        ], sort_keys=True).encode()).hexdigest()
    recipe_nodes = [*ancestor_nodes, graph_node, *target_nodes]
    recipe_fingerprint = hashlib.sha256(json.dumps({
        "nodes": [{**node, "metadata": {key: value for key, value in (node.get("metadata") or {}).items()
                                        if key not in {"nirs4all_finetune_params", "nirs4all_finetune_model_param_order"}}}
                  for node in recipe_nodes],
        "overrides": {node["id"]: _variant_overrides(task, node["id"]) for node in recipe_nodes},
        "variant": task.get("variant"),
    }, sort_keys=True).encode()).hexdigest()
    scope = {"node_id": node_id, "variant_id": variant_label, "phase": task["phase"], "fold_id": task.get("fold_id"),
             "training_sample_ids": train_ids, "recipe_fingerprint": recipe_fingerprint,
             "source_names": names, "data_content_fingerprint": data_fingerprint,
             "target_content_fingerprint": _content_fingerprint(y_train),
             "optimizer_fingerprint": hashlib.sha256(json.dumps(metadata["nirs4all_finetune_params"], sort_keys=True).encode()).hexdigest()}
    cache_key = ("nirs4all_finetune_best_params", hashlib.sha256(json.dumps(scope, sort_keys=True).encode()).hexdigest())
    cached = model_store.get(cache_key)
    if cached is not None:
        return dict(cached)
    try:
        best_params, evidence = run_scoped_finetune(
            model, inner_upstream, None, y_train, finetune_params,
            scope=scope, scoped_dataset=scoped_dataset, source_index=inner_source_index,
            task_type=resolver._dataset.task_type,  # noqa: SLF001 -- host resolver owns this dataset
            target_steps=_target_operators(task, target_nodes),
            inner_cv=scoped_inner_cv(finetune_params, resolver, train_ids),
            stack_steps=metadata.get("nirs4all_stack_search_steps"),
            source_concat_preprocessing=metadata.get("source_concat_preprocessing"),
            training_controls={
                key: value
                for key, value in effective_training_controls(metadata, task["phase"]).items()
                if key != "use_pipeline_folds_for_aom"
            },
            binary_indicators=binary_indicators,
        )
    except dag_ml.DagMlError as error:
        if is_operator_failure(error):  # The model of this fold has no parameters.
            reason = error.context["error"].rpartition(", fold ")[0]
            fail_operator(task, model_store, error.__cause__ or error, f"{reason} (no trial of finetune_params worked)")
        raise
    model_store[cache_key] = best_params
    model_store[("host_hpo_evidence", node_id, variant_label, task["phase"], task.get("fold_id"))] = evidence
    return best_params


def resolve_named_model_features(
    task: dict[str, Any], resolver: MaterializationResolver, specification: dict[str, Any],
    sample_ids: list[str], partition: str, generated_views: GeneratedTaskViews | None = None,
) -> dict[str, np.ndarray]:
    """Materialize each named table through its own native row/source scope.

    Buffers retain their storage dtype until the Torch adapter performs its
    explicit float32 conversion. No concatenation or positional source wrapper
    crosses this boundary. Every source uses the same ordered native row IDs.
    """
    from .envelope import source_ids, source_order

    names = source_order(resolver._dataset)
    native_ids = source_ids(resolver._dataset)
    mapping = dict(zip(names, native_ids, strict=True))
    ports = specification["ports"]
    if len(mapping) != len(names) or set(mapping) != {port["name"] for port in ports}:
        raise ValueError("named model sources disagree with the current cohort")
    bindings = task["node_plan"].get("data_bindings") or []
    if len(bindings) != len(ports):
        raise ValueError("named model task requires exactly one native binding per port")
    views = task.get("data_views") or {}
    result = {}
    for port in ports:
        name, metadata = port["name"], port["metadata"]
        if mapping[name] != metadata["source_id"]:
            raise ValueError(f"named source {name!r} changed captured native source identity")
        matched = [binding for binding in bindings if binding.get("input_name") == name]
        if (len(matched) != 1 or matched[0].get("source_ids") != [mapping[name]]
                or matched[0].get("output_representation") != port["accepted_representations"][0]):
            raise ValueError(f"named model binding for {name!r} disagrees with its source contract")
        matches = [(key, view) for key, view in views.items()
                   if key in (f"data:{name}", f"data:{name}:validation", f"data:{name}:test")
                   and view.get("partition") == partition]
        if len(matches) != 1 or matches[0][1].get("sample_ids") != sample_ids:
            raise ValueError(f"named model port {name!r} changed ordered native sample IDs")
        key, _ = matches[0]
        receipts = task.get("data_view_receipts") or {}
        from .fixed_cohort_views import FixedCohortTaskViews

        if key not in receipts or not isinstance(receipts[key], dict) or not isinstance(generated_views, FixedCohortTaskViews):
            raise ValueError("named model requires every native receipt and its bound fixed-cohort provider")
        generated_views.validate_task(task)
        resolved = generated_views.feature_blocks(name, partition, sample_ids, source_names=(name,))
        if (resolved.get("observation_ids") != sample_ids or tuple(resolved.get("source_names", ())) != (name,)
                or len(resolved["blocks"]) != 1 or "source_masks" in resolved):
            raise ValueError(f"named model port {name!r} requires its complete attested source table")
        values = np.asarray(resolved["blocks"][0])
        if (values.shape != (len(sample_ids), *metadata["feature_shape"])
                or str(values.dtype) != metadata["dtype"] or not np.isfinite(values).all()):
            raise ValueError(f"named source {name!r} changed shape, dtype or finite-value contract")
        result[name] = values
    return result


def emit_named_refit_origin(
    task: dict[str, Any], estimator: Any, specification: dict[str, Any], fit_ids: list[str],
    *, graph_node: dict[str, Any], target_names: list[str],
) -> dict[str, Any]:
    """Bind the actual completed named FIT to its immutable native REFIT origin."""
    from .named_torch import named_learned_state_sha256, named_task_seed
    from .tuning_contracts import tcv1_sha256

    if (task["phase"] != "REFIT" or task.get("fold_id") is not None or not fit_ids
            or len(fit_ids) != len(set(fit_ids)) or hasattr(estimator, "_nirs4all_named_refit_origin")):
        raise ValueError("named Torch origin can only be emitted once by a genuine full-Train REFIT")
    node = task["node_plan"]
    params = {**node["params"], **_variant_overrides(task, node["node_id"])}
    if estimator.get_params(deep=False) != params:
        raise ValueError("named Torch effective controls disagree with its native REFIT task")
    input_schema = getattr(estimator, "multimodal_input_schema", None)
    if not isinstance(input_schema, dict):
        raise ValueError("native named Torch REFIT requires its complete bound multimodal input schema")
    origin = {
        "schema_version": 1, "artifact_id": _artifact_id(node["node_id"], task.get("variant_id") or "base"),
        "run_id": task["run_id"], "node_id": node["node_id"], "controller_id": node["controller_id"],
        "phase": "REFIT", "fold_id": None, "variant_id": task.get("variant_id"), "native_seed": task.get("seed"),
        "effective_seed": named_task_seed(task),
        "fit_sample_ids": list(fit_ids), "params": params, "model_input": specification,
        "graph_node": graph_node, "target_names": target_names,
        "multimodal_input_schema": copy.deepcopy(input_schema),
        "learned_state_sha256": named_learned_state_sha256(estimator),
    }
    estimator._nirs4all_named_refit_origin = json.loads(json.dumps(origin))
    estimator._nirs4all_named_refit_fingerprint = tcv1_sha256(origin)
    return {"id": origin["artifact_id"], "kind": "sklearn_estimator", "controller_id": node["controller_id"],
            "backend": "joblib", "content_fingerprint": estimator._nirs4all_named_refit_fingerprint}


def validate_named_refit_origin(bundle: dict[str, Any], artifact: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify the original named REFIT record and current state, without repairing it."""
    from .named_torch import named_learned_state_sha256, named_task_seed
    from .tuning_contracts import tcv1_sha256

    estimator = bundle["estimator"]
    origin, fingerprint = bundle.get("named_refit_origin"), bundle.get("named_refit_fingerprint")
    if (not isinstance(origin, dict) or fingerprint != tcv1_sha256(origin)
            or getattr(estimator, "_nirs4all_named_refit_origin", None) != origin
            or getattr(estimator, "_nirs4all_named_refit_fingerprint", None) != fingerprint
            or origin.get("phase") != "REFIT" or origin.get("fold_id") is not None
            or type(origin.get("effective_seed")) is not int
            or origin["effective_seed"] != named_task_seed({
                "seed": origin.get("native_seed"), "node_plan": {"node_id": origin.get("node_id")},
                "variant_id": origin.get("variant_id"), "fold_id": None, "phase": "REFIT",
            })
            or not origin.get("fit_sample_ids") or len(set(origin["fit_sample_ids"])) != len(origin["fit_sample_ids"])
            or origin.get("params") != estimator.get_params(deep=False)
            or origin.get("model_input") != getattr(estimator, "_nirs4all_named_model_input", None)
            or not isinstance(origin.get("multimodal_input_schema"), dict)
            or origin["multimodal_input_schema"] != getattr(estimator, "multimodal_input_schema", None)
            or not isinstance(origin.get("graph_node"), dict)
            or origin["graph_node"].get("id") != origin.get("node_id")
            or origin["graph_node"].get("params") != origin["params"]
            or (origin["graph_node"].get("metadata") or {}).get("dsl_model_input") != origin["model_input"]
            or (origin["graph_node"].get("metadata") or {}).get("controller_id") != origin.get("controller_id")
            or not isinstance(origin.get("target_names"), list) or len(origin["target_names"]) != 1
            or origin.get("learned_state_sha256") != named_learned_state_sha256(estimator)
            or bundle.get("y_transform") is not None):
        raise ValueError("named Torch learned state, controls or original REFIT provenance changed")
    if artifact is not None and (
        artifact.get("id", artifact.get("artifact_id")) != origin["artifact_id"]
        or artifact.get("controller_id") != origin["controller_id"]
        or artifact.get("content_fingerprint") != fingerprint
    ):
        raise ValueError("named Torch native ArtifactRef disagrees with its original REFIT fingerprint")
    return origin


class _PerTargetLateEstimator(BaseEstimator):
    """Delegate each masked target's whole encoder/head fit to the public model."""

    def __init__(self, model: Any, source_name: str, chain_template: list[Any] | None = None):
        self.model = model
        self.source_name = source_name
        self.chain_template = chain_template

    def fit(self, X: Any, y: Any, *, target_mask: Any, sample_weight: Any = None) -> _PerTargetLateEstimator:
        from nirs4all.operators.models.multimodal import MultimodalRegressor

        encoder = make_pipeline(*self.chain_template) if self.chain_template else "passthrough"
        fitted = MultimodalRegressor(
            {self.source_name: encoder}, model=self.model, target_policy="per_target",
            missing_source_policy="error",
        )
        fitted.fit([X], y, target_mask=target_mask, sample_weight=sample_weight)
        self.model_ = fitted
        self.target_counts_ = fitted.target_counts_
        self.n_features_in_ = fitted.n_features_in_
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict([X]))


def _bind_partial_model_contract(estimator: Any, resolver: Any, availability: dict[str, Any],
                                 layout: dict[str, Any], fit_ids: list[str], target_mask: np.ndarray,
                                 *, source_name: str | None) -> None:
    """Retain exact fit scopes alongside the captured IO contract."""
    order = tuple(resolver._dataset.source_names)
    if order != tuple(source["source_name"] for source in layout["sources"]):
        raise ValueError("partial-source model order disagrees with the IO cohort")
    estimator.multimodal_source_order = order
    estimator.multimodal_source_names = order
    estimator.multimodal_target_names = tuple(availability["target_names"])
    estimator.multimodal_target_policy = layout["target_policy"]
    estimator.multimodal_missing_source_policy = layout["missing_source_policy"]
    estimator.multimodal_prediction_width = len(availability["target_names"])
    estimator.multimodal_source_name = source_name
    if source_name is not None:
        estimator.source_name = source_name
    if "class_labels" in availability:
        if not np.array_equal(np.asarray(estimator.classes_, dtype=float), availability["class_labels"]):
            raise ValueError("fitted class vocabulary differs from the native admitted vocabulary")
        estimator.multimodal_prediction_width = len(availability["class_labels"])
    if "class_labels" not in availability:
        estimator.multimodal_target_fit_sample_ids = {
            name: [sample for sample, valid in zip(fit_ids, target_mask[:, column], strict=True) if valid]
            for column, name in enumerate(availability["target_names"])
        }


def _probability_matrix(estimator: Any, features: Any, count: int, **options: Any) -> np.ndarray:
    """Read one distribution from the fitted classifier, retaining its column order."""
    predict = getattr(estimator, "predict_proba", None)
    if not callable(predict):
        raise ValueError("A probability output requires a fitted classifier with predict_proba")
    classes = np.asarray(getattr(estimator, "classes_", None))
    values = np.asarray(predict(features, **options), dtype=float)
    if classes.ndim != 1 or not len(classes) or values.shape != (count, len(classes)):
        raise ValueError("Classifier probabilities must match the fitted class axis and sample count")
    return values


def _votes_over_folds(task: dict[str, Any], metadata: dict[str, Any]) -> bool:
    """Whether a sample of this CV task is validated in more than one fold.

    DAG-ML averages the class probabilities that it receives for such a sample.
    A classifier that predicts classes sends none, so its folds vote, as in SDK 1.10.0.
    """
    if task["phase"] != "FIT_CV":
        return False
    fold_set = metadata.get("nirs4all_pipeline_fold_set") or {}
    folds = fold_set.get("folds", [])
    validated = [sample_id for fold in folds for sample_id in fold["validation_sample_ids"]]
    return len(set(validated)) != len(validated)


def _probability_block(
    point: dict[str, Any], estimator: Any, values: list[list[float]], *, hard: bool = True,
    training_classes: tuple[float, ...] | None = None, y_transform: Any = None,
) -> dict[str, Any]:
    """Bind predict_proba columns by fitted class ID on the declared training axis.

    A classifier behind a scaled target, such as ``{"y_processing": StandardScaler()}``, learned -1 and 1:
    ``y_transform`` gives their class numbers.
    """
    labels = np.asarray(estimator.classes_, dtype=float).tolist()
    if y_transform is not None:
        labels = np.rint(np.ravel(y_transform.inverse_transform(np.reshape(labels, (-1, 1))))).tolist()
    if training_classes is not None and tuple(labels) != training_classes:
        # A sklearn fit may omit a class from its fold. Such a model assigns
        # that class zero mass. Do not shift the remaining columns or rescale.
        columns = {label: index for index, label in enumerate(training_classes)}
        if len(set(labels)) != len(labels) or any(label not in columns for label in labels):
            raise ValueError("Fitted probability columns disagree with the fixed training vocabulary")
        expanded = np.zeros((len(values), len(training_classes)), dtype=float)
        expanded[:, [columns[label] for label in labels]] = values
        labels, values = list(training_classes), expanded.tolist()
    rows = np.asarray(values, dtype=float)
    if not (np.all((rows >= 0) & (rows <= 1)) and np.allclose(rows.sum(axis=1), 1, rtol=0, atol=_PROBABILITY_SUM_TOLERANCE)):
        raise ValueError("Classifier probabilities must be finite, non-negative and sum to one")
    return {
        **{key: point[key] for key in ("producer_node", "producer_port", "partition", "fold_id", "sample_ids") if key in point},
        "class_labels": labels,
        "values": values,
        "point_is_class_label": hard,
    }


@contextmanager
def _optional_probabilities(
    task: dict[str, Any], estimator: Any, model_store: MutableMapping[Any, Any], probabilities: list[dict[str, Any]], *, required: bool,
) -> Any:
    """Leave out the ``probabilities`` of a model with an unusual ``predict_proba``, with one warning, when nothing else reads them.

    A model has probabilities for all its rows or for none, so the blocks that it already gave are removed.
    """
    try:
        yield
    except Exception as error:  # noqa: BLE001 - predict_proba is code of the user
        if required:
            raise
        from .result import _legacy_fold_id

        probabilities.clear()
        model_store["no_class_probabilities", task["node_plan"]["node_id"], task.get("variant_id")] = True
        name = type(getattr(estimator, "_final_estimator", estimator)).__name__
        where, effect = {
            "FIT_CV": (f"in fold {_legacy_fold_id(task.get('fold_id') or '')}, ",
                       "The results have no probabilities of this model, and its averages over folds count votes. Its other scores stay the same."),
            "REFIT": ("in the final model, ", "Only the rows of the final model have no probabilities. The scores stay the same."),
        }.get(task["phase"], ("", "The predicted classes stay the same."))
        text = (f"The class probabilities of {name} are left out: {where}{error}. "
                f"`predict_proba` must give one column for each class of `classes_`, and rows that sum to 1. {effect}")
        if ("warned", text) not in model_store:
            model_store["warned", text] = True
            warnings.warn(text, stacklevel=3)


def _warn_components_of_rounding(estimator: Any) -> None:
    """Say when a PLSRegression has more components than its training spectra. The others are rounding, and its predictions too."""
    from sklearn.cross_decomposition import PLSRegression

    model = getattr(estimator, "_final_estimator", estimator)
    if not isinstance(model, PLSRegression):
        return
    size = np.linalg.norm(model.x_scores_, axis=0)
    found = int((size > 1e-12 * size.max()).sum())
    if found < size.size:
        warnings.warn(
            f"PLSRegression(n_components={size.size}) finds only {found} components in its training spectra. The others are rounding errors, "
            f"so its predictions can be very wrong. Use n_components={max(found, 1)} or less. For example, SNV leaves one component less than there are bands.",
            stacklevel=2,
        )


def run_model_node(
    task: dict[str, Any],
    resolver: MaterializationResolver,
    node_lookup: Callable[[str], dict[str, Any]],
    model_store: MutableMapping[Any, Any],
    edges: list[dict[str, Any]] | None = None,
    target_nodes: Sequence[dict[str, Any]] = (),
    sample_metadata: dict[str, dict[str, Any]] | None = None,
    generated_views: GeneratedTaskViews | None = None,
    *, graph_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a model-kind ``NodeTask`` with the real operator + real data; return a ``NodeResult``.

    When X transforms have native data bindings, the model consumes their fitted chain
    through a data-edge handle. Otherwise it reconstructs the upstream X-transform chain
    (e.g. SNV→PLS) into a sklearn ``Pipeline`` fitted on the model's fold-train rows. A
    model consumes only its declared target path. Each target operator fits on
    the preceding operator's fold-train output in DAG edge order. Numeric
    target scaling is inverted over predictions; classifiers after ordinal
    binning retain class IDs and score against the transformed targets.

    ``sample_metadata`` (``{wire_id: {col: value}}``) lets a separation-branch model honor its
    ``branch_view`` selector: train/predict ids are restricted to the partition, and the held-out
    TEST prediction (the refit best_rmse path) is likewise restricted to the branch's partition.
    """
    from .prediction_targets import _bin_count
    from .target_capture import CategoricalTargetTransform, TwoClassRegressor, _predicts_encoded_classes, declares_task, has_categorical_target_output

    node_plan = task["node_plan"]
    node_id = node_plan["node_id"]
    controller_id = node_plan["controller_id"]
    phase = task["phase"]
    diagram = active_diagram_trace() if phase == "REFIT" else None
    diagram_upstream = _upstream_x_chain(node_id, edges) if diagram is not None else ()
    variant_label = task.get("variant_id") or "base"
    fold_label = task.get("fold_id") or "nofold"

    train_ids, predict_ids = _train_predict_ids(task, sample_metadata)
    if phase != "PREDICT":
        train_ids = _mixed_training_ids(train_ids, resolver, graph_metadata, model_store)
    artifact_id = _artifact_id(node_id, variant_label)
    artifact_handle = _stable_handle(artifact_id)

    # An empty fold-train can only happen for a separation-branch partition with no sample in this
    # fold (the branch_view filtered it out). The model cannot fit, so emit an empty NodeResult — the
    # other partitions cover the fold, and the native concat-merge reassembles full coverage.
    if phase != "PREDICT" and not train_ids:
        return _build_result(task, [], [], {}, [])

    estimator: Any
    y_transform: Any
    # BY_SOURCE (S4): a late-fusion-by-source branch model is bound to ONE source via
    # ``metadata.source_index`` — it sees only that source's feature block (all samples, that source's
    # columns), NOT the early-fusion concat or the MB-PLS block list. Read from the graph node so every
    # phase (incl. PREDICT, which reloads the estimator) selects the same source. ``None`` for any other
    # node (single-source / duplication / separation-by-metadata) → the unchanged concat/multi-block path.
    graph_node = node_lookup(node_id)
    target_domain_policy = (graph_metadata or {}).get("target_domain_policy")
    if target_domain_policy is not None and target_domain_policy.get("node_id") != node_id:
        raise ValueError("fold-local target domain is bound to another model node")
    target_domain = None
    named_input = (graph_node.get("metadata") or {}).get("dsl_model_input")
    named_artifact_ref = None
    if named_input is not None:
        from .named_torch_estimator import DagMLNamedTorchEstimator

        metadata = graph_node.get("metadata") or {}
        if (metadata.get("named_torch_profile") != "cpu_named_intermediate_regression_v1"
                or any(metadata.get(key) for key in (
                    "nirs4all_finetune_params", "nirs4all_train_params", "nirs4all_refit_params",
                    "nirs4all_source_stacking", "source_concat_preprocessing", "nirs4all_prediction_output", "auxiliary_prediction_ports",
                ))
                or metadata.get("source_index") is not None
                or _upstream_x_chain(node_id, edges) or target_nodes):
            raise ValueError("named Torch requires its admitted plain model topology and complete sources")
    torch_selection = (graph_node.get("metadata") or {}).get("source_selection") if graph_node.get("operator") in ("nirs4all.pipeline.dagml.torch_estimator.DagMLTorchEstimator", {"class": "nirs4all.pipeline.dagml.torch_estimator.DagMLTorchEstimator"}) and node_plan.get("params", {}).get("factory_path") == "nirs4all.operators.models.pytorch.mlp.structural_mlp" else None
    transfer_request = _cv_weight_transfer_task_request(task, resolver, graph_node, model_store, edges, target_nodes, generated_views)
    if generated_views is not None and (graph_node.get("metadata") or {}).get("nirs4all_finetune_params"):
        raise ValueError("generated data views do not yet support branch-local finetune_params")
    proba_output = (graph_node.get("metadata") or {}).get("nirs4all_prediction_output") == "proba"
    dual_probability_output = "proba" in (graph_node.get("metadata") or {}).get("auxiliary_prediction_ports", [])
    indicators = (graph_metadata or {}).get("classification_report", {}).get("node_id") == node_id
    if indicators and (proba_output or dual_probability_output):
        raise ValueError("Multi-target binary classification only supports hard decisions")
    # A host callback can be captured before the DAG scheduler normalizes
    # its result. Identify the declared model handle in that capture too.
    declares_oof = any(port.get("name") == "oof" and port.get("kind") == "prediction"
                       for port in graph_node.get("ports", {}).get("outputs", []))
    residual_mode = node_plan["controller_id"] == _RESIDUAL_LEARNER_CONTROLLER_ID
    source_index = _source_index(graph_node)
    source_policy = ((graph_node.get("metadata") or {}).get("nirs4all_source_stacking") or {}).get("missing_source_policy", "error")
    if source_policy not in {"error", "zero_with_indicator"}:
        raise ValueError("unsupported source-stacking missing_source_policy")
    missing_source = source_policy == "zero_with_indicator"
    binding = (graph_node.get("metadata") or {}).get("nirs4all_source_stacking") or {}
    partial_source_name = (graph_node.get("metadata") or {}).get("prediction_availability_source")
    partial_profile = partial_source_name is not None
    availability = (graph_metadata or {}).get("prediction_availability")
    target_policy = binding.get("target_policy", "complete")
    if partial_profile:
        if (not isinstance(availability, dict) or source_index is None or not isinstance(partial_source_name, str)
                or partial_source_name != (graph_node.get("metadata") or {}).get("source_name")
                or target_policy not in {"complete", "per_target"} or generated_views is not None
                or target_nodes or residual_mode or transfer_request is not None):
            raise ValueError("partial-source models require their signed raw IO availability and unchanged target space")
        from .source_missing import checked_source_presence, checked_target_validity
    partial_artifact_ref = None
    if missing_source and source_index is None:
        raise ValueError("source-presence policy requires one declared raw source per base model")

    def generated_blocks(ids: list[str], partition: str, source_names: tuple[str, ...] | None = None) -> dict[str, Any]:
        if generated_views is None:
            raise ValueError("generated feature read requires a bound task view")
        from .envelope import source_order

        expected_names = tuple(source_order(resolver._dataset))
        ordered_names = source_names if source_names is not None else expected_names
        if len(ordered_names) != len(expected_names) or set(ordered_names) != set(expected_names):
            raise ValueError("generated feature sources differ from the PLAN source layout")
        return generated_views.feature_blocks("x", partition, ids, source_names=ordered_names)

    def generated_presence(ids: list[str], partition: str, index: int) -> np.ndarray:
        resolved = generated_blocks(ids, partition)
        names = resolved["source_names"]
        if not 0 <= index < len(names):
            raise ValueError("generated source index is outside the frozen source layout")
        return cast(np.ndarray, np.asarray(resolved.get("source_masks", {}).get(names[index], np.ones(len(ids), dtype=bool))))

    def generated_source(ids: list[str], partition: str, index: int, *, allow_missing: bool) -> Any:
        resolved = generated_blocks(ids, partition)
        names = resolved["source_names"]
        if not 0 <= index < len(names):
            raise ValueError("generated source index is outside the frozen source layout")
        mask = resolved.get("source_masks", {}).get(names[index])
        if mask is not None and not np.asarray(mask).all() and not allow_missing:
            raise ValueError("by_source and late fusion require complete modalities; use an explicit missing_source_policy")
        return resolved["blocks"][index]
    # INTERMEDIATE FUSION (S5): a multi-block model (MB-PLS) consumes a LIST of per-source blocks, NOT
    # the early-fusion concat. ``multi_block`` is true ONLY when BOTH the model is a multi-block consumer
    # AND the dataset actually has >1 source — a single-source MB-PLS stays the early-fusion concat path
    # (the degenerate one-block list would be identical, so we keep the simpler concat for it). At PREDICT
    # the estimator is reloaded; its wrapper type tells us the persisted model was multi-block.
    joined_chain: _PartitionedXChain | _DuplicatedXChain | _PredictionFeatureChain | None
    if phase == "PREDICT":
        bundle = model_store[artifact_handle]
        estimator, y_transform = bundle["estimator"], bundle["y_transform"]
        fitted_names = bundle["target_names"]
        if target_domain_policy is not None:
            from .target_domains import validate_captured_bin_domain

            captured_domain = validate_captured_bin_domain(y_transform)
            if captured_domain is None or captured_domain[0] != target_domain_policy:
                raise ValueError("PREDICT requires its original captured REFIT target domain")
            target_domain = captured_domain[1]
        if named_input is not None and (
            not isinstance(estimator, DagMLNamedTorchEstimator)
            or getattr(estimator, "_nirs4all_named_model_input", None) != named_input
        ):
            raise ValueError("named Torch replay graph disagrees with its captured REFIT input contract")
        if named_input is not None:
            validate_named_refit_origin(bundle)
        if partial_profile:
            from .multimodal_contracts import validate_late_partial_refit_origin

            validate_late_partial_refit_origin(bundle)
        incoming_chain = _fitted_input_chain(task, model_store)
        joined_chain = incoming_chain if isinstance(incoming_chain, _PredictionFeatureChain) else None
        if joined_chain is not None and joined_chain.feature_steps:
            joined_chain = joined_chain.with_features(estimator._nirs4all_mixed_branches)
        multi_block = isinstance(estimator, _MultiBlockEstimator)
        source_concat = isinstance(estimator, _SourceConcatEstimator)
    else:
        model = route_graph_node(graph_node, variant_overrides=_variant_overrides(task, node_id))
        if getattr(resolver._dataset, "_regressors_choose_class", False) and declares_task(model, "regression"):
            model = TwoClassRegressor(model)
        if named_input is not None and not isinstance(model, DagMLNamedTorchEstimator):
            raise ValueError("named model ports require the named Torch runtime adapter")
        from .autogluon_estimator import DagMLAutoGluonEstimator
        from .framework_estimator import DagMLFrameworkEstimator
        from .torch_estimator import DagMLTorchEstimator

        if isinstance(model, DagMLAutoGluonEstimator):
            model.set_params(task_type=resolver._dataset.task_type)
        if isinstance(model, (DagMLTorchEstimator, DagMLFrameworkEstimator)):
            dataset = resolver._dataset
            # A class that only the test rows have is not known in training, as for a scikit-learn classifier.
            class_count = len(resolver.training_class_ids) if dataset.is_classification else None
            model.set_params(
                task_type="regression" if class_count is None else "binary_classification" if class_count == 2 else "multiclass_classification",
                num_classes=class_count,
            )
            if class_count and "loss" not in {**(graph_node.get("params") or {}), **_variant_overrides(task, node_id)}:
                model.set_params(loss=None)  # MSELoss is the default of a regression. The outputs of the network decide for classes.
        from .training_controls import (
            apply_model_training_controls,
            apply_pipeline_folds_to_model,
            report_model_training_controls,
        )

        training_metadata = graph_node.get("metadata") or {}
        if getattr(resolver._dataset, "independent_unit_ids", None) is not None and training_metadata.get("nirs4all_finetune_params"):
            raise ValueError("experimental-unit influence requires native whole-pipeline tuning, not branch-local finetune")
        if (missing_source or partial_profile) and training_metadata.get("nirs4all_finetune_params"):
            raise ValueError("missing-source late fusion requires whole-stack tuning instead of branch-local finetune_params")
        has_training_controls = any(key in training_metadata for key in ("nirs4all_train_params", "nirs4all_refit_params"))
        if has_training_controls:
            # Reject invalid controls before an HPO trial or upstream fit. The
            # real estimator receives the same overrides after HPO selection.
            apply_model_training_controls(clone(model), training_metadata, phase)
        fitted_chain = _fitted_input_chain(task, model_store)
        if partial_profile and fitted_chain is not None:
            raise ValueError("partial-source encoders must be fitted inside each actual source/target training intersection")
        joined_chain = fitted_chain if isinstance(fitted_chain, (_PartitionedXChain, _DuplicatedXChain, _PredictionFeatureChain)) else None
        if joined_chain is not None and training_metadata.get("nirs4all_finetune_params"):
            raise ValueError("Local HPO requires a linear preprocessing recipe without feature or prediction joins")
        if fitted_chain is None and any(
            (node_lookup(upstream_id).get("metadata") or {}).get("nirs4all_fit_on_all") is True
            for upstream_id in _upstream_x_chain(node_id, edges)
        ):
            raise ValueError("model node is missing a fitted preprocessing data-edge artifact")
        upstream: list[Any]
        if isinstance(fitted_chain, _FittedXChain) and fitted_chain.source_steps is not None and source_index is not None:
            upstream = [_FrozenTransform(fitted_chain.for_source(source_index), train_ids)]
        else:
            upstream = [_FrozenTransform(fitted_chain, train_ids)] if isinstance(fitted_chain, _FittedXChain) else ([] if joined_chain is not None else [
                route_graph_node(node_lookup(upstream_id), variant_overrides=_variant_overrides(task, upstream_id))
                for upstream_id in _upstream_x_chain(node_id, edges)
            ])
        feature_axes = _feature_axes(task)
        if not (resolver.is_multi_source() and source_index is None) and fitted_chain is None:
            upstream = _coordinate_chain(upstream, feature_axes, source_index or 0)
        source_widths = None  # Of the sources that each step reads alone.
        if resolver.is_multi_source() and source_index is None and (fitted_chain is None or joined_chain is not None) and named_input is None:
            source_contract = ((graph_node.get("metadata") or {}).get("nirs4all_source_stacking") or {}).get("source")
            if isinstance(source_contract, dict) and "column_start" in source_contract:
                upstream = _coordinate_chain(upstream, feature_axes, int(source_contract["source_index"]))
            elif generated_views is None and (upstream or joined_chain is not None or joins_sources(model)) and not any(
                (node_lookup(upstream_id).get("metadata") or {}).get("nirs4all_structural_dense_concat") for upstream_id in _upstream_x_chain(node_id, edges)
            ):
                fold = task.get("fold_id") if phase == "FIT_CV" else "refit"
                source_widths = [_fixed_block_width(block) for block in resolver.resolve_feature_blocks(train_ids[:1], fold_label=fold)["blocks"]]
        best_params = _resolve_finetune_best_params(
            graph_node=graph_node,
            node_id=node_id,
            variant_label=variant_label,
            model=model,
            resolver=resolver,
            model_store=model_store,
            task=task,
            train_ids=train_ids,
            node_lookup=node_lookup,
            edges=edges,
            target_nodes=() if residual_mode else target_nodes,
            binary_indicators=indicators,
        )
        from .host_finetune import split_trial_fit_overrides

        selected_model_params, _ = split_trial_fit_overrides(best_params)
        if selected_model_params:
            if not hasattr(model, "set_params"):
                raise ValueError("Selected hyperparameters require an estimator with set_params")
            model = clone(model)
            model.set_params(**selected_model_params)
        training_controls = (
            apply_model_training_controls(model, training_metadata, phase)
            if has_training_controls else None
        )
        # In a trial, finetune_params.train_params replace the step's train_params.
        if not best_params:
            _, sampled_fit_params = split_trial_fit_overrides(_variant_overrides(task, node_id))
            if sampled_fit_params and hasattr(model, "set_params"):
                model.set_params(**sampled_fit_params)
        source_chains = _source_concat_chains(graph_node)
        from .steps import _needs_wavelength_injection

        source_concat = (
            source_chains is not None
            or ((graph_node.get("metadata") or {}).get("source_concat_x_chain") and resolver.is_multi_source())
            or (resolver.is_multi_source() and source_index is None and not any(map(joins_sources, upstream)) and any(
                getattr(step, "_requires_source_blocks", False) or _needs_wavelength_injection(step) for step in upstream
            ))
        )
        from nirs4all.operators.models.multimodal import MultimodalClassifier, MultimodalRegressor

        multimodal = isinstance(model, (MultimodalRegressor, MultimodalClassifier))
        multi_block = not source_concat and _is_multi_block_model(model) and (resolver.is_multi_source() or multimodal)
        direct_chain = False
        if (missing_source or partial_profile) and (source_concat or multi_block or joined_chain is not None):
            raise ValueError("source-presence late fusion requires single-source base models with encoders inside each branch")
        source_templates = (
            [[_FrozenTransform(fitted_chain.for_source(index), train_ids)] for index in range(len(fitted_chain.source_steps))]
            if isinstance(fitted_chain, _FittedXChain) and fitted_chain.source_steps is not None else None
        )
        if source_chains is not None:
            source_chains = [
                _coordinate_chain(chain, feature_axes, index)
                for index, chain in enumerate(source_chains)
            ]
        if source_chains is not None:
            if source_templates is not None:
                source_chains = [[*fitted, *configured] for fitted, configured in zip(source_templates, source_chains, strict=True)]
            joined_steps = graph_node["metadata"]["source_concat_preprocessing"].get("post_merge", [])
            if joined_steps:
                model = make_pipeline(*(SpectralTransform(route_graph_node(step)) for step in joined_steps), model)
            estimator = _SourceConcatEstimator(
                model,
                source_chains or [],
                preserve_legacy_sources_after_merge=_source_concat_preserve_legacy_sources(graph_node),
            )
            if generated_views is not None:
                spec = training_metadata.get("source_concat_preprocessing") or {}
                sources = spec.get("sources") or []
                source_name_order = tuple(source.get("source_name") for source in sources)
                if (len(source_name_order) != len(source_chains)
                        or not all(isinstance(name, str) and name for name in source_name_order)
                        or len(set(source_name_order)) != len(source_name_order)):
                    raise ValueError("generated source concat requires distinct named source chains")
                estimator.source_names = source_name_order
        elif multi_block:
            source_names = tuple(model.transformers) if isinstance(model, (MultimodalRegressor, MultimodalClassifier)) else None
            if source_templates is None and feature_axes is not None:
                source_templates = [_coordinate_chain(upstream, feature_axes, index) for index in range(len(feature_axes))]
            estimator = _MultiBlockEstimator(
                model, [] if source_templates is not None else upstream, source_names,
                source_chain_templates=source_templates,
            )
        elif source_concat:
            if source_templates is None and feature_axes is not None:
                source_templates = [_coordinate_chain(upstream, feature_axes, index) for index in range(len(feature_axes))]
            estimator = (
                _SourceConcatEstimator(model, source_chain_templates=source_templates)
                if source_templates is not None else _SourceConcatEstimator(model, shared_chain_template=upstream)
            )
        else:
            if partial_profile and target_policy == "per_target":
                assert isinstance(partial_source_name, str)
                estimator = _PerTargetLateEstimator(model, partial_source_name, upstream)
            else:
                if any(isinstance(op, list) for op in upstream):  # Not an error of the operator.
                    raise RunRefusal("A choice inside a branch by source cannot be a list of steps. Use one step for each choice.")
                if source_widths is not None:
                    upstream = by_source(upstream, source_widths, feature_axes)
                    if joins_sources(model):
                        (model,) = by_source([model], source_widths)
                elif fitted_chain is None and resolver.is_multi_source() and source_index is None:
                    upstream = _coordinate_chain(upstream, None)  # On joined sources too, an n4m step refuses the missing values that it spreads.
                direct_chain = bool(upstream)
                estimator = make_pipeline(*upstream, model) if upstream else model
        # The residual learner receives scheduler-derived targets in the original
        # numeric space. A pipeline target transform applies to the base model;
        # transforming residuals again would change the quantity being learned.
        target_steps = [] if residual_mode else _target_operators(task, target_nodes)
        y_transform = None
        if target_steps:
            y_transform = target_steps[0] if len(target_steps) == 1 else make_pipeline(*target_steps)
        # Fit views materialize TRAINING rows (FIT_CV fold_train, REFIT full_train): the view carries
        # BASE ids (dag-ml keeps the FoldSet a clean base-grain OOF partition). The native view policy
        # controls whether this model sees augmented children; an earlier model checkpoint can fit only
        # base rows while a later model in the same graph fits base + synthetic rows.
        # A no-op when no augmentation ran. A child's target is its origin's y (resolve_targets keys by
        # the origin's sample_id). The core fit view decides whether the leakage guard permits children.
        # FOLD-LOCAL augmentation: a fold's own children only join THAT fold's fit-train — FIT_CV uses
        # the task's fold_id, REFIT the "refit" key (the full-train pass). A child fit inside fold K's
        # train is therefore never expanded into fold L's fit, so a stateful augmenter cannot leak.
        fold_label = task.get("fold_id") if phase == "FIT_CV" else "refit"
        fit_view = _view_by_partition(task, "fold_train" if phase == "FIT_CV" else "full_train")
        include_augmented_fit = bool((fit_view or {}).get("include_augmented"))
        fit_partition = "fold_train" if phase == "FIT_CV" else "full_train"
        # The qualified generated profile has no augmentation operator. Native
        # FoldTrain still requests include_augmented=True by default; its
        # explicit sample IDs, materialized by IO, remain the complete fit set.
        if generated_views is not None:
            if resolver.expand_with_augmented_children(train_ids, fold_label) != train_ids:
                raise ValueError("generated data views cannot fit augmented children")
            fit_ids = train_ids
        else:
            fit_ids = resolver.expand_with_augmented_children(train_ids, fold_label) if include_augmented_fit else train_ids
        if partial_profile:
            assert isinstance(availability, dict) and source_index is not None and isinstance(partial_source_name, str)
            if fit_ids != train_ids:
                raise ValueError("partial-source fit cannot expand the native cohort with augmented children")
            presence = checked_source_presence(resolver, fit_ids, source_index, partial_source_name,
                                               availability, fold_label=fold_label, fitting=True)
            resolved_fit_targets = resolver.resolve_targets(fit_ids)
            observed = checked_target_validity(resolved_fit_targets, fit_ids, availability, fitting=True)
            fit_ids = [sample for sample, keep in zip(fit_ids, presence & observed.any(axis=1), strict=True) if keep]
            if not fit_ids:
                raise ValueError("partial-source model has no observed source/target training intersection")
        elif missing_source:
            presence = (
                generated_presence(fit_ids, fit_partition, cast(int, source_index))
                if generated_views is not None else
                resolver.resolve_source_presence(fit_ids, cast(int, source_index), include_augmented=include_augmented_fit, fold_label=fold_label)
            )
            fit_ids = [sample for sample, present in zip(fit_ids, presence, strict=True) if present]
            if not fit_ids:
                raise ValueError(f"source {source_index} has no observed rows in the native training view")
        # MULTI-BLOCK (S5): materialize the per-source blocks as a LIST (concat_source=False); the
        # wrapper applies the X-chain per block and fits ``model.fit([X1,X2,…], y)``. BY_SOURCE (S4):
        # materialize ONLY the bound source's block (one 2D matrix — late fusion by source). Otherwise the
        # single concat matrix (single-source OR early-fusion multi-source) is fit as before.
        x_train: Any
        fit_options: dict[str, Any] = {}
        if named_input is not None:
            if fit_ids != train_ids:
                raise ValueError("named Torch cannot substitute or augment native fit rows")
            x_train = resolve_named_model_features(task, resolver, named_input, fit_ids, fit_partition, generated_views)
        elif torch_selection is not None:
            from .torch_topology_replay import selected_torch_features

            x_train = selected_torch_features(resolver, fit_ids, torch_selection, include_augmented=include_augmented_fit, fold_label=fold_label)
        elif source_concat or multi_block:
            resolved = (
                generated_blocks(fit_ids, fit_partition, getattr(estimator, "source_names", None))
                if generated_views is not None else
                resolver.resolve_feature_blocks(
                    fit_ids, include_augmented=include_augmented_fit, source_names=getattr(estimator, "source_names", None), fold_label=fold_label,
                )
            )
            # Keep typed blocks intact until their explicit source encoder.
            x_train = resolved["blocks"]
            if "source_masks" in resolved:
                if not multi_block:
                    raise ValueError("partial modalities require a multimodal model with an explicit missing_source_policy")
                fit_options["source_masks"] = resolved["source_masks"]
        elif source_index is not None:
            if generated_views is not None:
                x_train = generated_source(fit_ids, fit_partition, source_index, allow_missing=False)
            else:
                x_train = resolver.resolve_source_block(fit_ids, source_index, include_augmented=include_augmented_fit, fold_label=fold_label)["values"]
        else:
            if generated_views is not None:
                resolved = generated_blocks(fit_ids, fit_partition)
                if len(resolved["blocks"]) != 1 or "source_masks" in resolved:
                    raise ValueError("generated raw sources require a source-aware model or complete single source")
                x_train = np.asarray(resolved["blocks"][0])
            else:
                x_train = resolver.resolve_features(fit_ids, include_augmented=include_augmented_fit, fold_label=fold_label)["values"]
        if joined_chain is not None:
            if source_concat or multi_block or source_index is not None:
                raise ValueError("joined prediction/feature data requires one feature source")
            if isinstance(joined_chain, _PartitionedXChain) and sample_metadata is None:
                raise ValueError("partition feature join requires sample metadata")
            if isinstance(joined_chain, _PredictionFeatureChain) and joined_chain.feature_steps:
                joined_chain = call_operator(task, model_store, joined_chain.fit_features, x_train,
                                             np.asarray(resolver.resolve_targets(resolver.target_sample_ids(fit_ids))["values"], dtype=float), widths=source_widths)
            x_train = call_operator(task, model_store, joined_chain.transform_ids, x_train, fit_ids, cast(dict[str, dict[str, Any]], sample_metadata))
        target_block = resolver.resolve_targets(resolver.target_sample_ids(fit_ids))
        y_train = np.asarray(target_block["values"], dtype=float)
        fitted_names = target_block.get("target_names", ["y"] if y_train.ndim == 1 else [f"y{i}" for i in range(y_train.shape[1])])
        if len(fitted_names) > 1 and not indicators and phase == "FIT_CV" and resolver._dataset.is_classification:
            raise ValueError("This pipeline cannot cross-validate several class targets. Run each target separately, or train without a splitter and without finetune_params. "
                             "Columns of 0 and 1 also work with one model, without separation branches or sample augmentation")
        if residual_mode:
            residual_targets = task.get("residual_targets")
            if not isinstance(residual_targets, dict):
                raise ValueError("residual learner requires scheduler-derived OOF targets")
            if len(fit_ids) != len(train_ids):
                raise ValueError("residual learner with augmented fit rows requires native residual target expansion")
            by_sample = dict(zip(residual_targets["sample_ids"], residual_targets["values"], strict=True))
            if set(by_sample) != set(fit_ids):
                raise ValueError("residual learner OOF targets do not exactly cover its fit rows")
            y_train = np.asarray([by_sample[sample_id] for sample_id in fit_ids], dtype=float)
            if y_transform is not None:
                raise ValueError("residual learner cannot apply a second target transform")
        target_mask = target_block.get("validity_masks")
        if partial_profile:
            assert isinstance(availability, dict)
            target_mask = checked_target_validity(target_block, fit_ids, availability, fitting=True)
            if target_policy == "complete" and not target_mask.all():
                raise ValueError("complete target policy cannot fit masked labels")
        if target_mask is not None and not partial_profile:
            if not isinstance(model, MultimodalRegressor) or getattr(model, "target_policy", "complete") != "per_target":
                raise ValueError("partial training targets require MultimodalRegressor(target_policy='per_target')")
            if upstream or y_transform is not None:
                raise ValueError("partial targets require encoders inside the multimodal model and no upstream or target transform")
        # MULTI-TARGET (S0): resolve_targets returns a 2D (n, n_targets) block, so y_train is already 2D
        # — pass it through unraveled (PLSRegression(n_targets>1)/MultiOutputRegressor consume 2D y) and
        # scale per-column. SINGLE-TARGET stays 1D (byte-identical legacy reshape(-1,1).ravel()).
        from .methods_lane import _role

        native_target = _role(y_transform)
        if native_target is not None and has_categorical_target_output(native_target):
            from n4m.roles import NativeEstimator
            from nirs4all_core import N4mRolePipeline

            from .methods_lane import native_params
            from .methods_operands import USED_METHODS_STEP

            if not _predicts_encoded_classes(model) or y_train.size != len(fit_ids):
                raise ValueError("native target binning requires a single target and a classifier")
            step = {"class": f"n4m:{native_target._method_id}", "params": native_params(native_target)}
            target_column = y_train.reshape(-1, 1)
            fitted = call_operator(task, model_store, N4mRolePipeline.fit_recipe, {"pipeline": [step]}, target_column, sample_ids=fit_ids)
            USED_METHODS_STEP.set(True)
            ((_, state, _),) = fitted.pipeline.export_states()
            y_transform = NativeEstimator.from_n4me(state)
            y_fit = fitted.transform(target_column).ravel()
        elif y_train.ndim > 1 and y_train.shape[1] > 1:
            y_fit = call_operator(task, model_store, y_transform.fit_transform, y_train) if y_transform is not None else y_train
        else:
            y_fit = call_operator(task, model_store, y_transform.fit_transform, y_train.reshape(-1, 1)).ravel() if y_transform is not None else y_train
        if _predicts_encoded_classes(model) and has_categorical_target_output(y_transform):
            y_transform = CategoricalTargetTransform(y_transform)
            y_transform.input_transformer_ = copy.deepcopy(resolver.target_decoder())
        if target_domain_policy is not None:
            from .target_domains import fitted_bin_domain

            if not isinstance(y_transform, CategoricalTargetTransform):
                raise ValueError("fold-local classification requires the declared categorical target transform")
            target_domain = fitted_bin_domain(y_transform, fit_ids, target_domain_policy)
            y_transform.target_domain_policy_ = copy.deepcopy(target_domain_policy)
            y_transform.target_domain_ = copy.deepcopy(target_domain)
        if target_mask is not None and (not partial_profile or target_policy == "per_target"):
            fit_options["target_mask"] = np.asarray(target_mask, dtype=bool).reshape(y_fit.shape)
        transfer_provenance = None
        if transfer_request is not None:
            # This closed profile has no wrapper or fitted representation. Only
            # public weights from the explicitly named native fold are retained.
            if estimator is not model or fit_ids != train_ids or fit_options:
                raise NotImplementedError("CV-weight transfer requires the unchanged plain estimator and complete native training rows")
            transfer_contract = _cv_weight_input_contract(task, resolver, x_train, y_fit, target_block)
            transfer_identity = TransferIdentity(task["run_id"], node_id, controller_id, variant_label)
            transfer_store = _cv_weight_transfer_store(model_store, transfer_identity)
            if phase == "REFIT":
                transfer_options, transfer_provenance = transfer_store.prepare_refit(transfer_request, transfer_identity, model, transfer_contract)
                fit_options.update(transfer_options)
        apply_pipeline_folds_to_model(model, training_metadata, phase, fit_ids)
        if generated_views is not None:
            if named_input is not None:
                for name, values in x_train.items():
                    generated_views.record_model_call("fit", name, fit_partition, fit_ids, values, options=fit_options, targets=y_fit)
            else:
                generated_views.record_model_call(
                    "fit", "x", fit_partition, fit_ids, x_train, options=fit_options, targets=y_fit,
                )
        with _gpu_device_scope(task, estimator):
            from .experimental_units import native_fit_weights, weighted_fit_kwargs

            weights = native_fit_weights(task, resolver._dataset, resolver._identity, fit_ids,
                                        target_names=target_block.get("target_names"),
                                        per_target=partial_profile and target_policy == "per_target"
                                        or isinstance(model, MultimodalRegressor) and model.target_policy == "per_target")
            if isinstance(estimator, _MultiBlockEstimator) and weights is not None:
                from .experimental_units import require_sample_weight_support

                require_sample_weight_support(estimator._model)
                for chain in estimator._source_chain_templates or [estimator._chain_template]:
                    for transformer in chain:
                        require_sample_weight_support(transformer)
                fit_options["sample_weight"] = weights
            else:
                fit_options.update(weighted_fit_kwargs(estimator, weights))
            if direct_chain:
                # Resolve sample weights against the original names and signatures.
                estimator.steps[:-1] = [(name, SpectralTransform(op)) for name, op in estimator.steps[:-1]]
            if diagram is None:
                call_operator(task, model_store, estimator.fit, x_train, y_fit, **fit_options)
            else:
                call_operator(task, model_store, diagram.model_call, task, "fit", estimator, diagram_upstream, x_train, estimator.fit, y_fit, **fit_options)
            if direct_chain:
                # Keep the conversion for sparse outputs on every later transform.
                # Dense estimators keep their public fitted types and original state.
                estimator.steps[:-1] = [(name, op if op.densified_ else op.operator) for name, op in estimator.steps[:-1]]
            _warn_components_of_rounding(estimator)
            if weights is not None:
                estimator._nirs4all_fit_influence = copy.deepcopy(task["fit_influence"])
        if transfer_request is not None:
            if phase == "FIT_CV":
                transfer_store.capture(transfer_request, transfer_identity, task["fold_id"], model, transfer_contract)
            else:
                estimator._nirs4all_cv_weight_transfer = transfer_provenance
        from .multimodal_contracts import bind_input_contract

        bind_input_contract(estimator, resolver._dataset, source_index)
        if named_input is not None:
            estimator._nirs4all_named_model_input = json.loads(json.dumps(named_input))
            if phase == "REFIT":
                named_artifact_ref = emit_named_refit_origin(
                    task, estimator, named_input, fit_ids, graph_node=graph_node,
                    target_names=target_block.get("target_names", ["y"]),
                )
        if missing_source:
            estimator.multimodal_missing_source_policy = source_policy
            estimator.multimodal_prediction_width = int(y_train.shape[1]) if y_train.ndim == 2 else 1
        if partial_profile:
            from .envelope import source_order

            assert isinstance(availability, dict) and target_mask is not None
            layout = {"sources": [{"source_name": name} for name in source_order(resolver._dataset)],
                      "target_policy": target_policy, "missing_source_policy": source_policy}
            _bind_partial_model_contract(estimator, resolver, availability, layout, fit_ids, target_mask,
                                         source_name=partial_source_name)

        if training_controls is not None:
            estimator._nirs4all_training_controls = training_controls
            report_model_training_controls(training_controls, model, len(fit_ids))
        _attach_search_evidence(estimator, model_store, node_id, variant_label, task)

    def _features(ids: list[str], include_augmented: bool, view_partition: str) -> tuple[Any, dict[str, Any]]:
        x: Any
        options: dict[str, Any] = {}
        if named_input is not None:
            x = resolve_named_model_features(task, resolver, named_input, ids, view_partition, generated_views)
        elif torch_selection is not None:
            from .torch_topology_replay import selected_torch_features

            x = selected_torch_features(resolver, ids, torch_selection, include_augmented=include_augmented, fold_label=fold_label)
        elif source_concat or multi_block:
            resolved = (
                generated_blocks(ids, view_partition, getattr(estimator, "source_names", None))
                if generated_views is not None else
                resolver.resolve_feature_blocks(
                    ids, include_augmented=include_augmented, source_names=getattr(estimator, "source_names", None), fold_label=fold_label,
                )
            )
            x = resolved["blocks"]
            if "source_masks" in resolved:
                if not multi_block:
                    raise ValueError("partial modalities require a multimodal model with an explicit missing_source_policy")
                options["source_masks"] = resolved["source_masks"]
        elif source_index is not None:
            if generated_views is not None:
                x = generated_source(ids, view_partition, source_index, allow_missing=missing_source)
            else:
                x = resolver.resolve_source_block(ids, source_index, include_augmented=include_augmented, fold_label=fold_label, allow_missing=missing_source)["values"]
        else:
            if generated_views is not None:
                resolved = generated_blocks(ids, view_partition)
                if len(resolved["blocks"]) != 1 or "source_masks" in resolved:
                    raise ValueError("generated raw sources require a source-aware model or complete single source")
                x = np.asarray(resolved["blocks"][0])
            else:
                x = resolver.resolve_features(ids, include_augmented=include_augmented, fold_label=fold_label)["values"]
        if joined_chain is not None:
            if isinstance(joined_chain, _PartitionedXChain) and sample_metadata is None:
                raise ValueError("partition feature join requires sample metadata")
            x = call_operator(task, model_store, joined_chain.transform_ids, x, ids, cast(dict[str, dict[str, Any]], sample_metadata))
        return x, options

    def _predict(ids: list[str], include_augmented: bool, view_partition: str, features: Any, options: dict[str, Any],
                 *, full_probabilities: bool = False, trace_test: bool = False) -> list[list[float]]:
        def called(predict: Callable[[], Any], rows: int = len(ids)) -> np.ndarray:
            if full_probabilities and not dual_probability_output:  # The model goes on without them, see `_optional_probabilities`.
                return cast(np.ndarray, predict())
            return cast(np.ndarray, call_operator(task, model_store, lambda: np.asarray(predict(), dtype=float).reshape(rows, -1)))

        if missing_source and not partial_profile:
            from .source_missing import predict_present_rows

            if proba_output or full_probabilities:
                raise ValueError("source-presence late fusion currently requires regression")
            presence = (
                generated_presence(ids, view_partition, cast(int, source_index))
                if generated_views is not None else
                resolver.resolve_source_presence(ids, cast(int, source_index), include_augmented=include_augmented, fold_label=fold_label)
            )

            def predict_original(block: Any) -> np.ndarray:
                if generated_views is not None:
                    present_ids = [sample_id for sample_id, present in zip(ids, presence, strict=True) if present]
                    generated_views.record_model_call(
                        "predict", "x", view_partition, present_ids, block, options=options,
                    )
                with _gpu_device_scope(task, estimator):
                    pred = called(lambda: estimator.predict(block, **options), len(block))
                return called(lambda: y_transform.inverse_transform(pred), len(block)) if y_transform is not None else pred

            scaled = predict_present_rows(predict_original, features, presence, estimator.multimodal_prediction_width)
            return [[float(value) for value in row] for row in scaled]
        with _gpu_device_scope(task, estimator):
            if proba_output or full_probabilities:
                if ((y_transform is not None and not isinstance(y_transform, CategoricalTargetTransform) and (proba_output or dual_probability_output))
                        or not hasattr(estimator, "predict_proba")):
                    raise ValueError(f"classifier model {node_id!r} cannot provide probabilities for proba_mean")
                if generated_views is not None:
                    generated_views.record_model_call(
                        "predict_proba", "x", view_partition, ids, features, options=options,
                    )
                pred = called(lambda: _probability_matrix(estimator, features, len(ids), **options))
            else:
                if isinstance(estimator, _PartitionJoinedEstimator):
                    if sample_metadata is None:
                        raise ValueError("partition feature join requires sample metadata")
                    pred = called(lambda: estimator.predict_with_ids(features, ids, sample_metadata))
                else:
                    if generated_views is not None:
                        if named_input is not None:
                            for name, values in features.items():
                                generated_views.record_model_call("predict", name, view_partition, ids, values, options=options)
                        else:
                            generated_views.record_model_call(
                                "predict", "x", view_partition, ids, features, options=options,
                            )
                    if diagram is not None and trace_test:
                        pred = called(lambda: diagram.model_call(task, "test", estimator, diagram_upstream, features, estimator.predict, **options))
                    else:
                        pred = called(lambda: estimator.predict(features, **options))
        scaled = (called(lambda: y_transform.inverse_transform(pred))
                  if y_transform is not None and not (proba_output or full_probabilities) else pred)
        if partial_profile:
            assert isinstance(availability, dict)
            if not np.isfinite(scaled).all():
                raise ValueError("partial-source predictions must be finite on every present row")
            if (proba_output or full_probabilities) and (
                scaled.shape[1] != len(availability["class_labels"]) or np.any(scaled < 0)
                or np.any(scaled > 1) or not np.allclose(scaled.sum(axis=1), 1, rtol=0, atol=_PROBABILITY_SUM_TOLERANCE)
            ):
                raise ValueError("partial-source classification requires full native-vocabulary probability distributions")
        return [[float(value) for value in row] for row in scaled]

    # What to predict: the phase's own partition and the independent held-out TEST cohort.
    # FIT_CV receives the cohort through DAG-ML's attested non-fit companion view; the core checks
    # both its sample scope and fold id. REFIT also scores its separately fitted final estimator.
    #
    # The TEST block is emitted with `fold_id=None` (the OFF-FOLD convention dag-ml keys on): a REFIT
    # runs `fold_id=None`, and dag-ml's `reassemble_branch_merge_off_fold` /
    # `collect_off_fold_prediction_input` read each base producer's `partition=Test`, `fold_id=None`
    # block (`fold_id.is_none()`). Emitting `fold_id=None` therefore makes a base/branch model's TEST
    # prediction reach the concat/fusion merge producer (a scored Test block → best_rmse) and the
    # stacking meta-node (the `...oof:refit` off-fold input → it predicts the holdout). A single
    # (non-branch) model reaches no merge node — its `(test, None)` block is read straight back by
    # `_scores_to_run_result` for best_rmse, exactly like the prior `(test, "final")` block.
    #
    # REFIT training resubstitution can include synthetic children only when
    # its native fit view explicitly opts in. Validation/OOF, held-out TEST,
    # and PREDICT remain non-fit holdout views.
    predict_is_train = phase == "REFIT"  # REFIT predict_ids == full_train (training rows); FIT_CV/PREDICT are holdout
    score_augmented_refit = (
        phase == "REFIT"
        and include_augmented_fit
        and bool((fit_view or {}).get("extra", {}).get("include_augmented_refit_predictions"))
    )
    final_ids = fit_ids if phase == "REFIT" and score_augmented_refit else predict_ids
    specs: list[tuple[list[str], str, str | None, bool]] = [
        (final_ids, _PREDICTION_PARTITION[phase], task.get("fold_id") if phase == "FIT_CV" else None, predict_is_train)
    ]
    if phase == "FIT_CV" and train_ids:
        score_augmented_cv_train = (
            include_augmented_fit
            and bool((fit_view or {}).get("extra", {}).get("include_augmented_cv_train_predictions"))
        )
        specs.append((fit_ids if score_augmented_cv_train else train_ids, "train", task.get("fold_id"), True))
        # The legacy CV ensemble asks every fold estimator to predict the
        # complete training pool. Keep this report-only surface distinct from
        # the fold's own in-sample `train` measurement and validation OOF.
        # The folds inside a stack give no such row: DAG-ML would average them with the folds of the run.
        train_pool_ids = list(dict.fromkeys([*train_ids, *predict_ids]))
        if generated_views is None and named_input is None and ".inner." not in fold_label:
            specs.append((train_pool_ids, "train_pool", task.get("fold_id"), True))
    if phase == "REFIT" or (phase == "FIT_CV" and not (graph_metadata or {}).get("nirs4all_refit_test_only")):
        if phase == "FIT_CV":
            test_view = _view_by_partition(task, "predict")
            test_ids = _sample_ids(test_view) if test_view is not None else []
        else:
            test_ids = resolver.partition_wire_ids("test")
        # A separation-branch model only ever trained on its partition, so its TEST prediction
        # must be restricted to that partition too.
        selector = _branch_selector(task)
        if selector is not None and sample_metadata is not None:
            test_ids = [sample_id for sample_id in test_ids if _branch_view_keep(sample_id, selector, sample_metadata)]
        if test_ids:
            specs.append((test_ids, "test", task.get("fold_id") if phase == "FIT_CV" else None, False))

    # One prediction block per spec, each paired 1:1 with an exactly-matching y_true block (dag-ml
    # scoring requires target units == prediction units). dag-ml matches block↔target by unit set.
    # Skip an empty spec (a branch partition with no validation sample in this fold).
    predictions: list[dict[str, Any]] = []
    regression_targets: list[dict[str, Any]] = []
    classification_probabilities: list[dict[str, Any]] = []
    votes_over_folds = _votes_over_folds(task, graph_node.get("metadata") or {})
    for spec_ids, partition, spec_fold, spec_include_augmented in specs:
        if partial_profile and spec_ids:
            assert isinstance(availability, dict) and source_index is not None and isinstance(partial_source_name, str)
            presence = checked_source_presence(resolver, spec_ids, source_index, partial_source_name,
                                               availability, fold_label=fold_label)
            spec_ids = [sample for sample, present in zip(spec_ids, presence, strict=True) if present]
            spec_include_augmented = False
        if not spec_ids:
            continue
        if generated_views is None and named_input is None:
            view_partition = ""
        else:
            if phase == "FIT_CV":
                view_partitions = {"validation": "fold_validation", "train": "fold_train", "test": "predict"}
            elif phase == "REFIT":
                view_partitions = {"final": "full_train", "test": "predict"}
            elif phase == "PREDICT":
                view_partitions = {"final": "predict"}
            else:
                raise ValueError(f"unsupported generated-view phase {phase!r}")
            if partition not in view_partitions:
                raise ValueError(f"no native data view for report partition {partition!r} in phase {phase!r}")
            view_partition = view_partitions[partition]
        # Both decisions and probabilities see one materialization. A second
        # transform could draw another augmentation or lose a source mask.
        features, options = _features(spec_ids, spec_include_augmented, view_partition)
        names = fitted_names
        if proba_output:
            names = [json.dumps(float(label)) if partial_profile else str(label) for label in estimator.classes_]
        point = {
            "prediction_id": f"pred:{node_id}:{phase}:{variant_label}:{fold_label}:{partition}",
            "producer_node": node_id,
            **({"producer_port": "oof"} if dual_probability_output or declares_oof else {}),
            "partition": partition,
            "fold_id": spec_fold,
            "sample_ids": spec_ids,
            "values": _predict(spec_ids, spec_include_augmented, view_partition, features, options, trace_test=partition == "test"),
            "target_names": names,
        }
        predictions.append(point)
        capture = (not proba_output and len(fitted_names) == 1 and target_domain_policy is None
                   and not (votes_over_folds and partition == "validation")
                   and (resolver._dataset.is_classification or isinstance(y_transform, CategoricalTargetTransform))
                   and callable(getattr(estimator, "predict_proba", None))
                   and ("no_class_probabilities", node_id, task.get("variant_id")) not in model_store)
        if target_domain_policy is not None and phase == "REFIT" and partition == "final" and callable(getattr(estimator, "predict_proba", None)):
            from .target_domains import NO_LEARNED_BIN_PROBABILITIES

            warnings.warn(NO_LEARNED_BIN_PROBABILITIES, stacklevel=2)
        if dual_probability_output or capture:
            with _optional_probabilities(task, estimator, model_store, classification_probabilities, required=dual_probability_output):
                distribution = _predict(spec_ids, spec_include_augmented, view_partition, features, options, full_probabilities=True)
                if dual_probability_output:
                    predictions.append({
                        **point, "prediction_id": f"{point['prediction_id']}:proba", "producer_port": "proba",
                        "values": distribution,
                        "target_names": [json.dumps(float(label)) if partial_profile else str(label) for label in estimator.classes_],
                    })
                if capture:
                    classes = None
                    binned = isinstance(y_transform, CategoricalTargetTransform)
                    if binned:
                        # A bin without any training sample keeps its column, with zero mass.
                        classes = tuple(map(float, range(_bin_count(y_transform))))
                    elif resolver._dataset.is_classification and (phase == "FIT_CV" or _branch_selector(task) is not None):
                        # A fold or a group may lack a class. Its column stays, with zero mass.
                        classes = resolver.training_class_ids
                    classification_probabilities.append(_probability_block(
                        point, estimator, distribution, training_classes=classes, y_transform=None if binned else y_transform,
                    ))
        if phase != "PREDICT" and not residual_mode and not proba_output:
            target_block = resolver.resolve_targets(resolver.target_sample_ids(spec_ids))
            true_values = np.asarray(target_block["values"], dtype=float).reshape(len(spec_ids), -1)
            if isinstance(y_transform, CategoricalTargetTransform):
                true_values = np.asarray(call_operator(task, model_store, y_transform.transform, true_values), dtype=float).reshape(len(spec_ids), -1)
            regression_targets.append({
                "level": "sample",
                "unit_ids": [{"level": "sample", "id": sample_id} for sample_id in spec_ids],
                "values": true_values.tolist(),
                "target_names": names,
                **({"validity_masks": target_block["validity_masks"]} if "validity_masks" in target_block else {}),
            })

    artifacts: list[dict[str, Any]] = []
    artifact_handles: dict[str, Any] = {}
    if (phase == "FIT_CV" and (graph_node.get("metadata") or {}).get("nirs4all_stack_fold_capture")
            and fold_label in (graph_node.get("metadata") or {}).get("nirs4all_stack_outer_fold_ids", [])):
        model_store[("stacking_fold_estimator", node_id, variant_label, fold_label)] = estimator
    if phase == "REFIT":
        model_store[artifact_handle] = {
            "estimator": (_PartitionJoinedEstimator(estimator, joined_chain, joined_chain.metadata_key())
                          if isinstance(joined_chain, _PartitionedXChain) else
                          _DuplicationJoinedEstimator(estimator, joined_chain)
                          if isinstance(joined_chain, _DuplicatedXChain) else estimator),
            "y_transform": y_transform,
            "target_decoder": resolver.target_decoder(),
            "target_names": fitted_names,
            "best_params": _refit_model_params(task, node_id, selected_model_params),
        }
        if (graph_node.get("metadata") or {}).get("nirs4all_stack_fold_capture"):
            model_store[artifact_handle]["fold_estimators"] = {
                key[3]: value for key, value in model_store.items()
                if isinstance(key, tuple) and len(key) == 4
                and key[:3] == ("stacking_fold_estimator", node_id, variant_label)
            }
        artifact_ref = {"id": artifact_id, "kind": "sklearn_estimator", "controller_id": controller_id, "backend": "joblib"}
        if partial_profile:
            from .multimodal_contracts import emit_late_partial_refit_origin

            assert isinstance(availability, dict)
            partial_artifact_ref = emit_late_partial_refit_origin(
                task, estimator, graph_node=graph_node, dataset=resolver._dataset,
                fit_sample_ids=fit_ids, target_names=availability["target_names"],
                source_name=partial_source_name, availability=availability,
                target_decoder=resolver.target_decoder(),
            )
            bundle = model_store[artifact_handle]
            bundle["late_partial_refit_origin"] = copy.deepcopy(estimator._nirs4all_late_partial_refit_origin)
            bundle["late_partial_refit_fingerprint"] = estimator._nirs4all_late_partial_refit_fingerprint
            artifact_ref = partial_artifact_ref
            from .multimodal_contracts import validate_late_partial_refit_origin

            validate_late_partial_refit_origin(bundle, artifact_ref)
        if named_input is not None:
            if named_artifact_ref is None:
                raise ValueError("named REFIT did not emit its actual completed-fit origin")
            bundle = model_store[artifact_handle]
            bundle["named_refit_origin"] = json.loads(json.dumps(estimator._nirs4all_named_refit_origin))
            bundle["named_refit_fingerprint"] = estimator._nirs4all_named_refit_fingerprint
            artifact_ref = named_artifact_ref
            validate_named_refit_origin(bundle, artifact_ref)
        if graph_metadata and "python_torch_profile" in graph_metadata:
            from .torch_topology_replay import emit_refit_attestation

            emit_refit_attestation(task, graph_node, model_store[artifact_handle], artifact_ref, fit_ids,
                                   graph_metadata, node_lookup, edges or [])
        artifacts.append(artifact_ref)
        artifact_handles[artifact_id] = {"handle": artifact_handle, "kind": "model", "owner_controller": controller_id}

    result = _build_result(task, predictions, artifacts, artifact_handles, regression_targets, classification_probabilities)
    if phase in ("FIT_CV", "REFIT"):
        width = getattr(model, "n_features_in_", None)
        if width is None and estimator is model and isinstance(x_train, np.ndarray) and x_train.ndim == 2:
            width = x_train.shape[1]
        if isinstance(width, (int, np.integer)) and width > 0:
            result["lineage"]["metrics"]["n_features"] = float(width)
    if isinstance(joined_chain, _PredictionFeatureChain) and joined_chain.branches and phase in ("FIT_CV", "REFIT"):
        result["lineage"]["metrics"]["n_features"] = float(x_train.shape[1])
        if phase == "REFIT":
            estimator._nirs4all_mixed_columns = joined_chain.columns
            estimator._nirs4all_mixed_branches = joined_chain.branches
            if joined_chain.features_first:
                estimator._nirs4all_features_first = True
    if target_domain is not None:
        result["lineage"]["target_domain"] = copy.deepcopy(target_domain)
    if generated_views is not None:
        reads = generated_views.consumed_data_views()
        if reads:
            result["consumed_data_views"] = reads
    return result


def _partial_meta_feature_matrix(specs: list[dict[str, Any]], node_id: str, resolver: Any,
                                 node_lookup: Callable[[str], dict[str, Any]], availability: dict[str, Any],
                                 fold_label: str | None) -> tuple[list[str], np.ndarray]:
    """Verify native joined features and preserve full source/class column order."""
    from .source_missing import checked_prediction_features, checked_source_presence

    layout = node_lookup(node_id)["metadata"]["nirs4all_source_stacking"]
    sources = layout["sources"]
    if not specs or len(specs) != len(sources):
        raise ValueError("partial meta features require every declared native source input")
    ids = list(specs[0]["sample_ids"])
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("partial meta features require unique ordered native sample IDs")
    columns = []
    for spec, source in zip(specs, sources, strict=True):
        metadata = node_lookup(spec["producer_node"]).get("metadata") or {}
        binding = metadata.get("nirs4all_source_stacking") or {}
        name, index = source["source_name"], source["source_index"]
        if (spec["sample_ids"] != ids or binding.get("layout_fingerprint") != layout["fingerprint"]
                or binding.get("source") != source or metadata.get("source_name") != name
                or metadata.get("source_index") != index or metadata.get("prediction_availability_source") != name
                or binding.get("target_policy") != layout["target_policy"]
                or binding.get("missing_source_policy") != layout["missing_source_policy"]):
            raise ValueError("native prediction source order/schema disagrees with the signed layout")
        presence = checked_source_presence(resolver, ids, index, name, availability, fold_label=fold_label)
        values = checked_prediction_features(spec, presence)
        expected_names = ([json.dumps(float(label)) for label in availability["class_labels"]]
                          if "class_labels" in availability else availability["target_names"])
        if values.shape[1] != len(expected_names) or spec.get("target_names") != expected_names:
            raise ValueError("native source prediction columns differ from the signed full target/class table")
        if "class_labels" in availability:
            if spec.get("source_port") != "proba":
                raise ValueError("partial classification requires the signed probability source port")
            observed = values[presence]
            if np.any(observed < 0) or np.any(observed > 1) or not np.allclose(observed.sum(axis=1), 1, rtol=0, atol=_PROBABILITY_SUM_TOLERANCE):
                raise ValueError("present source classification features must be genuine complete probability distributions")
        elif "class_labels" not in availability and spec.get("source_port", "oof") != "oof":
            raise ValueError("partial regression requires original target-space predictions")
        columns.append(np.column_stack([values, presence.astype(float)])
                       if layout["missing_source_policy"] == "zero_with_indicator" else values)
    return ids, np.column_stack(columns)


def _stacking_specs(task: dict[str, Any], delivery: str) -> list[dict[str, Any]]:
    """Apply scheduler-provided coordinates to the original prediction buffers."""
    if not task.get("stacking_features"):
        raise ValueError("meta-model execution requires ordered stacking features from DAG-ML")
    specs = []
    for source in task["stacking_features"].get(delivery, []):
        spec = task["prediction_inputs"][source["key"]]
        indices = source.get("row_indices")
        column = source.get("column")
        if indices or column is not None:
            spec = dict(spec)
            if indices:
                for field in ("sample_ids", "unit_ids", "values", "feature_validity_masks", "source_presence"):
                    rows = spec.get(field)
                    if rows is not None and len(rows):
                        spec[field] = [rows[i] for i in indices]
            if column is not None:
                spec["values"] = np.asarray(spec["values"], dtype=float)[:, column:column + 1]
                spec["prediction_width"] = 1
                if spec.get("target_names"):
                    spec["target_names"] = [spec["target_names"][column]]
        specs.append(spec)
    return specs


def _stacking_schema(task: dict[str, Any], delivery: str) -> list[dict[str, Any]]:
    """Retain the ordered, pre-projection column identities without row data."""
    schema = []
    for source in task["stacking_features"][delivery]:
        spec = task["prediction_inputs"][source["key"]]
        schema.append({
            "producer_node": spec["producer_node"], "source_port": spec["source_port"],
            "width": spec["prediction_width"], "target_names": list(spec.get("target_names", [])),
            "column": source.get("column"), "reduction": source.get("reduction"),
        })
    return schema


def _meta_feature_matrix(specs: list[dict[str, Any]], node_id: str,
                         *, resolver: MaterializationResolver | None = None,
                         node_lookup: Callable[[str], dict[str, Any]] | None = None,
                         fold_label: str | None = None,
                         availability: dict[str, Any] | None = None) -> tuple[list[str], np.ndarray]:
    """Expose the owner-ordered blocks to the estimator, preserving signed source availability."""
    if node_lookup is not None and (node_lookup(node_id).get("metadata") or {}).get("prediction_availability_meta"):
        if resolver is None or availability is None:
            raise ValueError("partial meta features require signed availability without probability projection")
        return _partial_meta_feature_matrix(specs, node_id, resolver, node_lookup, availability, fold_label)
    sample_ids = list(specs[0]["sample_ids"])
    blocks = [np.asarray(spec["values"], dtype=float) for spec in specs]
    matrix = blocks[0] if len(blocks) == 1 else np.column_stack(blocks)
    if node_lookup is None:
        return sample_ids, matrix
    layout = (node_lookup(node_id).get("metadata") or {}).get("nirs4all_source_stacking") or {}
    policy = layout.get("missing_source_policy", "error")
    if policy == "error":
        return sample_ids, matrix
    if policy != "zero_with_indicator" or resolver is None:
        raise ValueError("unsupported source-stacking availability layout")
    from .source_missing import append_source_presence

    columns: list[np.ndarray] = []
    seen: list[str] = []
    offset = 0
    for spec in specs:
        metadata = node_lookup(spec["producer_node"]).get("metadata") or {}
        binding = metadata.get("nirs4all_source_stacking") or {}
        source = binding.get("source") or {}
        index = metadata.get("source_index")
        if (binding.get("layout_fingerprint") != layout.get("fingerprint")
                or binding.get("missing_source_policy") != policy
                or type(index) is not int or source not in layout.get("sources", [])
                or source.get("source_index") != index or source.get("source_name") != metadata.get("source_name")):
            raise ValueError("base prediction source binding disagrees with the meta availability layout")
        seen.append(source["source_name"])
        width = np.asarray(spec["values"]).reshape(len(spec["sample_ids"]), -1).shape[1]
        presence = resolver.resolve_source_presence(sample_ids, index, fold_label=fold_label)
        columns.append(append_source_presence(matrix[:, offset:offset + width], presence))
        offset += width
    if len(set(seen)) != len(seen) or set(seen) != {source["source_name"] for source in layout["sources"]}:
        raise ValueError("meta availability features require each declared source exactly once")
    return sample_ids, np.column_stack(columns)


def run_meta_model_node(
    task: dict[str, Any],
    resolver: MaterializationResolver,
    node_lookup: Callable[[str], dict[str, Any]],
    model_store: MutableMapping[Any, Any],
    *, graph_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit on DAG-ML validation OOF rows and predict only on the separate evaluation deliveries.

    In FIT_CV the fit rows come from the parent fold's inner OOF. REFIT uses the declared
    refit pool. PREDICT consumes final rows and the model retained during REFIT.
    """
    node_plan = task["node_plan"]
    node_id = node_plan["node_id"]
    controller_id = node_plan["controller_id"]
    phase = task["phase"]
    diagram = active_diagram_trace() if phase == "REFIT" else None
    variant_label = task.get("variant_id") or "base"
    fold_label = task.get("fold_id") or "nofold"
    metadata = node_lookup(node_id).get("metadata") or {}
    partial_profile = bool(metadata.get("prediction_availability_meta"))
    availability = (graph_metadata or {}).get("prediction_availability")
    source_layout = metadata.get("nirs4all_source_stacking") or {}
    target_policy = source_layout.get("target_policy", "complete")
    if metadata.get("stacking_column_projection") and (partial_profile or source_layout.get("missing_source_policy") == "zero_with_indicator"):
        raise ValueError("source availability requires unprojected prediction columns")
    if partial_profile:
        if (not isinstance(availability, dict) or source_layout.get("schema") != "nirs4all.source-stacking-layout.v4"
                or target_policy not in {"complete", "per_target"}):
            raise ValueError("partial meta model requires signed availability and its exact layout")
        from .source_missing import checked_target_validity
    partial_artifact_ref = None
    probability_output = metadata.get("nirs4all_prediction_output") == "proba"
    dual_probability_output = "proba" in metadata.get("auxiliary_prediction_ports", [])

    votes_over_folds = not probability_output and not dual_probability_output and _votes_over_folds(task, metadata)
    fold_class_probabilities: list[dict[str, Any]] = []

    def feature_matrix(specs: list[dict[str, Any]]) -> tuple[list[str], np.ndarray]:
        return _meta_feature_matrix(
            specs, node_id,
            resolver=resolver, node_lookup=node_lookup,
            fold_label=task.get("fold_id") if phase == "FIT_CV" else "refit",
            availability=availability if partial_profile else None,
        )

    def prediction_blocks(estimator: Any, features: np.ndarray, sample_ids: list[str],
                          partition: str, fold_id: str | None, target_names: list[str],
                          *, trace_specs: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        required = probability_output or dual_probability_output
        capture = required or (resolver._dataset.is_classification and callable(getattr(estimator, "predict_proba", None))
                               and ("no_class_probabilities", node_id, task.get("variant_id")) not in model_store)
        distribution = call_operator(task, model_store, _probability_matrix, estimator, features, len(sample_ids)) if required else None
        if probability_output:
            # Scalar projection for the next stack, never a nominal decision.
            assert distribution is not None
            column = 1 if distribution.shape[1] == 2 else 0
            values = distribution[:, column:column + 1]
        else:
            values = call_operator(task, model_store, lambda: np.asarray(estimator.predict(features), dtype=float).reshape(len(sample_ids), -1))
        if diagram is not None and trace_specs is not None:
            diagram.fusion(task, "test", features, trace_specs, values)
        primary = _meta_prediction_block(
            node_id, phase, variant_label, fold_label, partition, fold_id, sample_ids,
            values, target_names,
            producer_port="oof" if dual_probability_output else None,
        )
        if (capture and (phase != "PREDICT" or not probability_output)
                and not (votes_over_folds and partition == "validation")):
            fixed = phase == "FIT_CV" and resolver._dataset.is_classification and not probability_output
            with _optional_probabilities(task, estimator, model_store, fold_class_probabilities, required=required):
                rows = _probability_matrix(estimator, features, len(sample_ids)) if distribution is None else distribution
                fold_class_probabilities.append(_probability_block(
                    primary, estimator, rows.tolist(), hard=not probability_output,
                    training_classes=resolver.training_class_ids if fixed else None,
                ))
        if not dual_probability_output:
            return [primary]
        assert distribution is not None
        auxiliary = _meta_prediction_block(
            node_id, phase, variant_label, fold_label, partition, fold_id, sample_ids,
            distribution, [json.dumps(float(label)) if partial_profile else str(label) for label in estimator.classes_], producer_port="proba",
        )
        return [primary, auxiliary]

    if phase == "PREDICT":
        # PREDICT replays the persisted meta-learner over the base producers' PREDICT-set predictions
        # (the `:predict` off-fold inputs); there are no Validation OOF inputs to fit on. dag-ml only
        # delivers `:predict` inputs here when each base producer emitted a PREDICT block, so a missing
        # one is a real wiring error.
        artifact_handle = _stable_handle(_artifact_id(node_id, variant_label))
        estimator = model_store[artifact_handle]["estimator"]
        if partial_profile:
            from .multimodal_contracts import validate_late_partial_refit_origin

            validate_late_partial_refit_origin(model_store[artifact_handle])
        predict_specs = _stacking_specs(task, "predict")
        if not predict_specs:
            raise ValueError(f"meta-model node {node_id!r} REFIT/PREDICT received no `:predict` off-fold inputs (no base predict-set predictions)")
        if "stacking_schema" not in model_store[artifact_handle]:
            raise ValueError("missing fitted stacking schema")
        if model_store[artifact_handle]["stacking_schema"] != _stacking_schema(task, "predict"):
            raise ValueError("prediction columns differ from the fitted stacking schema")
        sample_ids, x_meta = feature_matrix(predict_specs)
        predictions = prediction_blocks(estimator, x_meta, sample_ids, "final", None, model_store[artifact_handle]["target_names"])
        return _build_result(task, predictions, [], {}, classification_probabilities=fold_class_probabilities)

    # FIT_CV + REFIT both fit on Validation OOF. The unsuffixed OOF specs are the
    # meta-learner's training features; in FIT_CV they are inner OOF, in REFIT the full OOF.
    oof_specs = _stacking_specs(task, "oof")
    if not oof_specs:
        raise ValueError(f"meta-model node {node_id!r} received no Validation OOF inputs to fit on")
    sample_ids, x_meta = feature_matrix(oof_specs)
    retained = _mixed_training_ids(sample_ids, resolver, graph_metadata, model_store)
    if len(retained) != len(sample_ids):
        index = {sample: row for row, sample in enumerate(sample_ids)}
        x_meta = x_meta[[index[sample] for sample in retained]]
        sample_ids = retained
    train_target = resolver.resolve_targets(sample_ids)
    if "validity_masks" in train_target and not (partial_profile and target_policy == "per_target"):
        raise ValueError("late fusion partial targets require the signed per_target profile")
    target_mask = None
    if partial_profile:
        assert isinstance(availability, dict)
        target_mask = checked_target_validity(train_target, sample_ids, availability, fitting=True)
        if target_policy == "per_target":
            # Filter only the FIT rows. The native OOF/evaluation universes and
            # their feature masks stay intact for subsequent predictions.
            observed = np.asarray(target_mask.any(axis=1)).reshape(-1)
            if not observed.any():
                raise ValueError("partial meta model has no observed target fit rows")
            sample_ids = [sample for sample, active in zip(sample_ids, observed, strict=True) if active]
            x_meta = x_meta[observed]
            target_mask = target_mask[observed]
            train_target = resolver.resolve_targets(sample_ids)
    y_meta = np.asarray(train_target["values"], dtype=float)

    artifact_id = _artifact_id(node_id, variant_label)
    artifact_handle = _stable_handle(artifact_id)
    fit_estimator: Any = route_graph_node(node_lookup(node_id), variant_overrides=_variant_overrides(task, node_id))
    from .training_controls import apply_model_training_controls, report_model_training_controls

    selected: dict[str, Any] = {}
    if metadata.get("nirs4all_stack_search_steps"):
        selected = _resolve_finetune_best_params(
            graph_node=node_lookup(node_id), node_id=node_id, variant_label=variant_label, model=fit_estimator,
            resolver=resolver, model_store=model_store, task=task, train_ids=sample_ids, node_lookup=node_lookup,
        )
        fit_estimator.set_params(**selected)
    training_controls = (
        apply_model_training_controls(fit_estimator, metadata, phase)
        if any(key in metadata for key in ("nirs4all_train_params", "nirs4all_refit_params")) else None
    )
    if partial_profile:
        assert isinstance(availability, dict) and target_mask is not None
        if target_policy == "per_target":
            fit_estimator = _PerTargetLateEstimator(fit_estimator, "meta")
            from .experimental_units import native_fit_weights

            weights = native_fit_weights(task, resolver._dataset, resolver._identity, sample_ids,
                                        target_names=train_target["target_names"], per_target=True)
            call_operator(task, model_store, fit_estimator.fit, x_meta, y_meta, target_mask=target_mask.reshape(y_meta.shape), sample_weight=weights)
        else:
            if not target_mask.all():
                raise ValueError("complete meta target policy cannot fit missing labels")
            from .experimental_units import native_fit_weights, weighted_fit_kwargs

            weights = native_fit_weights(task, resolver._dataset, resolver._identity, sample_ids)
            call_operator(task, model_store, fit_estimator.fit, x_meta, y_meta, **weighted_fit_kwargs(fit_estimator, weights))
        from .multimodal_contracts import bind_input_contract

        bind_input_contract(fit_estimator, resolver._dataset, None)
        _bind_partial_model_contract(fit_estimator, resolver, availability, source_layout,
                                     sample_ids, target_mask, source_name=None)
    else:
        from .experimental_units import native_fit_weights, weighted_fit_kwargs

        weights = native_fit_weights(task, resolver._dataset, resolver._identity, sample_ids)
        call_operator(task, model_store, fit_estimator.fit, x_meta, y_meta, **weighted_fit_kwargs(fit_estimator, weights))
    if diagram is not None:
        if partial_profile or metadata.get("stacking_column_projection"):
            raise ValueError("Measured fusion diagrams require unprojected prediction columns")
        diagram.fusion(task, "fit", x_meta, oof_specs)
    if weights is not None:
        fit_estimator._nirs4all_fit_influence = copy.deepcopy(task["fit_influence"])
    source_layout = metadata.get("nirs4all_source_stacking") or {}
    if source_layout.get("missing_source_policy") == "zero_with_indicator":
        fit_estimator.multimodal_missing_source_policy = "zero_with_indicator"
        fit_estimator.multimodal_source_names = tuple(
            (node_lookup(spec["producer_node"]).get("metadata") or {})["source_name"] for spec in oof_specs
        )
    if training_controls is not None:
        fit_estimator._nirs4all_training_controls = training_controls
        report_model_training_controls(training_controls, fit_estimator, len(sample_ids))

    fold_predictions: list[dict[str, Any]] = []
    fold_targets: list[dict[str, Any]] = []
    if phase == "FIT_CV":
        # The outer rows must be distinct from the inner rows just used to fit.
        # Refuse a direct/old lowering rather than silently emitting optimistic
        # same-fold predictions.
        outer_specs = _stacking_specs(task, "outer")
        if not outer_specs:
            raise ValueError(
                f"meta-model node {node_id!r} FIT_CV received no `:outer` OOF evaluation inputs; "
                "nested scheduler evidence is required"
            )
        outer_ids, x_outer = feature_matrix(outer_specs)
        # DAG-ML delivers the rows sorted by the text of their ID: 10 before 2.
        rows = sorted(range(len(outer_ids)), key=lambda row: resolver._identity.to_int(outer_ids[row]))
        outer_ids, x_outer = [outer_ids[row] for row in rows], x_outer[rows]
        target = _meta_target_block(outer_ids, resolver.resolve_targets(outer_ids), allow_partial=partial_profile and target_policy == "per_target")
        fold_predictions.extend(prediction_blocks(fit_estimator, x_outer, outer_ids, "validation", task.get("fold_id"), target["target_names"]))
        fold_targets.append(target)
        test_specs = _stacking_specs(task, "test")
        if test_specs:
            test_ids, x_test = feature_matrix(test_specs)
            test_target = _meta_target_block(test_ids, resolver.resolve_targets(test_ids), allow_partial=partial_profile and target_policy == "per_target")
            fold_predictions.extend(prediction_blocks(fit_estimator, x_test, test_ids, "test", task.get("fold_id"), test_target["target_names"]))
            fold_targets.append(test_target)
        if metadata.get("nirs4all_stack_fold_capture") and fold_label in metadata.get("nirs4all_stack_outer_fold_ids", []):
            model_store[("stacking_fold_estimator", node_id, variant_label, fold_label)] = (fit_estimator, _stacking_schema(task, "oof"))

    artifacts: list[dict[str, Any]] = []
    artifact_handles: dict[str, Any] = {}
    if phase == "REFIT":
        _attach_search_evidence(fit_estimator, model_store, node_id, variant_label, task)
        model_store[artifact_handle] = {
            "estimator": fit_estimator, "y_transform": None, "target_decoder": resolver.target_decoder(),
            "best_params": _refit_model_params(task, node_id, selected),
            "target_names": train_target.get("target_names", ["y"] if y_meta.ndim == 1 or y_meta.shape[1] == 1 else [f"y{i}" for i in range(y_meta.shape[1])]),
        }
        model_store[artifact_handle]["stacking_schema"] = _stacking_schema(task, "oof")
        if metadata.get("nirs4all_stack_fold_capture"):
            paired_folds = {
                key[3]: value for key, value in model_store.items()
                if isinstance(key, tuple) and len(key) == 4
                and key[:3] == ("stacking_fold_estimator", node_id, variant_label)
            }
            model_store[artifact_handle]["fold_estimators"] = {fold: item[0] for fold, item in paired_folds.items()}
            model_store[artifact_handle]["fold_stacking_schemas"] = {fold: item[1] for fold, item in paired_folds.items()}
        artifact_ref = {"id": artifact_id, "kind": "sklearn_estimator", "controller_id": controller_id, "backend": "joblib"}
        if partial_profile:
            from .multimodal_contracts import emit_late_partial_refit_origin

            assert isinstance(availability, dict)
            partial_artifact_ref = emit_late_partial_refit_origin(
                task, fit_estimator, graph_node=node_lookup(node_id), dataset=resolver._dataset,
                fit_sample_ids=sample_ids, target_names=availability["target_names"], source_name=None,
                availability=availability, target_decoder=resolver.target_decoder(),
            )
            bundle = model_store[artifact_handle]
            bundle["late_partial_refit_origin"] = copy.deepcopy(fit_estimator._nirs4all_late_partial_refit_origin)
            bundle["late_partial_refit_fingerprint"] = fit_estimator._nirs4all_late_partial_refit_fingerprint
            artifact_ref = partial_artifact_ref
            from .multimodal_contracts import validate_late_partial_refit_origin

            validate_late_partial_refit_origin(bundle, artifact_ref)
        if graph_metadata and "python_torch_profile" in graph_metadata:
            from .torch_topology_replay import emit_refit_attestation

            emit_refit_attestation(task, node_lookup(node_id), model_store[artifact_handle], artifact_ref, sample_ids,
                                   graph_metadata, node_lookup, [])
        artifacts.append(artifact_ref)
        artifact_handles[artifact_id] = {"handle": artifact_handle, "kind": "model", "owner_controller": controller_id}

        # Predict the held-out TEST set from the base producers' `:refit` off-fold predictions (their
        # held-out Test predictions). The meta-model was fit on Validation OOF ONLY (above), so this is
        # leakage-safe: the Test meta-features come from base Test predictions, never OOF/train. Emit a
        # `(test, fold_id=None)` block so dag-ml scores best_rmse (off-fold convention, like a base model).
        test_specs = _stacking_specs(task, "refit")
        if test_specs:
            test_ids, x_test = feature_matrix(test_specs)
            target = _meta_target_block(test_ids, resolver.resolve_targets(test_ids), allow_partial=partial_profile and target_policy == "per_target")
            fold_predictions.extend(prediction_blocks(
                fit_estimator, x_test, test_ids, "test", None, target["target_names"], trace_specs=test_specs,
            ))
            fold_targets.append(target)
        elif not (graph_metadata and "python_torch_profile" in graph_metadata):  # Its signed outcome has no predictions here.
            # Without test rows, the final stack predicts its training rows, as a plain model does. Without this
            # report it has no final row, and another model of the run is taken for the best one.
            fit_ids, inputs = sorted(sample_ids, key=resolver._identity.to_int), {}
            for key, spec in task["prediction_inputs"].items():
                rows = model_store.get(("refit_rows", spec["producer_node"], variant_label, spec["source_port"]), {})
                if not partial_profile:  # There, a row without this source has no prediction and keeps its placeholder.
                    fit_ids = [sample for sample in fit_ids if sample in rows]
                inputs[key] = {**spec, "values": [rows.get(sample, value) for sample, value in zip(spec["sample_ids"], spec["values"], strict=True)]}
            if fit_ids:
                ids, x_fit = feature_matrix(_stacking_specs({**task, "prediction_inputs": inputs}, "oof"))
                target = _meta_target_block(fit_ids, resolver.resolve_targets(fit_ids), allow_partial=partial_profile and target_policy == "per_target")
                position = {sample: row for row, sample in enumerate(ids)}
                fold_predictions.extend(prediction_blocks(fit_estimator, x_fit[[position[sample] for sample in fit_ids]], fit_ids, "final", None, target["target_names"]))
                fold_targets.append(target)

    result = _build_result(task, fold_predictions, artifacts, artifact_handles, fold_targets, fold_class_probabilities)
    result["lineage"]["metrics"]["n_features"] = float(x_meta.shape[1])
    return result


def _meta_prediction_block(
    node_id: str, phase: str, variant_label: str, fold_label: str, partition: str,
    fold_id: str | None, sample_ids: list[str], values: np.ndarray, target_names: list[str],
    producer_port: str | None = None,
) -> dict[str, Any]:
    """A meta-node prediction block for one partition (validation OOF / test / final)."""
    return {
        "prediction_id": f"pred:{node_id}:{phase}:{variant_label}:{fold_label}:{partition}{':' + producer_port if producer_port else ''}",
        "producer_node": node_id,
        **({"producer_port": producer_port} if producer_port else {}),
        "partition": partition,
        "fold_id": fold_id,
        "sample_ids": sample_ids,
        "values": [[float(value) for value in row] for row in values],
        "target_names": target_names,
    }


def _meta_target_block(sample_ids: list[str], resolved: dict[str, Any], *, allow_partial: bool = False) -> dict[str, Any]:
    """The y_true block paired 1:1 with a meta-node prediction block (dag-ml scores against it)."""
    if "validity_masks" in resolved and not allow_partial:
        raise ValueError("late fusion does not support partial targets")
    values = np.asarray(resolved["values"], dtype=float).reshape(len(sample_ids), -1)
    names = resolved.get("target_names", ["y"] if values.shape[1] == 1 else [f"y{i}" for i in range(values.shape[1])])
    return {
        "level": "sample",
        "unit_ids": [{"level": "sample", "id": sample_id} for sample_id in sample_ids],
        "values": values.tolist(),
        "target_names": names,
        **({"validity_masks": resolved["validity_masks"]} if "validity_masks" in resolved else {}),
    }


def _run_node(
    task: dict[str, Any],
    resolver: MaterializationResolver,
    node_lookup: Callable[[str], dict[str, Any]],
    model_store: MutableMapping[Any, Any],
    edges: list[dict[str, Any]] | None = None,
    target_nodes: Sequence[dict[str, Any]] = (),
    sample_metadata: dict[str, dict[str, Any]] | None = None,
    generated_views: GeneratedTaskViews | None = None,
    *, graph_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch a ``NodeTask`` by node kind.

    A STACKING meta-model node (a ``model``-kind node bound to ``controller:nirs4all.meta_model``,
    recognised by its ``prediction_inputs`` of base-branch OOF) runs the meta-model over those OOF
    meta-features. Other ``model``/``tuner`` nodes apply their upstream feature
    and target paths. Bound ``transform`` nodes fit
    their own operator and pass the fitted chain by data-edge handle; unbound transforms are
    reconstructed at the model.
    A ``prediction_join`` (concat-merge) node is also a
    passthrough here — the dag-ml runtime reassembles it natively before any controller runs.

    ``sample_metadata`` (``{wire_id: {col: value}}``) honors separation-branch ``branch_view``
    selectors so each fanned model node sees only its partition.
    """
    from .cancellation import check_cancellation

    check_cancellation()
    node_plan = task["node_plan"]
    kind = node_plan["kind"]
    if kind in ("model", "tuner"):
        _cv_weight_transfer_task_request(task, resolver, node_lookup(node_plan["node_id"]), model_store, edges, target_nodes, generated_views)
    if task.get("data_view_receipts") and generated_views is None:
        raise ValueError("native task has generated view receipts without bound IO views")
    if generated_views is not None:
        if not isinstance(generated_views, GeneratedTaskViews):
            raise TypeError("generated_views must be a GeneratedTaskViews bound to the native task")
        generated_views.validate_task(task)
        if not task.get("data_view_receipts"):
            raise ValueError("generated task is missing native data view receipts")
        # Native FoldTrain selectors set include_augmented even when the
        # qualified pipeline contains no augmentation operator. The IO store
        # checks that selector and materializes only its exact ordered IDs.
        if kind not in ("model", "tuner", "transform") or node_plan["controller_id"] == _META_MODEL_CONTROLLER_ID:
            raise ValueError("generated data views do not yet support this controller kind")
    if kind == "transform" and task.get("data_views"):
        if (node_lookup(node_plan["node_id"]).get("metadata") or {}).get("nirs4all_source_recipe") is not None:
            raise ValueError("source preprocessing recipe cannot perform an independent FIT")
        return _run_fitted_transform_node(task, resolver, node_lookup, model_store, sample_metadata, generated_views, graph_metadata)
    if kind == "feature_join" and (node_lookup(node_plan["node_id"]).get("metadata") or {}).get("merge_mode") == "concat":
        return _run_feature_join_node(task, model_store, node_lookup, edges)
    if kind in ("prediction_join", "mixed_join"):
        metadata = node_lookup(node_plan["node_id"]).get("metadata") or {}
        if metadata.get("prediction_feature_execution") == "native_oof_v1":
            return _run_prediction_feature_join_node(task, model_store, metadata)
    if kind in ("model", "tuner"):
        if node_plan["controller_id"] == _META_MODEL_CONTROLLER_ID:
            result = run_meta_model_node(task, resolver, node_lookup, model_store, graph_metadata=graph_metadata)
        else:
            result = run_model_node(task, resolver, node_lookup, model_store, edges, target_nodes, sample_metadata, generated_views, graph_metadata=graph_metadata)
        if non_finite_predictions(task, result):  # DAG-ML leaves the variant out.
            restore_generators(model_store)
        if task["phase"] == "REFIT":  # DAG-ML gives a stack the out-of-fold predictions of its models, not these.
            model_store.update({
                ("refit_rows", node_plan["node_id"], task.get("variant_id") or "base", block.get("producer_port", "oof")): dict(zip(block["sample_ids"], block["values"], strict=True))
                for block in result["predictions"] if block["partition"] == "final"
            })
        return result
    return _build_result(task, [], [], {})


def run_node(
    task: dict[str, Any], resolver: MaterializationResolver,
    node_lookup: Callable[[str], dict[str, Any]], model_store: MutableMapping[Any, Any],
    edges: list[dict[str, Any]] | None = None, y_transform_node: dict[str, Any] | tuple[dict[str, Any], ...] | None = None,
    sample_metadata: dict[str, dict[str, Any]] | None = None, generated_views: GeneratedTaskViews | None = None,
    *, graph_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Dispatch existing owners within the declared CPU topology task scope."""
    from .named_torch import named_torch_task_scope
    from .torch_topology_replay import predict_torch_task, torch_task_scope

    start_variant(task, model_store)
    # Mixed-language controllers supply one pre-bound operator directly.
    target_nodes = (y_transform_node,) if isinstance(y_transform_node, dict) else y_transform_node or ()
    if (task["node_plan"]["kind"] == "model"
            or task["node_plan"]["controller_id"].startswith("controller:nirs4all.named_torch.")):
        node = node_lookup(task["node_plan"]["node_id"])
        metadata = node.get("metadata") or {}
        if ("named_torch_profile" in metadata or "dsl_model_input" in metadata
                or task["node_plan"]["controller_id"].startswith("controller:nirs4all.named_torch.")):
            if (task["node_plan"]["kind"] != "model"
                    or metadata.get("named_torch_profile") != "cpu_named_intermediate_regression_v1"
                    or metadata.get("dsl_model_input") is None
                    or graph_metadata and "python_torch_profile" in graph_metadata):
                raise ValueError("named Torch requires its distinct admitted named model task")
            from .fixed_cohort_views import FixedCohortTaskViews

            if not isinstance(generated_views, FixedCohortTaskViews) or not task.get("data_view_receipts"):
                raise ValueError("named Torch requires its native receipts and bound fixed-cohort views before the model callback")
            generated_views.validate_task(task)
            with named_torch_task_scope(task, node):
                return _run_node(task, resolver, node_lookup, model_store, edges, target_nodes, sample_metadata, generated_views, graph_metadata=graph_metadata)
    if graph_metadata and "python_torch_profile" in graph_metadata and (target_nodes or generated_views is not None):
        raise ValueError("Python Torch topology: unsigned target transforms or generated views are unsupported")
    with torch_task_scope(task, resolver, node_lookup, edges or [], graph_metadata):
        if graph_metadata and "python_torch_profile" in graph_metadata and task["phase"] == "PREDICT" and task["node_plan"]["kind"] == "model":
            return predict_torch_task(task, resolver, node_lookup, model_store, target_names=graph_metadata["python_torch_profile"]["target_names"])
        return _run_node(task, resolver, node_lookup, model_store, edges, target_nodes, sample_metadata, generated_views, graph_metadata=graph_metadata)


def capture_torch_topology(training: Any, frames: list[dict[str, Any]], store: dict[Any, Any]) -> dict[str, Any]:
    """Retain the complete native-selected Torch closure before detach."""
    from .torch_topology_replay import capture_torch_topology as capture

    return capture(training, frames, store)
