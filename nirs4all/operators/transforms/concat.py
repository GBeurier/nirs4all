"""``FeatureConcat`` — a JSON-spec'd horizontal feature concatenation transformer.

This is the single-source, single-processing horizontal-concat lowering of nirs4all's
``concat_transform`` (backlog #27) and ``feature_augmentation`` (backlog #31 / S6) steps onto the
dag-ml engine. Both grow the dataset's *processing* axis (parallel preprocessing layers on the same
samples); for a 2D model nirs4all materializes that axis with the ``FLAT_2D`` layout, which
``reshape``-flattens ``(samples, processings, features)`` → ``(samples, processings × features)`` —
i.e. an ``np.hstack`` of the per-processing layers in processing order (``layout_transformer.py``).
So a 2D model consuming the augmented/concatenated layers sees exactly the same matrix as a
``FeatureUnion`` over the layer transformers. Expressing it as ONE sklearn-compatible transformer
lets the dag-ml engine run it as an ordinary X-chain transform node: the model node reconstructs
``make_pipeline(FeatureConcat(...), model)`` and fits it on fold-train only (leakage-safe), so the
column-count change propagates through fold-val / test apply just like the supervised /
column-changing X-transforms (OSC/EPO/CARS/MC-UVE, backlog #24).

The sub-transformer list is carried as a JSON-serializable ``operations`` spec (a list of
``{"class": "<FQN>", "params": {...}}`` entries, where an entry may itself be a *chain* —
a list of such dicts applied sequentially, or ``None`` for a pass-through "raw" channel) so the
whole node round-trips through the dag-ml compat DSL as a single ``{"class", "params"}`` node. The
transformers are instantiated lazily at ``fit`` time, so an unfitted ``FeatureConcat`` stays
JSON-cloneable.

Pass-through (raw) channel: a ``None`` entry keeps the un-transformed base layer alongside the new
ones — this is the ``feature_augmentation`` raw layer (``[raw, op1(raw), op2(raw), …]``),
lowered as ``FeatureConcat([None, op1, op2, …])``. The raw channel maps to
``sklearn``'s native ``"passthrough"`` ``FeatureUnion`` member (raw columns first, in spec order).

The multi-source host applies channels with Methods transforms separately to each
source before flattening the result. Three-dimensional CNN inputs and nested
concatenations require a different layout.
"""

from __future__ import annotations

import importlib
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import FeatureUnion


def _import_class(fqn: str) -> type:
    """Import a fully-qualified ``module.QualName`` and return the class object."""
    module_name, _, qualname = fqn.rpartition(".")
    if not module_name:
        raise ValueError(f"not a fully-qualified class name: {fqn!r}")
    obj: Any = importlib.import_module(module_name)
    for attr in qualname.split("."):
        obj = getattr(obj, attr)
    if not isinstance(obj, type):
        raise TypeError(f"{fqn!r} resolved to a {type(obj).__name__}, not a class")
    return obj


def _operation_class(operation: Any) -> type:
    """Return the class of a spec, or of the operator that a saved pipeline restored from it."""
    return _import_class(operation["class"]) if isinstance(operation, dict) else type(operation)


class _Chain(BaseEstimator, TransformerMixin):
    """A sequential transformer chain (``[A, B, C] → C(B(A(X)))``) for use inside a ``FeatureUnion``.

    A plain ``make_pipeline`` is unusable here: ``Pipeline.transform`` runs ``check_is_fitted`` on
    itself, which raises ``NotFittedError`` when *every* step is a nirs4all stateless transformer
    (those set no fitted attribute), even right after ``fit``. This wrapper fits/transforms the steps
    directly, so a chain of stateless preprocessings concatenates cleanly.
    """

    def __init__(self, steps: list[Any]):
        self.steps = steps

    def fit(self, X: Any, y: Any = None) -> _Chain:
        self.fitted_: list[Any] = []
        current = X
        for step in self.steps:
            fitted = clone(step)
            current = fitted.fit_transform(current, y)
            self.fitted_.append(fitted)
        return self

    def transform(self, X: Any) -> Any:
        current = X
        for fitted in self.fitted_:
            current = fitted.transform(current)
        return current


def _build_operation(operation: Any, coordinates: tuple[str, ...] | None = None) -> Any:
    """Instantiate one ``operations`` entry: ``None`` (raw pass-through), a single ``{class, params}``, or a chain list."""
    if operation is None:
        # The feature_augmentation extend/add raw layer: keep the base matrix unchanged beside the
        # transformed layers. sklearn's native FeatureUnion member "passthrough" emits X as-is.
        return "passthrough"
    if isinstance(operation, list):
        # Chain [A, B, C] → C(B(A(X))), applied sequentially before concatenation.
        return _Chain([_build_operation(item, coordinates) for item in operation])
    from n4m import roles

    from nirs4all.operators.augmentation.native import as_augmenter
    from nirs4all.pipeline.dagml.methods_operands import bind_branch_transform
    from nirs4all.pipeline.dagml.steps import _needs_wavelength_injection

    transformer = _instantiate_operation(operation)
    if isinstance(transformer, roles.NativeAugmenter):
        transformer = as_augmenter(transformer)
    if isinstance(transformer, roles.NativeSelector):
        from nirs4all.pipeline.dagml.node_runner import _CoordinateTransform

        return _CoordinateTransform(transformer, coordinates or ())
    if _needs_wavelength_injection(transformer):
        if coordinates is None:
            raise ValueError("wavelength-aware feature augmentation requires feature-axis coordinates")
        from nirs4all.pipeline.dagml.node_runner import _CoordinateTransform

        return _CoordinateTransform(transformer, coordinates)
    return bind_branch_transform(transformer, feature_union=True)


def _instantiate_operation(operation: Any) -> Any:
    """Decode a single operation before choosing its execution owner."""
    if not isinstance(operation, dict):
        return clone(operation)
    cls = _import_class(operation["class"])
    from nirs4all.pipeline.dagml.operator_parameters import decode_constructor_value
    from nirs4all.pipeline.dagml.operator_routing import _coerce_json_params

    return cls(**_coerce_json_params(cls, decode_constructor_value(operation.get("params", {}))))


def _operation_needs_coordinates(operation: Any) -> bool:
    """Detect strict wavelength requirements inside serialized feature channels."""
    if operation is None:
        return False
    if isinstance(operation, list):
        return any(_operation_needs_coordinates(item) for item in operation)
    from nirs4all.pipeline.dagml.steps import _needs_wavelength_injection

    instance = _instantiate_operation(operation)
    return _needs_wavelength_injection(instance)


def _has_learned_operation(operation: Any) -> bool:
    """Detect channels whose fitted state needs stable floating-point replay."""
    if operation is None:
        return False
    if isinstance(operation, list):
        return any(_has_learned_operation(item) for item in operation)
    return not getattr(_operation_class(operation), "_stateless", False)


class FeatureConcat(BaseEstimator, TransformerMixin):
    """Fit several sub-transformers and horizontally concatenate their transform outputs.

    Mirrors nirs4all's ``concat_transform`` (replace mode) and ``feature_augmentation`` (extend/add/
    replace) on a single 2D feature matrix: every sub-transformer fits on the same training rows and
    the per-sample outputs are stacked column-wise. Equivalent to ``sklearn.pipeline.FeatureUnion``
    over the supplied operations, but parameterised by a JSON-serializable ``operations`` spec so it
    serializes as one DSL node.

    Args:
        operations: A list whose entries are each either a single transformer spec
            (``{"class": "<FQN>", "params": {...}}``), a *chain* (a list of such specs applied
            sequentially), or ``None`` for a pass-through "raw" channel (the un-transformed base
            layer — the feature_augmentation extend/add raw layer). The raw channel emits its columns
            first, in spec order. A ``shared_fit_id`` on selector specs fits the first
            processing lane once and applies its selected columns to later lanes.
    """

    _stateless = False

    def __init__(self, operations: list[Any] | None = None):
        self.operations = operations

    @property
    def _requires_wavelengths(self) -> bool:
        return any(_operation_needs_coordinates(operation) for operation in self.operations or [])

    @property
    def _requires_source_blocks(self) -> bool:
        """Avoid applying a spectral kernel across source boundaries.

        ``SNV`` and ``SavitzkyGolay`` were classes of nirs4all until 1.10. Alone, they read the joined row, as they did there.
        """
        names = {
            spec["class"] if isinstance(spec, dict) else f"{type(spec).__module__}.{type(spec).__name__}"
            for operation in self.operations or []
            for spec in (operation if isinstance(operation, list) else [operation])
        }
        return any(name.startswith("n4m.roles.") for name in names - {"n4m.roles.SNV", "n4m.roles.SavitzkyGolay"})

    def _make_union(self, coordinates: tuple[str, ...] | None = None) -> FeatureUnion:
        if not self.operations:
            raise ValueError("FeatureConcat requires a non-empty `operations` spec")
        return FeatureUnion(
            [(f"op{index}", _build_operation(operation, coordinates)) for index, operation in enumerate(self.operations)]
        )

    def fit(self, X: Any, y: Any = None, wavelengths: Any = None) -> FeatureConcat:
        # Learned float32 projections can differ after joblib reload because BLAS
        # sees a different array alignment; downstream ill-conditioned models
        # amplify those few ULPs. Keep the fitted and replayed path in float64.
        self._promote_input_ = any(_has_learned_operation(op) for op in self.operations or [])
        values = np.asarray(X, dtype=np.float64) if self._promote_input_ else np.asarray(X)
        coordinates = tuple(str(value) for value in wavelengths) if wavelengths is not None else None
        if any(
            isinstance(item, dict) and item.get("shared_fit_id")
            for operation in self.operations or []
            for item in (operation if isinstance(operation, list) else [operation])
        ):
            # sklearn FeatureUnion fits its channels independently. Legacy's
            # FeatureSelectionController instead fits CARS/MCUVE once on the
            # first processing and reuses the fitted mask on later channels.
            shared: dict[str, Any] = {}
            fitted_channels: list[tuple[str, Any]] = []
            from nirs4all.pipeline.dagml.node_runner import _axis_after_step, _CoordinateTransform

            for index, operation in enumerate(self.operations or []):
                if operation is None:
                    fitted_channels.append((f"op{index}", "passthrough"))
                    continue
                specs = operation if isinstance(operation, list) else [operation]
                current = values
                current_coordinates = coordinates
                fitted_steps = []
                for spec in specs:
                    shared_id = spec.get("shared_fit_id") if isinstance(spec, dict) else None
                    if shared_id is not None and shared_id in shared:
                        fitted = shared[shared_id]
                        current = fitted.transform(current)
                    else:
                        fitted = _build_operation(spec, current_coordinates)
                        current = fitted.fit_transform(current, y)
                        if shared_id is not None:
                            shared[shared_id] = fitted
                    fitted_steps.append(fitted)
                    current_coordinates = _axis_after_step(
                        fitted.transformer if isinstance(fitted, _CoordinateTransform) else fitted,
                        current_coordinates,
                        0,
                    )
                chain = _Chain([])
                chain.fitted_ = fitted_steps
                fitted_channels.append((f"op{index}", chain))
            self.union_ = FeatureUnion(fitted_channels)
        else:
            self.union_ = self._make_union(coordinates)
            self.union_.fit(values, y)
        return self

    def transform(self, X: Any) -> np.ndarray:
        values = np.asarray(X, dtype=np.float64) if self._promote_input_ else np.asarray(X)
        return np.asarray(self.union_.transform(values))

    def channel_widths(self, X: Any) -> tuple[int, ...]:
        """Report fitted output widths so a following operator can preserve processing lanes."""
        values = np.asarray(X, dtype=np.float64) if self._promote_input_ else np.asarray(X)
        widths = []
        for _name, transform in self.union_.transformer_list:
            output = values if transform == "passthrough" else np.asarray(transform.transform(values))
            widths.append(int(output.shape[1]))
        return tuple(widths)
