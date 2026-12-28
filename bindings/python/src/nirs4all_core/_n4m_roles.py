"""The sklearn interface of a Methods pipeline and its portable Core envelope."""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ._native import N4M_ROLE_PREFIX, N4M_TRAINED_PIPELINE_SCHEMA


def _roles():
    try:
        from n4m import roles
    except ImportError as exc:  # pragma: no cover - exercised by optional installs
        raise ImportError(
            "n4m role recipes require the nirs4all-methods Python binding with ABI 2.14 "
            "role pipelines. Install `nirs4all-core[methods]`."
        ) from exc
    return roles


def n4m_role_capabilities() -> tuple[dict[str, Any], ...]:
    """The role steps in the Methods catalog."""
    from . import _native

    return tuple({key: tuple(value) if isinstance(value, list) else value for key, value in item.items()}
                 for item in _native.role_capabilities(_roles().manifest()))


def _arrays(value: Any) -> Any:
    """Write NumPy operands, including the individual arrays of a draw stream."""
    if isinstance(value, Mapping):
        return {key: _arrays(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_arrays(item) for item in value]
    if hasattr(value, "to_numpy"):
        value = value.to_numpy()
    return value.tolist() if hasattr(value, "tolist") else value


def _inputs(X: Any, ids: Sequence[str] | None, inputs: Mapping[str, Any], *, fit: bool = True) -> dict[str, Any]:
    from numpy import asarray
    from . import _native

    array = asarray(X)
    if fit and ids is not None and array.dtype.kind == "f" and array.dtype.itemsize != 8:
        raise ValueError("Identified fit requires binary64 features")
    rows, width = array.shape
    return _native.role_inputs(rows, width, ids, _arrays(inputs))


class N4mRolePipeline:
    """A fitted recipe of n4m role steps, portable as N4ME states.

    Args:
        recipe: ``{"pipeline": [step tokens]}``; a deep copy is kept as the
            recipe the fitted states attest.
        pipeline: The fitted native ``n4m.roles.RolePipeline`` of that recipe
            (also used for ``transform``, ``decision_function``,
            ``predict_proba`` and ``steps_info_``).
    """

    def __init__(self, recipe: dict[str, Any], pipeline: Any) -> None:
        self._recipe = copy.deepcopy(recipe)
        self.pipeline = pipeline

    @property
    def recipe(self) -> dict[str, Any]:
        """The recipe of the fitted states (a copy: editing it changes neither the model nor its export)."""

        return copy.deepcopy(self._recipe)

    @property
    def n_features(self) -> int:
        """Input width."""

        return int(self.pipeline.n_features_in_)

    @property
    def feature_names(self) -> list[str] | None:
        """Fitted input column names, in order (None: positional input)."""

        names = getattr(self.pipeline, "feature_names_in_", None)
        return None if names is None else [str(name) for name in names]

    @classmethod
    def fit_recipe(
        cls, recipe: dict[str, Any], X: Any, y: Any = None, *,
        sample_ids: Sequence[str] | None = None, **fit_inputs: Any,
    ) -> N4mRolePipeline:
        """Fit ``recipe`` natively on ``X`` (DataFrame column names are kept) and ``y``.

        ``y`` holds the responses of a final regressor (one or several
        columns) or the labels of a final classifier. Missing or non-finite
        labels are refused. Methods validates all named operands and their
        parameter-dependent requirements. With sample_ids, weights, groups,
        fold IDs, external parameters and ordered draws carry matching IDs in
        a {"sample_ids", "values"} record. X_target also declares paired or
        independent alignment. Axis, feature groups and blocks follow X columns.
        """

        from . import _native

        _native.role_steps(recipe)
        inputs = _inputs(X, sample_ids, fit_inputs) if fit_inputs or sample_ids is not None else {}
        return cls(recipe, _roles().RolePipeline(copy.deepcopy(recipe["pipeline"])).fit(X, y, **inputs))

    @classmethod
    def from_json(cls, source: str | Path) -> N4mRolePipeline:
        """Read a v8 envelope (JSON text or path) and rebuild its fitted pipeline."""

        if isinstance(source, Path) or not source.lstrip().startswith("{"):
            source = Path(source).read_text(encoding="utf-8")
        from . import _native

        return cls(*_native.read_role_pipeline(source, _roles().RolePipeline.from_states))

    def to_json(self, file: str | Path | None = None, *, allow_training_rows: bool = False) -> str:
        """The v8 envelope; also written to ``file`` when given.

        A state that embeds training rows (kernel PLS, LW-PLS, ...) is
        refused unless ``allow_training_rows`` is set.
        """

        from . import _native

        states = self.pipeline.export_states(allow_training_rows=allow_training_rows)
        labels = self.pipeline.label_names_
        document = _native.role_document(self._recipe, self.n_features, self.feature_names, states, None if labels is None else labels.tolist())
        text = json.dumps(document, indent=1)
        if file is not None:
            Path(file).write_text(text + "\n", encoding="utf-8")
        return text

    def predict(self, X: Any) -> Any:
        """Predictions (regressor) or class labels (classifier) of the final model.

        A DataFrame is checked against the fitted column names and order.
        """

        return self.pipeline.predict(X)

    def transform(
        self, X: Any, *, sample_ids: Sequence[str] | None = None, external_parameter: Any = None,
    ) -> Any:
        """Transform features with an optional identified evaluation operand."""
        if external_parameter is not None and sample_ids is not None:
            external_parameter = _inputs(X, sample_ids, {"external_parameter": external_parameter}, fit=False)["external_parameter"]
        return self.pipeline.transform(X, external_parameter=external_parameter)

    def retrain(self, X: Any, y: Any = None, **fit_inputs: Any) -> N4mRolePipeline:
        """Fit the same recipe afresh on new training rows."""

        return type(self).fit_recipe(self._recipe, X, y, **fit_inputs)
