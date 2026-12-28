"""The explainers of the Python packages ``shap`` and ``lime``, for ``nirs4all.explain(engine=...)``.

They ask Core for the predictions of the complete fitted model, so they explain the same columns as the
default engine, one by one. Their answer is the same ``nirs4all.explanation.v1`` record.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from copy import copy
from importlib import import_module
from typing import Any

import numpy as np
from nirs4all_core import NativePipeline

Predict = Callable[[np.ndarray], np.ndarray]


def explain_with(engine: str, model: NativePipeline, x: np.ndarray, *, method: str, names: Sequence[str] | None, **options: Any) -> dict[str, Any]:
    """Explain rows of ``x`` with a Python package and give the explanation record.

    Args:
        engine: ``shap`` or ``lime``.
        model: A model that Core fitted.
        x: Rows to explain and rows of the background.
        method: ``auto``, ``permutation``, ``kernel`` or ``exact`` for ``shap``; ``auto`` for ``lime``.
        names: Names of the columns, when the data has them.
        **options: The options of Core.

    Returns:
        The ``nirs4all.explanation.v1`` record.
    """
    class Explainer:
        """One host call with the rows to explain and their background as binary64 blocks."""

        language = "explain"

        def __call__(self, fields: str, features: bytes, reference: bytes, state: None) -> tuple[str, bytes]:
            try:
                package = import_module(engine)
            except ImportError as error:
                raise ImportError(f"engine='{engine}' needs the package `{engine}`: pip install {engine}. The default engine needs no package.") from error
            version = getattr(package, "__version__", None) or import_module("importlib.metadata").version(engine)

            call = json.loads(fields)
            params, shapes = call["params"], call["rows"]
            rows = np.frombuffer(features).reshape(shapes["x"])
            background = np.frombuffer(reference).reshape(shapes["y"])

            def predict(values: np.ndarray) -> np.ndarray:
                values = np.asarray(values, dtype=float)
                key, name = params["prediction"], params["sample_id"]
                if name is None and not params["metadata"]:
                    answer = model.predict(values)[key]
                else:
                    # All masks describe one sample. Its name must be unique in a batch.
                    ids = [name] if name is not None else None
                    answer = [model.predict(row[None, :], sample_ids=ids, metadata=params["metadata"])[key][0] for row in values]
                return np.asarray(answer).reshape(len(values), params["outputs"])

            seed, outputs = params["seed"], params["outputs"]
            if engine == "lime":
                values, expected = _lime(predict, rows, background, seed, outputs)
            elif call["operator"] == "kernel":
                values, expected = _kernel(package, predict, rows, background, seed)
            else:
                masker = package.maskers.Independent(background, max_samples=len(background))
                if call["operator"] == "exact":
                    made = package.explainers.Exact(predict, masker)(rows)
                else:
                    budget = params["n_permutations"] * (2 * rows.shape[1] + 1)
                    made = package.PermutationExplainer(predict, masker, seed=seed)(rows, max_evals=budget, silent=True)
                values, expected = np.asarray(made.values), np.asarray(made.base_values)
            values = values.reshape(*rows.shape, outputs)
            expected = np.broadcast_to(expected.reshape(-1, outputs), (len(rows), outputs))
            block = np.concatenate((expected[:, None, :], values), axis=1).astype("<f8", copy=False)
            return json.dumps({"shape": [len(rows), block.shape[1] * block.shape[2]], "result": str(version)}), block.tobytes()

    fitted = copy(model)
    fitted._hosts = [*model._hosts, Explainer()]
    if names is not None:
        options.setdefault("feature_names", list(names))
    return fitted.explain(x, engine=engine, method=method, **options)


def _kernel(shap: Any, predict: Predict, x: np.ndarray, background: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """KernelExplainer draws from the NumPy generator that the whole process shares."""
    state = np.random.get_state()  # noqa: NPY002
    np.random.seed(seed % 2**32)  # noqa: NPY002
    try:
        explainer = shap.KernelExplainer(predict, background)
        return np.asarray(explainer.shap_values(x, silent=True)), np.asarray(explainer.expected_value)
    finally:
        np.random.set_state(state)  # noqa: NPY002


def _lime(predict: Predict, x: np.ndarray, background: np.ndarray, seed: int, outputs: int) -> tuple[np.ndarray, np.ndarray]:
    """What each column adds in the line that LIME fits around a row, against the mean of the background."""
    from lime.lime_tabular import LimeTabularExplainer

    values, base = np.zeros((*x.shape, outputs)), np.zeros((len(x), outputs))
    for output in range(outputs):
        explainer = LimeTabularExplainer(background, mode="regression", discretize_continuous=False, feature_selection="none", random_state=seed)
        for at, row in enumerate(x):
            line = explainer.explain_instance(row, lambda rows, output=output: predict(rows)[:, output], num_features=x.shape[1])
            slopes = np.zeros(x.shape[1])
            for column, slope in line.local_exp[1]:
                slopes[column] = slope
            values[at, :, output] = slopes * (row - explainer.scaler.mean_) / explainer.scaler.scale_
            base[at, output] = line.intercept[1]
    return values, base
