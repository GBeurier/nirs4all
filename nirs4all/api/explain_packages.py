"""The explainers of the Python packages ``shap`` and ``lime``, for ``nirs4all.explain(engine=...)``.

They ask Core for the predictions of the complete fitted model, so they explain the same columns as the
default engine, one by one. Their answer is the same ``nirs4all.explanation.v1`` record.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from importlib import import_module
from typing import Any

import numpy as np
from nirs4all_core import NativePipeline

SHAP_METHODS = {"permutation": ("permutation_shap", "sampled"), "kernel": ("kernel_shap", "sampled"), "exact": ("exact_shap", "exact")}
OPTIONS = {"n_background", "n_permutations", "background_indices", "sample_indices", "seed", "output", "feature_names"}

Predict = Callable[[np.ndarray], np.ndarray]


def explain_with(engine: str, model: NativePipeline, x: np.ndarray, *, method: str, names: Sequence[str] | None, **options: Any) -> dict[str, Any]:
    """Explain rows of ``x`` with a Python package and give the explanation record.

    Args:
        engine: ``shap`` or ``lime``.
        model: A model that Core fitted.
        x: Rows to explain and rows of the background.
        method: ``auto``, ``permutation``, ``kernel`` or ``exact`` for ``shap``; ``auto`` for ``lime``.
        names: Names of the columns, when the data has them.
        **options: Those of ``OPTIONS``.

    Returns:
        The ``nirs4all.explanation.v1`` record.
    """
    if unknown := sorted(options.keys() - OPTIONS):
        raise ValueError(f"engine='{engine}' does not take `{unknown[0]}`. It takes: {', '.join(sorted(OPTIONS))}; the default engine takes groups of columns too.")
    try:
        package = import_module(engine)
    except ImportError as error:
        raise ImportError(f"engine='{engine}' needs the package `{engine}`: pip install {engine}. The default engine needs no package.") from error
    seed = int(options.get("seed", 0))
    rows = _chosen(options.get("sample_indices"), len(x))
    pool = np.asarray(_chosen(options.get("background_indices"), len(x)))
    count = min(int(options.get("n_background", 100)), len(pool))
    background = x[np.sort(np.random.default_rng(seed).choice(pool, count, replace=False))]
    names = list(options.get("feature_names") or names or [f"x{column}" for column in range(x.shape[1])])
    if len(names) != x.shape[1]:
        raise ValueError(f"`feature_names` has {len(names)} names for {x.shape[1]} columns")
    _, labels, space = _answer(model, x[rows[:1]])

    def predict(values: np.ndarray) -> np.ndarray:
        return _answer(model, np.asarray(values, dtype=float))[0]

    if engine == "shap":
        (values, expected), (kind, exactness) = _shap(package, predict, x[rows], background, method, seed, int(options.get("n_permutations", 10)))
    else:
        if method != "auto":
            raise ValueError("engine='lime' has one method; leave `explainer_type` out.")
        values, expected = _lime(predict, x[rows], background, seed, len(labels))
        kind, exactness = "lime", "surrogate"
    prediction = predict(x[rows])
    additive = kind != "lime"
    index = _output(options.get("output", 0), labels)
    version = getattr(package, "__version__", None) or import_module("importlib.metadata").version(engine)
    axis = np.arange(x.shape[1], dtype=float).tolist()
    return {
        "schema": "nirs4all.explanation.v1",
        "kind": kind,
        "engine": {"name": f"python-{engine}", "version": str(version)},
        "exactness": exactness,
        "additive": additive,
        "group_aggregation": "none",
        "attribution_space": "raw_input",
        "output": {"index": index, "label": labels[index], "space": space},
        "output_labels": labels,
        "axis": {"values": axis, "unit": None, "kind": "feature_index"},
        "feature_names": names,
        "groups": [
            {"label": name, "feature_start": at, "feature_end": at + 1, "axis_start": axis[at], "axis_end": axis[at], "source": "per_feature"}
            for at, name in enumerate(names)
        ],
        "rows": {"count": len(rows), "sample_indices": rows},
        "attributions": values.tolist(),
        "std_error": None,
        "expected_value": expected.tolist(),
        "prediction": prediction.tolist(),
        "additivity_max_abs_error": float(np.abs(values.sum(axis=1) + expected - prediction).max()) if additive else None,
        "settings": {"baseline": "background", "n_background": count, "background_selection": "seeded_without_replacement", "seed": seed},
        "summary": {
            "output_index": index,
            "mean_abs": np.abs(values[:, :, index]).mean(axis=0).tolist(),
            "mean_signed": values[:, :, index].mean(axis=0).tolist(),
        },
    }


def _chosen(indices: Any, count: int) -> list[int]:
    rows = list(range(count)) if indices is None else [int(row) for row in indices]
    if not rows or len(set(rows)) != len(rows) or min(rows) < 0 or max(rows) >= count:
        raise ValueError(f"Name at least one row, each one once, from 0 to {count - 1}")
    return rows


def _output(wanted: int | str, labels: list[Any]) -> int:
    if isinstance(wanted, str) and wanted in labels:
        return labels.index(wanted)
    if isinstance(wanted, int) and 0 <= wanted < len(labels):
        return wanted
    raise ValueError(f"`output`: the model has no output {wanted}; it has {len(labels)}, from 0: {labels}")


def _answer(model: NativePipeline, x: np.ndarray) -> tuple[np.ndarray, list[Any], str]:
    """The predictions, `[row][output]`, with the names of the outputs. A classifier gives its probabilities."""
    answer = model.predict(x)
    if scores := answer.get("classification_probabilities"):
        labels = answer.get("class_labels") or [str(label) for label in scores[0]["class_labels"]]
        return np.asarray(scores[0]["values"]), labels, "class_probability"
    if "class_labels" in answer:
        raise ValueError("This classifier gives the name of a class and no probability, so nothing can be explained.")
    block = answer["outputs"][0]["predictions"][0]
    return np.asarray(block["values"], dtype=float), list(block["target_names"]), "target"


def _shap(shap: Any, predict: Predict, x: np.ndarray, background: np.ndarray, method: str, seed: int, permutations: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[str, str]]:
    method = "permutation" if method == "auto" else method
    if method not in SHAP_METHODS:
        raise ValueError(f"engine='shap' explains a complete pipeline with {', '.join(SHAP_METHODS)}, not with `{method}`. The default engine has `linear`.")
    if method == "kernel":
        # This explainer draws from the generator of NumPy that the whole process shares.
        state = np.random.get_state()  # noqa: NPY002
        np.random.seed(seed % 2**32)  # noqa: NPY002
        try:
            explainer = shap.KernelExplainer(predict, background)
            values = np.asarray(explainer.shap_values(x, silent=True))
        finally:
            np.random.set_state(state)  # noqa: NPY002
        base = np.asarray(explainer.expected_value)
    else:
        masker = shap.maskers.Independent(background, max_samples=len(background))
        if method == "exact":
            made = shap.explainers.Exact(predict, masker)(x)
        else:
            made = shap.PermutationExplainer(predict, masker, seed=seed)(x, max_evals=permutations * (2 * x.shape[1] + 1), silent=True)
        values, base = np.asarray(made.values), np.asarray(made.base_values)
    outputs = values.shape[2] if values.ndim == 3 else 1
    base = np.broadcast_to(base.reshape(-1, outputs), (len(x), outputs))
    return (values.reshape(len(x), x.shape[1], outputs), base), SHAP_METHODS[method]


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
