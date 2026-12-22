"""ResidualModel predictions recomputed with scikit-learn for every fold and for the refit.

The frozen parity tests ran a private engine beside DAG-ML and compared finite scores.
Here an independent oracle fits the same models on the declared rows only:

- the base model learns the target on the fold's training rows;
- the learner learns ``y - base`` where ``base`` is out of fold *inside* those rows;
- the automatic gate is the clipped least-squares weight of the learner's own nested
  out-of-fold predictions, and it is zero below the learnability threshold.

No prediction, score or fitted estimator of the SDK enters the oracle.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline, make_union
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.operators.models import MetaModel
from nirs4all.operators.models.residual import ResidualModel

from ._dagml_cli import dagml_cli_path

pytestmark = [pytest.mark.parity]

_ROWS, _TRAIN, _WIDTH = 60, 48, 8
_FOLDS = KFold(3, shuffle=True, random_state=1)
# Float32 storage of the spectra bounds the agreement of two linear solvers.
_TOLERANCE = 1e-5

Preparation = Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]


def _spectra() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(_ROWS, _WIDTH)).astype(np.float32)
    # The interaction and the square leave a residual that a linear base cannot learn.
    y = 2 * x[:, 0] - x[:, 1] + 1.5 * x[:, 2] * x[:, 3] + x[:, 4] ** 2 + 0.1 * rng.normal(size=_ROWS)
    return x, y


X, Y = _spectra()
_SOURCES = [X[:, :3], X[:, 3:]]


def _dataset(*, y: np.ndarray = Y, sources: list[np.ndarray] | None = None) -> SpectroDataset:
    dataset = SpectroDataset("residual_oracle")
    blocks = sources or [X]
    headers = [[str(1000 + column) for column in range(block.shape[1])] for block in blocks]
    for partition, rows in (("train", slice(None, _TRAIN)), ("test", slice(_TRAIN, None))):
        values = [block[rows] for block in blocks]
        options = {"headers": headers if sources else headers[0]} if partition == "train" else {}
        dataset.add_samples(values if sources else values[0], {"partition": partition}, **options)
    dataset.add_targets(y.reshape(_ROWS, -1))
    dataset.add_metadata(np.asarray(["a", "b"] * (_ROWS // 2)).reshape(-1, 1), headers=["group"])
    return dataset


def _inner_folds(rows: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Two alternating halves of the training rows, ordered by their text identity."""
    order = np.asarray(sorted(rows, key=lambda row: f"s{row}"))
    halves = np.sort(order[::2]), np.sort(order[1::2])
    return [(halves[1], halves[0]), (halves[0], halves[1])]


def _raw(fit: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return X[fit], X[query]


def _scaled(step: Any) -> Preparation:
    """A transform chain learned on the fit rows only."""
    def prepare(fit: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fitted = clone(step).fit(X[fit])
        return fitted.transform(X[fit]), fitted.transform(X[query])

    return prepare


def _scaled_per_group(step: Any) -> Preparation:
    """One transform per value of the metadata column, learned on the fit rows of that value only."""
    def prepare(fit: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        scaled = np.empty(X.shape)
        for group in (0, 1):  # the column holds a, b, a, b...
            rows = np.arange(_ROWS) % 2 == group
            scaled[rows] = clone(step).fit(X[fit[fit % 2 == group]]).transform(X[rows])
        return scaled[fit], scaled[query]

    return prepare


def _scaled_sources(*steps: Any) -> Preparation:
    def prepare(fit: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fitted = [clone(step).fit(block[fit]) for step, block in zip(steps, _SOURCES, strict=True)]
        left, right = (np.hstack([step.transform(block[rows]) for step, block in zip(fitted, _SOURCES, strict=True)]) for rows in (fit, query))
        return left, right

    return prepare


def _scaled_on_all_at_refit(fit: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``fit_on_all`` widens the full-training fit; every CV fit keeps its own rows."""
    fitted = StandardScaler().fit(X if len(fit) == _TRAIN else X[fit])
    return fitted.transform(X[fit]), fitted.transform(X[query])


def _joined_predictions(*models: Any, features: Any = None) -> Preparation:
    """Out-of-fold prediction columns for the fit rows, full-fit columns for the query rows."""
    def prepare(fit: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        oof = np.full((_ROWS, len(models)), np.nan)
        for train, held_out in _inner_folds(fit):
            for column, model in enumerate(models):
                oof[held_out, column] = clone(model).fit(X[train], Y[train]).predict(X[held_out]).ravel()
        future = np.column_stack([clone(model).fit(X[fit], Y[fit]).predict(X[query]).ravel() for model in models])
        if features is None:
            return oof[fit], future
        left, right = _scaled(features)(fit, query)
        return np.hstack([left, oof[fit]]), np.hstack([right, future])

    return prepare


def _residual_oracle(
    operator: ResidualModel, fit: np.ndarray, query: np.ndarray, *,
    prepare: Preparation = _raw, target: Any = None, y: np.ndarray = Y,
) -> np.ndarray:
    """Recompute ``base + lam * gate * learner`` for one training scope."""
    y = y.reshape(_ROWS, -1)
    learner = clone(operator.learner).set_params(**(operator.train_params or {}))

    def base_predictions(train: np.ndarray, rows: np.ndarray) -> np.ndarray:
        left, right = prepare(train, rows)
        scaler = clone(target).fit(y[train]) if target is not None else None
        goal = scaler.transform(y[train]) if scaler is not None else y[train]
        predicted = clone(operator.base).fit(left, goal if goal.shape[1] > 1 else goal.ravel()).predict(right).reshape(len(rows), -1)
        return np.asarray(scaler.inverse_transform(predicted) if scaler is not None else predicted)

    def residuals(train: np.ndarray) -> np.ndarray:
        oof = np.full(y.shape, np.nan)
        for inner_train, held_out in _inner_folds(train):
            oof[held_out] = base_predictions(inner_train, held_out)
        return np.asarray((y - oof)[train])

    def learner_predictions(train: np.ndarray, rows: np.ndarray) -> np.ndarray:
        left, right = prepare(train, rows)
        goal = residuals(train)
        return np.asarray(clone(learner).fit(left, goal if goal.shape[1] > 1 else goal.ravel()).predict(right)).reshape(len(rows), -1)

    return base_predictions(fit, query) + operator.lam * _gate(operator, fit, residuals, learner_predictions) * learner_predictions(fit, query)


def _gate(operator: ResidualModel, fit: np.ndarray, residuals: Callable, learner_predictions: Callable) -> float:
    if operator.gate is False:
        return 1.0
    if isinstance(operator.gate, float):
        return operator.gate
    oof = np.full(_ROWS, np.nan)
    for train, held_out in _inner_folds(fit):
        oof[held_out] = learner_predictions(train, held_out).ravel()
    learned, actual = oof[fit], residuals(fit).ravel()
    learnability = 1 - np.sqrt(np.mean((actual - learned) ** 2)) / actual.std()
    if learnability <= operator.rli_threshold:
        return 0.0
    return float(np.clip(actual @ learned / (learned @ learned), 0, 1))


def _transport(mechanism: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if mechanism == "subprocess":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "in_process" else "0")


def _run(pipeline: list[Any], dataset: SpectroDataset, workspace: Any) -> Any:
    return nirs4all.run(pipeline, dataset, engine="dag-ml", allow_fallback=False, workspace_path=workspace,
                        save_artifacts=False, save_charts=False, verbose=0)


def _assert_matches(result: Any, oracle: Callable[[np.ndarray, np.ndarray], np.ndarray], *, folds: Any = _FOLDS, y: np.ndarray = Y) -> None:
    """Compare every outer fold, the pooled CV score and the held-out refit rows."""
    y = y.reshape(_ROWS, -1)
    rows = result.predictions.filter_predictions(load_arrays=True)
    pooled = np.full(y.shape, np.nan)
    for fold, (train, validation) in enumerate(folds.split(X[:_TRAIN])):
        row, = [row for row in rows if row["partition"] == "val" and str(row["fold_id"]) == str(fold)]
        samples = np.asarray(row["sample_indices"])
        assert sorted(samples) == sorted(validation)
        predicted = np.asarray(row["y_pred"]).reshape(len(samples), -1)
        np.testing.assert_allclose(predicted, oracle(train, samples), rtol=0, atol=_TOLERANCE)
        np.testing.assert_allclose(np.asarray(row["y_true"]).reshape(len(samples), -1), y[samples], rtol=0, atol=1e-12)
        pooled[samples] = predicted
    if y.shape[1] == 1:
        expected_score = np.sqrt(np.mean((y[:_TRAIN] - pooled[:_TRAIN]) ** 2))
        average, = [row for row in rows if row["partition"] == "val" and row["fold_id"] == "avg"]
        assert average["val_score"] == pytest.approx(expected_score, abs=_TOLERANCE)
    final, = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final"]
    samples = np.asarray(final["sample_indices"])
    assert sorted(samples) == list(range(_TRAIN, _ROWS))
    np.testing.assert_allclose(np.asarray(final["y_pred"]).reshape(len(samples), -1), oracle(np.arange(_TRAIN), samples), rtol=0, atol=_TOLERANCE)


def _operator(**changes: Any) -> ResidualModel:
    options = {"base": PLSRegression(n_components=2), "learner": KernelRidge(alpha=0.2, kernel="rbf", gamma=0.1), "lam": 0.6, "gate": False}
    return ResidualModel(**{**options, **changes})


def _branches(merge: Any) -> list[dict[str, Any]]:
    return [{"branch": [[StandardScaler()], [MinMaxScaler()]]}, {"merge": merge}]


def _model_branches(merge: str) -> list[dict[str, Any]]:
    return [{"branch": [[StandardScaler(), {"model": Ridge(alpha=0.5)}], [MinMaxScaler(), {"model": Ridge(alpha=1.0)}]]}, {"merge": merge}]


_BRANCH_MODELS = (make_pipeline(StandardScaler(), Ridge(alpha=0.5)), make_pipeline(MinMaxScaler(), Ridge(alpha=1.0)))
_BOTH_SCALERS = make_union(StandardScaler(), MinMaxScaler())

_COMPOSITIONS: dict[str, tuple[list[Any], ResidualModel, dict[str, Any]]] = {
    # Operators, signed weights and gates.
    "linear_base_nonlinear_learner": ([], _operator(), {}),
    "nonlinear_base_linear_learner": ([], _operator(base=KernelRidge(kernel="rbf", gamma=0.1), learner=Ridge()), {}),
    "pls_learner": ([], _operator(base=Ridge(), learner=PLSRegression(n_components=2)), {}),
    "zero_weight": ([], _operator(lam=0.0), {}),
    "negative_weight": ([], _operator(lam=-0.5), {}),
    "fixed_gate": ([], _operator(lam=-0.5, gate=0.4), {}),
    "automatic_gate": ([], _operator(gate="auto"), {}),
    "automatic_gate_true": ([], _operator(gate=True, rli_threshold=0.02), {}),
    "automatic_gate_none": ([], _operator(gate=None), {}),
    "automatic_gate_abstains": ([], _operator(gate="auto", rli_threshold=1.0), {}),
    "learner_parameters": ([], _operator(learner=Ridge(alpha=0.1), train_params={"alpha": 4.0}), {}),
    # Prefixes. Each one is learned again on the rows of every nested fit.
    "target_scaler": ([{"y_processing": StandardScaler()}], _operator(base=Ridge(alpha=5.0)), {"target": StandardScaler()}),
    "target_chain": ([{"y_processing": StandardScaler()}, {"y_processing": MinMaxScaler()}], _operator(base=Ridge(alpha=5.0)),
                     {"target": make_pipeline(StandardScaler(), MinMaxScaler())}),
    "feature_scaler": ([StandardScaler()], _operator(), {"prepare": _scaled(StandardScaler())}),
    "fit_on_all": ([{"preprocessing": StandardScaler(), "fit_on_all": True}], _operator(), {"prepare": _scaled_on_all_at_refit}),
    "merged_branch_features": (_branches("features"), _operator(), {"prepare": _scaled(_BOTH_SCALERS)}),
    "selected_branch_features": (_branches({"features": [1]}), _operator(), {"prepare": _scaled(MinMaxScaler())}),
    "metadata_concat": ([{"branch": {"by_metadata": "group", "steps": [StandardScaler()]}}, {"merge": "concat"}], _operator(),
                        {"prepare": _scaled_per_group(StandardScaler())}),
    "branch_predictions": (_model_branches("predictions"), _operator(), {"prepare": _joined_predictions(*_BRANCH_MODELS)}),
    "branch_predictions_automatic_gate": (_model_branches("predictions"), _operator(gate="auto"), {"prepare": _joined_predictions(*_BRANCH_MODELS)}),
    # Published 1.10.0 trained both stages on predictions of rows that the branch models had learned.
    "branch_features_and_predictions": (_model_branches("all"), _operator(), {"prepare": _joined_predictions(*_BRANCH_MODELS, features=_BOTH_SCALERS)}),
    "branch_features_and_predictions_automatic_gate": (_model_branches("all"), _operator(gate="auto"), {"prepare": _joined_predictions(*_BRANCH_MODELS, features=_BOTH_SCALERS)}),
}


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("composition", list(_COMPOSITIONS))
def test_residual_composition_matches_nested_oof_oracle(tmp_path, monkeypatch, mechanism: str, composition: str) -> None:
    """Fold membership, nested fit scope, gate, pooled score, refit and archive replay agree."""
    _transport(mechanism, monkeypatch)
    prefix, operator, options = _COMPOSITIONS[composition]

    def oracle(fit: np.ndarray, query: np.ndarray) -> np.ndarray:
        return _residual_oracle(operator, fit, query, **options)

    with _run([_FOLDS, *prefix, {"model": operator}], _dataset(), tmp_path) as result:
        _assert_matches(result, oracle)
        test_rows = np.arange(_TRAIN, _ROWS)
        archive = result.export(tmp_path / "residual.n4a")
        # Reversed rows expose any join by position.
        query = {"X": X[test_rows[::-1]], "metadata": {"group": np.asarray(["b", "a"] * 6)}} if composition == "metadata_concat" else X[test_rows[::-1]]
        replayed = np.asarray(nirs4all.predict(archive, query).y_pred).ravel()
        np.testing.assert_allclose(replayed, oracle(np.arange(_TRAIN), test_rows[::-1]).ravel(), rtol=0, atol=_TOLERANCE)


def test_automatic_gate_cases_exercise_open_partial_and_closed_gates() -> None:
    """The gate compositions above would prove nothing if every gate were zero."""
    def gates(name: str) -> list[float]:
        _, operator, options = _COMPOSITIONS[name]
        closed = _operator(gate=False, lam=operator.lam)
        scopes = [*_FOLDS.split(X[:_TRAIN]), (np.arange(_TRAIN), np.arange(_TRAIN, _ROWS))]
        ratios = []
        for fit, query in scopes:
            base = _residual_oracle(_operator(lam=0.0), fit, query, **options)
            ungated = _residual_oracle(closed, fit, query, **options) - base
            ratios.append(float(np.median((_residual_oracle(operator, fit, query, **options) - base) / ungated)))
        return ratios

    automatic, thresholded = gates("automatic_gate"), gates("automatic_gate_true")
    assert any(0.1 < gate < 0.9 for gate in automatic) and any(gate == 0 for gate in automatic)
    # The same data opens fewer gates when the learnability threshold rises.
    assert sum(gate > 0 for gate in thresholded) < sum(gate > 0 for gate in automatic)
    assert gates("automatic_gate_abstains") == [0.0] * 4


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("steps", ["shared", "distinct"])
def test_residual_after_source_concat_learns_each_source_in_scope(tmp_path, monkeypatch, mechanism: str, steps: str) -> None:
    """Source preprocessing is learned per source and per nested fit before both stages."""
    _transport(mechanism, monkeypatch)
    operator = _operator()
    scalers = (StandardScaler(), StandardScaler()) if steps == "shared" else (StandardScaler(), MinMaxScaler())
    declared = [StandardScaler()] if steps == "shared" else {"source_0": [scalers[0]], "source_1": [scalers[1]]}
    pipeline = [_FOLDS, {"branch": {"by_source": True, "steps": declared}}, {"merge": "concat"}, {"model": operator}]
    with _run(pipeline, _dataset(sources=_SOURCES), tmp_path) as result:
        _assert_matches(result, lambda fit, query: _residual_oracle(operator, fit, query, prepare=_scaled_sources(*scalers)))


@pytest.mark.parametrize("syntax", ["bare", "residual_operator", "residual_mapping", "nested_operator", "nested_model", "nested_mapping"])
def test_every_public_residual_syntax_runs_the_same_model(tmp_path, monkeypatch, syntax: str) -> None:
    _transport("in_process", monkeypatch)
    operator = _operator()
    mapping = {"residual": operator.get_params(deep=False)}
    step = {"bare": operator, "residual_operator": {"residual": operator}, "residual_mapping": mapping,
            "nested_operator": [operator], "nested_model": [{"model": operator}], "nested_mapping": [mapping]}[syntax]
    with _run([_FOLDS, step], _dataset(), tmp_path) as result:
        _assert_matches(result, lambda fit, query: _residual_oracle(operator, fit, query))


@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
def test_residual_checkpoint_is_independent_of_neighbouring_models(tmp_path, monkeypatch, mechanism: str) -> None:
    """A model and a MetaModel before the residual step, or a model after it, do not enter its fit."""
    _transport(mechanism, monkeypatch)
    operator = _operator()

    def residual(fit: np.ndarray, query: np.ndarray) -> np.ndarray:
        return _residual_oracle(operator, fit, query)

    def plain(fit: np.ndarray, query: np.ndarray) -> np.ndarray:
        return Ridge(alpha=2.0).fit(X[fit], Y[fit]).predict(X[query]).reshape(-1, 1)

    with _run([_FOLDS, {"residual": operator}, Ridge(alpha=2.0)], _dataset(), tmp_path / "after") as result:
        assert len(result.runs) == 2
        _assert_matches(result.runs[0], residual)
        _assert_matches(result.runs[1], plain)
    with _run([_FOLDS, Ridge(alpha=2.0), {"model": MetaModel(Ridge())}, {"model": operator}], _dataset(), tmp_path / "before") as result:
        assert len(result.runs) == 3
        _assert_matches(result.runs[0], plain)
        _assert_matches(result.runs[2], residual)


@pytest.mark.parametrize("prefix", ["target_scaler", "merged_branch_features"])
def test_residual_choices_select_the_lowest_oof_error(tmp_path, monkeypatch, prefix: str) -> None:
    """A 2x2 base and learner choice is ranked on validation rows, then only the winner is replayed."""
    _transport("in_process", monkeypatch)
    steps, _, options = _COMPOSITIONS[prefix]
    bases, learners = [Ridge(alpha=5.0), Ridge(alpha=50.0)], [Ridge(alpha=0.5), KernelRidge(alpha=0.2, kernel="rbf", gamma=0.1)]
    candidates = [_operator(base=base, learner=learner) for base in bases for learner in learners]
    expected = []
    for candidate in candidates:
        oof = np.full(_ROWS, np.nan)
        for train, validation in _FOLDS.split(X[:_TRAIN]):
            oof[validation] = _residual_oracle(candidate, train, validation, **options).ravel()
        expected.append(np.sqrt(np.mean((Y[:_TRAIN] - oof[:_TRAIN]) ** 2)))
    winner = int(np.argmin(expected))
    ranked = sorted(expected)
    assert ranked[1] - ranked[0] > 100 * _TOLERANCE

    choice = {"residual": {"base": {"_or_": bases}, "learner": {"_or_": learners}, "lam": 0.6, "gate": False}}
    with _run([_FOLDS, *steps, choice], _dataset(), tmp_path) as result:
        np.testing.assert_allclose(sorted(run.cv_best_score for run in result.runs), ranked, rtol=0, atol=_TOLERANCE)
        assert result.cv_best_score == pytest.approx(ranked[0], abs=_TOLERANCE)
        archive = result.export(tmp_path / "winner.n4a")
        replayed = np.asarray(nirs4all.predict(archive, X[_TRAIN:]).y_pred).ravel()
    refit = _residual_oracle(candidates[winner], np.arange(_TRAIN), np.arange(_TRAIN, _ROWS), **options).ravel()
    np.testing.assert_allclose(replayed, refit, rtol=0, atol=_TOLERANCE)


def test_learner_search_refits_the_selected_alpha_on_oof_residuals(tmp_path, monkeypatch) -> None:
    """The learner search keeps its lowest inner error and refits that value on the residuals."""
    _transport("in_process", monkeypatch)
    operator = _operator(learner=Ridge(), finetune_space={"n_trials": 2, "sampler": "grid", "approach": "single", "model_params": {"alpha": [0.01, 500.0]}})
    with _run([_FOLDS, {"model": operator}], _dataset(), tmp_path) as result:
        learner, = [artifact["estimator"] for artifact in result._dagml_refit_artifacts  # noqa: SLF001
                    if artifact["controller_id"] == "controller:nirs4all.residual_learner"]
        trials = learner._nirs4all_host_hpo["trials"]  # noqa: SLF001
        best = min(trials, key=lambda trial: trial["score"])["params"]["alpha"]
        final, = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
    assert {trial["params"]["alpha"] for trial in trials} == {0.01, 500.0}
    query = np.asarray(final["sample_indices"])
    expected, other = (
        _residual_oracle(_operator(learner=Ridge(alpha=alpha)), np.arange(_TRAIN), query).ravel()
        for alpha in (best, 500.0 if best == 0.01 else 0.01)
    )
    np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=0, atol=_TOLERANCE)
    assert np.abs(expected - other).max() > 100 * _TOLERANCE


def test_residual_without_splitter_uses_training_rows_only(tmp_path, monkeypatch) -> None:
    """The implicit two-fold CV never sees the test rows, which stay a held-out measurement."""
    _transport("in_process", monkeypatch)
    operator = _operator()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _run([{"model": operator}], _dataset(), tmp_path)
    assert any("training-only CV" in str(warning.message) for warning in caught)
    with result:
        _assert_matches(result, lambda fit, query: _residual_oracle(operator, fit, query), folds=KFold(2, shuffle=True, random_state=0))


def test_multi_target_residual_corrects_each_column(tmp_path, monkeypatch) -> None:
    """The private engine of the frozen tests failed here; the published 1.10.0 package did not."""
    _transport("in_process", monkeypatch)
    targets = np.column_stack([Y, X[:, 5] - 3 * X[:, 6] + X[:, 7] ** 2])
    operator = _operator()
    with _run([_FOLDS, {"model": operator}], _dataset(y=targets), tmp_path) as result:
        _assert_matches(result, lambda fit, query: _residual_oracle(operator, fit, query, y=targets), y=targets)
