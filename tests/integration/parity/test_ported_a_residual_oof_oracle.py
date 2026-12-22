"""Residual models recomputed with direct sklearn fits.

The learner must be fitted on ``y - base_oof``, where every base prediction
comes from rows outside its own fit, and the automatic gate on learner
predictions that are out of fold as well. Published SDK 1.10.0 passes the
in-process cases. The private pre-1.7 engine behind the historical tests
reported the base model's CV score instead, so its CV value is not a reference.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.models.residual import ResidualModel
from nirs4all.pipeline.dagml.residual_run import ResidualImplicitCvWarning

from ._dagml_cli import dagml_cli_path

pytestmark = pytest.mark.parity

_N_TRAIN = 44
Factory = Callable[[], Any]


def _cohort() -> tuple[SpectroDataset, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(60, 5)) * [1, 10, 0.1, 3, 1] + [0, 5, 0, 1, 0]
    y = 3 * np.sin(x[:, 0]) + x[:, 3] + 0.2 * x[:, 1] + 0.1 * rng.normal(size=60)
    dataset = SpectroDataset("residual_oracle")
    dataset.add_samples(x[:_N_TRAIN], {"partition": "train"})
    dataset.add_samples(x[_N_TRAIN:], {"partition": "test"})
    dataset.add_targets(y)
    return dataset, x.astype(np.float32), y


class _Residual:
    """Base plus gated residual learner, fitted with two disjoint inner halves."""

    def __init__(self, x: np.ndarray, y: np.ndarray, base: Factory, learner: Factory, gate: float | str) -> None:
        self.x, self.y, self.base, self.learner, self.gate = x, y, base, learner, gate

    def _halves(self, rows: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        ordered = np.asarray(sorted(rows, key=lambda row: str(int(row))))
        return ordered, [np.arange(len(ordered)) % 2 == half for half in range(2)]

    def _residuals(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ordered, halves = self._halves(rows)
        oof = np.empty(len(ordered))
        for held_out in halves:
            fit = ordered[~held_out]
            oof[held_out] = self.base().fit(self.x[fit], self.y[fit]).predict(self.x[ordered[held_out]]).ravel()
        return ordered, self.y[ordered] - oof

    def _fit_learner(self, rows: np.ndarray) -> Any:
        ordered, residuals = self._residuals(rows)
        return self.learner().fit(self.x[ordered], residuals)

    def gate_value(self, rows: np.ndarray) -> float:
        if self.gate != "auto":
            return float(self.gate)
        ordered, residuals = self._residuals(rows)
        correction = np.empty(len(ordered))
        for held_out in self._halves(rows)[1]:
            correction[held_out] = self._fit_learner(ordered[~held_out]).predict(self.x[ordered[held_out]]).ravel()
        if np.sqrt(np.mean((residuals - correction) ** 2)) >= residuals.std():
            return 0.0  # The learner explains nothing out of fold.
        return float(np.clip(residuals @ correction / (correction @ correction), 0, 1))

    def predict(self, rows: np.ndarray, query: np.ndarray) -> np.ndarray:
        base = self.base().fit(self.x[rows], self.y[rows]).predict(query).ravel()
        return base + self.gate_value(rows) * self._fit_learner(rows).predict(query).ravel()

    def cross_validate(self, folds: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        oof = np.empty(len(self.y))
        for train, validation in folds:
            oof[validation] = self.predict(train, self.x[validation])
        return oof


def _rmse(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.sqrt(np.mean((left - right) ** 2)))


def _select_transport(monkeypatch: pytest.MonkeyPatch, mechanism: str) -> None:
    if mechanism == "subprocess":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")


@pytest.mark.parametrize(("mechanism", "gate", "scaled", "declared_cv"), [
    *(("in_process", gate, scaled, True) for gate in (False, 0.25, "auto") for scaled in (False, True)),
    ("subprocess", False, True, True), ("subprocess", "auto", False, True),
    ("in_process", False, False, False), ("in_process", "auto", False, False), ("subprocess", "auto", False, False),
])
def test_residual_learner_and_gate_use_out_of_fold_values_only(tmp_path, monkeypatch, mechanism: str, gate: Any, scaled: bool, declared_cv: bool) -> None:
    _select_transport(monkeypatch, mechanism)
    dataset, x, y = _cohort()

    def stage(model: Any) -> Factory:
        return (lambda: make_pipeline(StandardScaler(), model())) if scaled else model

    x_train, y_train, x_test, y_test = x[:_N_TRAIN], y[:_N_TRAIN], x[_N_TRAIN:], y[_N_TRAIN:]
    # Without a splitter the run declares a two-fold CV of the training rows, seed 0.
    splitter = KFold(2, shuffle=True, random_state=1 if declared_cv else 0)
    oracle = _Residual(
        x_train, y_train, stage(lambda: PLSRegression(n_components=1)), stage(lambda: Ridge(alpha=1.0)), 1.0 if gate is False else gate,
    )
    pipeline = [
        *([splitter] if declared_cv else []), *([StandardScaler()] if scaled else []),
        {"model": ResidualModel(base=PLSRegression(n_components=1), learner=Ridge(alpha=1.0), gate=gate)},
    ]

    def run() -> Any:
        return nirs4all.run(pipeline, dataset, engine="dag-ml", workspace_path=tmp_path / "ws", save_charts=False, verbose=0)

    if declared_cv:
        result = run()
    else:
        with pytest.warns(ResidualImplicitCvWarning, match="training-only CV"):
            result = run()
    with result:
        folds = list(splitter.split(x_train))
        oof = oracle.cross_validate(folds)
        rows = result.predictions.filter_predictions(load_arrays=True)
        fold_rows = {str(row["fold_id"]).removeprefix("fold"): row for row in rows if row["partition"] == "val"}
        for fold, (_, validation) in enumerate(folds):
            row = fold_rows[str(fold)]
            assert sorted(row["sample_indices"]) == validation.tolist()
            np.testing.assert_allclose(np.ravel(row["y_pred"]), oof[row["sample_indices"]], rtol=0, atol=1e-5)
        assert result.cv_best_score == pytest.approx(_rmse(oof, y_train), abs=1e-6)

        everything = np.arange(_N_TRAIN)
        expected = oracle.predict(everything, x_test)
        (final,) = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final"]
        assert final["sample_indices"] == list(range(_N_TRAIN, len(y)))
        np.testing.assert_allclose(np.ravel(final["y_pred"]), expected, rtol=0, atol=1e-5)
        assert result.best_rmse == pytest.approx(_rmse(expected, y_test), abs=1e-6)
        (metadata,) = result.per_dataset.values()
        assert metadata["residual_replay"]["gate"] == pytest.approx(oracle.gate_value(everything), abs=1e-6)


def test_residual_choices_rank_on_the_fused_out_of_fold_error(tmp_path) -> None:
    dataset, x, y = _cohort()
    splitter = KFold(2, shuffle=True, random_state=1)
    bases: list[Factory] = [lambda: PLSRegression(n_components=1), lambda: Ridge(alpha=50.0)]
    learners: list[Factory] = [lambda: Ridge(alpha=1.0), lambda: Ridge(alpha=1000.0)]
    x_train, y_train, x_test = x[:_N_TRAIN], y[:_N_TRAIN], x[_N_TRAIN:]
    folds = list(splitter.split(x_train))
    oracles = [_Residual(x_train, y_train, base, learner, 1.0) for base in bases for learner in learners]
    scores = [_rmse(oracle.cross_validate(folds), y_train) for oracle in oracles]
    winner = oracles[int(np.argmin(scores))]
    pipeline = [splitter, {"residual": {
        "base": {"_or_": [base() for base in bases]}, "learner": {"_or_": [learner() for learner in learners]}, "gate": False,
    }}]
    with nirs4all.run(pipeline, dataset, engine="dag-ml", workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        assert len(result.runs) == 4
        np.testing.assert_allclose(sorted(run.cv_best_score for run in result.runs), sorted(scores), rtol=0, atol=1e-6)
        assert result.cv_best_score == pytest.approx(min(scores), abs=1e-6)
        archive = result.export(tmp_path / "winner.n4a")
    replay = np.ravel(nirs4all.predict(archive, x_test).y_pred)
    np.testing.assert_allclose(replay, winner.predict(np.arange(_N_TRAIN), x_test), rtol=0, atol=1e-5)
