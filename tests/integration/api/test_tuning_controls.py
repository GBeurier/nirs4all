"""What a search with `tuning` keeps fixed: the settings of the model, the sequence of its trials and the record of them."""

import copy
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from nirs4all_core import open_workspace
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.models.multimodal import MultimodalRegressor

RNG = np.random.default_rng(5)
X = RNG.normal(size=(36, 5)) * [1, 2, 3, 4, 5]
Y = X[:, 0] * 2 + X[:, 3] + RNG.normal(size=36) * 0.3
NEW = RNG.normal(size=(6, 5))
QUIET: dict[str, Any] = {"verbose": 0, "save_charts": False}


def test_a_search_keeps_the_fixed_settings_and_the_final_fit_takes_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`train_params` holds in each trial, and `refit_params` replaces the chosen value in the last fit alone."""
    model = MultimodalRegressor({"spectra": StandardScaler()}, Ridge(alpha=0.2))
    steps = [KFold(3), {"model": model, "train_params": {"model__tol": 0.003}, "refit_params": {"model__alpha": 9.0}}]
    written = copy.deepcopy([steps[1]["train_params"], steps[1]["refit_params"], model.model.get_params()])
    fits, fit = [], Ridge.fit

    def record(self: Ridge, x: Any, y: Any, **weights: Any) -> Any:
        fits.append((len(x), self.alpha, self.tol))
        return fit(self, x, y, **weights)

    monkeypatch.setattr(Ridge, "fit", record)
    result = nirs4all.run(steps, (X, Y), tuning={"metric": "rmse", "sampler": "grid", "space": {"model__alpha": [0.1, 1.0]}}, workspace_path=tmp_path / "ws", **QUIET)
    assert {alpha for rows, alpha, _ in fits if rows == 24} == {0.1, 1.0}
    assert [(alpha, tol) for rows, alpha, tol in fits if rows == 36] == [(9.0, 0.003)]
    assert {tol for *_, tol in fits} == {0.003}
    assert [steps[1]["train_params"], steps[1]["refit_params"], model.model.get_params()] == written
    monkeypatch.undo()
    scaler = StandardScaler().fit(X)
    expected = Ridge(alpha=9.0, tol=0.003).fit(scaler.transform(X), Y).predict(scaler.transform(NEW))
    np.testing.assert_allclose(np.ravel(nirs4all.predict(result.export(tmp_path / "model.n4a"), NEW).y_pred), expected, rtol=1e-9)


def _forest(folder: Path, **tuning: Any) -> Any:
    space = {"model.max_depth": {"type": "int", "low": 1, "high": 6}, "model.max_features": {"type": "float", "low": 0.2, "high": 1.0}}
    options = {"metric": "rmse", "n_trials": 12, "seed": 3, "space": space, "storage": (folder / "study").as_uri(), "study_name": "forest", **tuning}
    return nirs4all.run([KFold(3), RandomForestRegressor(5)], (X, Y), tuning=options, workspace_path=folder / "ws", random_state=1, **QUIET)


def _trials(result: Any) -> list[tuple[Any, float]]:
    return [(trial["params"], trial["score"]) for trial in result.searches[0]["trials"]]


def test_a_stopped_search_goes_on_as_if_nothing_had_happened(tmp_path: Path) -> None:
    """Neither the random numbers that a callback draws nor `tpe` written out, which is the default, change the next trials."""

    def stop(event: dict[str, Any]) -> bool:
        np.random.normal(size=1000)
        return len(event["checkpoint"]["trials"]) < 2

    with pytest.raises(Exception, match="after 2 of them"):
        _forest(tmp_path / "stopped", progress_callback=stop)
    np.random.normal(size=777)
    resumed = _forest(tmp_path / "stopped", resume=True, sampler="tpe")
    whole = _forest(tmp_path / "whole")
    assert len(_trials(whole)) == 12
    assert _trials(resumed) == _trials(whole)
    assert _trials(whole) != _trials(_forest(tmp_path / "random", sampler="random"))
    files = [result.export(tmp_path / name) for name, result in (("resumed.n4a", resumed), ("whole.n4a", whole))]
    np.testing.assert_array_equal(*(nirs4all.predict(file, NEW).y_pred for file in files))


def test_a_workspace_keeps_the_trials_and_the_model_of_the_best_one(tmp_path: Path) -> None:
    result = nirs4all.run([KFold(3), Ridge()], (X, Y), tuning={"metric": "rmse", "sampler": "grid", "space": {"model.alpha": [0.1, 1.0, 100.0]}}, workspace_path=tmp_path / "ws", **QUIET)
    expected = []
    for alpha in (0.1, 1.0, 100.0):
        errors = [Ridge(alpha).fit(X[fit], Y[fit]).predict(X[held]) - Y[held] for fit, held in KFold(3).split(X)]
        expected.append(({"model.alpha": alpha}, pytest.approx(np.mean([np.sqrt(np.mean(error**2)) for error in errors]), rel=1e-9)))
    assert _trials(result) == expected
    with open_workspace(tmp_path / "ws") as workspace:
        stored = workspace.experiment(result.run_id).view["manifest"]["run"]["searches"]
        workspace.export_model(result.run_id, tmp_path / "stored.n4a")
    assert [{"run_id": result.run_id, **search} for search in stored] == result.searches
    np.testing.assert_allclose(np.ravel(nirs4all.predict(tmp_path / "stored.n4a", NEW).y_pred), Ridge(result.tuning_best_params["model.alpha"]).fit(X, Y).predict(NEW), rtol=1e-9)
