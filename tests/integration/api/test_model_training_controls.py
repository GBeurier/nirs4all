"""Model training controls in native scopes and a focused legacy oracle."""

import copy
import json

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nirs4all.data import SpectroDataset
from tests._core_reads import score_set


@pytest.mark.parametrize("refit_alpha", [3.0, 7.0])
def test_real_native_cv_and_refit_use_historical_parameter_precedence(tmp_path, monkeypatch, refit_alpha):
    import nirs4all

    rng = np.random.default_rng(912)
    X = rng.normal(size=(36, 8)).astype(np.float32)
    y = X[:, 0] * 2 + X[:, 1] * 0.3 + rng.normal(scale=0.07, size=36)
    dataset = SpectroDataset("training-controls")
    dataset.add_samples(X, {"partition": "train"})
    dataset.add_targets(y)
    X = dataset.x({"partition": "train"}, layout="2d")
    y = np.asarray(dataset.y({"partition": "train"}), dtype=float).ravel()
    pipeline = [StandardScaler(), KFold(3, shuffle=True, random_state=31), {
        "model": Ridge(0.1), "train_params": {"alpha": 3.0, "verbose": 0}, "refit_params": {"alpha": refit_alpha},
    }]
    fits = []
    original = Ridge.fit

    def record(self, X, y, **kwargs):
        fits.append((len(X), self.alpha))
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(Ridge, "fit", record)
    result = nirs4all.run(pipeline, dataset, workspace_path=tmp_path, save_charts=False, save_artifacts=False, verbose=0)
    assert fits == [(24, 3.0)] * 3 + [(36, refit_alpha)]
    monkeypatch.setattr(Ridge, "fit", original)
    oof = np.empty(len(y))
    for train, val in KFold(3, shuffle=True, random_state=31).split(X):
        fitted = make_pipeline(StandardScaler(), Ridge(3.0)).fit(X[train], y[train])
        oof[val] = fitted.predict(X[val])
    assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((y - oof) ** 2)), abs=1e-10)
    expected = make_pipeline(StandardScaler(), Ridge(refit_alpha)).fit(X, y)
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("export/replay fit"))
    archive = result.export(tmp_path / "controlled.n4a")
    np.testing.assert_array_equal(nirs4all.predict(archive, X[:7]).y_pred, expected.predict(X[:7]))
    result.close()


def test_invalid_training_control_is_diagnosed_before_any_hpo_or_preprocessing_fit(tmp_path, monkeypatch):
    import nirs4all

    rng = np.random.default_rng(91)
    X = rng.normal(size=(24, 4))
    y = X[:, 0] + 0.2
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("invalid control reached model fit"))
    monkeypatch.setattr(StandardScaler, "fit", lambda *args, **kwargs: pytest.fail("invalid control reached preprocessing fit"))
    with pytest.raises(Exception, match="invalid control"):
        nirs4all.run([StandardScaler(), KFold(3), {"model": Ridge(), "train_params": {"nonexistent_parameter": 9},
                       "finetune_params": {"n_trials": 2, "sampler": "grid", "approach": "single", "model_params": {"alpha": [0.1, 1]}}}],
                      (X, y), workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)


def test_nested_stacking_applies_each_branch_and_meta_control_in_native_scopes(tmp_path, monkeypatch):
    import nirs4all

    rng = np.random.default_rng(923)
    X = rng.normal(size=(36, 5))
    y = X @ np.arange(1.0, 6.0) + 0.3
    fits = []
    original = Ridge.fit

    def record(self, X, y, **kwargs):
        fits.append((len(X), self.alpha))
        return original(self, X, y, **kwargs)

    monkeypatch.setattr(Ridge, "fit", record)
    result = nirs4all.run([StandardScaler(), KFold(3, shuffle=True, random_state=23), {"branch": [
        [{"model": Ridge(11), "train_params": {"alpha": 1}, "refit_params": {"alpha": 4}}],
        [{"model": Ridge(22), "train_params": {"alpha": 2}, "refit_params": {"alpha": 5}}],
    ]}, {"merge": "predictions"}, {"model": Ridge(33), "train_params": {"alpha": 3}, "refit_params": {"alpha": 7}}],
        (X, y), workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0)
    assert np.isfinite(result.cv_best_score)
    assert fits.count((24, 3)) == 3  # Three outer meta fits, inner OOF only.
    assert sorted(alpha for rows, alpha in fits if rows == 36) == [4, 5, 7]
    assert {alpha for _, alpha in fits} == {1, 2, 3, 4, 5, 7}
    result.close()


def test_a_step_of_methods_keeps_the_pipeline_folds_for_an_aom_model(tmp_path):
    import nirs4all

    roles = pytest.importorskip("n4m.roles")
    aom_search = pytest.importorskip("n4m.model_selection.aom_search")
    rng = np.random.default_rng(0)
    X = np.cumsum(rng.normal(size=(60, 50)), axis=1) + 5
    y = X[:, 10] - X[:, 30] + rng.normal(scale=3, size=60)

    def score(steps, spectra, policy):
        model = {"model": aom_search.AOMPLSRegressor(max_components=8, cv=5), "train_params": {"use_pipeline_folds_for_aom": policy}}
        with nirs4all.run([*steps, KFold(4, shuffle=True, random_state=3), model], (spectra, y),
                          workspace_path=tmp_path / f"{len(steps)}{policy}", save_charts=False, verbose=0) as result:
            return result.cv_best_score

    ready = roles.SNV().fit_transform(X)
    assert score([roles.SNV()], X, "required") == pytest.approx(score([], ready, "required"), abs=1e-6)
    assert score([roles.SNV()], X, "auto") != pytest.approx(score([roles.SNV()], X, False), abs=1e-3)


def test_an_aom_role_keeps_its_own_folds_or_refuses_the_pipeline_folds(tmp_path):
    import nirs4all
    pass

    roles = pytest.importorskip("n4m.roles")
    X = np.random.default_rng(0).normal(size=(40, 20)).cumsum(axis=1)

    def score(policy):
        model = {"model": roles.AOMPLS(), "train_params": {"use_pipeline_folds_for_aom": policy}}
        with nirs4all.run([KFold(3), model], (X, X[:, 5]), workspace_path=tmp_path / str(policy), save_charts=False, verbose=0) as result:
            return result.cv_best_score

    assert score("auto") == score(False)
    with pytest.raises(ValueError, match="AOMPLS of n4m.roles makes its own cv folds"):
        score("required")
