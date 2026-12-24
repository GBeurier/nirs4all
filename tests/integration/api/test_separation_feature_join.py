"""One estimator learns features that each site prepared from its own training rows."""

import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dag_ml import DagMlRuntimeError
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.operators.models import ResidualModel


@pytest.mark.sklearn
@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("keyed", [False, True], ids=["shared", "per-site"])
def test_metadata_feature_join_fits_each_fold_and_replays_by_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keyed: bool, mechanism: str) -> None:
    if mechanism == "subprocess" and sys.platform == "win32":
        pytest.skip("the adapter launcher of dag-ml-cli is a shell script")
    if mechanism == "subprocess":
        from tests.integration.parity._dagml_cli import dagml_cli_path

        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0" if mechanism == "subprocess" else "1")

    X = np.random.default_rng(59).normal(size=(30, 5)).astype(np.float32)
    X[:, 0] = np.arange(len(X))
    y = X[:, 0] * 0.1 + 2.5 * X[:, 1] - X[:, 3]
    sites = np.tile(["west", "east", "east", "west", "east"], 6)
    train, test = np.arange(24), np.arange(24, 30)
    data = SpectroDataset("metadata-join")
    data.add_samples(X, {"partition": ["train"] * len(train) + ["test"] * len(test)})
    data.add_targets(y)
    data.add_metadata(sites[:, None], headers=["site"])
    data.set_task_type("regression")
    splitter = ShuffleSplit(n_splits=3, test_size=0.4, random_state=12)
    folds = list(splitter.split(X[train]))

    # Each scaler learns the training rows of its own site. The model learns all of them together.
    with_std = {"east": True, "west": not keyed}

    def oracle(fit_ids: np.ndarray) -> np.ndarray:
        scaled = np.empty_like(X)
        for site, std in with_std.items():
            scaled[sites == site] = StandardScaler(with_std=std).fit(X[fit_ids[sites[fit_ids] == site]]).transform(X[sites == site])
        return np.asarray(Ridge().fit(scaled[fit_ids], y[fit_ids]).predict(scaled))

    reference = [oracle(fit_ids) for fit_ids, _ in folds]
    refit = oracle(train)
    fits = []
    fit = StandardScaler.fit

    def observe_fit(scaler: StandardScaler, X: np.ndarray, *args: Any, **kwargs: Any) -> StandardScaler:
        fits.append((scaler.with_std, tuple(sorted(X[:, 0]))))
        return fit(scaler, X, *args, **kwargs)

    if mechanism == "in_process":
        monkeypatch.setattr(StandardScaler, "fit", observe_fit)
    steps = {"east": [StandardScaler()], "west": [StandardScaler(with_std=False)]} if keyed else [StandardScaler()]
    pipeline = [splitter, {"branch": {"by_metadata": "site", "steps": steps}}, {"merge": "concat"}, {"model": Ridge()}]
    archive = tmp_path / "joined.n4a"
    result = nirs4all.run(pipeline, data, engine="dag-ml", refit=True, workspace_path=tmp_path / "workspace", verbose=0)
    assert isinstance(result, nirs4all.RunResult)
    with result:
        if mechanism == "in_process":
            scopes = [ids for ids, _ in folds] + [train]
            assert Counter(fits) == Counter((std, tuple(sorted(ids[sites[ids] == site]))) for ids in scopes for site, std in with_std.items())
        rows = {(row["fold_id"], row["partition"]): row for row in result.predictions.to_dicts()}
        held_out: dict[int, list[float]] = defaultdict(list)

        def check_row(fold: str, partition: str, expected_ids: np.ndarray, expected: np.ndarray) -> None:
            row = rows[fold, partition]
            ids = row["sample_indices"]
            assert sorted(ids) == sorted(expected_ids)
            np.testing.assert_allclose(np.ravel(row["y_true"]), y[ids])
            np.testing.assert_allclose(np.ravel(row["y_pred"]), expected[ids], rtol=1e-5, atol=1e-5)

        for i, (fit_ids, val_ids) in enumerate(folds):
            check_row(str(i), "train", fit_ids, reference[i])
            check_row(str(i), "val", val_ids, reference[i])
            for sample in val_ids:
                held_out[sample].append(reference[i][sample])
        pooled = np.full(len(X), np.nan)
        for sample, values in held_out.items():
            pooled[sample] = np.mean(values)
        validation = np.asarray(list(held_out))
        check_row("avg", "val", validation, pooled)
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((pooled[validation] - y[validation]) ** 2)), abs=1e-5)
        check_row("final", "test", test, refit)
        assert result._dagml_score_set
        assert result._dagml_refit_artifacts and len(result._dagml_refit_artifacts) == 1
        branches = result._dagml_refit_artifacts[0]["estimator"].chain.branches
        assert len(branches) == 2
        for selector, chain in branches:
            own = train[sites[train] == selector["metadata"]["site"]]
            np.testing.assert_allclose(chain.steps[0].mean_, X[own].mean(axis=0, dtype=np.float64))
        result.export(archive)

    def forbid_fit(*args: Any, **kwargs: Any) -> None:
        pytest.fail("archive prediction attempted to fit a transform or model")

    monkeypatch.setattr(StandardScaler, "fit", forbid_fit)
    monkeypatch.setattr(Ridge, "fit", forbid_fit)
    reverse = test[::-1]
    replay = nirs4all.predict(archive, {"X": X[reverse], "metadata": {"site": sites[reverse]}})
    np.testing.assert_allclose(np.ravel(replay.y_pred), refit[reverse], rtol=1e-5, atol=1e-5)
    with pytest.raises((ValueError, RuntimeError), match="metadata|site"):
        nirs4all.predict(archive, X[reverse])
    with pytest.raises((ValueError, DagMlRuntimeError), match="no branch|unknown.*site"):
        nirs4all.predict(archive, {"X": X[reverse], "metadata": {"site": ["unknown", *sites[reverse[1:]]]}})


@pytest.mark.parametrize("after", [False, True])
def test_split_design_uses_metadata_chain_only_before_split(tmp_path: Path, after: bool) -> None:
    """Only the distance calculation may see a calibration-wide scaler."""
    from n4m.roles import SPXY

    from .test_workspace_split_placement import _spxy_reference

    X = np.random.default_rng(59).normal(size=(30, 5)).astype(np.float32)
    X[:, 0] *= 30
    y = (X[:, 0] * 0.1 + 2.5 * X[:, 1] - X[:, 3]).astype(np.float32)
    sites = np.tile(["west", "east"], 15)
    data = SpectroDataset("ordered-design")
    data.add_samples(X, {"partition": ["train"] * 24 + ["test"] * 6})
    data.add_targets(y)
    data.add_metadata(sites[:, None], headers=["site"])
    data.set_task_type("regression")

    def design(ids: np.ndarray) -> np.ndarray:
        block = X[:24].astype(float)
        scaled = np.empty_like(block)
        for site, scaler in (("east", StandardScaler()), ("west", StandardScaler(with_mean=False))):
            rows = sites[:24] == site
            scaled[rows] = scaler.fit(block[ids[sites[ids] == site]]).transform(block[rows])
        return scaled

    before_geometry = X[:24].astype(float)
    after_geometry = design(np.arange(24))
    raw = _spxy_reference(before_geometry, y[:24].astype(float))
    routed = _spxy_reference(after_geometry, y[:24].astype(float))
    assert set(raw[1]) != set(routed[1])
    train, val = routed if after else raw
    fold = design(train)
    expected = Ridge().fit(fold[train], y[train]).predict(fold[val])
    assert not np.allclose(expected, Ridge().fit(after_geometry[train], y[train]).predict(after_geometry[val]))
    steps = {"east": [StandardScaler()], "west": [StandardScaler(with_mean=False)]}
    pipeline = [{"branch": {"by_metadata": "site", "steps": steps}}, {"merge": "concat"}]
    pipeline.insert(2 if after else 0, SPXY(test_size=0.3))
    result = nirs4all.run([*pipeline, {"model": Ridge()}], data, workspace_path=tmp_path, verbose=0, refit=False)
    assert isinstance(result, nirs4all.RunResult)
    with result:
        assert not result._dagml_refit_artifacts
        row, = result.predictions.filter_predictions(fold_id="0", partition="val", load_arrays=True)
        ids = row["sample_indices"]
        np.testing.assert_array_equal(sorted(ids), sorted(val))
        np.testing.assert_allclose(np.ravel(row["y_pred"])[np.argsort(ids)], expected[np.argsort(val)], rtol=2e-5, atol=2e-5)


def test_single_training_site_keeps_its_replay_contract(tmp_path: Path) -> None:
    X = np.random.default_rng(42).standard_normal((24, 4)).astype(np.float32)
    y = X[:, 1] - X[:, 2]
    data = SpectroDataset("one-site")
    data.add_samples(X, {"partition": ["train"] * 20 + ["test"] * 4})
    data.add_targets(y)
    data.add_metadata(np.full((24, 1), "east"), headers=["site"])
    data.set_task_type("regression")
    pipeline = [ShuffleSplit(n_splits=2, random_state=2), {"branch": {"by_metadata": "site", "steps": {"east": [StandardScaler()]}}},
                {"merge": "concat"}, {"model": Ridge()}]
    result = nirs4all.run(pipeline, data, workspace_path=tmp_path, verbose=0)
    assert isinstance(result, nirs4all.RunResult)
    with result:
        archive = result.export(tmp_path / "single.n4a")
    scaler = StandardScaler().fit(X[:20])
    reference = Ridge().fit(scaler.transform(X[:20]), y[:20]).predict(scaler.transform(X[20:]))
    replay = nirs4all.predict(archive, {"X": X[20:], "metadata": {"site": ["east"] * 4}})
    np.testing.assert_allclose(np.ravel(replay.y_pred), reference, atol=1e-5)
    with pytest.raises((ValueError, DagMlRuntimeError), match="no branch|unknown.*site"):
        nirs4all.predict(archive, {"X": X[20:], "metadata": {"site": ["west"] * 4}})


def _site_offsets(sites: np.ndarray, n_train: int) -> tuple[SpectroDataset, np.ndarray, np.ndarray]:
    """Spectra with one offset and one scale per site, as with two instruments."""
    rng = np.random.default_rng(3)
    signal = rng.normal(size=(len(sites), 4))
    west = (sites == "west")[:, None]
    X = np.where(west, 8 * signal + 40, signal).astype(np.float32)
    y = signal @ [1.0, -2.0, 0.5, 0.0]
    data = SpectroDataset("two-instruments")
    data.add_samples(X, {"partition": ["train"] * n_train + ["test"] * (len(sites) - n_train)})
    data.add_targets(y)
    data.add_metadata(sites[:, None], headers=["site"])
    return data, X, y


def test_a_scaler_per_site_removes_the_difference_between_sites(tmp_path: Path) -> None:
    """SDK 1.10.0 fitted both scalers on both sites, so the sites kept their offset."""
    sites = np.tile(["west", "east"], 30)
    data, X, y = _site_offsets(sites, 48)
    pipeline = [KFold(4), {"branch": {"by_metadata": "site", "steps": [StandardScaler()]}}, {"merge": "concat"}, {"model": Ridge()}]

    def predict(fit_ids: np.ndarray, rows: np.ndarray, own: bool) -> np.ndarray:
        scaled = np.empty(X.shape)
        for site in ("west", "east"):
            learned = fit_ids[sites[fit_ids] == site] if own else fit_ids
            scaled[sites == site] = StandardScaler().fit(X[learned]).transform(X[sites == site])
        return np.asarray(Ridge().fit(scaled[fit_ids], y[fit_ids]).predict(scaled[rows]))

    def errors(own: bool) -> tuple[float, float]:
        train, test = np.arange(48), np.arange(48, 60)
        held_out = np.concatenate([predict(fit_ids, rows, own) for fit_ids, rows in KFold(4).split(train)])
        return float(np.sqrt(np.mean((held_out - y[train]) ** 2))), float(np.sqrt(np.mean((predict(train, test, own) - y[test]) ** 2)))

    with nirs4all.run(pipeline, data, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        assert (result.cv_best_score, result.best_score) == pytest.approx(errors(own=True), abs=1e-5)
    assert errors(own=False)[0] > 1.5 * errors(own=True)[0]


def test_a_site_without_training_rows_in_a_fold(tmp_path: Path) -> None:
    """A row-wise step runs for that site. A scaler learns from all training rows of the fold, and a warning says so."""
    from n4m import roles

    sites = np.array(["west"] * 12 + ["east"] * 24 + ["west", "east"] * 3)
    data, X, y = _site_offsets(sites, 36)

    def recipe(step: Any) -> list[Any]:
        return [KFold(3), {"branch": {"by_metadata": "site", "steps": [step]}}, {"merge": "concat"}, {"model": Ridge()}]

    centered = X.astype(float) - X.mean(axis=1, keepdims=True, dtype=float)
    rowwise = centered / X.std(axis=1, keepdims=True, dtype=float)
    held_out = np.concatenate([Ridge().fit(rowwise[fit], y[fit]).predict(rowwise[rows]) for fit, rows in KFold(3).split(np.arange(36))])
    with nirs4all.run(recipe(roles.SNV()), data, workspace_path=tmp_path / "rowwise", save_charts=False, verbose=0) as result:
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((held_out - y[:36]) ** 2)), rel=1e-4)

    held_out = []
    for fit, rows in KFold(3).split(np.arange(36)):
        scaled = np.empty(X.shape)
        for site in ("west", "east"):
            own = fit[sites[fit] == site]
            scaled[sites == site] = StandardScaler().fit(X[own if own.size else fit].astype(float)).transform(X[sites == site])
        held_out.append(Ridge().fit(scaled[fit], y[fit]).predict(scaled[rows]))
    with (
        pytest.warns(UserWarning, match="StandardScaler learns from the training rows of each group.*site='west'"),
        nirs4all.run(recipe(StandardScaler()), data, workspace_path=tmp_path / "scaler", save_charts=False, verbose=0) as result,
    ):
        assert result.cv_best_score == pytest.approx(np.sqrt(np.mean((np.concatenate(held_out) - y[:36]) ** 2)), rel=1e-4)


def test_inner_folds_of_a_residual_model_can_lack_a_site(tmp_path: Path) -> None:
    """The inner folds are automatic: with alternating sites each one holds out a whole site, and the recipe still runs."""
    sites = np.array(["west", "east"] * 21)
    data, _, _ = _site_offsets(sites, 36)
    recipe = [KFold(3), {"branch": {"by_metadata": "site", "steps": [StandardScaler()]}}, {"merge": "concat"},
              {"model": ResidualModel(base=Ridge(), learner=Ridge(), gate=False)}]
    with nirs4all.run(recipe, data, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        assert np.isfinite(result.cv_best_score) and np.isfinite(result.best_rmse)


def test_sites_with_different_feature_counts_are_never_joined(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Two features of one site and three of the other have no common columns, so no model learns them."""
    X = np.random.default_rng(59).normal(size=(24, 5))
    data = SpectroDataset("two-widths")
    data.add_samples(X, {"partition": "train"})
    data.add_targets(X[:, 0] + X[:, 1])
    data.add_metadata(np.tile(["east", "west"], 12)[:, None], headers=["site"])
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("unexpected model fit"))
    steps = {"east": [SelectKBest(f_regression, k=2)], "west": [SelectKBest(f_regression, k=3)]}
    pipeline = [KFold(3), {"branch": {"by_metadata": "site", "steps": steps}}, {"merge": "concat"}, {"model": Ridge()}]
    with pytest.raises((ValueError, DagMlRuntimeError), match="branches produced different feature widths"):
        nirs4all.run(pipeline, data, workspace_path=tmp_path, save_charts=False, verbose=0)
