"""One estimator consumes metadata-routed features, fitted on each full training fold."""

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dag_ml import DagMlRuntimeError
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset


@pytest.mark.sklearn
@pytest.mark.parametrize("mechanism", ["in_process", "subprocess"])
@pytest.mark.parametrize("keyed", [False, True], ids=["shared", "per-site"])
def test_metadata_feature_join_fits_each_fold_and_replays_by_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keyed: bool, mechanism: str) -> None:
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

    # Membership chooses a transform only after both scalers have learned the full fold.
    def oracle(fit_ids: np.ndarray) -> np.ndarray:
        scaled = StandardScaler().fit(X[fit_ids]).transform(X)
        if keyed:
            west = sites == "west"
            scaled[west] = StandardScaler(with_std=False).fit(X[fit_ids]).transform(X[west])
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
            assert Counter(fits) == Counter((std, tuple(sorted(ids))) for ids in scopes for std in (True, not keyed))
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
        for _, chain in branches:
            np.testing.assert_allclose(chain.steps[0].mean_, X[train].mean(axis=0, dtype=np.float64))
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
        scaled = StandardScaler().fit(block[ids]).transform(block)
        west = sites[:24] == "west"
        scaled[west] = StandardScaler(with_mean=False).fit(block[ids]).transform(block[west])
        return np.asarray(scaled)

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
