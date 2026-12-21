"""Public oracles for ordered model checkpoints around pipeline stages."""

import numpy as np
import pytest
from n4m import roles
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, ShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from tests import _legacy_oracle

from ._dagml_cli import dagml_cli_path


def _dataset(*, outlier: bool = False) -> tuple[SpectroDataset, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(804)
    features = rng.normal(size=(34, 8))
    targets = 2 * features[:, 0] - features[:, 1] + 0.1 * rng.normal(size=34)
    if outlier:
        targets[3] = 25.0
    dataset = SpectroDataset("checkpoint_positions")
    dataset.add_samples(features[:30], {"partition": "train"}, headers=[str(index) for index in range(8)])
    dataset.add_samples(features[30:], {"partition": "test"})
    dataset.add_targets(targets.reshape(-1, 1))
    return dataset, features[30:], targets[30:]


def _splitter() -> KFold:
    return KFold(2, shuffle=True, random_state=1)


def _first_model() -> dict:
    return {"model": PLSRegression(n_components=2)}


def _second_model() -> dict:
    return {"model": Ridge(alpha=0.3)}


def _pipeline(stage: str) -> list:
    if stage == "none":
        return [_splitter(), _first_model(), _second_model()]
    if stage == "preprocessing":
        return [_splitter(), _first_model(), StandardScaler(), _second_model()]
    if stage == "y_processing":
        return [_splitter(), _first_model(), {"y_processing": StandardScaler()}, _second_model()]
    if stage == "feature_augmentation":
        return [_splitter(), _first_model(), {"feature_augmentation": [StandardScaler()], "action": "add"}, _second_model()]
    if stage == "concat_transform":
        return [_splitter(), _first_model(), {"concat_transform": [StandardScaler(), MinMaxScaler()]}, _second_model()]
    if stage == "splitter":
        return [_splitter(), _first_model(), _splitter(), _second_model()]
    if stage == "branch":
        return [_splitter(), _first_model(), {"branch": [[StandardScaler()], [MinMaxScaler()]]}, _second_model()]
    if stage == "merge":
        return [_splitter(), {"branch": [[StandardScaler()], [MinMaxScaler()]]}, _first_model(), {"merge": "features"}, _second_model()]
    if stage == "exclude":
        return [_splitter(), _first_model(), {"exclude": [roles.YOutlierFilter(method="iqr", threshold=1.0)]}, _second_model()]
    raise ValueError(f"unknown checkpoint stage {stage!r}")


def _transport(mechanism: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if mechanism == "cli":
        cli = dagml_cli_path()
        if not cli.exists():
            pytest.skip(f"dag-ml-cli binary not built at {cli}")
        monkeypatch.setenv("N4A_DAGML_CLI", str(cli))
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1" if mechanism == "pyo3" else "0")


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["pyo3", "cli"])
@pytest.mark.parametrize("stage", ["none", "preprocessing", "y_processing", "feature_augmentation", "concat_transform"])
def test_two_model_checkpoints_preserve_final_predictions_and_archive(tmp_path, monkeypatch, mechanism: str, stage: str) -> None:
    """Both model identities survive; each final prediction agrees with legacy."""
    _transport(mechanism, monkeypatch)
    legacy_data, x_test, _ = _dataset()
    legacy = _legacy_oracle.run(_pipeline(stage), legacy_data, engine="legacy", allow_fallback=False,
                          workspace_path=tmp_path / "legacy", save_artifacts=False, save_charts=False, verbose=0)
    native_data, _, _ = _dataset()
    native = nirs4all.run(_pipeline(stage), native_data, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "native", save_artifacts=True, save_charts=False, verbose=0)
    try:
        assert native.execution_engine == "dag-ml"
        assert native.get_models() == legacy.get_models() == ["PLSRegression", "Ridge"]
        assert len(native.runs) == 2
        native_rows = native.predictions.filter_predictions()
        legacy_rows = legacy.predictions.filter_predictions()
        assert len(native_rows) == len(legacy_rows) == 28
        for model in ("PLSRegression", "Ridge"):
            native_final = next(row for row in native_rows if row["model_name"] == model
                                and row["partition"] == "test" and row["fold_id"] == "final")
            legacy_final = next(row for row in legacy_rows if row["model_name"] == model
                                and row["partition"] == "test" and row["fold_id"] == "final")
            assert native_final["id"] != legacy_final["id"]
            assert native_final["test_score"] == pytest.approx(legacy_final["test_score"], abs=1e-5)
            np.testing.assert_allclose(np.asarray(native_final["y_pred"]).ravel(),
                                       np.asarray(legacy_final["y_pred"]).ravel(), atol=1e-5)
        selected_model = native.cv_best["model_name"]
        selected_final = next(row for row in native_rows if row["model_name"] == selected_model
                              and row["partition"] == "test" and row["fold_id"] == "final")
        archive = native.export(tmp_path / "checkpoint.n4a")
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        np.testing.assert_allclose(replay, np.asarray(selected_final["y_pred"]).ravel(), atol=1e-4)
    finally:
        native.close()
        legacy.close()


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["pyo3", "cli"])
def test_exclusion_between_model_checkpoints_preserves_original_folds_and_refits(tmp_path, monkeypatch, mechanism: str) -> None:
    """The first model uses all rows; the second retains its original fold sides after exclusion."""
    _transport(mechanism, monkeypatch)
    legacy_data, x_test, _ = _dataset(outlier=True)
    legacy = _legacy_oracle.run(_pipeline("exclude"), legacy_data, engine="legacy", allow_fallback=False,
                          workspace_path=tmp_path / "legacy", save_artifacts=False, save_charts=False, verbose=0)
    native_data, _, _ = _dataset(outlier=True)
    native = nirs4all.run(_pipeline("exclude"), native_data, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "native", save_artifacts=True, save_charts=False, verbose=0)
    try:
        assert native.execution_engine == "dag-ml"
        assert native.get_models() == legacy.get_models() == ["PLSRegression", "Ridge"]
        assert len(native.runs) == 2
        native_rows = native.predictions.filter_predictions()
        legacy_rows = legacy.predictions.filter_predictions()
        assert len(native_rows) == len(legacy_rows) == 28
        for model in ("PLSRegression", "Ridge"):
            native_final = next(row for row in native_rows if row["model_name"] == model
                                and row["partition"] == "test" and row["fold_id"] == "final")
            legacy_final = next(row for row in legacy_rows if row["model_name"] == model
                                and row["partition"] == "test" and row["fold_id"] == "final")
            assert np.isfinite(native_final["test_score"])
            assert native_final["test_score"] == pytest.approx(legacy_final["test_score"], abs=1e-5)
            np.testing.assert_allclose(np.asarray(native_final["y_pred"]).ravel(),
                                       np.asarray(legacy_final["y_pred"]).ravel(), atol=1e-5)
        assert native.cv_best["model_name"] == "Ridge"
        selected_final = next(row for row in native_rows if row["model_name"] == "Ridge"
                              and row["partition"] == "test" and row["fold_id"] == "final")
        archive = native.export(tmp_path / "checkpoint_exclude.n4a")
        np.testing.assert_allclose(np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel(),
                                   np.asarray(selected_final["y_pred"]).ravel(), atol=1e-4)
    finally:
        native.close()
        legacy.close()


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["pyo3", "cli"])
@pytest.mark.parametrize("named", [False, True])
def test_shared_branch_terminal_fits_and_replays_its_own_preprocessing(tmp_path, monkeypatch, mechanism: str, named: bool) -> None:
    """Compare every native branch to fold-local fits and replay the CV winner without fitting."""
    from tests._runner_guard import forbid_pipeline_runner
    from tests.integration.pipeline.test_branch_roundtrip import create_reproducible_dataset

    forbid_pipeline_runner(monkeypatch)
    _transport(mechanism, monkeypatch)
    dataset = create_reproducible_dataset()
    x = np.asarray(dataset.x({}, layout="2d"))
    y = np.asarray(dataset.y({})).ravel()
    if named:
        # Preserve declaration order even when JSON map keys would sort differently.
        branches = {"z-range": [MinMaxScaler()], "a-scale": [StandardScaler()]}
        transforms = {"z-range": MinMaxScaler, "a-scale": StandardScaler}
    else:
        branches = [[{"class": "sklearn.preprocessing.StandardScaler"}]]
        transforms = {"branch_0": StandardScaler}
    splitter = ShuffleSplit(n_splits=2, test_size=0.2, random_state=42)
    pipeline = [splitter, {"branch": branches}, {"model": Ridge(alpha=1.0)}]
    native = nirs4all.run(pipeline, dataset, engine="dag-ml", workspace_path=tmp_path, save_artifacts=True, save_charts=False, verbose=0)
    try:
        rows = native.predictions.filter_predictions(load_arrays=True)
        assert {(r["branch_id"], r["branch_name"]) for r in rows} == set(enumerate(transforms))
        finals = {}
        scores = {}
        for name, transform in transforms.items():
            oof: dict[int, list[float]] = {}
            for fold, (train, validation) in enumerate(splitter.split(x[:80])):
                row, = [r for r in rows if r["branch_name"] == name and r["partition"] == "val" and str(r["fold_id"]) == str(fold)]
                ids = np.asarray(row["sample_indices"])
                np.testing.assert_array_equal(np.sort(ids), np.sort(validation))
                fitted = make_pipeline(transform(), Ridge(alpha=1.0)).fit(x[train], y[train])
                expected_fold = fitted.predict(x[ids])
                np.testing.assert_allclose(np.ravel(row["y_pred"]), expected_fold, rtol=2e-5, atol=2e-5)
                for sample, prediction in zip(ids, expected_fold, strict=True):
                    oof.setdefault(int(sample), []).append(float(prediction))
            # A resampled validation row contributes once, using its mean OOF prediction.
            assert len(oof) == 28 and any(len(values) > 1 for values in oof.values())
            scores[name] = np.sqrt(np.mean([(y[sample] - np.mean(values)) ** 2 for sample, values in oof.items()]))
            average, = [r for r in rows if r["branch_name"] == name and r["partition"] == "val" and r["fold_id"] == "avg"]
            assert average["val_score"] == pytest.approx(scores[name], abs=2e-5)
            final, = [r for r in rows if r["branch_name"] == name and r["partition"] == "test" and r["fold_id"] == "final"]
            np.testing.assert_array_equal(final["sample_indices"], np.arange(80, 100))
            expected = make_pipeline(transform(), Ridge(alpha=1.0)).fit(x[:80], y[:80]).predict(x[80:])
            finals[name] = np.ravel(final["y_pred"])
            np.testing.assert_allclose(finals[name], expected, rtol=2e-5, atol=2e-5)
            assert not np.allclose(finals[name], Ridge().fit(x[:80], y[:80]).predict(x[80:]))
        if named:
            assert not np.allclose(finals["z-range"], finals["a-scale"])
            assert scores["a-scale"] < scores["z-range"]
        winner = native.cv_best["branch_name"]
        assert winner == min(scores, key=scores.__getitem__)
        archive = native.export(tmp_path / "common-terminal.n4a")
        monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("unexpected refit"))
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, x[80:]).y_pred), finals[winner], rtol=1e-8, atol=1e-9)
    finally:
        native.close()


@pytest.mark.parity
@pytest.mark.parametrize("branch_name", ["scaled", "strategy"])
def test_prior_checkpoint_keeps_the_named_single_branch_separate(tmp_path, monkeypatch, branch_name: str) -> None:
    """A previous model remains independent of the named branch's transform."""
    from tests._runner_guard import forbid_pipeline_runner

    forbid_pipeline_runner(monkeypatch)
    dataset, x_test, _ = _dataset()
    x_train = np.asarray(dataset.x({"partition": "train"}, layout="2d"))
    y_train = np.asarray(dataset.y({"partition": "train"})).ravel()
    pipeline = [_splitter(), _first_model(), {"branch": {branch_name: [StandardScaler()]}}, _second_model()]
    with nirs4all.run(pipeline, dataset, engine="dag-ml", workspace_path=tmp_path, save_artifacts=False, save_charts=False, verbose=0) as native:
        rows = [r for r in native.predictions.filter_predictions(load_arrays=True) if r["partition"] == "test" and r["fold_id"] == "final"]
        assert {(r["model_name"], r["branch_id"]) for r in rows} == {("PLSRegression", None), ("Ridge", 0)}
        ridge, = [r for r in rows if r["branch_id"] == 0]
        assert ridge["branch_name"] == branch_name
        expected = make_pipeline(StandardScaler(), Ridge(alpha=0.3)).fit(x_train, y_train).predict(x_test)
        np.testing.assert_allclose(np.ravel(ridge["y_pred"]), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["pyo3", "cli"])
def test_model_checkpoint_before_duplication_branch_replays_selected_native_producer(tmp_path, monkeypatch, mechanism: str) -> None:
    """One DAG retains a pre-branch model and both branch models through REFIT and archive."""
    _transport(mechanism, monkeypatch)
    legacy_data, x_test, _ = _dataset()
    legacy = _legacy_oracle.run(_pipeline("branch"), legacy_data, engine="legacy", allow_fallback=False,
                          workspace_path=tmp_path / "legacy", save_artifacts=False, save_charts=False, verbose=0)
    native_data, _, _ = _dataset()
    native = nirs4all.run(_pipeline("branch"), native_data, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "native", save_artifacts=True, save_charts=False, verbose=0)
    try:
        assert native.execution_engine == "dag-ml"
        assert native.get_models() == legacy.get_models() == ["PLSRegression", "Ridge"]
        assert native.per_dataset["checkpoint_positions"]["checkpoint_producers"] == [
            "model:checkpoint_before_branch", "branch:0.node:1", "branch:1.node:1",
        ]
        native_rows = native.predictions.filter_predictions()
        legacy_rows = legacy.predictions.filter_predictions()
        # Legacy redundantly emits the pre-branch REFIT model once per branch;
        # DAG keeps one attested producer/artifact for the same model.
        assert len(native_rows) == 42 and len(legacy_rows) == 44
        for model, branch in (("PLSRegression", None), ("Ridge", 0), ("Ridge", 1)):
            native_final = next(row for row in native_rows if row["model_name"] == model
                                and row["branch_id"] == branch and row["partition"] == "test"
                                and row["fold_id"] == "final")
            legacy_final_rows = [row for row in legacy_rows if row["model_name"] == model
                                 and row["partition"] == "test" and row["fold_id"] == "final"]
            # Legacy drops branch_id on REFIT rows, but emits them in branch order.
            legacy_final = legacy_final_rows[branch or 0]
            assert np.isfinite(native_final["test_score"])
            assert native_final["test_score"] == pytest.approx(legacy_final["test_score"], abs=1e-5)
            np.testing.assert_allclose(np.asarray(native_final["y_pred"]).ravel(),
                                       np.asarray(legacy_final["y_pred"]).ravel(), atol=1e-5)
        winner = native.cv_best
        selected_final = next(row for row in native_rows if row["model_name"] == winner["model_name"]
                              and row["branch_id"] == winner["branch_id"]
                              and row["partition"] == "test" and row["fold_id"] == "final")
        archive = native.export(tmp_path / "checkpoint_branch.n4a")
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        np.testing.assert_allclose(replay, np.asarray(selected_final["y_pred"]).ravel(), atol=1e-4)
    finally:
        native.close()
        legacy.close()


@pytest.mark.parity
@pytest.mark.parametrize("mechanism", ["pyo3", "cli"])
def test_model_checkpoint_inside_duplication_feature_merge_preserves_legacy_refits(tmp_path, monkeypatch, mechanism: str) -> None:
    """Branch-local model refits and selected archive agree across the native transports."""
    _transport(mechanism, monkeypatch)
    legacy_data, x_test, _ = _dataset()
    legacy = _legacy_oracle.run(_pipeline("merge"), legacy_data, engine="legacy", allow_fallback=False,
                          workspace_path=tmp_path / "legacy", save_artifacts=False, save_charts=False, verbose=0)
    native_data, _, _ = _dataset()
    native = nirs4all.run(_pipeline("merge"), native_data, engine="dag-ml", allow_fallback=False,
                         workspace_path=tmp_path / "native", save_artifacts=True, save_charts=False, verbose=0)
    try:
        assert native.execution_engine == "dag-ml"
        assert native.get_models() == legacy.get_models() == ["PLSRegression", "Ridge"]
        assert native.per_dataset["checkpoint_positions"]["checkpoint_producers"] == [
            "branch:0.node:1", "branch:0.node:2", "branch:1.node:1", "branch:1.node:2",
        ]
        native_rows = native.predictions.filter_predictions()
        legacy_rows = legacy.predictions.filter_predictions()
        assert len(native_rows) == len(legacy_rows) == 44
        # Legacy's feature merge keeps the two terminal branch models, but
        # emits CV evidence for only the first Ridge.  Both native REFIT
        # artifacts must still reproduce their exact legacy test predictions.
        for model in ("PLSRegression", "Ridge"):
            native_final = [row for row in native_rows if row["model_name"] == model
                            and row["partition"] == "test" and row["fold_id"] == "final"]
            legacy_final = [row for row in legacy_rows if row["model_name"] == model
                            and row["partition"] == "test" and row["fold_id"] == "final"]
            assert len(native_final) == len(legacy_final) == 2
            for actual, expected in zip(native_final, legacy_final, strict=True):
                assert actual["test_score"] == pytest.approx(expected["test_score"], abs=1e-5)
                np.testing.assert_allclose(np.asarray(actual["y_pred"]).ravel(),
                                           np.asarray(expected["y_pred"]).ravel(), atol=1e-5)
        winner = native.cv_best
        selected_final = next(row for row in native_rows if row["model_name"] == winner["model_name"]
                              and row["partition"] == "test" and row["fold_id"] == "final")
        archive = native.export(tmp_path / "checkpoint_merge.n4a")
        replay = np.asarray(nirs4all.predict(archive, x_test).y_pred).ravel()
        np.testing.assert_allclose(replay, np.asarray(selected_final["y_pred"]).ravel(), atol=1e-4)
    finally:
        native.close()
        legacy.close()
