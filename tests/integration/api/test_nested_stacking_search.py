"""Public nested stack isolation and fitted archive replay on retained samples."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.datasets import make_regression
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.api.result import RunResult
from nirs4all.operators.models import MetaModel
from nirs4all.pipeline.dagml import in_process_runner
from nirs4all.pipeline.dagml.general_archive import load_general_archive
from nirs4all.pipeline.dagml.host_finetune import meta_search_params


def _pipeline(mixed: bool) -> list[Any]:
    if not mixed:
        return [
            KFold(3), Ridge(alpha=1), Ridge(alpha=20),
            {"model": MetaModel(model=Ridge(), finetune_space={
                "model__alpha": [0.01, 100.0], "n_trials": 2, "sampler": "grid", "seed": 42, "metric": "rmse",
            })},
        ]
    return [
        StandardScaler(), {"y_processing": StandardScaler()}, KFold(3),
        {"branch": {
            "a": [StandardScaler(), {"model": Ridge()}, {"model": Ridge(alpha=10)}],
            "b": [StandardScaler(), {"model": Ridge(alpha=3)}, {"model": Ridge(alpha=7)}],
            "x": [PCA(n_components=0.9)],
        }},
        {"model": MetaModel(model=Ridge())},
        {"merge": {
            "predictions": [{"branch": "a", "select": "best", "metric": "rmse"},
                            {"branch": "b", "select": {"top_k": 2}, "metric": "r2"}],
            "features": ["x"], "feature_widths": [6], "on_missing": "error", "output_as": "features",
        }},
        {"model": Ridge()},
    ]


def _check_mixed_replay(archive: Path, fitted: Any, x: np.ndarray, train_y: np.ndarray, scored: np.ndarray) -> None:
    """Compare like batches before testing the effect of changing the dispatch order."""
    # The retained SpectroDataset delivered float32 rows to each base Ridge.
    held_out = x.astype(np.float32)
    restored = load_general_archive(archive)["artifact"]["estimator"]
    np.testing.assert_allclose(np.ravel(restored.predict(held_out)), scored, rtol=1e-6, atol=1e-6)

    # Inference has fresh identities. Match the original estimator to the actual
    # native dispatch order, then check the public values in input order.
    replay = nirs4all.predict(archive, x)
    ids = replay.metadata["sample_ids"]
    block, = [b for node in replay.metadata["node_results"] for b in node["predictions"]]
    positions = [ids.index(i) for i in block["sample_ids"]]
    assert sorted(positions) == list(range(len(x)))
    direct = np.ravel(fitted.predict(held_out[positions]))
    np.testing.assert_allclose(np.ravel(replay.y_pred)[positions], direct, rtol=1e-6, atol=1e-6)

    # Moving a row into a BLAS remainder block can change the last bits before
    # inverse scaling. Allow one float32 epsilon at the training target scale.
    floor = np.finfo(np.float32).eps * np.std(train_y)
    np.testing.assert_allclose(np.ravel(replay.y_pred), scored, rtol=1e-6, atol=floor)
    nearest_zero = [int(np.argmin(np.abs(scored)))]
    single = nirs4all.predict(archive, x[nearest_zero])
    np.testing.assert_allclose(np.ravel(single.y_pred), np.ravel(fitted.predict(held_out[nearest_zero])), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("mixed", [False, True])
def test_nested_stack_isolation_and_replay(mixed: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    original = in_process_runner.run_node
    fits: list[tuple[np.ndarray, np.ndarray]] = []
    columns: list[list[str]] = []
    ridge_fit = Ridge.fit

    def record_fit(estimator: Ridge, x: np.ndarray, y: np.ndarray, **kwargs: Any) -> Any:
        if x.shape == (40, 9 if mixed else 2):
            fits.append((x.copy(), y.copy()))
        return ridge_fit(estimator, x, y, **kwargs)

    def capture(task: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        if task["node_plan"]["node_id"] == "merge:mixed":
            train = task["prediction_feature_matrix"]
            other = task["prediction_feature_off_fold_matrix"]
            assert train["columns"] == other["columns"]
            assert set(train["sample_ids"]).isdisjoint(other["sample_ids"])
            columns.append(train["columns"])
        return original(task, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", record_fit)
    monkeypatch.setattr(in_process_runner, "run_node", capture)
    x, y = make_regression(n_samples=80, n_features=6, noise=0.3, random_state=42)

    def execute(label: str, changed: slice) -> tuple[Any, ...]:
        features, targets = x.copy(), y.copy()
        features[changed] *= -4
        targets[changed] += 500
        fits.clear()
        columns.clear()
        dataset: tuple[Any, ...] = (features, targets, {"train": 60})
        run = nirs4all.run(
            _pipeline(mixed), dataset, engine="dag-ml", allow_fallback=False,
            workspace_path=tmp_path / label, save_artifacts=False, save_charts=False, verbose=0, random_state=42,
        )
        assert isinstance(run, RunResult)
        try:
            rows = run.predictions.to_dicts()
            test, = [row for row in rows if row["partition"] == "test" and str(row["fold_id"]) == "final"]
            assert all(str(row["fold_id"]) == "final" for row in rows if row["partition"] == "test")
            if label == "reference":
                archive = run.export(tmp_path / "stack.n4a")
                with monkeypatch.context() as guard:
                    guard.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("replay fitted a model"))
                    if mixed:
                        assert list(test["sample_indices"]) == list(range(60, 80))
                        _check_mixed_replay(archive, run._dagml_refit_artifacts[0]["estimator"], x[60:], y[:60], np.ravel(test["y_pred"]))
                    else:
                        replay = nirs4all.predict(archive, x[60:]).y_pred
                        np.testing.assert_allclose(np.ravel(replay), np.ravel(test["y_pred"]), rtol=1e-6, atol=1e-6)
            if mixed:
                artifact, = run._dagml_refit_artifacts
                order = artifact["mixed_producers"]
                assert [node.split(".")[0] for node in order] == ["branch:0", "branch:1", "branch:1"]
                estimator = artifact["estimator"].meta_member.estimator
                assert len(columns) == 4 and all(tuple(names) == estimator._nirs4all_mixed_columns for names in columns)
                assert {row["n_features"] for row in rows} == {estimator.n_features_in_} == {9}
                selection = order
                scores = []
            else:
                estimator = next(a["estimator"] for a in run._dagml_refit_artifacts if a["controller_id"] == "controller:nirs4all.meta_model")
                history = estimator._nirs4all_host_hpo_history
                assert [item["scope"]["phase"] for item in history] == ["FIT_CV"] * 3 + ["REFIT"]
                assert {int(sample.rsplit(".s", 1)[1]) for sample in history[0]["scope"]["training_sample_ids"]} == set(range(20, 60))
                scores = [[trial["score"] for trial in entry["trials"]] for entry in history]
                assert np.isfinite(scores).all() and all(len(set(pair)) == 2 for pair in scores)
                for entry in history:
                    assert {trial["params"]["alpha"] for trial in entry["trials"]} == {0.01, 100.0}
                    assert min(entry["trials"], key=lambda trial: trial["score"])["params"] == entry["selected_params"]
                selection = [entry["selected_params"] for entry in history]
                assert estimator.alpha == selection[-1]["alpha"]
            return fits[0], scores, selection, estimator.coef_, run.cv_best_score
        finally:
            run.close()

    baseline = execute("reference", slice(0, 0))
    outer = execute("outer", slice(0, 20))
    for before, after in zip(baseline[0], outer[0], strict=True):
        np.testing.assert_allclose(before, after)
    if not mixed:
        np.testing.assert_allclose(baseline[1][0], outer[1][0])
        assert baseline[2][0] == outer[2][0]
    retained = execute("retained", slice(60, 80))
    np.testing.assert_allclose(baseline[1], retained[1])
    assert baseline[2] == retained[2]
    np.testing.assert_allclose(baseline[3], retained[3])
    assert baseline[4] == pytest.approx(retained[4])


def test_meta_search_refuses_misbound_params() -> None:
    for key in ["alpha", "model__unknown", "model"]:
        with pytest.raises(ValueError, match="Unknown MetaModel"):
            meta_search_params({key: [1, 2]}, Ridge())


def test_mixed_cv_aligns_processed_features_by_identity(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Compare the downstream training matrix with independent fold-local sklearn fits."""
    x, y = make_regression(n_samples=48, n_features=4, random_state=17)
    x = x.astype(np.float32)
    captured = []
    fit = Ridge.fit

    def record(estimator: Ridge, features: np.ndarray, targets: np.ndarray, **kwargs: Any) -> Any:
        if features.shape[1] == 5:
            captured.append((features.copy(), targets.copy()))
        return fit(estimator, features, targets, **kwargs)

    monkeypatch.setattr(Ridge, "fit", record)
    pipeline = [
        KFold(3), {"branch": [[{"model": Ridge(alpha=0.1)}, {"model": Ridge(alpha=1e6)}], [StandardScaler()]]},
        {"merge": {"predictions": [{"branch": 0, "select": "best", "metric": "rmse"}], "features": [1],
                   "output_as": "features", "on_missing": "warn"}}, {"model": Ridge()},
    ]
    run = nirs4all.run(pipeline, (x, y), engine="dag-ml", refit=False, workspace_path=tmp_path, verbose=0)
    assert isinstance(run, RunResult)
    try:
        assert not run._dagml_refit_artifacts
        for (train, _), (matrix, targets) in zip(KFold(3).split(x), captured, strict=True):
            ordered = np.asarray(sorted(train, key=lambda i: f"s{i}"))
            predicted = np.empty(len(train))
            for fold in range(2):
                valid = np.arange(len(train)) % 2 == fold
                model = Ridge(alpha=0.1).fit(x[ordered[~valid]], y[ordered[~valid]])
                predicted[valid] = model.predict(x[ordered[valid]])
            # Targets are unique and identify the received order independently.
            lookup = np.argsort(y[ordered])
            pos = np.argsort(targets.ravel())
            np.testing.assert_allclose(targets.ravel()[pos], y[ordered][lookup], rtol=1e-6)
            np.testing.assert_allclose(matrix[pos, 0], predicted[lookup], rtol=1e-5, atol=1e-4)
            processed = StandardScaler().fit(x[train]).transform(x[ordered])
            np.testing.assert_allclose(matrix[pos, 1:], processed[lookup], atol=1e-6)
    finally:
        run.close()


def test_branch_meta_tuning_cv_only(tmp_path: Path) -> None:
    pipeline = [
        KFold(2), {"branch": [[StandardScaler(), {"model": Ridge()}], [{"model": Ridge(alpha=10)}]]},
        {"merge": "predictions"},
        {"model": MetaModel(model=Ridge(), finetune_space={"model__alpha": [0.1, 10.0], "n_trials": 2, "sampler": "grid"})},
    ]
    run = nirs4all.run(pipeline, make_regression(n_samples=48, n_features=4, random_state=17), engine="dag-ml",
                       refit=False, workspace_path=tmp_path, verbose=0)
    assert isinstance(run, RunResult)
    try:
        assert np.isfinite(run.cv_best_score)
        assert not run._dagml_refit_artifacts
    finally:
        run.close()


def test_mixed_variable_ranks_keep_source_offsets() -> None:
    from nirs4all.pipeline.dagml.node_runner import _FittedXChain, _FixedWidthBranch

    x, _ = make_regression(n_samples=32, n_features=6, random_state=7)
    first, second = np.split(x, 2, axis=1)
    left = PCA(n_components=1).fit(first)
    right = PCA(n_components=2).fit(second)
    chain = _FittedXChain(source_steps=[[left], [right]], source_widths=(3, 3))
    expected = np.column_stack([left.transform(first), np.zeros(len(x)), right.transform(second)])
    np.testing.assert_allclose(_FixedWidthBranch(chain, 2).transform(x), expected)
    with pytest.raises(ValueError, match="exceeds"):
        _FixedWidthBranch(chain, 1).transform(x)
