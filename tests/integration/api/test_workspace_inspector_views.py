"""Inspector views display the stored evidence of real runs at one pinned Core revision."""

import hashlib
import json
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.api.inspector_views import read_inspector_view
from nirs4all.data import SpectroDataset
from nirs4all.workspace.store import WorkspaceStore
from tests._core_reads import needs_read_at_revision

TRAIN = 24


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    return tmp_path


def _data():
    rng = np.random.default_rng(16)
    x = rng.normal(size=(32, 4)).astype(np.float32)
    y = (10 + 2 * x[:, 0] + np.sin(2 * x[:, 1]) + rng.normal(0, 0.3, len(x))).astype(np.float32)
    return x, y


def _publish(project, pipeline, data, *, retain=False):
    with nirs4all.run(
        pipeline, data, workspace_path=project, engine="dag-ml", save_artifacts=retain, save_charts=False, verbose=0,
    ) as result:
        (dataset,) = result.per_dataset.values()
        return result.predictions.to_dicts(), dict(dataset)


def _publish_ridge(project, *, retain=False, **params):
    x, y = _data()
    return _publish(project, [KFold(3), Ridge(**params)], (x, y, {"train": TRAIN}), retain=retain)


def _cohort(name, x, y):
    dataset = SpectroDataset(name)
    dataset.set_task_type("regression")
    dataset.add_samples(x[:TRAIN], {"partition": "train"})
    dataset.add_samples(x[TRAIN:], {"partition": "test"})
    dataset.add_targets(y)
    return dataset


def _every_request(public, chain_ids):
    return {
        **dict.fromkeys(("data", "histogram", "rankings", "heatmap", "candlestick", "branch-comparison", "preprocessing-impact"), {}),
        **dict.fromkeys(("scatter", "fold-stability", "confusion", "bias-variance"), {"chain_ids": chain_ids}),
        "branch-topology": {"pipeline_id": public[0]["pipeline_uid"]},
        "hyperparameter": {"param_name": "alpha"},
    }


def _pin(dataset):
    return {"expected_workspace_id": dataset["workspace_id"], "expected_revision": dataset["workspace_revision"]}


def _view(project, operation, request, **pin):
    with patch("joblib.load", side_effect=AssertionError("Inspector hydrated fitted state")):
        view = read_inspector_view(f"inspector.{operation}", str(project), request, **pin)
    json.dumps(view, allow_nan=False)
    return view


def _row(public, partition, fold):
    (row,) = [row for row in public if (row["partition"], str(row["fold_id"])) == (partition, fold)]
    return row


def _chain_id(public):
    (chain_id,) = {row["chain_id"] for row in public}
    return chain_id


def _snapshot(project):
    return {path.relative_to(project): path.read_bytes() for path in project.rglob("*") if path.is_file()}


def _rmse(truth, points):
    return float(np.sqrt(np.mean((np.asarray(truth, dtype=float) - np.asarray(points, dtype=float)) ** 2)))


def _summaries(project):
    with WorkspaceStore.open_readonly(project) as store:
        return {row["chain_id"]: row for row in store.query_chain_summaries().to_dicts()}


def test_scatter_and_folds_match_the_published_measurements(project):
    x, y = _data()
    public, dataset = _publish_ridge(project)
    chain_id = _chain_id(public)
    pin = _pin(dataset)
    before = _snapshot(project)

    data = _view(project, "data", {}, **pin)
    assert data["total"] == 1 and data["available_metrics"] == ["rmse"]
    assert data["available_runs"] == [dataset["run_id"]]
    (chain,) = data["chains"]
    assert chain["chain_id"] == chain_id
    assert chain["cv_val_score"] == _summaries(project)[chain_id]["cv_val_score"]

    refit = Ridge().fit(x[:TRAIN], y[:TRAIN])
    expected = {
        "test": ("final", range(TRAIN, len(x)), refit.predict(x[TRAIN:])),
        "train": ("final", range(TRAIN), refit.predict(x[:TRAIN])),
        "val": ("avg", range(TRAIN), cross_val_predict(Ridge(), x[:TRAIN], y[:TRAIN], cv=KFold(3))),
    }
    for partition, (fold, samples, points) in expected.items():
        scatter = _view(project, "scatter", {"chain_ids": [chain_id], "partition": partition}, **pin)
        (point,) = scatter["points"]
        original = _row(public, partition, fold)
        assert point["fold_id"] == fold and scatter["reason"] is None
        # One block, not the fold, average and final rows added together.
        assert scatter["total_samples"] == len(samples)
        assert sorted(point["sample_indices"]) == list(samples)
        np.testing.assert_array_equal(point["sample_indices"], original["sample_indices"])
        np.testing.assert_array_equal(point["y_true"], np.ravel(original["y_true"]))
        np.testing.assert_array_equal(point["y_pred"], np.ravel(original["y_pred"]))
        np.testing.assert_allclose(point["y_true"], y[point["sample_indices"]], rtol=1e-6)
        np.testing.assert_allclose(point["y_pred"], points[np.asarray(point["sample_indices"]) - samples[0]], rtol=1e-5, atol=1e-5)
        assert point["score"] == original[f"{partition}_score"]
        assert point["score"] == pytest.approx(_rmse(point["y_true"], point["y_pred"]), abs=1e-5)

    folds = _view(project, "fold-stability", {"chain_ids": [chain_id]}, **pin)
    assert folds["score_column"] == "cv_val_score"
    assert len(folds["entries"]) == len(folds["fold_ids"]) == 3
    for entry in folds["entries"]:
        assert entry["score"] == _row(public, "val", entry["fold_id"])["val_score"]
    assert np.mean([entry["score"] for entry in folds["entries"]]) == pytest.approx(chain["cv_val_score"], abs=1e-9)

    test_folds = _view(project, "fold-stability", {"chain_ids": [chain_id], "partition": "test"}, **pin)
    assert test_folds["score_column"] == "cv_test_score"
    assert test_folds["fold_ids"] == folds["fold_ids"]
    for entry in test_folds["entries"]:
        assert entry["score"] == _row(public, "test", entry["fold_id"])["test_score"]
    reference = {"protocol": "cv", "partition": "test", "aggregation": "mean", "metric": "rmse"}
    assert _view(project, "fold-stability", {"chain_ids": [chain_id], "score_ref": reference}, **pin) == test_folds

    topology = _view(project, "branch-topology", {"pipeline_id": public[0]["pipeline_uid"]}, **pin)
    (node,) = topology["nodes"]
    assert node["id"] == chain_id and node["metrics"]["mean_score"] == chain["cv_val_score"]
    assert not topology["has_branches"] and not topology["has_stacking"]

    assert _snapshot(project) == before
    assert not (project / "store.sqlite").exists()


def test_rankings_and_summaries_follow_stored_validation_scores(project):
    weak, _ = _publish_ridge(project, alpha=50)
    strong, latest = _publish_ridge(project)
    pin = _pin(latest)
    stored = _summaries(project)
    order = [_chain_id(strong), _chain_id(weak)]
    best, worst = (stored[chain_id]["cv_val_score"] for chain_id in order)
    assert best < worst

    ranked = _view(project, "rankings", {}, **pin)
    assert ranked["total"] == 2 and ranked["sort_ascending"] is True
    assert [row["rank"] for row in ranked["rankings"]] == [1, 2]
    assert [row["chain_id"] for row in ranked["rankings"]] == order
    for row in ranked["rankings"]:
        for field in ("metric", "cv_basis", "cv_val_score", "cv_test_score", "final_test_score", "cv_fold_count"):
            assert row[field] == stored[row["chain_id"]][field]
    by_test = _view(project, "rankings", {"score_column": "final_test_score"}, **pin)["rankings"]
    assert [row["chain_id"] for row in by_test] == sorted(order, key=lambda chain_id: stored[chain_id]["final_test_score"])
    page = _view(project, "rankings", {"limit": 1, "offset": 1}, **pin)
    assert page["rankings"] == ranked["rankings"][1:] and page["total"] == 2

    for aggregate, value in (("best", best), ("worst", worst), ("mean", (best + worst) / 2)):
        (cell,) = _view(project, "heatmap", {"aggregate": aggregate}, **pin)["cells"]
        assert cell["value"] == pytest.approx(value, abs=1e-6) and set(cell["chain_ids"]) == set(order)
    # A user can ask for the test score in each view.
    tests = [stored[chain_id]["final_test_score"] for chain_id in order]
    for aggregate, value in (("best", min(tests)), ("worst", max(tests)), ("mean", np.mean(tests))):
        (cell,) = _view(project, "heatmap", {"score_column": "final_test_score", "aggregate": aggregate}, **pin)["cells"]
        assert cell["value"] == pytest.approx(value, abs=1e-6)
    (branch,) = _view(project, "branch-comparison", {"score_column": "final_test_score"}, **pin)["branches"]
    assert (branch["mean"], branch["std"]) == (pytest.approx(np.mean(tests), abs=1e-6), pytest.approx(np.std(tests, ddof=1), abs=1e-6))
    assert _view(project, "preprocessing-impact", {"score_column": "final_test_score"}, **pin)["total_chains"] == 2

    assert _view(project, "histogram", {"score_column": "final_test_score"}, **pin)["total_chains"] == 2

    assert _view(project, "histogram", {}, **pin)["total_chains"] == 2
    (category,) = _view(project, "candlestick", {}, **pin)["categories"]
    assert (category["min"], category["max"]) == (round(best, 6), round(worst, 6))
    assert _view(project, "branch-comparison", {}, **pin)["total_chains"] == 2

    # Both runs share one cohort, so each out-of-fold sample has exactly two predictions.
    (entry,) = _view(project, "bias-variance", {"chain_ids": order}, **pin)["entries"]
    rows = [_row(public, "val", "avg") for public in (strong, weak)]
    assert rows[0]["metadata"]["physical_sample_id"] == rows[1]["metadata"]["physical_sample_id"]
    points = np.stack([np.ravel(row["y_pred"]) for row in rows])
    truth = np.ravel(rows[0]["y_true"])
    assert (entry["n_samples"], entry["n_folds"], entry["n_chains"]) == (TRAIN, 6, 2)
    assert entry["bias_squared"] == pytest.approx(np.mean((points.mean(axis=0) - truth) ** 2), abs=1e-6)
    assert entry["variance"] == pytest.approx(np.mean(points.var(axis=0)), abs=1e-6)
    single = _view(project, "bias-variance", {"chain_ids": order[:1]}, **pin)
    assert single["entries"] == [] and "repeated validation predictions" in single["reason"]


def test_views_never_hydrate_a_retained_refit(project, monkeypatch):
    public, dataset = _publish_ridge(project, retain=True)
    chain_id, pin = _chain_id(public), _pin(dataset)
    with WorkspaceStore.open_readonly(project) as store:
        assert store.get_chain(chain_id)["fold_artifacts"]["final"]
    hydrated = []
    restore = Ridge.__setstate__

    def record(model, state):
        hydrated.append(model)
        restore(model, state)

    # Any pickle-based loader restores the estimator through this method, not only joblib.load.
    monkeypatch.setattr(Ridge, "__setstate__", record)
    before = _snapshot(project)
    for operation, request in _every_request(public, [chain_id]).items():
        _view(project, operation, request, **pin)
    assert hydrated == [] and _snapshot(project) == before

    # The same retained state does reach the guard when a caller loads it.
    held_out = _data()[0][TRAIN:]
    ids = [f"sample.{index}" for index in range(len(held_out))]
    nirs4all.predict(
        chain_id=chain_id, data={"X": held_out, "sample_ids": ids}, workspace_path=project, trust_host_state=True, verbose=0,
    )
    assert hydrated


def test_datasets_with_one_name_and_different_content_are_listed_with_a_warning(project):
    x, y = _data()
    pipeline = [KFold(3), Ridge()]
    first, first_run = _publish(project, pipeline, _cohort("cohort", x, y))
    other, other_run = _publish(project, pipeline, _cohort("cohort", x + 1, 100 * y))
    repeat, repeat_run = _publish(project, pipeline, _cohort("cohort", x, y))
    pin = _pin(repeat_run)
    first_id, other_id, repeat_id = (_chain_id(public) for public in (first, other, repeat))
    stored = _summaries(project)
    assert {row["dataset_name"] for row in stored.values()} == {"cohort"}
    assert stored[first_id]["dataset_hash"] == stored[repeat_id]["dataset_hash"] != stored[other_id]["dataset_hash"]

    with pytest.warns(UserWarning, match="several datasets"):
        (branch,) = _view(project, "branch-comparison", {}, **pin)["branches"]
    assert branch["count"] == 3
    assert branch["mean"] == pytest.approx(np.mean([row["cv_val_score"] for row in stored.values()]), abs=1e-6)
    with pytest.warns(UserWarning, match="several datasets"):
        assert _view(project, "preprocessing-impact", {}, **pin)["total_chains"] == 3
    # The two datasets have the same sample numbers. Their samples are not repeated predictions of one another.
    with pytest.warns(UserWarning, match="several datasets"):
        assert _view(project, "bias-variance", {"chain_ids": [first_id, other_id]}, **pin)["entries"] == []
    # A ranking lists every dataset, in the order of the raw scores, and says what they are worth.
    ordered = sorted(stored.values(), key=lambda row: (row["cv_val_score"], row["chain_id"]))
    with pytest.warns(UserWarning, match="several datasets"):
        listed = _view(project, "rankings", {}, **pin)
    assert [row["chain_id"] for row in listed["rankings"]] == [row["chain_id"] for row in ordered] and listed["total"] == 3
    for aggregate, row in (("best", ordered[0]), ("worst", ordered[-1])):
        with pytest.warns(UserWarning, match="several datasets"):
            (cell,) = _view(project, "heatmap", {"aggregate": aggregate}, **pin)["cells"]
        assert cell["value"] == pytest.approx(row["cv_val_score"], abs=1e-6)
    with pytest.warns(UserWarning, match="several datasets"):
        cells = _view(project, "heatmap", {"x_variable": "run_id"}, **pin)["cells"]
    assert {cell["x_label"]: cell["value"] for cell in cells} == {
        row["run_id"]: pytest.approx(row["cv_val_score"], abs=1e-6) for row in stored.values()
    }
    with pytest.warns(UserWarning, match="several datasets"):
        assert _view(project, "histogram", {}, **pin)["total_chains"] == 3

    # A repeated model on the same dataset stays comparable, with its own identities.
    assert first_id != repeat_id
    assert {row["id"] for row in first}.isdisjoint(row["id"] for row in repeat)
    runs = {"run_id": [first_run["run_id"], repeat_run["run_id"]]}
    ranked = _view(project, "rankings", runs, **pin)["rankings"]
    assert {row["chain_id"] for row in ranked} == {first_id, repeat_id}
    (entry,) = _view(project, "bias-variance", {"chain_ids": [first_id, repeat_id]}, **pin)["entries"]
    assert (entry["n_samples"], entry["n_folds"], entry["n_chains"]) == (TRAIN, 6, 2)
    assert entry["variance"] == pytest.approx(0, abs=1e-6)
    assert _view(project, "rankings", {"run_id": [other_run["run_id"]]}, **pin)["total"] == 1


def test_preprocessing_impact_compares_the_means_with_and_without_a_step(project):
    x, y = _data()
    for name, scale in (("wheat", 1), ("corn", 10)):
        for steps in ([StandardScaler()], []):
            _publish(project, [KFold(3), *steps, Ridge(5.0)], _cohort(name, x * [1, 5, 1, 1], scale * y))
    with pytest.warns(UserWarning, match="several datasets"):
        (entry,) = _view(project, "preprocessing-impact", {"score_column": "final_test_score"})["entries"]
    means = []
    for model in (make_pipeline(StandardScaler(), Ridge(5.0)), Ridge(5.0)):
        fitted = [model.fit((x * [1, 5, 1, 1])[:TRAIN], scale * y[:TRAIN]).predict((x * [1, 5, 1, 1])[TRAIN:]) for scale in (1, 10)]
        means.append(np.mean([_rmse(scale * y[TRAIN:], points) for scale, points in zip((1, 10), fitted, strict=True)]))
    assert entry["step_name"] == "StandardScaler"
    assert (entry["mean_with"], entry["mean_without"]) == (pytest.approx(means[0], abs=1e-4), pytest.approx(means[1], abs=1e-4))
    # A lower error is an improvement.
    assert entry["impact"] == pytest.approx(means[1] - means[0], abs=2e-4)


def test_confusion_adds_the_counts_of_different_datasets(project):
    x, _ = _data()
    labels = (x[:, 0] + x[:, 1] > 0).astype(int)
    pipeline = [KFold(3, shuffle=True, random_state=5), LogisticRegression()]
    chain_ids = [_chain_id(_publish(project, pipeline, (x + shift, labels, {"train": TRAIN}))[0]) for shift in (0, 1)]
    with pytest.warns(UserWarning, match="several datasets"):
        matrix = _view(project, "confusion", {"chain_ids": chain_ids})
    folds = KFold(3, shuffle=True, random_state=5)
    counts = sum(confusion_matrix(labels[:TRAIN], cross_val_predict(LogisticRegression(), (x + shift)[:TRAIN], labels[:TRAIN], cv=folds)) for shift in (0, 1))
    assert [cell["count"] for cell in matrix["cells"]] == counts.ravel().tolist()


def test_checkpoints_are_no_candidates_and_the_largest_error_comes_first(project):
    x, _ = _data()
    # The checkpoint fits this target exactly, so it would win any ranking that admitted it.
    y = 3 * x[:, 0] + 1
    pipeline = [KFold(3), {"branch": {"a": [Ridge()], "b": [LinearRegression(), DummyRegressor()]}}]
    _publish(project, pipeline, (x, y, {"train": TRAIN}), retain=True)
    stored = {row["model_name"]: row for row in _summaries(project).values()}
    assert stored["LinearRegression"]["output_role"] == "checkpoint"
    scores = {name: row["cv_val_score"] for name, row in stored.items()}
    assert scores["LinearRegression"] < scores["Ridge"] < scores["DummyRegressor"]

    one_cell = {"x_variable": "metric", "y_variable": "task_type"}
    for aggregate, value, names in (
        ("best", scores["Ridge"], {"Ridge", "DummyRegressor"}),
        ("worst", scores["DummyRegressor"], {"Ridge", "DummyRegressor"}),
        ("mean", np.mean(list(scores.values())), set(scores)),
    ):
        (cell,) = _view(project, "heatmap", {**one_cell, "aggregate": aggregate})["cells"]
        assert cell["value"] == pytest.approx(value, abs=1e-6)
        assert set(cell["chain_ids"]) == {stored[name]["chain_id"] for name in names} and cell["count"] == len(names)

    # Branch "b" has the larger errors.
    for score_column in ("cv_val_score", "final_test_score"):
        categories = _view(project, "candlestick", {"category_variable": "branch_name", "score_column": score_column})["categories"]
        assert [category["label"] for category in categories] == ["b", "a"]
        assert categories[0]["median"] > categories[1]["median"]
    chain_ids = [stored[name]["chain_id"] for name in ("DummyRegressor", "Ridge")]
    entries = _view(project, "bias-variance", {"chain_ids": chain_ids, "group_by": "branch_name", "score_column": "cv_test_score"})["entries"]
    assert [entry["group_label"] for entry in entries] == ["b", "a"]
    assert entries[0]["total_error"] > entries[1]["total_error"]


def test_every_view_refuses_a_different_workspace_or_revision(project):
    public, first = _publish_ridge(project)
    requests = _every_request(public, [])
    current = _pin(first)
    for operation, request in requests.items():
        _view(project, operation, request, **current)
    _, second = _publish_ridge(project, alpha=50)
    assert second["workspace_id"] == first["workspace_id"] and second["workspace_revision"] > first["workspace_revision"]
    for operation, request in requests.items():
        with pytest.raises(RuntimeError, match="revision_conflict"):
            _view(project, operation, request, **current)
        with pytest.raises(RuntimeError, match="workspace_identity_mismatch"):
            _view(project, operation, request, **{**_pin(second), "expected_workspace_id": "other-workspace"})
        _view(project, operation, request, **_pin(second))
    for partial in ({"expected_revision": second["workspace_revision"]}, {"expected_workspace_id": second["workspace_id"]}):
        with pytest.raises(ValueError, match="requires both"):
            _view(project, "data", {}, **partial)


@needs_read_at_revision
def test_a_commit_after_the_pin_check_does_not_change_the_view(project, monkeypatch):
    public, dataset = _publish_ridge(project)
    request = {"chain_ids": [_chain_id(public)], "partition": "test"}
    expected = _view(project, "scatter", request, **_pin(dataset))
    check_identity = WorkspaceStore.check_identity

    def commit_after_check(store, workspace_id, revision):
        check_identity(store, workspace_id, revision)
        payload = '{"actor":"concurrent writer"}'
        native_workspace(
            project, "append_record", profile="nirs4all.test.writer.v1", record_id="concurrent-writer", payload_json=payload,
            fingerprint=hashlib.sha256(payload.encode()).hexdigest(), expected_workspace_id=workspace_id, expected_revision=revision,
        )

    monkeypatch.setattr(WorkspaceStore, "check_identity", commit_after_check)
    assert _view(project, "scatter", request, **_pin(dataset)) == expected
    assert native_workspace(project, "identity", read_only=True)["revision"] == dataset["workspace_revision"] + 1


def test_mixed_tasks_are_refused_and_confusion_counts_each_sample_once(project):
    x, _ = _data()
    labels = (x[:, 0] + x[:, 1] > 0).astype(int)
    regression, regression_run = _publish_ridge(project)
    public, dataset = _publish(project, [KFold(3, shuffle=True, random_state=5), LogisticRegression()], (x, labels, {"train": TRAIN}))
    pin = _pin(dataset)
    chain_id, regression_id = _chain_id(public), _chain_id(regression)

    for operation in ("histogram", "candlestick", "heatmap", "branch-comparison", "preprocessing-impact"):
        with pytest.raises(ValueError, match="one metric and task type"):
            _view(project, operation, {}, **pin)
    with pytest.raises(ValueError, match="Give one: query_top_chains\\(metric='"):
        _view(project, "rankings", {}, **pin)
    with pytest.raises(ValueError, match="one metric and task type"):
        _view(project, "fold-stability", {"chain_ids": [chain_id, regression_id]}, **pin)
    ranked = _view(project, "rankings", {"run_id": [dataset["run_id"]]}, **pin)
    assert [row["chain_id"] for row in ranked["rankings"]] == [chain_id] and ranked["sort_ascending"] is False
    ranked = _view(project, "rankings", {"run_id": [regression_run["run_id"]]}, **pin)
    assert [row["chain_id"] for row in ranked["rankings"]] == [regression_id] and ranked["sort_ascending"] is True

    for partition, fold, count in (("test", "final", len(x) - TRAIN), ("val", "avg", TRAIN)):
        confusion = _view(project, "confusion", {"chain_ids": [chain_id], "partition": partition}, **pin)
        original = _row(public, partition, fold)
        truth, points = np.ravel(original["y_true"]), np.ravel(original["y_pred"])
        assert confusion["total_samples"] == sum(cell["count"] for cell in confusion["cells"]) == count
        for cell in confusion["cells"]:
            assert cell["count"] == np.sum((truth == float(cell["true_label"])) & (points == float(cell["pred_label"])))
    assert "only available for classification" in _view(project, "confusion", {"chain_ids": [regression_id]}, **pin)["reason"]
    assert "only available for regression" in _view(project, "bias-variance", {"chain_ids": [chain_id]}, **pin)["reason"]


def test_scatter_keeps_target_identity_and_does_not_borrow_the_joint_score(project):
    x, y = _data()
    targets = np.column_stack((y, 2 * x[:, 2] - x[:, 3]))
    dataset = SpectroDataset("two-targets")
    dataset.set_task_type("regression")
    dataset.add_samples(x[:TRAIN], {"partition": "train"})
    dataset.add_samples(x[TRAIN:], {"partition": "test"})
    dataset.add_targets(targets)
    public, run = _publish(project, [KFold(3), Ridge()], dataset)
    chain_id, pin = _chain_id(public), _pin(run)
    original = _row(public, "test", "final")
    names = original["result_metadata"]["dagml_projection"]["target_names"]
    assert len(names) == 2
    for index, name in enumerate(names):
        (point,) = _view(project, "scatter", {"chain_ids": [chain_id], "partition": "test", "target_index": index}, **pin)["points"]
        np.testing.assert_array_equal(point["y_true"], original["y_true"][:, index])
        np.testing.assert_array_equal(point["y_pred"], original["y_pred"][:, index])
        assert point["score"] == original["scores"]["test"].get(f"rmse:{name}")
    with pytest.raises(ValueError, match="Target index 2 is not recorded"):
        _view(project, "scatter", {"chain_ids": [chain_id], "partition": "test", "target_index": 2}, **pin)
    with pytest.raises(ValueError, match="requires a single target"):
        _view(project, "bias-variance", {"chain_ids": [chain_id]}, **pin)


def test_requests_outside_the_stored_evidence_are_refused(project):
    absent = project / "absent"
    with pytest.raises(ValueError, match="not_found"):
        _view(absent, "data", {})
    assert not absent.exists()

    public, dataset = _publish_ridge(project)
    chain_id, pin = _chain_id(public), _pin(dataset)
    for operation in ("scatter", "fold-stability", "confusion", "bias-variance"):
        with pytest.raises(ValueError, match="Chain not found"):
            _view(project, operation, {"chain_ids": [chain_id, "missing-chain"]}, **pin)
    for operation, request, message in (
        ("branch-topology", {"pipeline_id": "missing-pipeline"}, "not_found"),
        ("histogram", {"score_column": "cv_fold_count"}, "Unknown score column"),
        ("heatmap", {"aggregate": "top"}, "aggregate"),
        ("rankings", {"sort_ascending": "false"}, "sort_ascending"),
        ("scatter", {"chain_ids": [chain_id], "partition": "holdout"}, "partition"),
        ("scatter", {"chain_ids": [chain_id], "target_index": 1}, "Target index 1 is not recorded"),
        ("fold-stability", {"chain_ids": [chain_id], "score_column": "cv_val_score", "partition": "test"}, "does not measure the test partition"),
        ("fold-stability", {"chain_ids": [chain_id], "score_ref": {"metric": "rmse"}}, "does not identify a stored score"),
        ("fold-stability", {"chain_ids": [chain_id], "score_ref": {"legacyScoreColumn": "cv_val_score", "metric": "r2"}}, "not r2"),
    ):
        with pytest.raises(ValueError, match=message):
            _view(project, operation, request, **pin)


def test_confusion_displays_public_unicode_labels_from_workspace(project):
    x, _ = _data()
    names = np.where(np.arange(len(x)) % 2, "blé", "orge")
    predictions, run = _publish(project, [KFold(3), LogisticRegression()], (x, names, {"train": TRAIN}))
    expected = LogisticRegression().fit(x[:TRAIN], names[:TRAIN]).predict(x[TRAIN:])
    confusion = _view(project, "confusion", {"chain_ids": [_chain_id(predictions)], "partition": "test"}, **_pin(run))
    assert confusion["labels"] == ["blé", "orge"]
    assert confusion["total_samples"] == len(x) - TRAIN
    for cell in confusion["cells"]:
        assert cell["count"] == np.sum((names[TRAIN:] == cell["true_label"]) & (expected == cell["pred_label"]))


def test_confusion_counts_real_test_only_classes_without_a_prediction_column(project):
    x, _ = _data()
    fitted = np.array([9007199254740993, 9007199254740997], dtype=np.int64)
    held_out = -9007199254740995
    dataset = SpectroDataset("closed-classifier")
    dataset.set_task_type("classification")
    dataset.add_samples(x[:TRAIN], {"partition": "train"})
    dataset.add_targets(np.tile(fitted, TRAIN // 2))
    dataset.add_samples(x[TRAIN:], {"partition": "test"})
    dataset.add_targets(np.tile([fitted[0], held_out], 4))
    rows, run = _publish(project, [KFold(3), LogisticRegression()], dataset)
    result = _view(project, "confusion", {"chain_ids": [_chain_id(rows)], "partition": "test"}, **_pin(run))
    assert result["total_samples"] == 8
    assert sum(cell["count"] for cell in result["cells"] if cell["true_label"] == str(held_out)) == 4
    assert sum(cell["count"] for cell in result["cells"] if cell["pred_label"] == str(held_out)) == 0
    assert str(fitted[0]) in result["labels"]
    assert set(result["labels"]) <= {str(held_out), *map(str, fitted)}


def test_confusion_joins_measured_class_names_and_keeps_unseen_truth(project, monkeypatch):
    x, _ = _data()
    labels = (np.arange(len(x)) % 2).astype(int)
    declarations = [KFold(3), LogisticRegression()]
    first, _ = _publish(project, declarations, (x, labels, {"train": TRAIN}))
    second, run = _publish(project, declarations, (x, labels, {"train": TRAIN}))
    chains = [_chain_id(first), _chain_id(second)]
    assert len(set(chains)) == 2
    exact = "9007199254740993"
    other = "9007199254740997"
    unseen = "-9007199254740995"
    originals = WorkspaceStore.get_prediction
    use_axis = True
    mixed_types = False

    def v2_projection(store, prediction_id, load_arrays=False):
        row = originals(store, prediction_id, load_arrays=load_arrays)
        assert row is not None and row["native_partition"] == "test"
        # Two controllers for one dataset can have different encodings. Exercise
        # the join independently of the SDK's own canonical encoder.
        axis = row["result_metadata"]["dagml_projection"]["classification_axis"]
        if not use_axis:
            row["result_metadata"]["dagml_projection"].pop("classification_axis")
            return row
        first_axis = row["chain_id"] == chains[0]
        names = [exact, other] if first_axis else ["-5", exact]
        axis.update(
            schema_version=2, label_type="str" if mixed_types and not first_axis else "int64", class_labels=[0, 1], label_names=names,
            held_out_label_names=[unseen],
        )
        row["y_true"] = np.tile([0 if first_axis else 1, 2], 4)
        row["y_pred"] = np.tile([1, 0] if first_axis else [0, 1], 4)
        assert len(row["y_true"]) == len(row["sample_ids"])
        return row

    monkeypatch.setattr(WorkspaceStore, "get_prediction", v2_projection)
    result = _view(project, "confusion", {"chain_ids": chains, "partition": "test", "normalize": "row"}, **_pin(run))
    assert result["total_samples"] == 16
    counts = {(cell["true_label"], cell["pred_label"]): (cell["count"], cell["normalized"])
              for cell in result["cells"] if cell["count"]}
    assert counts == {(exact, other): (4, 0.5), (exact, "-5"): (4, 0.5), (unseen, exact): (8, 1.0)}
    assert all(cell["count"] == 0 for cell in result["cells"] if cell["pred_label"] == unseen)


    mixed_types = True
    with pytest.raises(ValueError, match="compatible class label identities"):
        _view(project, "confusion", {"chain_ids": chains, "partition": "test"}, **_pin(run))

    use_axis = False
    legacy = _view(project, "confusion", {"chain_ids": chains, "partition": "test"}, **_pin(run))
    assert legacy["labels"] == ["0.0", "1.0"]
    assert legacy["total_samples"] == 16
