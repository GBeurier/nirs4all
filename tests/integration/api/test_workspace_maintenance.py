"""Reports, exports, SQL, merges and removals of a workspace, on runs made by ``nirs4all.run``."""

import json
from datetime import datetime
from threading import Thread

import numpy as np
import polars as pl
import pytest
import yaml
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_predict

import nirs4all
from nirs4all.data import MergeReport, Predictions, SpectroDataset
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.pipeline.storage import WorkspaceStore

# A dataset holds spectra in single precision, so scikit-learn fits the same numbers.
X = np.random.default_rng(4).normal(size=(30, 4)).astype(np.float32)
Y = X[:, 0].astype(float) + X[:, 1].astype(float) ** 2
TRAIN, TEST = np.arange(21), np.arange(21, 30)
NAMES = np.array([f"s{i // 3}" for i in range(30)])
FOLDS = 3


def _run(path, model, name="wheat", scale=1.0, *, aggregate=False, **options):
    data = SpectroDataset(name)
    data.add_samples(X[TRAIN], {"partition": "train"})
    data.add_samples(X[TEST], {"partition": "test"})
    data.add_targets(Y * scale)
    if aggregate:
        data.add_metadata(NAMES.reshape(-1, 1), headers=["sample"])
        data.set_aggregate("sample")
    return nirs4all.run([KFold(FOLDS), model], data, workspace_path=path, save_charts=False, verbose=0, **options)


def _fold_scores(model, scale=1.0):
    """Validation RMSE of each fold with scikit-learn only."""
    scores = []
    for train, val in KFold(FOLDS).split(X[TRAIN]):
        scores.append(root_mean_squared_error(Y[val] * scale, model.fit(X[train], Y[train] * scale).predict(X[val])))
    return scores


def _final(model, rows, scale=1.0):
    return model.fit(X[TRAIN], Y[TRAIN] * scale).predict(X[rows])


@pytest.fixture
def workspace(tmp_path):
    path = tmp_path / "workspace"
    _run(path, Ridge(1.0), name="wheat", project="harvest")
    _run(path, Ridge(50.0), name="wheat", project="harvest")
    _run(path, LinearRegression(), name="corn", scale=10.0)
    return path


def test_top_predictions_rank_the_stored_fold_rows(workspace):
    expected = sorted([*_fold_scores(Ridge(1.0)), *_fold_scores(Ridge(50.0))])
    with WorkspaceStore.open_readonly(workspace) as store:
        rows = store.top_predictions(100, dataset_name="wheat").filter(pl.col("fold_id").is_in(["0", "1", "2"]))
        np.testing.assert_allclose(rows["val_score"], expected, rtol=1e-6)
        worst = store.top_predictions(1, ascending=False, dataset_name="wheat")["val_score"].item()
        assert worst == pytest.approx(expected[-1], rel=1e-6)
        tests = store.top_predictions(1, metric="test_score", partition="test", group_by="dataset_name")
        assert set(tests["dataset_name"]) == {"wheat", "corn"}
        assert store.top_predictions(3, dataset_name="missing").is_empty()
        with pytest.raises(ValueError, match="Invalid metric column: 'zz'"):
            store.top_predictions(3, metric="zz")
        with pytest.raises(ValueError, match="Invalid group_by column: 'zz'"):
            store.top_predictions(3, group_by="zz")


def test_a_percent_sign_in_a_filter_is_a_pattern(workspace):
    with WorkspaceStore.open_readonly(workspace) as store:
        assert set(store.query_predictions(model_class="%Ridge")["dataset_name"]) == {"wheat"}
        assert store.query_chain_summaries(model_class="%linear_model%").height == 3
        assert store.query_predictions(model_class="Ridge").is_empty()


def test_a_percent_sign_in_the_name_of_a_run_a_pipeline_or_a_removal_is_a_character(workspace):
    """These calls take one exact name, as in SDK 1.10.0. A removal with a pattern would take other datasets too."""
    with WorkspaceStore(workspace) as store:
        assert store.list_runs(dataset="w%").is_empty()
        assert store.list_runs(status="comp%").is_empty()
        assert store.list_runs(project_id="harv%").is_empty()
        assert store.list_pipelines(dataset_name="w%").is_empty()
        rows = store.query_predictions().height
        assert store.delete_dataset_predictions("%") == 0
        assert store.query_predictions().height == rows


def test_two_threads_share_one_open_store(workspace):
    """A write moves the handle to the new revision, while the other thread reads through it."""
    errors = []

    def write(store):
        for index in range(10):
            store.complete_run(store.begin_run(f"group {index}", config={}, datasets=[]), {})

    def read(store):
        for _ in range(20):
            if store.query_predictions(dataset_name="corn").is_empty() or store.query_chain_summaries().height != 3:
                errors.append("missing rows")

    def guarded(work, store):
        try:
            work(store)
        except Exception as error:
            errors.append(error)

    with WorkspaceStore(workspace) as store:
        threads = [Thread(target=guarded, args=(work, store)) for work in (write, read)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        assert errors == []
        assert store.list_runs(limit=None).height == 13


def test_a_warning_names_the_line_of_the_caller(workspace):
    with WorkspaceStore.open_readonly(workspace) as store, pytest.warns(UserWarning, match="several datasets") as caught:
        store.query_top_chains()
    assert caught[0].filename == __file__


def test_an_unknown_pipeline_has_no_log(workspace):
    with WorkspaceStore.open_readonly(workspace) as store:
        assert store.get_pipeline_log("missing").is_empty()


def test_an_empty_list_in_a_chain_query_is_no_filter(workspace):
    with WorkspaceStore.open_readonly(workspace) as store:
        for name in ("run_id", "pipeline_id", "chain_id", "dataset_name", "model_class"):
            assert store.query_chain_summaries(**{name: []}).height == 3
            assert store.count_chain_summaries(**{name: []}) == 3


def test_projects_are_the_labels_of_the_runs(workspace):
    with WorkspaceStore.open_readonly(workspace) as store:
        (project,) = store.list_projects().to_dicts()
        assert project["name"] == "harvest"
        assert store.get_project_by_name("harvest") == store.get_project(project["project_id"]) == project
        assert store.get_project_by_name("other") is None
        runs = store.list_runs(project_id=project["project_id"])
        assert runs.height == 2
        assert project["created_at"] == min(runs["created_at"])


def test_a_pipeline_reports_its_pooled_validation_score_and_no_duration(workspace):
    expected = [root_mean_squared_error(Y[TRAIN], cross_val_predict(Ridge(alpha), X[TRAIN], Y[TRAIN], cv=KFold(FOLDS))) for alpha in (1.0, 50.0)]
    with WorkspaceStore.open_readonly(workspace) as store:
        scores = store.list_pipelines(dataset_name="wheat")
        np.testing.assert_allclose(sorted(scores["best_val"]), sorted(expected), rtol=1e-6)
        assert isinstance(scores["created_at"][0], datetime)
        assert scores["duration_ms"].to_list() == [None, None]
        assert store.get_pipeline(scores["pipeline_id"][0])["generator_choices"] == []


def test_a_chain_names_its_retained_model_and_replays_it(workspace):
    with WorkspaceStore.open_readonly(workspace) as store:
        summary = store.query_chain_summaries(dataset_name="corn").row(0, named=True)
        chain = store.get_chain(summary["chain_id"])
        assert chain["fold_strategy"] == "refit_only"
        (step,) = chain["steps"]
        assert step["operator_class"].endswith("LinearRegression")
        assert step["artifact_id"] == chain["fold_artifacts"]["final"]
        row = store.get_chains_for_pipeline(summary["pipeline_id"]).row(0, named=True)
        assert json.loads(row["steps"]) == chain["steps"]
        predicted = store.replay_chain(summary["chain_id"], X[TEST], trust_host_state=True)
        np.testing.assert_allclose(np.ravel(predicted), _final(LinearRegression(), TEST, 10.0), rtol=1e-6)
        with pytest.raises(ValueError, match="trust_host_state=True"):
            store.replay_chain(summary["chain_id"], X[TEST])
        with pytest.raises(KeyError, match="Chain not found"):
            store.replay_chain("missing", X[TEST])


def test_the_summary_has_the_scores_of_the_aggregated_test_rows(tmp_path):
    _run(tmp_path, Ridge(1.0), aggregate=True)
    predicted = _final(Ridge(1.0), TEST)
    groups = np.unique(NAMES[TEST])
    truth, points = (np.array([values[NAMES[TEST] == name].mean() for name in groups]) for values in (Y[TEST], predicted))
    with WorkspaceStore.open_readonly(tmp_path) as store:
        summary = store.query_chain_summaries().row(0, named=True)
    assert summary["final_agg_test_score"] == pytest.approx(root_mean_squared_error(truth, points), rel=1e-6)
    assert json.loads(summary["final_agg_scores"])["test"]["rmse"] == summary["final_agg_test_score"]


def test_exports_write_the_recorded_recipe_scores_and_predictions(workspace, tmp_path):
    with WorkspaceStore.open_readonly(workspace) as store:
        run = store.list_runs(dataset="corn").row(0, named=True)
        pipeline = store.list_pipelines(run_id=run["run_id"]).row(0, named=True)
        path = store.export_run(run["run_id"], tmp_path / "exports" / "run")
        assert path == tmp_path / "exports" / "run.yaml"
        exported = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert exported["run_id"] == run["run_id"]
        assert datetime.fromisoformat(exported["created_at"]) == run["created_at"]
        assert exported["pipelines"][0]["chains"][0]["final_test_score"] == pytest.approx(
            root_mean_squared_error(Y[TEST] * 10, _final(LinearRegression(), TEST, 10.0)), rel=1e-6)
        recipe = store.export_pipeline_config(pipeline["pipeline_id"], tmp_path / "recipe")
        assert json.loads(recipe.read_text(encoding="utf-8")) == json.loads(pipeline["expanded_config"])
        table = pl.read_parquet(store.export_predictions_parquet(tmp_path / "rows", dataset_name="corn", partition="val"))
        assert set(table["prediction_id"]) == set(store.query_predictions(dataset_name="corn", partition="val")["prediction_id"])
        with pytest.raises(KeyError, match="Run not found"):
            store.export_run("missing", tmp_path / "no")
        with pytest.raises(KeyError, match="Pipeline not found"):
            store.export_pipeline_config("missing", tmp_path / "no")
    # The exported steps are a recipe that trains the same model again.
    again = _run(tmp_path / "again", LinearRegression(), name="corn", scale=10.0)
    repeated = nirs4all.run(json.loads(recipe.read_text(encoding="utf-8")), (X, Y * 10, {"train": len(TRAIN)}),
                            workspace_path=tmp_path / "repeated", save_charts=False, verbose=0)
    assert repeated.best_score == pytest.approx(again.best_score, rel=1e-6)


def test_studio_reads_one_run_as_json(workspace):
    with WorkspaceStore.open_readonly(workspace) as store:
        run_id = store.list_runs(dataset="corn")["run_id"].item()
        logs = store.get_run_log_summary(run_id)
        pipeline_id = store.list_pipelines(run_id=run_id)["pipeline_id"].item()
        assert store.get_run_log_summary("missing").is_empty()
    assert logs["pipeline_id"].item() == pipeline_id
    detail = WorkspaceStore.get_studio_run_detail_v1(workspace, run_id)
    assert json.loads(json.dumps(detail, allow_nan=False)) == detail
    assert detail["config"]["has_refit"] is True
    assert detail["log_summary"] == logs.to_dicts()
    assert detail["pipelines"][0]["log_count"] == logs["log_count"].item()
    runtime = WorkspaceStore.get_studio_run_detail_runtime_v1(workspace, run_id)
    assert runtime["pipeline_runtime"][0]["pipeline_id"] == pipeline_id
    assert WorkspaceStore.get_studio_run_detail_v1(workspace, "missing") is None
    with pytest.raises(ValueError, match="canonical non-empty string"):
        WorkspaceStore.get_studio_run_detail_v1(workspace, "")
    with pytest.raises(FileNotFoundError):
        WorkspaceStore.get_studio_run_detail_v1(workspace / "missing", run_id)


def test_results_are_saved_loaded_and_listed_on_one_open_store(workspace):
    calibrated = nirs4all.calibrate(
        y_true=[1.0, 2.0, 3.0, 4.0], y_pred_calibration=[0.5, 2.0, 3.0, 4.0], y_pred=[12.0, 3.0], coverage=0.5,
        calibration_sample_ids=["c1", "c2", "c3", "c4"], prediction_sample_ids=["n1", "n2"],
    )
    report = nirs4all.robustness(calibrated.to_predict_result(), y_true=[12.0, 3.5])
    with WorkspaceStore(workspace) as store:
        run_id = store.list_runs()["run_id"][0]
        key = store.save_conformal_result(calibrated, name="oven", run_id=run_id, conformal_id="oven-1")
        other = store.save_robustness_result(report, conformal_id=key)
        assert store.load_conformal_result(key).to_dict() == calibrated.to_dict()
        assert store.load_conformal_result(calibrated.fingerprint).to_dict() == calibrated.to_dict()
        assert store.load_robustness_result(other).to_dict() == report.to_dict()
        (row,) = store.list_conformal_results().to_dicts()
        assert (row["conformal_id"], row["name"], row["run_id"]) == ("oven-1", "oven", run_id)
        assert store.list_robustness_results()["conformal_id"].to_list() == ["oven-1"]
        assert store.list_tuning_results().is_empty()
        with pytest.raises(KeyError, match="not found"):
            store.load_tuning_result("missing")
        stored = Predictions(store=store).query("SELECT conformal_id FROM conformal_results")
        assert stored["conformal_id"].to_list() == ["oven-1"]
    with WorkspaceStore.open_readonly(workspace) as store, pytest.raises(RuntimeError, match="read-only"):
        store.save_conformal_result(calibrated)


def test_sql_reads_the_catalog_and_changes_nothing(workspace):
    with WorkspaceStore(workspace) as store:
        table = Predictions(store=store)
        counts = table.query("SELECT dataset_name, COUNT(*) AS n FROM predictions GROUP BY dataset_name ORDER BY dataset_name")
        expected = store.query_predictions().group_by("dataset_name").len().sort("dataset_name")
        assert counts.rows() == expected.rows()
        joined = table.query("SELECT r.run_id, s.final_test_score AS score FROM v_chain_summary s JOIN runs r USING (run_id) WHERE s.dataset_name = 'corn'")
        assert joined["score"].item() == pytest.approx(root_mean_squared_error(Y[TEST] * 10, _final(LinearRegression(), TEST, 10.0)), rel=1e-6)
        assert table.query("SELECT * FROM predictions WHERE model_name = 'zz'").is_empty()
        with pytest.raises(Exception, match="no such column"):
            table.query("SELECT zz FROM predictions")
        with pytest.raises(Exception, match="readonly"):
            table.query("DELETE FROM predictions")
        assert store.query_predictions().height == expected["len"].sum()


@pytest.mark.parametrize("on_conflict", ["keep_best", "keep_existing", "overwrite"])
def test_merge_keeps_one_row_for_a_repeated_recipe(tmp_path, on_conflict):
    """The two sources train the same recipe on targets of another scale, so every score differs."""
    first, second = tmp_path / "first", tmp_path / "second"
    _run(first, Ridge(1.0))
    _run(second, Ridge(1.0), scale=0.5)
    rows = Predictions(second).num_predictions
    report = Predictions.merge_stores([first, second, tmp_path / "missing"], tmp_path / "target", on_conflict=on_conflict)
    assert isinstance(report, MergeReport)
    assert report.total_sources == 3
    assert report.conflicts_resolved == rows
    assert report.datasets_merged == ["wheat"]
    assert len(report.errors) == 1
    merged = Predictions(tmp_path / "target")
    assert merged.num_predictions == rows
    scale = 1.0 if on_conflict == "keep_existing" else 0.5
    folds = sorted(row["val_score"] for row in merged.filter_predictions(partition="val") if row["fold_id"] in ("0", "1", "2"))
    np.testing.assert_allclose(folds, sorted(_fold_scores(Ridge(1.0), scale)), rtol=1e-6)


def test_merged_runs_keep_scores_and_models(workspace, tmp_path):
    other, target = tmp_path / "other", tmp_path / "target"
    _run(other, Ridge(3.0), name="barley", retain_inputs=True)
    with WorkspaceStore(other) as store:
        group = store.begin_run("comparison", {}, [{"name": "oats"}])
    _run(other, Ridge(4.0), name="oats", store_run_id=group)
    expected = Predictions(workspace).num_predictions + Predictions(other).num_predictions
    report = Predictions.merge_stores([workspace, other], target)
    assert (report.predictions_merged, report.conflicts_resolved, report.errors) == (expected, 0, [])
    for name, model, scale in (("corn", LinearRegression(), 10.0), ("barley", Ridge(3.0), 1.0), ("oats", Ridge(4.0), 1.0)):
        with WorkspaceStore.open_readonly(target) as store:
            summary = store.query_chain_summaries(dataset_name=name).row(0, named=True)
            assert store.get_run(summary["run_id"])["status"] == "completed"
        assert summary["cv_val_score"] == pytest.approx(np.mean(_fold_scores(model, scale)), rel=1e-6)
        result = nirs4all.predict(data=X[TEST], chain_id=summary["chain_id"], workspace_path=target, trust_host_state=True)
        np.testing.assert_allclose(np.ravel(result.y_pred), _final(model, TEST, scale), rtol=1e-6)
    again = Predictions.merge_stores([workspace, other], target)
    assert (again.predictions_merged, again.conflicts_resolved) == (0, expected)
    assert Predictions(target).num_predictions == expected


def test_merge_copies_a_prediction_saved_without_a_run(tmp_path):
    result = nirs4all.PredictResult(y_pred=np.array([1.5, 2.5]), model_name="PLS", sample_ids=["a", "b"])
    key = nirs4all.save_workspace_predict_result(tmp_path / "source", result, dataset_name="wheat", X=np.eye(2))
    assert Predictions.merge_stores([tmp_path / "source"], tmp_path / "none", datasets=["corn"]).predictions_merged == 0
    assert Predictions.merge_stores([tmp_path / "source"], tmp_path / "target").predictions_merged == 1
    copied = nirs4all.load_workspace_predict_result(tmp_path / "target", key)
    np.testing.assert_array_equal(copied.y_pred, result.y_pred)
    np.testing.assert_array_equal(copied.metadata["X"], np.eye(2))


def test_merge_copies_class_labels_without_a_known_truth(tmp_path):
    """One prediction saved without a run, and one run whose test rows have no label."""
    source, target = tmp_path / "source", tmp_path / "target"
    labels = np.array(["dry", "ripe", "wet"])[np.digitize(X[:, 0], [-0.5, 0.5])].astype(object)
    expected = LogisticRegression().fit(X[TRAIN], labels[TRAIN].astype(str)).predict(X[TEST])
    key = nirs4all.save_workspace_predict_result(
        source, nirs4all.PredictResult(y_pred=np.array([["ripe"], ["dry"]]), sample_ids=["a", "b"]), dataset_name="saved",
        task_type="multiclass_classification", observed_class_ids=[1, 0],
        class_vocabulary={"schema_version": 1, "class_labels": [0, 1, 2], "label_names": ["dry", "ripe", "wet"]},
    )
    labels[TEST] = None
    data = SpectroDataset("open")
    data.add_samples(X[TRAIN], {"partition": "train"})
    data.add_samples(X[TEST], {"partition": "test"})
    data.add_targets(labels)
    data.set_task_type("multiclass_classification")
    nirs4all.run([LogisticRegression()], data, workspace_path=source, save_charts=False, verbose=0)

    assert Predictions.merge_stores([source], target).datasets_merged == ["open", "saved"]
    assert nirs4all.load_workspace_predict_result(target, key).y_pred.tolist() == [["ripe"], ["dry"]]
    (row,) = Predictions(target).filter_predictions(dataset_name="open", partition="prediction")
    assert [["dry", "ripe", "wet"][int(code)] for code in np.ravel(row["y_pred"])] == expected.tolist()


def test_a_removed_dataset_leaves_the_other_runs_and_can_be_merged_again(workspace, tmp_path):
    nirs4all.save_workspace_predict_result(
        workspace, nirs4all.PredictResult(y_pred=np.array([1.5]), model_name="PLS", sample_ids=["a"]), dataset_name="corn")
    copy = tmp_path / "copy"
    Predictions.merge_stores([workspace], copy)
    with WorkspaceStore(copy) as store:
        table = Predictions(store=store)
        wheat = store.query_predictions(dataset_name="wheat").height
        corn = store.query_predictions(dataset_name="corn").height
        assert table.remove_dataset("corn", dry_run=True) == {"predictions_removed": corn, "parquet_deleted": True}
        assert store.query_predictions(dataset_name="corn").height == corn
        assert table.remove_dataset("corn") == {"predictions_removed": corn, "parquet_deleted": True}
        assert table.remove_dataset("corn") == {"predictions_removed": 0, "parquet_deleted": False}
        assert store.query_predictions().height == wheat
        assert set(store.query_chain_summaries()["dataset_name"]) == {"wheat"}
        assert store.list_runs().height == 3
        assert table.store_stats()["tables"]["predictions"] == wheat
    assert nirs4all.load_workspace_predict_results(copy, dataset_name="corn") == []
    assert Predictions(copy).num_predictions == wheat
    assert Predictions.merge_stores([workspace], copy).predictions_merged == corn
    assert len(nirs4all.load_workspace_predict_results(copy, dataset_name="corn")) == corn


def test_store_methods_need_an_open_store(workspace):
    table = Predictions(workspace)
    assert table.store_stats()["tables"]["runs"] == 3
    for call in (lambda: table.query("SELECT 1"), lambda: table.remove_run("x"), lambda: table.remove_dataset("wheat"), Predictions().store_stats):
        with pytest.raises(RuntimeError, match="requires a workspace store"):
            call()
    with pytest.raises(ValueError, match="Unknown conflict strategy: newest"):
        Predictions.merge_stores([workspace], workspace.parent / "target", on_conflict="newest")


@pytest.mark.parametrize("trust_host_state", [False, True])
def test_a_missing_chain_has_the_same_error_with_and_without_a_workspace(workspace, tmp_path, monkeypatch, trust_host_state):
    """The permission question is only for a model that exists. Verbs, causes and capabilities are those of SDK 1.10.0."""

    def refusal(call, *args, kind=RtError, **options):
        with pytest.raises(kind) as caught:
            call(*args, **options, trust_host_state=trust_host_state)
        return caught.value.verb, caught.value.cause, caught.value.unsupported_capability

    unknown = ("predict", "unsupported_capability", "native_model_replay_unavailable")
    monkeypatch.chdir(tmp_path)  # Here ./workspace, the default location, holds three runs.
    for engine in (None, "dag-ml"):
        assert refusal(nirs4all.predict, chain_id="chain-1", data=X[TEST], engine=engine) == unknown
    for path in (workspace, tmp_path / "absent"):
        locator = {"chain_id": "chain-1", "workspace_path": path}
        assert refusal(nirs4all.predict, locator, X[TEST]) == unknown
        assert refusal(nirs4all.retrain, locator, (X, Y)) == ("run", "invalid_request", "dagml_full_retrain_source")
        assert refusal(nirs4all.explain, locator, X[TEST], kind=ValueError) == ("explain", "invalid_request", None)
    assert not (tmp_path / "absent").exists()

    with WorkspaceStore.open_readonly(workspace) as store:
        known = store.query_chain_summaries(dataset_name="corn").row(0, named=True)["chain_id"]
    if trust_host_state:
        assert len(nirs4all.predict(chain_id=known, data=X[TEST], trust_host_state=True).y_pred) == len(TEST)
