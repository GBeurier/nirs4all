"""Readings, rankings, removals and exports of ``WorkspaceStore`` on runs made by ``nirs4all.run``.

The tests of the retired writer in ``test_workspace_store.py``, ``test_aggregated_predictions.py`` and
``test_predictions_store.py`` make the same checks on rows that they wrote one by one.
"""

import json
import math
from datetime import datetime

import numpy as np
import polars as pl
import pytest
import yaml
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data import Predictions, SpectroDataset
from nirs4all.operators.base import SpectraTransformerMixin
from nirs4all.pipeline.storage import WorkspaceStore

# A dataset holds spectra in single precision, so scikit-learn fits the same numbers.
X = np.random.default_rng(4).normal(size=(30, 4)).astype(np.float32)
Y = X[:, 0].astype(float) + X[:, 1].astype(float) ** 2
TRAIN = 21


class AddWavelengths(SpectraTransformerMixin):
    """Multiply each column by its wavelength, so that a replay without the axis gives other numbers."""

    _requires_wavelengths = True

    def _fit_impl(self, X, y, wavelengths):
        return self

    def _transform_impl(self, X, wavelengths):
        return np.asarray(X) * np.asarray(wavelengths, dtype=float) / 1000.0


def _data(name="wheat", scale=1.0, headers=None):
    data = SpectroDataset(name)
    axis = {} if headers is None else {"headers": headers, "header_unit": "nm"}
    data.add_samples(X[:TRAIN], {"partition": "train"}, **axis)
    data.add_samples(X[TRAIN:], {"partition": "test"}, **axis)
    data.add_targets(Y * scale)
    return data


def _run(path, steps, data=None, **options):
    return nirs4all.run(steps, data or _data(), workspace_path=path, save_charts=False, verbose=0, **options)


def _fold_scores(model, scale=1.0):
    """Validation RMSE of each fold with scikit-learn only."""
    return [
        root_mean_squared_error(Y[val] * scale, model.fit(X[fit], Y[fit] * scale).predict(X[val]))
        for fit, val in KFold(3).split(X[:TRAIN])
    ]


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    path = tmp_path_factory.mktemp("store") / "workspace"
    _run(path, [KFold(3), Ridge(1.0)], name="first")
    _run(path, [KFold(3), LinearRegression()], _data("corn", 10.0), name="second")
    return path


@pytest.fixture
def workspace(tmp_path):
    path = tmp_path / "workspace"
    _run(path, [KFold(3), Ridge(1.0)], name="first")
    _run(path, [KFold(3), Ridge(1.0)], _data("corn"), name="second")
    return path


def _ids(store, dataset="wheat"):
    return store.query_chain_summaries(dataset_name=dataset).select("run_id", "pipeline_id", "chain_id").row(0)


def test_one_identifier_selects_one_record_and_none_selects_nothing(built):
    """``None`` returned an arbitrary record, and ``%`` was a pattern."""
    with WorkspaceStore.open_readonly(built) as store:
        run_id, pipeline_id, chain_id = _ids(store)
        prediction_id = store.query_predictions(dataset_name="wheat")["prediction_id"][0]
        assert store.get_pipeline(pipeline_id)["run_id"] == run_id
        assert store.get_chain(chain_id)["pipeline_id"] == pipeline_id
        assert store.get_prediction(prediction_id)["dataset_name"] == "wheat"
        assert set(store.get_chains_for_pipeline(pipeline_id)["chain_id"]) == {chain_id}
        for wrong in (None, "%", "missing", ""):
            assert store.get_run(wrong) is None
            assert store.get_pipeline(wrong) is None
            assert store.get_chain(wrong) is None
            assert store.get_prediction(wrong) is None
            assert store.get_chains_for_pipeline(wrong).is_empty()
            assert store.get_chain_predictions(wrong).is_empty()
            assert store.get_pipeline_log(wrong).is_empty()
            assert store.get_run_log_summary(wrong).is_empty()
        assert store.list_pipelines(run_id="%").is_empty()
        assert store.query_predictions(run_id="%").is_empty()
        assert store.top_predictions(3, dataset_name="%").is_empty()


def test_a_fold_is_found_by_its_number_or_its_text(built, tmp_path):
    with WorkspaceStore.open_readonly(built) as store:
        _, _, chain_id = _ids(store)
        text = store.query_predictions(fold_id="0")
        assert set(text["fold_id"]) == {"0"} and text.height == 6
        assert store.query_predictions(fold_id=0).equals(text)
        assert store.get_chain_predictions(chain_id, fold_id=0).height == 3
        path = store.export_predictions_parquet(tmp_path / "fold.parquet", fold_id=0)
        assert pl.read_parquet(path).height == 6


def test_the_newest_run_comes_first_with_its_rows_in_the_order_of_writing(built):
    with WorkspaceStore.open_readonly(built) as store:
        rows = store.query_predictions()
        written = [(partition, fold) for fold in ("0", "1", "2", "avg", "w_avg") for partition in ("train", "val", "test")]
        written += [("train", "final"), ("test", "final")]
        assert rows.select("dataset_name", "partition", "fold_id").rows() == [(name, *row) for name in ("corn", "wheat") for row in written]
        assert store.query_predictions(limit=1)["prediction_id"][0] == rows["prediction_id"][0]
        assert store.query_predictions(limit=3, offset=16).equals(rows[16:19])


def test_a_row_without_a_branch_or_a_refit_says_none(built):
    with WorkspaceStore.open_readonly(built) as store:
        rows = store.query_predictions(dataset_name="wheat")
        folds, final = rows.filter(pl.col("fold_id") != "final"), rows.filter(pl.col("fold_id") == "final")
        assert folds.filter(pl.col("refit_context").is_null()).height == folds.height > 0
        assert set(final["refit_context"]) == {"standalone"}
        assert rows["branch_name"].null_count() == rows.height
        one = store.get_prediction(folds["prediction_id"][0])
        assert one["refit_context"] is None and one["branch_name"] is None
        assert isinstance(one["created_at"], datetime)
        assert one["created_at"] == folds["created_at"][0]


def test_a_negative_limit_gives_every_row(built):
    with WorkspaceStore.open_readonly(built) as store:
        rows = store.query_predictions().height
        assert store.query_predictions(limit=-1).height == rows
        assert store.query_predictions(limit=5).height == 5
        assert store.list_runs(limit=-1).height == 2
        assert store.query_top_chains("rmse", n=-1, dataset_name="wheat").height == 1
        assert store.top_predictions(-1).height == store.query_predictions(partition="val").height


def test_equal_scores_keep_the_order_of_writing_and_groups_are_sorted(built):
    """The two averages of the folds have one validation score. The plain average comes first."""
    with WorkspaceStore.open_readonly(built) as store:
        ranked = store.top_predictions(10, dataset_name="corn")
        assert ranked["fold_id"].to_list().index("avg") + 1 == ranked["fold_id"].to_list().index("w_avg")
        np.testing.assert_allclose(
            ranked.filter(pl.col("fold_id").is_in(["0", "1", "2"]))["val_score"], sorted(_fold_scores(LinearRegression(), 10.0)), rtol=1e-6)
        folds = store.top_predictions(1, group_by="fold_id", dataset_name="corn")
        assert folds["fold_id"].to_list() == ["0", "1", "2", "avg", "w_avg"]
        best = store.top_predictions(1, ascending=False, group_by="dataset_name")
        assert best["dataset_name"].to_list() == ["corn", "wheat"]
        assert store.top_predictions(2, group_by="dataset_name")["dataset_name"].to_list() == ["corn", "corn", "wheat", "wheat"]


def test_a_run_reports_its_best_validation_score(tmp_path):
    path = tmp_path / "workspace"
    with _run(path, [KFold(3), Ridge(1.0)], name="folds") as result:
        best = result.cv_best_score
    _run(path, [Ridge(1.0)], name="no folds")
    with WorkspaceStore.open_readonly(path) as store:
        runs = {row["name"]: json.loads(row["summary"]) for row in store.list_runs().to_dicts()}
        assert runs["folds"]["cv_best_score"] == pytest.approx(best) and math.isfinite(best)
        assert runs["folds"]["evaluation"] == {}
        assert runs["no folds"]["cv_best_score"] is None
        assert set(runs["no folds"]["evaluation"]) == {"wheat"}
        for row in store.list_runs().to_dicts():
            assert store.get_run(row["run_id"])["summary"] == runs[row["name"]]


def test_a_tuned_pipeline_has_the_name_of_its_run(tmp_path):
    path = tmp_path / "workspace"
    search = {"model_params": {"alpha": [0.1, 10.0]}, "n_trials": 2, "sampler": "grid"}
    _run(path, [KFold(3), {"model": Ridge(), "finetune_params": search}], name="tuned")
    with WorkspaceStore.open_readonly(path) as store:
        run_id, pipeline_id, chain_id = _ids(store)
        assert store.list_pipelines()["name"].to_list() == ["tuned"]
        assert store.get_pipeline(pipeline_id)["name"] == "tuned"
        assert store.get_run_log_summary(run_id)["pipeline_name"].to_list() == ["tuned"]
        assert store.get_chain(chain_id)["best_params"]["alpha"] in (0.1, 10.0)


def test_a_pipeline_and_its_chain_keep_the_recipe(tmp_path):
    path = tmp_path / "workspace"
    recipe = [KFold(3), {"_or_": [StandardScaler(), MinMaxScaler()]}, Ridge(1.0)]
    _run(path, recipe, name="choice")
    with WorkspaceStore.open_readonly(path) as store:
        pipelines = [store.get_pipeline(row["pipeline_id"]) for row in store.list_pipelines().to_dicts()]
        assert len(pipelines) == 2
        for pipeline in pipelines:
            assert pipeline["status"] == "completed" and pipeline["error"] is None
            assert pipeline["name"].startswith("choice_") and pipeline["metric"] == "rmse"
            assert "_or_" in json.dumps(pipeline["original_template"])
            assert store.export_pipeline_config(pipeline["pipeline_id"], tmp_path / "recipe.json").is_file()
            assert json.loads((tmp_path / "recipe.json").read_text()) == pipeline["expanded_config"]
            (chain,) = store.get_chains_for_pipeline(pipeline["pipeline_id"]).to_dicts()
            assert chain["model_class"].endswith("Ridge")
            assert isinstance(json.loads(chain["steps"]), list)
        used = [store.get_chain(row["chain_id"])["preprocessings"] for row in store.query_chain_summaries().to_dicts()]
        assert {"Standard" in name for name in used} == {True, False}


def test_arrays_are_loaded_on_request_only(built):
    with WorkspaceStore.open_readonly(built) as store:
        row = store.query_predictions(dataset_name="wheat", partition="test", fold_id="final").row(0, named=True)
        assert "y_pred" not in store.get_prediction(row["prediction_id"])
        stored = store.get_prediction(row["prediction_id"], load_arrays=True)
        expected = Ridge(1.0).fit(X[:TRAIN], Y[:TRAIN]).predict(X[TRAIN:])
        np.testing.assert_allclose(np.ravel(stored["y_pred"]), expected, rtol=1e-5)
        np.testing.assert_allclose(np.ravel(stored["y_true"]), Y[TRAIN:], rtol=1e-6)
        np.testing.assert_array_equal(stored["sample_indices"], np.arange(TRAIN, 30))
        assert stored["y_proba"] is None and stored["weights"] is None and stored["X"] is None


def test_chain_predictions_are_ordered_by_partition_and_fold(built):
    with WorkspaceStore.open_readonly(built) as store:
        _, _, chain_id = _ids(store)
        rows = store.get_chain_predictions(chain_id)
        keys = list(zip(rows["partition"], rows["fold_id"], strict=True))
        assert keys == sorted(keys) and set(rows["chain_id"]) == {chain_id}
        assert rows.height == store.query_predictions(dataset_name="wheat").height
        assert {fold for part, fold in keys if part == "val"} >= {"0", "1", "2", "avg", "w_avg"}


def test_a_replay_uses_the_recorded_wavelengths(tmp_path):
    path, axis = tmp_path / "workspace", ["1000", "1200", "1400", "1600"]
    _run(path, [AddWavelengths(), KFold(3), Ridge(1.0)], _data(headers=axis))
    factor = np.array([1.0, 1.2, 1.4, 1.6])
    expected = Ridge(1.0).fit(X[:TRAIN] * factor, Y[:TRAIN]).predict(X[TRAIN:] * factor)
    with WorkspaceStore.open_readonly(path) as store:
        _, _, chain_id = _ids(store)
        replayed = store.replay_chain(chain_id, X[TRAIN:], trust_host_state=True)
        np.testing.assert_allclose(np.ravel(replayed), expected, rtol=1e-4)


def test_removing_one_row_keeps_the_others(workspace):
    with WorkspaceStore(workspace) as store:
        _, pipeline_id, chain_id = _ids(store)
        rows = store.get_chain_predictions(chain_id)["prediction_id"].to_list()
        assert store.delete_prediction(rows[0]) is True
        assert store.delete_prediction(rows[0]) is False
        assert store.get_prediction(rows[0]) is None
        assert store.get_chain_predictions(chain_id)["prediction_id"].to_list() == rows[1:]
        assert store.get_chain(chain_id) is not None
        for row in rows[1:]:
            assert store.delete_prediction(row) is True
        assert store.get_chain(chain_id) is None and store.get_pipeline(pipeline_id) is None
        assert store.query_chain_summaries(chain_id=chain_id).is_empty()
        assert store.query_chain_summaries(dataset_name="corn").height == 1


def test_removing_a_run_or_a_dataset_keeps_the_model_of_the_other(workspace):
    """Both runs fit the same data and share one model file."""
    with WorkspaceStore(workspace) as store:
        run_id, pipeline_id, chain_id = _ids(store)
        _, _, other = _ids(store, "corn")
        rows = store.query_predictions(dataset_name="wheat").height
        assert store.delete_run(run_id) == rows + 3
        assert store.get_run(run_id) is None and store.get_pipeline(pipeline_id) is None and store.get_chain(chain_id) is None
        assert store.query_predictions(dataset_name="wheat").is_empty()
        expected = Ridge(1.0).fit(X[:TRAIN], Y[:TRAIN]).predict(X[TRAIN:])
        np.testing.assert_allclose(np.ravel(store.replay_chain(other, X[TRAIN:], trust_host_state=True)), expected, rtol=1e-5)
        assert store.delete_dataset_predictions("corn") == rows
        assert store.query_predictions().is_empty() and store.query_chain_summaries().is_empty()


def test_exports_of_a_run_and_a_chain(built, tmp_path):
    with WorkspaceStore.open_readonly(built) as store:
        run_id, _, chain_id = _ids(store)
        exported = yaml.safe_load(store.export_run(run_id, tmp_path / "run.yaml").read_text())
        assert exported["run_id"] == run_id and exported["name"] == "first" and exported["status"] == "completed"
        assert exported["summary"]["cv_best_score"] == pytest.approx(store.get_run(run_id)["summary"]["cv_best_score"])
        bundle = store.export_chain(chain_id, tmp_path / "chain.n4a")
        predicted = nirs4all.predict(bundle, X[TRAIN:])
        expected = Ridge(1.0).fit(X[:TRAIN], Y[:TRAIN]).predict(X[TRAIN:])
        np.testing.assert_allclose(np.ravel(predicted.y_pred), expected, rtol=1e-5)
        with pytest.raises(KeyError):
            store.export_chain("missing", tmp_path / "missing.n4a")


@pytest.fixture
def repeated(tmp_path):
    """A run on files with an ``aggregate`` column: three scans for each sample."""
    names = np.array([f"s{i // 3}" for i in range(30)])
    config = {"name": "wheat", "aggregate": "sample"}
    for part, rows in (("train", slice(0, TRAIN)), ("test", slice(TRAIN, 30))):
        tables = {"x": pl.DataFrame(X[rows], schema=["1000", "1100", "1200", "1300"]), "y": pl.DataFrame({"y": Y[rows]}),
                  "group": pl.DataFrame({"sample": names[rows]})}
        for kind, table in tables.items():
            config[f"{part}_{kind}"] = str(tmp_path / f"{part}_{kind}.csv")
            table.write_csv(config[f"{part}_{kind}"], separator=";")
    path = tmp_path / "workspace"
    with _run(path, [KFold(3), Ridge(1.0)], config) as result:
        rows = {(row["partition"], str(row["fold_id"])): row for row in result.predictions.filter_predictions()}
    return path, rows


def test_the_rows_of_an_aggregate_column_are_predictions_of_the_store(repeated, tmp_path):
    """The store listed no ``_agg`` row, although the result of the run and ``Predictions.from_workspace`` have them."""
    path, live = repeated
    with WorkspaceStore.open_readonly(path) as store:
        rows = store.query_predictions()
        assert {(row["partition"], row["fold_id"]) for row in rows.to_dicts()} == set(live) and rows.height == 34
        assert store.list_runs()["summary"].str.json_path_match("$.num_predictions").item() == "34"
        assert store.query_predictions(fold_id="%_agg").height == 17
        assert store.query_predictions(fold_id="final_agg", partition="test").height == 1
        assert store.get_chain_predictions(rows["chain_id"][0], partition="val", fold_id="avg_agg").height == 1
        assert pl.read_parquet(store.export_predictions_parquet(tmp_path / "rows.parquet")).height == 34
        assert store.top_predictions(1)["fold_id"].item().endswith("_agg")
        for row in rows.to_dicts():
            expected = live[row["partition"], row["fold_id"]]
            assert row["prediction_id"] == expected["id"] and row["n_samples"] == expected["n_samples"]
            for score in ("val_score", "test_score", "train_score"):
                assert row[score] == (None if expected[score] is None else pytest.approx(expected[score]))

        stored = store.get_prediction(live["test", "final_agg"]["id"], load_arrays=True)
        predicted = Ridge(1.0).fit(X[:TRAIN], Y[:TRAIN]).predict(X[TRAIN:]).reshape(3, 3).mean(axis=1)
        truth = Y[TRAIN:].reshape(3, 3).mean(axis=1)
        np.testing.assert_allclose(np.ravel(stored["y_pred"]), predicted, rtol=1e-5)
        np.testing.assert_allclose(np.ravel(stored["y_true"]), truth, rtol=1e-6)
        assert stored["test_score"] == pytest.approx(root_mean_squared_error(truth, predicted), rel=1e-5)
        assert store.get_prediction(live["test", "final_agg"]["id"])["scores"] == stored["scores"]
        # The mean of the folds counts each fold once.
        assert store.query_aggregated_predictions()["prediction_count"].item() == 9


def test_an_aggregated_row_and_its_measurement_are_removed_one_by_one(repeated):
    path, live = repeated
    with WorkspaceStore(path) as store:
        assert store.delete_prediction(live["test", "final"]["id"]) is True
        assert store.delete_prediction(live["val", "0_agg"]["id"]) is True
        assert store.query_predictions().height == 32
        kept = store.get_prediction(live["test", "final_agg"]["id"], load_arrays=True)
        np.testing.assert_allclose(np.ravel(kept["y_pred"]), np.ravel(live["test", "final_agg"]["y_pred"]), rtol=1e-6)
    keys = {(row["partition"], str(row["fold_id"])) for row in Predictions.from_workspace(path).filter_predictions()}
    assert keys == set(live) - {("test", "final"), ("val", "0_agg")}
    with WorkspaceStore(path) as store:
        assert store.delete_dataset_predictions("wheat") == 32
        assert store.query_predictions().is_empty()
