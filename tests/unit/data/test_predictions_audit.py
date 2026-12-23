"""Regression coverage for the reviewed DT1 and VIZ prediction findings."""

import numpy as np
import pytest
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore
from nirs4all.workspace._merge import _is_kept

HALF = 10  # Rows of each validation fold.
CLASSES = np.tile([0, 1], HALF)


def _constant(**parameters):
    return DummyRegressor(strategy="constant", constant=0.0, **parameters)


def _recipe(metric, score):
    """Return a model and data on which every validation score, by fold and pooled, is ``score`` by construction."""
    features = np.random.default_rng(3).normal(size=(2 * HALF, 3)).astype(np.float32)
    if metric == "rmse":  # Always 0 against targets of plus and minus the score.
        return _constant(), features, np.where(CLASSES == 1, score, -score)
    count = round(score * HALF)
    if metric == "accuracy":  # Always class 1.
        model = {"model": DummyClassifier(strategy="constant", constant=1), "finetune_params": {"model_params": {"random_state": [0]}, "metric": "accuracy"}}
        return model, features, np.tile([1] * count + [0] * (HALF - count), 2)
    # balanced_accuracy: the feature names the class, except for some rows of class 0.
    shown = CLASSES.reshape(2, HALF).copy()
    shown[:, np.arange(0, 2 * (HALF - count), 2)] = 1
    return DecisionTreeClassifier(max_depth=1, random_state=0), np.repeat(shown.reshape(-1, 1), 2, axis=1).astype(np.float32), CLASSES


def _publish(path, metric="rmse", score=0.1, *, steps=(), model=None):
    """Train one recipe in a workspace. It stores the validation rows of folds 0 and 1 and of their two averages for each model."""
    default, features, targets = _recipe(metric, score)
    data = SpectroDataset("data")
    data.set_task_type("regression" if metric == "rmse" else "binary_classification")
    data.add_samples(features, {"partition": "train"})
    data.add_targets(targets)
    recipe = [KFold(2), *steps, default if model is None else model]
    nirs4all.run(recipe, data, workspace_path=path, save_charts=False, verbose=0)
    with WorkspaceStore.open_readonly(path) as store:
        assert set(store.query_predictions(partition="val")["fold_id"]) == {"0", "1", "avg", "w_avg"}


def _rows(path, **filters):
    with WorkspaceStore.open_readonly(path) as store:
        return store.query_predictions(**filters)


@pytest.mark.parametrize("policy", ["keep_best", "keep_existing", "overwrite"])
def test_merge_preserves_same_source_variants_and_arrays(tmp_path, policy):
    """DT1-03: same-named variants must not conflict with their own source."""
    source = tmp_path / "source"
    for unused in (0.1, 0.2, 0.3):  # Three recipes with equal names, scores and predictions.
        _publish(source, score=0.3, model=_constant(quantile=unused))
    original = {row["id"]: row for row in Predictions(source).iter_entries()}
    assert len({row["model_name"] for row in original.values()}) == 1
    report = Predictions.merge_stores([source], tmp_path / "target", on_conflict=policy)
    assert report.predictions_merged == len(original)
    assert report.conflicts_resolved == 0
    merged = {row["id"]: row for row in Predictions(tmp_path / "target").iter_entries()}
    assert merged.keys() == original.keys()
    for key, row in merged.items():
        for name in ("sample_indices", "y_true", "y_pred"):
            np.testing.assert_array_equal(row[name], original[key][name])
        np.testing.assert_array_equal(np.abs(row["y_true"]), 0.3)
    # The configuration survives merging, so re-merging identifies all variants.
    repeated = Predictions.merge_stores([source], tmp_path / "target", on_conflict="keep_existing")
    assert repeated.predictions_merged == 0
    assert repeated.conflicts_resolved == len(original)
    assert set(_rows(tmp_path / "target")["prediction_id"]) == original.keys()


@pytest.mark.parametrize("metric,scores,expected", [
    ("rmse", [0.1, 0.5], 0.1), ("rmse", [0.5, 0.1], 0.1),
    ("accuracy", [0.9, 0.5], 0.9), ("accuracy", [0.5, 0.9], 0.9),
    ("balanced_accuracy", [0.9, 0.7], 0.9), ("rmse", [0.1, 0.1], 0.1),
])
def test_merge_keep_best_uses_metric_direction(tmp_path, metric, scores, expected):
    """DT1-07: skip worse sources; replace worse targets without stale chains."""
    sources = [tmp_path / "first", tmp_path / "second"]
    for path, score in zip(sources, scores, strict=True):
        _publish(path, metric, score)
    report = Predictions.merge_stores(sources, tmp_path / "target")
    best = _rows(sources[scores.index(expected)])  # The first source of two equal ones.
    assert report.conflicts_resolved == len(best)
    with WorkspaceStore.open_readonly(tmp_path / "target") as store:
        kept = store.query_predictions()
        assert set(kept["prediction_id"]) == set(best["prediction_id"])
        assert set(kept["metric"]) == {metric}
        np.testing.assert_allclose(kept["val_score"], expected)
        for chain_id in set(kept["chain_id"]):
            assert store.get_chain(chain_id) is not None


@pytest.mark.parametrize("metric,incoming,stored,kept", [
    ("rmse", None, 0.1, True), ("rmse", 0.1, None, False), ("rmse", float("nan"), 0.1, True), ("r2", 0.5, 0.9, True), ("r2", 0.9, 0.5, False),
])
def test_merge_keep_best_prefers_a_measured_score(metric, incoming, stored, kept):
    """Runs of one recipe cannot give these pairs: a missing score comes with another refit, and no run selects on R2."""
    assert _is_kept({"metric": metric, "val_score": incoming}, [{"val_score": stored}], "keep_best") is kept


@pytest.mark.parametrize("differing_field", ["preprocessings", "branch_id", "config", "metric"])
def test_merge_distinct_specifications_do_not_conflict(tmp_path, differing_field):
    sources = [tmp_path / "first", tmp_path / "second"]
    if differing_field == "preprocessings":
        for path, scaler in zip(sources, (StandardScaler(), MinMaxScaler()), strict=True):
            _publish(path, steps=[scaler])
    elif differing_field == "config":
        for path, unused in zip(sources, (0.1, 0.2), strict=True):
            _publish(path, model=_constant(quantile=unused))
    elif differing_field == "metric":
        _publish(sources[0], "accuracy", 0.9)
        _publish(sources[1], "accuracy", 0.9, model=DummyClassifier(strategy="constant", constant=1))
    else:  # The same two branches in both sources, each source with the rows of another one.
        for removed, path in enumerate(sources):
            _publish(path, model={"branch": [[_constant()], [_constant()]]})
            with WorkspaceStore(path) as store:
                for prediction_id in store.query_predictions(branch_id=removed)["prediction_id"].to_list():
                    assert store.delete_prediction(prediction_id)
    rows = [_rows(path) for path in sources]
    if differing_field != "config":
        assert set(rows[0][differing_field]).isdisjoint(rows[1][differing_field])
    report = Predictions.merge_stores(sources, tmp_path / "target")
    assert report.predictions_merged == len(rows[0]) + len(rows[1])
    assert report.conflicts_resolved == 0
    assert set(_rows(tmp_path / "target")["prediction_id"]) == {key for table in rows for key in table["prediction_id"]}


@pytest.mark.parametrize("metric,scores,remaining", [
    ("rmse", [0.1, 0.2, 0.3, 0.4, 0.5], [0.1, 0.2, 0.3]),
    ("accuracy", [0.5, 0.6, 0.7, 0.8, 0.9], [0.7, 0.8, 0.9]),
    ("balanced_accuracy", [0.6, 0.7, 0.8, 0.9, 1.0], [0.8, 0.9, 1.0]),
])
def test_remove_bottom_keeps_best_models(tmp_path, metric, scores, remaining):
    """DT1-02: verify survivors, not merely deletion counts. Each model has four validation rows."""
    path = tmp_path / "workspace"
    for score in scores:
        _publish(path, metric, score)
    with WorkspaceStore(path) as store:
        result = Predictions(store=store).remove_bottom(0.4)
    assert (result["removed"], result["remaining"]) == (8, 12)
    assert result["threshold_score"] == pytest.approx(scores[3] if metric == "rmse" else scores[1])
    np.testing.assert_allclose(sorted(_rows(path, partition="val")["val_score"]), np.repeat(remaining, 4))


def test_remove_bottom_groups_incomparable_metrics(tmp_path):
    path = tmp_path / "workspace"
    for metric, scores in [("accuracy", [0.5, 0.9]), ("rmse", [10.0, 20.0])]:
        for score in scores:
            _publish(path, metric, score)
    with WorkspaceStore(path) as store:
        result = Predictions(store=store).remove_bottom(0.5)
    assert result == {"removed": 8, "remaining": 8, "threshold_score": None}
    np.testing.assert_allclose(sorted(_rows(path, partition="val")["val_score"]), np.repeat([0.9, 10.0], 4))


@pytest.mark.parametrize("fraction", [0., 0.01, 0.5, 1.])
@pytest.mark.parametrize("dry_run", [True, False])
def test_remove_bottom_fraction_and_dry_run_counts(tmp_path, fraction, dry_run):
    """DT1-25: zero and rounding-to-zero cannot delete even one row. A dry run reports the same counts and keeps every row."""
    path = tmp_path / "workspace"
    _publish(path)
    with WorkspaceStore(path) as store:
        result = Predictions(store=store).remove_bottom(fraction, dry_run=dry_run)
    expected = {0.: 0, 0.01: 0, 0.5: 2, 1.: 4}[fraction]
    assert result["removed"] == expected
    assert result["remaining"] == 4 - expected
    assert _rows(path, partition="val").height == (4 if dry_run else 4 - expected)


@pytest.mark.parametrize("fraction", [-0.1, 1.1, float("nan"), float("inf")])
def test_remove_bottom_rejects_invalid_fraction(tmp_path, fraction):
    path = tmp_path / "workspace"
    _publish(path)
    with WorkspaceStore(path) as store, pytest.raises(ValueError, match="fraction"):
        Predictions(store=store).remove_bottom(fraction)
    assert _rows(path, partition="val").height == 4


def test_top_preserves_validation_order_when_display_scores_disagree():
    """VIZ-01: downstream top-k slicing must retain validation selection."""
    predictions = Predictions()
    for name, val_score, test_score in [("CV winner", 0.1, 0.9), ("test winner", 0.2, 0.01)]:
        predictions.add_prediction(
            dataset_name="data", model_name=name, fold_id=0, partition="val", metric="rmse", val_score=val_score,
            scores={"val": {"rmse": val_score}, "test": {"rmse": test_score}},
        )
    results = predictions.top(1, group_by="model_name", score_scope="cv", display_metrics=["rmse"], aggregate_partitions=True)
    assert [row["model_name"] for row in results] == ["CV winner", "test winner"]
    assert results[0]["rank_score"] == 0.1
    assert results[0]["rmse"] == 0.9


@pytest.mark.parametrize("identity", ["dataset_name", "pipeline_uid", "branch_id", "chain_id"])
def test_final_deduplication_preserves_independent_outputs(identity):
    """DT1-04: independent finals survive while train/test twins collapse."""
    predictions = Predictions()
    for index, value in enumerate(["A", "B"] if identity != "branch_id" else [0, 1]):
        for partition in ["train", "test"]:
            entry = {"dataset_name": "data", "model_name": "Ridge", "fold_id": "final", "partition": partition, "metric": "rmse", "val_score": 0.1 + index}
            entry[identity] = value
            predictions.extend_from_list([entry])
    results = predictions.top(10, score_scope="refit")
    assert len(results) == 2
    assert [row[identity] for row in results] == ([0, 1] if identity == "branch_id" else ["A", "B"])
    assert all(row["partition"] == "test" for row in results)


@pytest.mark.parametrize("by_repetition", [None, "sample"])
def test_missing_display_partition_has_no_fabricated_metrics(by_repetition):
    """DT1-05: no test partition means no test display score."""
    predictions = Predictions()
    predictions.add_prediction(
        dataset_name="data", model_name="Ridge", fold_id=0, partition="val", metric="rmse", val_score=0.2,
        y_true=np.array([1., 2.]), y_pred=np.array([1.2, 2.2]), metadata={"sample": [1, 2]},
    )
    row = predictions.top(1, display_metrics=["rmse", "median_ae"], by_repetition=by_repetition)[0]
    assert row["rmse"] is None
    assert row["median_ae"] is None


def test_refit_metric_mismatch_rejected_without_reading_test_arrays():
    """DT1-10: changing a direction cannot reinterpret CV selection scores."""
    predictions = Predictions()
    for name, cv_score in [("good", 0.02), ("bad", 0.5)]:
        predictions.add_prediction(
            dataset_name="data", model_name=name, fold_id="final", partition="test", metric="rmse", val_score=cv_score,
            scores={"test": {"r2": 1000.}}, y_true=np.array([1., 2.]), y_pred=np.array([99., 99.]),
        )
    assert predictions.top(2, score_scope="refit")[0]["model_name"] == "good"
    with pytest.raises(ValueError, match="selection evidence uses 'rmse'"):
        predictions.top(2, score_scope="refit", rank_metric="r2")


def test_refit_default_uses_stored_classification_selection_metric():
    predictions = Predictions()
    for name, score in [("bad", 0.5), ("good", 0.9)]:
        predictions.add_prediction(dataset_name="data", model_name=name, fold_id="final", partition="test", metric="accuracy", task_type="classification", val_score=score)
    assert predictions.top(1, score_scope="refit")[0]["model_name"] == "good"


@pytest.mark.parametrize("identity", ["branch_id", "pipeline_uid", "preprocessings", "chain_id"])
def test_partition_lookup_keeps_matching_variant(identity):
    """DT1-11: enrichment cannot borrow a different branch's arrays."""
    predictions = Predictions()
    for index in [0, 1]:
        for partition in ["val", "train"]:
            row = {
                "dataset_name": "data", "config_name": "shared", "model_name": "Ridge", "fold_id": 0, "partition": partition,
                "metric": "rmse", "val_score": 0.1, "y_true": np.array([1., 2.]), "y_pred": np.array([1., 2.]) + index + 0.1,
            }
            row[identity] = index if identity == "branch_id" else str(index)
            predictions.extend_from_list([row])
    results = predictions.top(1, score_scope="cv", display_partition="train", display_metrics=["median_ae"], aggregate_partitions=True, **{identity: 1 if identity == "branch_id" else "1"})
    assert results[0]["median_ae"] == pytest.approx(1.1)
    assert results[0]["partitions"]["train"][identity] == (1 if identity == "branch_id" else "1")


@pytest.mark.parametrize("group_by", [None, "model_name"])
def test_group_by_fold_returns_top_n_per_fold(group_by):
    """DT1-24: fold grouping must affect selection and grouped output."""
    predictions = Predictions()
    for fold in [0, 1]:
        for score in [0.1, 0.2]:
            predictions.add_prediction(dataset_name="data", model_name="Ridge", fold_id=fold, partition="val", metric="rmse", val_score=score)
    assert len(predictions.top(1, score_scope="cv", group_by=group_by)) == 1
    grouped = predictions.top(1, score_scope="cv", group_by=group_by, group_by_fold=True, return_grouped=True)
    assert len(grouped) == 2
    assert {rows[0]["fold_id"] for rows in grouped.values()} == {"0", "1"}
    assert all(rows[0]["rank_score"] == 0.1 for rows in grouped.values())


@pytest.mark.parametrize("score_scope", ["cv", "folds"])
@pytest.mark.parametrize("group_by", [None, "model_name"])
@pytest.mark.parametrize("context_present", [False, True])
def test_cv_ranking_excludes_legacy_finals_without_refit_context(score_scope, group_by, context_present):
    """API-01/VIZ-01: a final fold is refit evidence even without optional context."""
    predictions = Predictions()
    final = {"dataset_name": "data", "model_name": "final winner", "fold_id": "final", "partition": "test", "metric": "rmse", "val_score": .01}
    if context_present:
        final["refit_context"] = None
    predictions.extend_from_list([final])
    predictions.add_prediction(dataset_name="data", model_name="CV winner", fold_id=0, partition="val", metric="rmse", val_score=.4)
    rows = predictions.top(10, score_scope=score_scope, group_by=group_by)
    assert [row["model_name"] for row in rows] == ["CV winner"]
    assert rows[0]["rank_score"] == .4
    assert predictions.top(1, score_scope="refit")[0]["model_name"] == "final winner"


def test_mixed_ranking_never_relabels_a_selection_score_as_a_missing_diagnostic():
    predictions = Predictions()
    predictions.add_prediction(
        dataset_name="data", model_name="Ridge", fold_id="final", partition="test", metric="rmse",
        val_score=0.3, test_score=0.25, y_true=np.array([1., 2.]), y_pred=np.array([1.25, 2.25]),
    )
    (row,) = predictions.iter_entries()
    row.update(selection_score=0.3, selection_metric="rmse")
    assert not predictions.top(1, rank_metric="rpiq", rank_partition="test")
    assert predictions.top(1, score_scope="refit")[0]["rank_score"] == pytest.approx(0.3)
    row["scores"] = {"test": {"rpiq": 2.5}}
    assert predictions.top(1, rank_metric="rpiq", rank_partition="test")[0]["rank_score"] == pytest.approx(2.5)


@pytest.mark.parametrize("metric", ["bias", "custom"])
def test_ranking_a_diagnostic_with_no_objective_requires_order(metric):
    predictions = Predictions()
    for model, score in (("A", -1.0), ("B", 0.25)):
        predictions.add_prediction(
            dataset_name="data", model_name=model, fold_id=0, partition="val", metric=metric, val_score=score,
        )
    with pytest.raises(ValueError, match="ascending"):
        predictions.top(1, rank_metric=metric)
    assert predictions.top(1, rank_metric=metric, ascending=True)[0]["model_name"] == "A"
    assert predictions.top(1, rank_metric=metric, ascending=False)[0]["model_name"] == "B"
