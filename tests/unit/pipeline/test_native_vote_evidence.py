"""Classification evidence is tied to real fitted native tasks, never a refit substitute."""

from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from nirs4all.pipeline.dagml.identity import IdentityMap
from nirs4all.pipeline.dagml.node_runner import _probability_block, _probability_matrix
from nirs4all.pipeline.dagml.result import _scores_to_run_result, _with_class_probabilities


class FittedClassifier(ClassifierMixin, BaseEstimator):
    classes_ = np.array([0., 2.])

    def fit(self, *args):
        raise AssertionError("evidence collection must never fit")

    def predict_proba(self, x, *, source_masks=None):
        positive = np.asarray(x)[:, 0] / 10
        if source_masks is not None:
            positive = np.where(source_masks["nir"], positive, 0.25)
        return np.column_stack([1 - positive, positive])


@pytest.mark.parametrize("with_options", [False, True])
def test_capture_retains_native_fold_proba_ids_and_separate_training_views(with_options):
    estimator = FittedClassifier()
    indices = {"a": 1, "b": 2, "c": 8, "d": 9}
    records = {}
    for partition, ids in (
        ("validation", ["c"]), ("train", ["b", "a"]), ("train_pool", ["a", "b", "c"]), ("test", ["d"]),
    ):
        options = {"source_masks": {"nir": np.asarray([sample != "d" for sample in ids])}} if with_options else {}
        features = np.array([[indices[sample]] for sample in ids])
        point = _point(partition, ids)
        values = _probability_matrix(estimator, features, len(ids), **options)
        evidence = _probability_block(point, estimator, values.tolist())
        records[partition] = _with_class_probabilities(point, {"classification_probabilities": [evidence]})
    assert records["train"]["sample_ids"] == ["b", "a"]
    assert records["validation"]["sample_ids"] == ["c"]
    assert records["train_pool"]["sample_ids"] == ["a", "b", "c"]
    assert records["test"]["sample_ids"] == ["d"]
    np.testing.assert_allclose(records["train"]["y_proba"], [[.8, .2], [.9, .1]])
    np.testing.assert_allclose(records["validation"]["y_proba"], [[.2, .8]])
    np.testing.assert_allclose(records["train_pool"]["y_proba"], [[.9, .1], [.8, .2], [.2, .8]])
    np.testing.assert_allclose(records["test"]["y_proba"], [[.75, .25]] if with_options else [[.1, .9]])
    assert all(record["class_labels"] == [0., 2.] for record in records.values())


def _point(partition="test", ids=None):
    ids = ["sample"] if ids is None else ids
    return {"producer_node": "model", "fold_id": "fold0", "partition": partition, "sample_ids": ids,
            "values": [[2.] for _ in ids], "target_names": ["y"]}


def _frame():
    point = _point()
    return {"node_id": "model", "predictions": [point],
            "classification_probabilities": [_probability_block(point, FittedClassifier(), [[.1, .9]])]}


def test_fold_probability_alignment_uses_class_identity_not_column_position():
    point = _point()
    evidence = _probability_block(point, SimpleNamespace(classes_=[2., 0., 1.]), [[.5, .1, .4]])
    result = _with_class_probabilities(point, {"classification_probabilities": [evidence]})
    np.testing.assert_allclose(result["y_proba"], [[.1, .4, .5]])
    assert result["class_labels"] == [0., 1., 2.]
    assert result["values"] == [[2.]]
    assert result["sample_ids"] == ["sample"]


def test_hard_vote_does_not_invent_probabilities():
    import dag_ml

    predictions, _, probabilities, sizes, _ = dag_ml.aggregate_prediction_groups(
        np.array([2., 0., 2.]), np.array([0, 0, 0]), method="vote", classification=True,
    )
    np.testing.assert_array_equal(predictions, [2.])
    np.testing.assert_array_equal(sizes, [3])
    assert probabilities is None
    assert "y_proba" not in _with_class_probabilities(_point(), {})


def test_probability_ensemble_refuses_misaligned_sample_or_target_identity():
    frame = _frame()
    evidence = frame["classification_probabilities"][0]
    evidence["sample_ids"] = ["different"]
    with pytest.raises(ValueError, match="exact sample and class axes"):
        _with_class_probabilities(_point(), frame)
    evidence.update(sample_ids=["sample"], class_labels=[2., 2.])
    with pytest.raises(ValueError, match="exact sample and class axes"):
        _with_class_probabilities(_point(), frame)


def test_projection_refuses_evidence_disagreeing_with_native_block():
    from nirs4all.pipeline.dagml.native_results import _check_workspace_block

    point = _point()
    row = {**point, "sample_indices": [4], "task_type": "classification", "target_width": 1,
           "y_true": [2.], "y_true_shape": [1], "y_pred": [0.], "y_pred_shape": [1],
           "weights": [], "y_proba": [], "y_proba_shape": []}
    target = {"target_names": ["y"], "level": "sample", "unit_ids": [{"level": "sample", "id": "sample"}], "values": [[2.]]}
    report = {"target_names": ["y"], "row_count": 1}
    with pytest.raises(ValueError, match="y_pred disagrees with the DAG"):
        _check_workspace_block(row, point, report, point, target, "classification", {})
    row["y_pred"] = [2.]
    _check_workspace_block(row, point, report, point, target, "classification", {})


def test_subprocess_emits_one_result_with_native_probabilities():
    import io
    import json

    from nirs4all.pipeline.dagml.process_adapter import run_jsonl_loop

    task = {"node_plan": {"node_id": "model"}, "phase": "FIT_CV", "fold_id": "fold0"}
    output = io.StringIO()
    run_jsonl_loop(io.StringIO(json.dumps({"type": "task", "task": task}) + "\n"), output, lambda _: _frame())
    result = json.loads(output.getvalue())
    assert result["type"] == "result"
    assert result["result"] == _frame()
    assert "classification_evidence" not in output.getvalue()


@pytest.mark.parametrize("version", [1, 2])
def test_subprocess_router_separates_host_search_from_native_results(tmp_path, monkeypatch, version):
    import json

    from nirs4all.pipeline.dagml import cli_runner, in_process_runner

    native = _frame()
    search = {"producer_node": "model", "best_params": {"alpha": 1.0}}
    sidecar = {"type": "nirs4all_cv_search", "schema_version": version, "search": search}
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0")
    cli = tmp_path / "cli"
    cli.touch()
    (tmp_path / "bundle.json").write_text(json.dumps({"scores": {"reports": []}}))
    monkeypatch.setattr(cli_runner, "run_cv_refit_bundle", lambda **kwargs: {"returncode": 0, "results": [native, sidecar]})
    kwargs = {"dsl": {}, "envelope": {}, "graph": {}, "dataset_path": "", "workdir": tmp_path, "dagml_cli": str(cli), "venv_python": "unused"}
    if version != 1:
        with pytest.raises(ValueError, match="invalid CV search sidecar"):
            in_process_runner.run_cv_refit_bundle_router(**kwargs)
    else:
        outcome = in_process_runner.run_cv_refit_bundle_router(**kwargs)
        assert outcome["results"] == [native]
        assert outcome["cv_searches"] == [search]
    sidecar["type"] = "nirs4all_classification_evidence"
    with pytest.raises(ValueError, match="unexpected DAG-ML result frame type"):
        in_process_runner.run_cv_refit_bundle_router(**kwargs)


def _count_vote_calls(monkeypatch, classifier):
    calls = []
    predicting = False
    fit, predict, predict_proba = classifier.fit, classifier.predict, classifier.predict_proba

    def counted_fit(self, x, *args, **kwargs):
        calls.append(("fit", len(x)))
        return fit(self, x, *args, **kwargs)

    def counted_predict(self, x, *args, **kwargs):
        nonlocal predicting
        calls.append(("predict", len(x)))
        predicting = True
        try:
            return predict(self, x, *args, **kwargs)
        finally:
            predicting = False

    def counted_proba(self, x, *args, **kwargs):
        # sklearn may use predict_proba internally to implement predict.
        if not predicting:
            calls.append(("predict_proba", len(x)))
        return predict_proba(self, x, *args, **kwargs)

    monkeypatch.setattr(classifier, "fit", counted_fit)
    monkeypatch.setattr(classifier, "predict", counted_predict)
    monkeypatch.setattr(classifier, "predict_proba", counted_proba)
    return calls


def _expected_vote_calls(n_folds, *, fit_rows, validation_rows, folds_vote=False):
    cv = [("fit", fit_rows)]
    refit = [("fit", 144)]
    for view_rows, events in (((validation_rows, fit_rows, 144, 36), cv), ((144, 36), refit)):
        events.extend((method, rows) for rows in view_rows for method in ("predict", "predict_proba"))
    if folds_vote:
        # The probabilities of the validation rows are read from the prediction of all 144 training rows.
        assert cv.pop(2) == ("predict_proba", validation_rows)
    return cv * n_folds + refit


def test_overlapping_validation_keeps_native_oof_ids_and_scores_after_reload(tmp_path, monkeypatch):
    import sys

    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import ShuffleSplit
    from sklearn.neighbors import KNeighborsClassifier

    from nirs4all.data.config import DatasetConfigs
    from nirs4all.pipeline.dagml.native_results import read_native_results, write_native_results
    from nirs4all.pipeline.dagml.run_paths import _run_repetition
    from tests.integration.parity import cases_aggregation_reps  # noqa: F401 - register the immutable corpus cases
    from tests.integration.parity._datasets import dataset_path
    from tests.integration.parity._registry import all_cases

    case = next(case for case in all_cases() if case.name == "aggregation_classification_vote")
    dataset = DatasetConfigs(dataset_path(case.dataset_key), **case.dataset_kwargs).get_dataset_at(0)
    pipeline = list(case.pipeline)
    pipeline[1] = ShuffleSplit(n_splits=5, test_size=0.25, random_state=42)

    # Fit the independent reference before counting any SDK model operations.
    x = dataset.x({}, layout="2d")
    y = dataset.y({}).ravel()
    x = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    groups = np.asarray(dataset.metadata({"partition": "train"}, columns=["sample_id"]).get_column("sample_id"))
    specimens = list(dict.fromkeys(groups))
    members = [np.flatnonzero(groups == specimen) for specimen in specimens]
    train_pool = np.arange(len(groups))
    test_ids = np.arange(len(groups), len(x))
    numbered = {}
    validation_votes = {}
    train_probabilities, test_probabilities, base_weights = [], [], []
    for fold, (fit_groups, val_groups) in enumerate(pipeline[1].split(specimens)):
        fit_ids = np.concatenate([members[index] for index in fit_groups])
        val_ids = np.concatenate([members[index] for index in val_groups])
        estimator = KNeighborsClassifier(n_neighbors=5).fit(x[fit_ids], y[fit_ids])
        for partition, ids in (("train", fit_ids), ("val", val_ids), ("test", test_ids)):
            probability = estimator.predict_proba(x[ids])
            prediction = estimator.predict(x[ids])
            numbered[str(fold), partition] = (ids, prediction, probability)
            if partition == "val":
                base_weights.append(balanced_accuracy_score(y[ids], prediction))
                for sample, vote, distribution in zip(ids, prediction, probability, strict=True):
                    validation_votes.setdefault(sample, []).append((vote, distribution))
        train_probabilities.append(estimator.predict_proba(x[train_pool]))
        test_probabilities.append(estimator.predict_proba(x[test_ids]))

    calls = _count_vote_calls(monkeypatch, KNeighborsClassifier)
    native = _run_repetition(pipeline, dataset, "", "", sys.executable,
                             tmp_path / "native", "balanced_accuracy", "classification")
    run_dir = write_native_results(native, native._dagml_score_set, tmp_path / "stored")
    restored = read_native_results(run_dir)
    assert restored["score_set"] == native._dagml_score_set
    for predictions in (native.predictions, restored["predictions"]):
        rows = {(str(row["fold_id"]), row["partition"]): row for row in predictions.iter_entries()}
        for key, (indices, decisions, probabilities) in numbered.items():
            row = rows[key]
            np.testing.assert_array_equal(row["sample_indices"], indices)
            np.testing.assert_array_equal(row["y_true"], y[indices])
            np.testing.assert_array_equal(row["y_pred"], decisions)
            np.testing.assert_array_equal(row["y_proba"], probabilities)
        validation = [rows[str(fold), "val"] for fold in range(5)]
        sample_ids = {index: sample for row in validation for index, sample in zip(row["sample_indices"], row["metadata"]["physical_sample_id"], strict=True)}
        assert len(set(sample_ids.values())) == len(sample_ids) == len(validation_votes) == 117
        assert sum(len(row["y_true"]) for row in validation) == 180
        for label in ("avg", "w_avg"):
            row = rows[label, "val"]
            indices = row["sample_indices"]
            ids = row["metadata"]["physical_sample_id"]
            assert row["n_samples"] == len(indices) == len(ids) == len(validation_votes)
            assert set(indices) == validation_votes.keys()
            assert list(ids) == [sample_ids[index] for index in indices]
            provenance = row["result_metadata"]["dagml_projection"]["score_provenance"]["val"]
            assert provenance["fold_id"] == label
            assert provenance["level"] == "sample" and provenance["purpose"] == "measurement"
            assert provenance["aggregation"] == ("oof_prediction_per_sample" if label == "avg" else "same_oof_as_avg")
            expected = []
            votes = []
            for index in indices:
                labels, probabilities = zip(*validation_votes[index], strict=True)
                expected.append(np.mean(probabilities, axis=0))
                votes.append(np.bincount(np.asarray(labels, dtype=int)).argmax())
            np.testing.assert_array_equal(row["y_true"], y[indices])
            np.testing.assert_array_equal(row["y_pred"], votes)
            assert np.any(np.asarray(votes) != np.argmax(expected, axis=1))
            # The row is a vote. The mean probability would contradict some of its classes.
            assert np.size(row["y_proba"]) == 0
            assert balanced_accuracy_score(row["y_true"], votes) == pytest.approx(row["val_score"])
            for partition, pool, distributions in (("train", train_pool, train_probabilities), ("test", test_ids, test_probabilities)):
                ensemble = rows[label, partition]
                probabilities = np.asarray(distributions)
                weights = None if label == "avg" else probabilities.max(axis=2) * np.asarray(base_weights)[:, None]
                expected_mean = probabilities.mean(axis=0) if weights is None else (
                    np.sum(probabilities * weights[:, :, None], axis=0) / np.sum(weights, axis=0)[:, None]
                )
                order = {sample: index for index, sample in enumerate(pool)}
                indices = ensemble["sample_indices"]
                assert set(indices) == set(pool) and len(indices) == ensemble["n_samples"]
                expected_mean = expected_mean[[order[index] for index in indices]]
                np.testing.assert_allclose(ensemble["y_proba"], expected_mean, atol=1e-14, rtol=1e-14)
                np.testing.assert_array_equal(ensemble["y_pred"], expected_mean.argmax(axis=1))
        assert set(sample_ids.values()).isdisjoint(rows["final", "test"]["metadata"]["physical_sample_id"])
    assert calls == _expected_vote_calls(5, fit_rows=108, validation_rows=36, folds_vote=True)


def test_real_native_vote_preserves_all_fold_and_final_arrays_without_extra_fits(tmp_path, monkeypatch):
    import copy
    import json
    import sys
    from pathlib import Path

    from sklearn.neighbors import KNeighborsClassifier

    from nirs4all.data.config import DatasetConfigs
    from nirs4all.pipeline.dagml import run_paths
    from nirs4all.pipeline.dagml.native_results import read_native_results, write_native_results
    from nirs4all.pipeline.dagml.run_paths import _run_repetition
    from tests.integration.parity import cases_aggregation_reps  # noqa: F401 - register the immutable corpus cases
    from tests.integration.parity._datasets import dataset_path
    from tests.integration.parity._registry import all_cases

    case = next(case for case in all_cases() if case.name == "aggregation_classification_vote")
    configs = DatasetConfigs(dataset_path(case.dataset_key), **case.dataset_kwargs)
    path = Path(__file__).parent / "fixtures" / "native_vote_reference.json"
    reference = json.loads(path.read_text(encoding="utf-8"))
    calls = _count_vote_calls(monkeypatch, KNeighborsClassifier)
    original_run = run_paths.run_cv_refit_lane  # both the host lane and the Methods lane, which this recipe takes
    native_scores = []

    def capture_run(**kwargs):
        outcome = original_run(**kwargs)
        native_scores.append(copy.deepcopy(outcome["scores"]))
        return outcome

    monkeypatch.setattr(run_paths, "run_cv_refit_lane", capture_run)
    native = _run_repetition(case.pipeline, configs.get_dataset_at(0), "", "", sys.executable,
                                      tmp_path / "native", "balanced_accuracy", "classification")
    # E06 has 48 calibration specimens and 12 external specimens, each scanned three times.
    # Each CV fit sees 32 specimens. Only REFIT sees all 48. Evidence must not refit.
    assert calls == _expected_vote_calls(3, fit_rows=96, validation_rows=48)
    assert native.best_score == pytest.approx(reference["scores"]["best_score"], abs=1e-12)
    assert native.best_accuracy == reference["scores"]["best_accuracy"]
    assert native.cv_best_score == reference["scores"]["cv_best_score"]
    assert native._dagml_score_set == native_scores[0]
    native_test_ensembles = {
        report["fold_id"]: report["metrics"]["balanced_accuracy"]
        for report in native_scores[0]["reports"]
        if report["partition"] == "test" and report.get("fold_id") in {"avg", "w_avg"}
    }
    assert set(native_test_ensembles) == {"avg", "w_avg"}
    expected = {(str(row["fold_id"]), row["partition"]): row for row in reference["rows"]}
    normalized = np.asarray([
        report["metrics"]["balanced_accuracy"]
        for report in native_scores[0]["reports"]
        if report["partition"] == "validation" and report.get("fold_id") in {"fold0", "fold1", "fold2"}
    ])
    np.testing.assert_allclose(normalized / normalized.sum(), reference["fold_weights"], atol=1e-14, rtol=1e-14)
    observed = {(str(row["fold_id"]), row["partition"]): row for row in native.predictions.iter_entries()}
    expected_native_keys = {
        (fold_id, partition)
        for fold_id, partition in (
            ("0", "val"), ("1", "val"), ("2", "val"), ("avg", "val"),
            ("0", "test"), ("1", "test"), ("2", "test"), ("avg", "test"), ("w_avg", "test"),
            ("final", "train"), ("final", "test"),
            ("0_agg", "val"), ("1_agg", "val"), ("2_agg", "val"), ("avg_agg", "val"),
            ("0_agg", "test"), ("1_agg", "test"), ("2_agg", "test"), ("avg_agg", "test"), ("w_avg_agg", "test"),
            ("final_agg", "train"), ("final_agg", "test"),
        )
    }
    # Keep numbered and ensemble training results and their repetition-level views.
    native_train_keys = {
        (fold_id, "train")
        for fold_id in ("0", "1", "2", "avg", "w_avg", "0_agg", "1_agg", "2_agg", "avg_agg", "w_avg_agg")
    }
    native_weighted_oof_keys = {("w_avg", "val"), ("w_avg_agg", "val")}
    assert set(observed) == expected_native_keys | native_train_keys | native_weighted_oof_keys
    for fold_id, score in native_test_ensembles.items():
        assert observed[(fold_id, "test")]["test_score"] == pytest.approx(score)
    assert set(expected) == set(observed)
    for key, row in observed.items():
        historic = expected[key]
        assert row["n_samples"] == historic["n_samples"]
        reference_indices = historic.get("sample_indices")
        row_indices = row.get("sample_indices")
        positions = {
            sample: index
            for index, sample in enumerate(reference_indices if reference_indices is not None else [])
        }
        order = [positions[sample] for sample in row_indices] if positions and row_indices is not None else slice(None)
        np.testing.assert_array_equal(row["y_pred"], np.asarray(historic["y_pred"]).ravel()[order], err_msg=str(key))
        np.testing.assert_array_equal(row["y_true"], np.asarray(historic["y_true"]).ravel()[order], err_msg=str(key))
        expected_proba = np.asarray(historic["y_proba"])[order]
        assert row["result_metadata"]["class_labels"] == [0.0, 1.0, 2.0]
        assert expected_proba.shape == row["y_proba"].shape
        np.testing.assert_allclose(row["y_proba"], expected_proba, atol=1e-14, rtol=1e-14, err_msg=str(key))
        if key[0].endswith("_agg"):
            evidence = row["result_metadata"]["aggregate_evidence"]
            original = observed[(key[0].removesuffix("_agg"), key[1])]
            assert evidence["selection_score"] is False and evidence["source_prediction_id"] == original["id"]
            groups = np.asarray(original["metadata"]["sample_id"])
            means = np.asarray([original["y_proba"][groups == group].mean(axis=0) for group in np.unique(groups)])
            np.testing.assert_allclose(row["y_proba"], means, atol=1e-14, rtol=1e-14)
        else:
            assert set(reference_indices) == set(row_indices)
            score_key = row["result_metadata"]["dagml_projection"]["score_provenance"][key[1]]
            native_partition = {"val": "validation", "train": "final" if key[0] == "final" else "train", "test": "test"}[key[1]]
            owner_fold = None if key[0] == "final" else f"fold{key[0]}" if key[0].isdigit() else key[0]
            assert score_key["partition"] == native_partition and score_key["fold_id"] == owner_fold
            owner, = [block for frame in native._dagml_node_results for block in frame.get("classification_probabilities", [])
                      if block["partition"] == native_partition and block["fold_id"] == owner_fold
                      and block["producer_node"] == score_key["producer_node"] and block["producer_port"] == score_key["producer_port"]]
            assert list(row["metadata"]["physical_sample_id"]) == owner["sample_ids"]
            np.testing.assert_array_equal(row["y_proba"], owner["values"])
    stored = write_native_results(native, native._dagml_score_set, tmp_path / "stored")
    reloaded = read_native_results(stored)
    assert reloaded["score_set"] == native_scores[0]
    cold = {(str(row["fold_id"]), row["partition"]): row for row in reloaded["predictions"].iter_entries()}
    assert set(cold) == set(observed)
    for key, row in cold.items():
        for field in ("sample_indices", "y_pred", "y_true", "y_proba"):
            np.testing.assert_array_equal(row[field], observed[key][field], err_msg=f"{key} {field}")
    assert calls == _expected_vote_calls(3, fit_rows=96, validation_rows=48)


def test_vote_projection_preserves_native_score_aliases_and_their_population():
    rows = {"a": 4, "b": 7, "c": 2}
    identity = IdentityMap("test", (), rows, {row: name for name, row in rows.items()})
    labels = [2.0, 0.0]
    scores = {"accuracy": 0.5, "accuracy:y": 0.5, "balanced_accuracy": 0.5, "balanced_accuracy:y": 0.5}
    def report(partition, fold, metrics):
        return {"producer_node": "model", "variant_id": "variant:base", "partition": partition,
                "fold_id": fold, "level": "sample", "metrics": metrics}

    reports = [
        report("validation", "fold0", {"accuracy": 1.0}),
        report("validation", "avg", {"accuracy": 1.0}),
        report("test", "fold0", {"accuracy": 2 / 3, "accuracy:y": 2 / 3}),
        report("test", "avg", scores),
    ]

    def frame(fold, ids, predicted, evidence_ids, probabilities):
        scope = {"producer_node": "model", "partition": "test", "fold_id": fold}
        units = [{"level": "sample", "id": sample} for sample in ids]
        block = {**scope, "target_names": ["y"], "values": [[value] for value in predicted]}
        evidence = _probability_block({**scope, "sample_ids": evidence_ids}, FittedClassifier(), probabilities)
        target = {"unit_ids": units, "level": "sample", "target_names": ["y"], "values": [[2.0] for _ in ids]}
        result = {"regression_targets": [target], "classification_probabilities": [evidence]}
        if fold == "avg":
            result["aggregated_predictions"] = [{**block, "unit_ids": units, "level": "sample"}]
        else:
            result["predictions"] = [{**block, "sample_ids": ids}]
        return result

    # The DAG ensemble scored a different subset. Its measured decisions
    # can differ from the most probable class and must not be reconstructed.
    frames = [
        frame("fold0", ["a", "b", "c"], [2., 0., 2.], ["b", "c", "a"], [[.8, .2], [.2, .8], [.1, .9]]),
        frame("avg", ["c", "a"], labels, ["c", "a"], [[.2, .8], [.1, .9]]),
    ]
    with _scores_to_run_result(
        {"reports": reports}, "votes", "model", metric="accuracy", task_type="binary_classification",
        producer="model", results=frames, identity=identity,
    ) as result:
        direct, = result.predictions.filter_predictions(partition="test", fold_id="0", load_arrays=True)
        ensemble, = result.predictions.filter_predictions(partition="test", fold_id="avg", load_arrays=True)

    # Test rows follow the order of the dataset: c is row 2, a is row 4 and b is row 7.
    np.testing.assert_allclose(direct["y_proba"], [[.2, .8], [.1, .9], [.8, .2]])
    assert direct["n_samples"] == 3
    np.testing.assert_array_equal(direct["sample_indices"], [2, 4, 7])
    assert direct["metadata"]["physical_sample_id"] == ["c", "a", "b"]
    assert direct["scores"]["test"] == {"accuracy": 2 / 3, "accuracy:y": 2 / 3}
    np.testing.assert_array_equal(direct["y_pred"], [2.0, 2.0, 0.0])
    assert ensemble["n_samples"] == len(ensemble["sample_indices"]) == 2
    assert ensemble["metadata"]["physical_sample_id"] == ["c", "a"]
    assert ensemble["scores"]["test"] == scores
    assert ensemble["test_score"] == 0.5
    np.testing.assert_array_equal(ensemble["y_pred"], labels)
    np.testing.assert_allclose(ensemble["y_proba"], [[0.2, 0.8], [0.1, 0.9]])
    assert ensemble["test_score"] == np.mean(ensemble["y_true"] == ensemble["y_pred"])
