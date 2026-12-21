"""Classification evidence is tied to real fitted native tasks, never a refit substitute."""

from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from nirs4all.pipeline.dagml.native_vote import _ensemble_record, capture_vote_evidence, collect_vote_evidence, project_vote_evidence
from tests import _legacy_oracle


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
    resolver = SimpleNamespace(
        _dataset=SimpleNamespace(repetition="physical_sample", aggregate_method="vote"),
        partition_wire_ids=lambda part: {"train": ["a", "b", "c"], "test": ["d"]}[part],
        resolve_targets=lambda ids: {"values": [0. if identity in {"a", "b"} else 2. for identity in ids]},
    )
    indices = {"a": 1, "b": 2, "c": 8, "d": 9}
    materialized = []

    def features(ids, include_augmented, view_partition):
        assert not include_augmented
        materialized.append((ids, view_partition))
        options = {"source_masks": {"nir": np.asarray([identity != "d" for identity in ids])}} if with_options else {}
        return np.array([[indices[identity]] for identity in ids]), options

    def predict(ids, include_augmented, view_partition):
        assert view_partition in {"fold_train", "fold_validation", "predict", ""}
        return [[0. if identity in {"a", "b"} else 2.] for identity in ids]

    task = {"phase": "FIT_CV", "fold_id": "fold0", "variant_id": None, "run_id": "real-run",
            "node_plan": {"node_id": "model", "params_fingerprint": "native-params"}}
    store = {101: {"estimator": "unrelated"}}
    capture_vote_evidence(task, resolver, FittedClassifier(),
                          [{"partition": "validation", "sample_ids": ["c"], "values": [[2.]]}],
                          ["b", "a"], features, predict, store)
    records = {record["partition"]: record for record in collect_vote_evidence(store)}
    assert records["train"]["sample_ids"] == ["b", "a"]
    assert records["validation"]["sample_ids"] == ["c"]
    assert records["ensemble_train"]["sample_ids"] == ["a", "b", "c"]
    assert records["test"]["sample_ids"] == ["d"]
    np.testing.assert_allclose(records["test"]["y_proba"], [[.75, .25]] if with_options else [[.1, .9]])
    assert records["test"]["classes"] == [0., 2.]
    assert all(record["training_performed_for_evidence"] is False for record in records.values())
    assert 101 in store and [partition for _, partition in materialized] == ["fold_validation", "fold_train", "", "predict"]


def _record(classes, proba, pred=2.):
    return {"node_id": "model", "variant_id": None, "phase": "FIT_CV", "fold_id": "fold0",
            "partition": "test", "sample_ids": ["sample"], "classes": classes,
            "y_true": [2.], "y_pred": [pred], "y_proba": proba}


def test_fold_probability_alignment_uses_class_identity_not_column_position():
    first = _record([0., 2.], [[.1, .9]])
    second = _record([0., 1., 2.], [[.1, .8, .1]], 1.)
    result = _ensemble_record([first, second], None, np.array([0., 1., 2.]), oof=False)
    np.testing.assert_allclose(result["y_proba"], [[.1, .4, .5]])
    assert result["y_pred"] == [2.]
    assert result["sample_ids"] == ["sample"]


def test_hard_vote_does_not_invent_probabilities():
    records = [_record([0., 2.], None, label) for label in (2., 0., 2.)]
    result = _ensemble_record(records, None, np.array([0., 2.]), oof=False)
    assert result["y_pred"] == [2.]
    assert result["y_proba"] is None


def test_probability_ensemble_refuses_misaligned_sample_or_target_identity():
    first = _record([0., 2.], [[.1, .9]])
    second = {**first, "sample_ids": ["different"]}
    with pytest.raises(ValueError, match="identities"):
        _ensemble_record([first, second], None, np.array([0., 2.]), oof=False)


def test_projection_refuses_evidence_disagreeing_with_native_block():
    record = {**_record([0., 2.], [[.1, .9]]), "phase": "REFIT", "fold_id": None}
    entry = {"fold_id": "final", "partition": "test", "sample_indices": [4], "y_true": [2.], "y_pred": [0.]}
    result = SimpleNamespace(predictions=SimpleNamespace(iter_entries=lambda: [entry]))
    with pytest.raises(ValueError, match="disagrees"):
        project_vote_evidence(result, [record], SimpleNamespace(to_int=lambda _: 4))


def test_subprocess_sidecar_stays_out_of_protocol_and_is_drained_once(tmp_path):
    import io
    import json

    from nirs4all.pipeline.dagml.process_adapter import _capture_vote_sidecar, run_jsonl_loop

    task = {"node_plan": {"node_id": "model"}, "phase": "FIT_CV", "fold_id": "fold0"}
    record = _record([0., 2.], [[.1, .9]])
    store = {("classification_evidence", "model", None, "FIT_CV", "fold0"): [record], 7: "artifact"}
    capture = tmp_path / "capture.jsonl"

    def handler(current):
        _capture_vote_sidecar(current, store, str(capture))
        return {"node_id": "model", "predictions": []}

    output = io.StringIO()
    run_jsonl_loop(io.StringIO(json.dumps({"type": "task", "task": task}) + "\n"), output, handler)
    assert json.loads(output.getvalue())["type"] == "result"
    assert "classification_evidence" not in output.getvalue()
    assert json.loads(capture.read_text())["records"] == [record]
    _capture_vote_sidecar(task, store, str(capture))
    assert len(capture.read_text().splitlines()) == 1
    assert store == {7: "artifact"}


@pytest.mark.parametrize("version", [1, 2])
def test_subprocess_router_separates_host_evidence_from_native_results(tmp_path, monkeypatch, version):
    import json

    from nirs4all.pipeline.dagml import cli_runner, in_process_runner

    record = _record([0., 2.], [[.1, .9]])
    native = {"node_id": "model", "predictions": []}
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "0")
    cli = tmp_path / "cli"
    cli.touch()
    (tmp_path / "bundle.json").write_text(json.dumps({"scores": {"reports": []}}))
    monkeypatch.setattr(cli_runner, "run_cv_refit_bundle", lambda **kwargs: {
        "returncode": 0, "results": [native, {"type": "nirs4all_classification_evidence", "schema_version": version, "records": [record]}],
    })
    kwargs = {"dsl": {}, "envelope": {}, "graph": {}, "dataset_path": "", "workdir": tmp_path, "dagml_cli": str(cli), "venv_python": "unused"}
    if version != 1:
        with pytest.raises(ValueError, match="invalid classification evidence sidecar"):
            in_process_runner.run_cv_refit_bundle_router(**kwargs)
    else:
        outcome = in_process_runner.run_cv_refit_bundle_router(**kwargs)
        assert outcome["results"] == [native]
        assert outcome["classification_evidence"] == [record]
        assert outcome["scores"] == {"reports": []}


def test_overlapping_validation_keeps_native_oof_ids_and_scores_after_reload(tmp_path):
    import sys

    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import ShuffleSplit

    from nirs4all.pipeline.dagml.native_results import read_native_results, write_native_results
    from nirs4all.pipeline.dagml.run_paths import _run_repetition
    from tests.integration.parity import cases_aggregation_reps  # noqa: F401 - register the immutable corpus cases
    from tests.integration.parity._conformance_helpers import make_dataset
    from tests.integration.parity._registry import all_cases

    case = next(case for case in all_cases() if case.name == "aggregation_classification_vote")
    pipeline = list(case.pipeline)
    pipeline[1] = ShuffleSplit(n_splits=5, test_size=0.25, random_state=42)
    native = _run_repetition(pipeline, make_dataset(case).get_dataset_at(0), "", "", sys.executable,
                                      tmp_path / "native", "balanced_accuracy", "classification")
    run_dir = write_native_results(native, native._dagml_score_set, tmp_path / "stored")
    restored = read_native_results(run_dir)
    for predictions in (native.predictions, restored["predictions"]):
        rows = {(str(row["fold_id"]), row["partition"]): row for row in predictions.iter_entries()}
        validation = [rows[str(fold), "val"] for fold in range(5)]
        targets = {sample: target for row in validation for sample, target in zip(row["metadata"]["physical_sample_id"], row["y_true"], strict=True)}
        assert sum(len(row["y_true"]) for row in validation) > len(targets)
        assert all(len(row["y_proba"]) == len(row["y_true"]) for row in validation)
        provenance = rows["avg", "val"]["result_metadata"]["dagml_projection"]["score_provenance"]
        assert provenance["val"]["aggregation"] == "oof_prediction_per_sample"
        for label in ("avg", "w_avg"):
            row = rows[label, "val"]
            ids = row["metadata"]["physical_sample_id"]
            assert row["n_samples"] == len(row["sample_indices"]) == len(ids) == len(targets)
            assert set(ids) == targets.keys()
            np.testing.assert_array_equal(row["y_true"], [targets[sample] for sample in ids])
            assert row.get("y_proba") is None or np.size(row["y_proba"]) == 0
            assert balanced_accuracy_score(row["y_true"], row["y_pred"]) == pytest.approx(row["val_score"])
            for partition in ("train", "test"):
                ensemble = rows[label, partition]
                assert len(ensemble["y_proba"]) == len(ensemble["y_pred"]) == ensemble["n_samples"] > 0
        assert set(targets).isdisjoint(rows["final", "test"]["metadata"]["physical_sample_id"])


def test_real_native_vote_preserves_all_fold_and_final_arrays_without_extra_fits(tmp_path, monkeypatch):
    import copy
    import sys

    from sklearn.neighbors import KNeighborsClassifier

    from nirs4all.pipeline.dagml import run_paths
    from nirs4all.pipeline.dagml.run_paths import _run_repetition
    from tests.integration.parity import cases_aggregation_reps  # noqa: F401 - register the immutable corpus cases
    from tests.integration.parity._conformance_helpers import make_dataset
    from tests.integration.parity._registry import all_cases

    case = next(case for case in all_cases() if case.name == "aggregation_classification_vote")
    configs = make_dataset(case)
    legacy = _legacy_oracle.run(case.pipeline, configs, engine="legacy", verbose=0, save_charts=False, workspace_path=tmp_path / "oracle")
    native_fits = []
    original_fit = KNeighborsClassifier.fit
    original_run = run_paths.run_cv_refit_bundle
    native_scores = []

    def capture_run(**kwargs):
        outcome = original_run(**kwargs)
        native_scores.append(copy.deepcopy(outcome["scores"]))
        return outcome

    def counted_fit(self, x, y):
        native_fits.append(len(x))
        return original_fit(self, x, y)

    monkeypatch.setattr(KNeighborsClassifier, "fit", counted_fit)
    monkeypatch.setattr(run_paths, "run_cv_refit_bundle", capture_run)
    native = _run_repetition(case.pipeline, configs.get_dataset_at(0), "", "", sys.executable,
                                      tmp_path / "native", "balanced_accuracy", "classification")
    # E06 has 48 calibration specimens and 12 external specimens, each scanned three times.
    # Each CV fit sees 32 specimens. Only REFIT sees all 48. Evidence must not refit.
    assert native_fits == [32 * 3] * 3 + [48 * 3]
    assert native.best_score == pytest.approx(legacy.best_score, abs=1e-12)
    assert native.best_accuracy == legacy.best_accuracy
    assert native.cv_best_score == legacy.cv_best_score
    assert native._dagml_score_set == native_scores[0]
    native_test_ensembles = {
        report["fold_id"]: report["metrics"]["balanced_accuracy"]
        for report in native_scores[0]["reports"]
        if report["partition"] == "test" and report.get("fold_id") in {"avg", "w_avg"}
    }
    assert set(native_test_ensembles) == {"avg", "w_avg"}
    expected = {(str(row["fold_id"]), row["partition"]): row for row in legacy.predictions.iter_entries()}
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
    # The native CV training surface now includes fold-train and both train
    # ensembles. Legacy omits these for this repetition pipeline, but every
    # legacy row must retain the same classification presentation.
    native_train_keys = {
        (fold_id, "train")
        for fold_id in ("0", "1", "2", "avg", "w_avg", "0_agg", "1_agg", "2_agg", "avg_agg", "w_avg_agg")
    }
    native_weighted_oof_keys = {("w_avg", "val"), ("w_avg_agg", "val")}
    assert set(observed) == expected_native_keys | native_train_keys | native_weighted_oof_keys
    for fold_id, score in native_test_ensembles.items():
        assert observed[(fold_id, "test")]["test_score"] == pytest.approx(score)
    for key, row in observed.items():
        if key not in expected:
            assert row["n_samples"] > 0
            assert len(row["y_pred"]) == row["n_samples"]
            continue
        reference = expected[key]
        assert row["n_samples"] == reference["n_samples"]
        reference_indices = reference.get("sample_indices")
        row_indices = row.get("sample_indices")
        positions = {
            sample: index
            for index, sample in enumerate(reference_indices if reference_indices is not None else [])
        }
        order = [positions[sample] for sample in row_indices] if positions and row_indices is not None else slice(None)
        np.testing.assert_array_equal(row["y_pred"], np.asarray(reference["y_pred"]).ravel()[order], err_msg=str(key))
        np.testing.assert_array_equal(row["y_true"], np.asarray(reference["y_true"]).ravel()[order], err_msg=str(key))
        expected_proba = np.asarray(reference["y_proba"])[order]
        if expected_proba.shape[1] < row["y_proba"].shape[1]:
            expected_proba = np.pad(expected_proba, ((0, 0), (0, row["y_proba"].shape[1] - expected_proba.shape[1])))
        np.testing.assert_allclose(row["y_proba"], expected_proba, atol=1e-14, rtol=1e-14, err_msg=str(key))
        if key[0].endswith("_agg"):
            assert row["result_metadata"]["aggregate_evidence"]["selection_score"] is False
        else:
            assert row["result_metadata"]["classification_evidence"]["training_performed_for_evidence"] is False
            assert row["metadata"]["physical_sample_id"] == row["result_metadata"]["classification_evidence"]["sample_ids"]


def test_vote_projection_preserves_native_score_aliases_and_their_population():
    identity = SimpleNamespace(to_int={"a": 4, "b": 7, "c": 2}.__getitem__)
    labels = [2.0, 0.0]
    scores = {"accuracy": 0.5, "accuracy:y": 0.5, "balanced_accuracy": 0.5, "balanced_accuracy:y": 0.5}
    records = [{
        **_record([0.0, 2.0], [[0.8, 0.2], [0.2, 0.8], [0.1, 0.9]]),
        "sample_ids": ["b", "c", "a"],
        "y_true": [2.0, 2.0, 2.0],
        "y_pred": [0.0, 2.0, 2.0],
    }]
    direct = {
        "fold_id": "0", "partition": "test", "sample_indices": [4, 7, 2],
        "y_true": [2.0, 2.0, 2.0], "y_pred": [2.0, 0.0, 2.0], "n_samples": 3,
        "metric": "accuracy", "test_score": 2 / 3,
        "scores": {"test": {"accuracy": 2 / 3, "accuracy:y": 2 / 3}},
        "metadata": {"physical_sample_id": ["a", "b", "c"]},
        "result_metadata": {"dagml_projection": {"score_provenance": {"test": {"fold_id": "fold0"}}}},
    }
    # The independent DAG ensemble owns a two-observation subset. The
    # probability presentation prefers class 2 for both rows, but those
    # labels are not what the DAG measured.
    ensemble = {
        **direct, "fold_id": "avg", "sample_indices": [2, 4], "n_samples": 2,
        "y_true": [2.0, 2.0], "y_pred": labels, "test_score": scores["accuracy"], "scores": {"test": scores.copy()},
        "metadata": {"physical_sample_id": ["c", "a"]},
        "result_metadata": {"dagml_projection": {"score_provenance": {"test": {"fold_id": "avg"}}}},
    }
    validation = {"fold_id": "0", "partition": "val", "val_score": 1.0}
    result = SimpleNamespace(predictions=SimpleNamespace(iter_entries=lambda: [validation, direct, ensemble]))

    project_vote_evidence(result, records, identity)

    assert direct["n_samples"] == len(direct["sample_indices"]) == 3
    assert direct["metadata"]["physical_sample_id"] == ["a", "b", "c"]
    assert direct["scores"]["test"] == {"accuracy": 2 / 3, "accuracy:y": 2 / 3}
    np.testing.assert_array_equal(direct["y_pred"], [2.0, 0.0, 2.0])
    assert ensemble["n_samples"] == len(ensemble["sample_indices"]) == 2
    assert ensemble["metadata"]["physical_sample_id"] == ["c", "a"]
    assert ensemble["scores"]["test"] == scores
    assert ensemble["test_score"] == 0.5
    np.testing.assert_array_equal(ensemble["y_pred"], labels)
    np.testing.assert_allclose(ensemble["y_proba"], [[0.2, 0.8], [0.1, 0.9]])
    assert ensemble["test_score"] == np.mean(ensemble["y_true"] == ensemble["y_pred"])
