"""Publish target-free predictions atomically with the measured experiment."""

import copy
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest
from nirs4all_core import native_workspace, open_workspace, save_experiment

pytestmark = pytest.mark.skipif(
    not os.environ.get("NIRS4ALL_CORE_CLI"), reason="native CLI required"
)


@pytest.fixture(scope="module", params=[False, True], ids=["results-only", "retained"])
def experiment(request, tmp_path_factory):
    sdk = pytest.importorskip("nirs4all")
    np = pytest.importorskip("numpy")
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold

    root = tmp_path_factory.mktemp("unscored-experiment")
    original, artifact = root / "original", root / "experiment"
    native_workspace(original, "create", project_id="unscored-original")
    rng = np.random.default_rng(42)
    X = rng.normal(size=(24, 3)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] ** 2).astype(np.float32)
    inference = np.array([[2.0, -0.5, 1.0], [-4.0, 0.25, 3.0]], dtype=np.float32)
    points = Ridge().fit(X[:18], y[:18]).predict(inference).reshape(-1, 1).tolist()
    with sdk.run(
        [KFold(3), Ridge()],
        (X, y, {"train": 18}),
        workspace_path=original,
        engine="dag-ml",
        save_artifacts=request.param,
        save_charts=False,
        verbose=0,
    ):
        (entry,) = native_workspace(original, "list", read_only=True)["result"]["runs"]
    run_id = entry["run_id"]
    assert entry["model_retained"] is request.param
    native_workspace(
        original, "export_run", read_only=True, run_id=run_id, destination=str(artifact)
    )
    measured = native_workspace(original, "query", read_only=True, run_id=run_id)[
        "result"
    ]["predictions"]
    summaries = native_workspace(
        original, "query_score_summaries", read_only=True, run_id=run_id
    )["result"]
    (refit,) = [
        row
        for row in measured
        if row["partition"] == "train" and row["fold_id"] == "final"
    ]
    report = refit["score_links"]["train"]["report"]
    assert report["partition"] == "final" and summaries[0]["cv_fold_count"] == 3
    return {
        "artifact": str(artifact),
        "run_id": run_id,
        "digest": hashlib.sha256(
            (artifact / "experiment.json").read_bytes()
        ).hexdigest(),
        "retained": request.param,
        "measured": measured,
        "summaries": summaries,
        "observed_id": next(
            sample
            for row in measured
            if row["fold_id"] == "0" and row["partition"] == "test"
            for sample in row["sample_ids"]
        ),
        "supplement": {
            "prediction_id": "unscored.fixture",
            "producer_node": report["producer_node"],
            "producer_port": report.get("producer_port"),
            "prediction": {
                "schema_version": 1,
                "points": points,
                "sample_labels": ["lot.Z", "Thé vert n° 8"],
                "target_names": refit["target_names"],
            },
        },
        "variant_id": refit["variant_id"],
    }


def _project(tmp_path):
    project = tmp_path / "workspace"
    native_workspace(project, "create", project_id="unscored")
    return project


def _list(project):
    return native_workspace(project, "list", read_only=True)


def _import(project, experiment, supplement, *, revision=0, **preconditions):
    operation = (
        "import_host_experiment" if experiment["retained"] else "import_experiment"
    )
    workspace_id = _list(project)["workspace_id"]
    preconditions.setdefault("expected_workspace_id", workspace_id)
    if experiment["retained"]:
        preconditions.setdefault("workspace_id", workspace_id)
    return native_workspace(
        project,
        operation,
        artifact=experiment["artifact"],
        companion={
            "profile": "fixture.unscored.v1",
            "record_id": "companion",
            "fingerprint": "companion",
            "payload_json": "{}",
            "references": [
                {
                    "kind": "run",
                    "run_id": experiment["run_id"],
                    "sha256": experiment["digest"],
                }
            ],
        },
        unscored_prediction=supplement,
        expected_revision=revision,
        **preconditions,
    )


def test_atomic_import_keeps_unscored_prediction_separate_from_measurements(
    tmp_path, experiment
):
    project = _project(tmp_path)
    supplement = experiment["supplement"]
    result = _import(project, experiment, supplement)
    assert result["revision"] == 1
    listing = _list(project)
    assert listing["revision"] == 1
    (entry,) = listing["result"]["runs"]
    assert entry["sha256"] == experiment["digest"]
    assert entry["model_retained"] is experiment["retained"]
    (stored,) = listing["result"]["predictions"]
    assert len(listing["result"]["records"]) == 1
    assert stored["validation_level"] == "host_declared"
    assert stored["sample_count"] == 2
    assert _import(project, experiment, supplement, revision=1)["revision"] == 1
    assert _list(project) == listing

    prediction_id = supplement["prediction_id"]
    link = {
        "run_id": experiment["run_id"],
        "sha256": experiment["digest"],
        "variant_id": experiment["variant_id"],
        "producer_node": supplement["producer_node"],
        "producer_port": supplement["producer_port"],
    }
    assert stored["prediction_id"] == prediction_id
    assert stored["experiment_output"] == link
    backup = tmp_path / "backup"
    native_workspace(project, "backup", read_only=True, destination=str(backup))
    read = native_workspace(
        backup, "read_prediction", prediction_id=prediction_id, read_only=True
    )["result"]
    assert read["experiment_output"] == link
    with open_workspace(backup) as reopened:
        assert reopened.read_prediction(prediction_id) == read
    assert "source_run" not in read
    assert read["intervals"] == []
    for key, expected in supplement["prediction"].items():
        assert read["prediction"][key] == expected
    assert read["prediction"].get("calibration") is None
    assert "y_true" not in read["prediction"]
    assert "score_links" not in read and "scores" not in read
    assert (
        native_workspace(backup, "query", read_only=True, run_id=experiment["run_id"])[
            "result"
        ]["predictions"]
        == experiment["measured"]
    )
    assert (
        native_workspace(
            backup, "query_score_summaries", read_only=True, run_id=experiment["run_id"]
        )["result"]
        == experiment["summaries"]
    )
    assert (
        native_workspace(
            backup,
            "query_predictions",
            read_only=True,
            run_ids=[experiment["run_id"]],
            limit=10_000,
            filters={"sample_id": supplement["prediction"]["sample_labels"][0]},
        )["result"]["rows"]
        == []
    )


def test_atomic_import_refuses_invalid_unscored_binding_and_rolls_back(
    tmp_path, experiment
):
    project = _project(tmp_path)
    supplement = experiment["supplement"]
    points = supplement["prediction"]
    before = _list(project)
    with pytest.raises(RuntimeError, match="workspace_identity_mismatch"):
        _import(
            project, experiment, supplement, expected_workspace_id="different-project"
        )
    assert _list(project) == before


    objects = set((project / "objects").iterdir())
    for malformed in (
        {**supplement, "profile": "unknown"},
        {**supplement, "producer_node": "other:model"},
        {**supplement, "producer_port": "other:port"},
        {**supplement, "prediction": {**points, "target_names": ["other-target"]}},
        {
            **supplement,
            "prediction": {
                **points,
                "sample_labels": [experiment["observed_id"], "unseen"],
            },
        },
        {
            **supplement,
            "prediction": {**points, "sample_labels": ["duplicate", "duplicate"]},
        },
    ):
        with pytest.raises(RuntimeError) as error:
            _import(project, experiment, malformed)
        assert "unknown field `unscored_prediction`" not in str(error.value)
        assert _list(project) == before
        assert set((project / "objects").iterdir()) == objects

    prediction_id = supplement["prediction_id"]
    native_workspace(
        project,
        "append_prediction",
        prediction_id=prediction_id,
        prediction={"schema_version": 1, "points": [[99.0]]},
    )
    before = _list(project)
    with pytest.raises(RuntimeError, match="identity_conflict"):
        _import(project, experiment, supplement, revision=before["revision"])
    assert _list(project) == before
    assert before["result"]["runs"] == [] and "records" not in before["result"]
    with open_workspace(project) as reopened:
        assert reopened.records("fixture.unscored.v1") == []
    existing = native_workspace(
        project, "read_prediction", read_only=True, prediction_id=prediction_id
    )["result"]
    assert existing["prediction"]["points"] == [[99.0]]
    assert "experiment_output" not in existing
    with pytest.raises(RuntimeError, match="unknown field `experiment_output`"):
        native_workspace(
            project,
            "append_prediction",
            prediction_id="forged.output",
            prediction=points,
            experiment_output={
                "run_id": experiment["run_id"],
                "sha256": experiment["digest"],
            },
        )
    assert _list(project) == before


@pytest.mark.parametrize("initially_bound", [False, True])
def test_unscored_cannot_be_attached_or_rebound_after_import(
    tmp_path, experiment, initially_bound
):
    project = _project(tmp_path)
    supplement = experiment["supplement"]
    _import(project, experiment, supplement if initially_bound else None)
    before = _list(project)
    late = {**supplement, "prediction_id": "unscored.late"}
    with pytest.raises(RuntimeError, match="unscored_prediction_requires_initial_import"):
        _import(project, experiment, late, revision=before["revision"])
    assert _list(project) == before

    if initially_bound:
        changed = copy.deepcopy(supplement)
        changed["prediction"]["points"][0][0] += 1.0
        with pytest.raises(RuntimeError, match="identity_conflict"):
            _import(project, experiment, changed, revision=before["revision"])
        assert _list(project) == before


def _rewrite_experiment(tmp_path, experiment, view):
    import dag_ml

    triple = tmp_path / "results"
    triple.mkdir()
    dag_ml.write_native_results_v2(
        triple, view["manifest"], view["score_set"], view["predictions"]
    )
    artifact = tmp_path / "rewritten"
    save_experiment(
        triple, artifact, run_id=experiment["run_id"], winner_variant_id=experiment["variant_id"]
    )
    if experiment["retained"]:
        shutil.copyfile(Path(experiment["artifact"]) / "host_state", artifact / "host_state")
    return {
        **experiment,
        "artifact": str(artifact),
        "digest": hashlib.sha256((artifact / "experiment.json").read_bytes()).hexdigest(),
    }


def _without_measurement_arrays(row):
    row["arrays_present"] = False
    for field in ("y_true", "y_pred", "y_proba", "y_true_shape", "y_pred_shape", "y_proba_shape",
                  "sample_ids", "sample_indices", "weights"):
        row[field] = []


@pytest.mark.parametrize(
    ("fold", "omit_row", "refusal"),
    [
        ("final", False, "unscored_prediction_measurement_ids_required"),
        ("0", False, "unscored_prediction_measurement_ids_required"),
        ("0", True, "unscored_prediction_measurement_ids_required"),
        ("final", True, "unscored_prediction_producer_mismatch"),
    ],
)
def test_unscored_requires_array_coverage_of_linked_measurements(
    tmp_path, experiment, fold, omit_row, refusal
):
    view = json.loads((Path(experiment["artifact"]) / "result_view.json").read_bytes())
    (row,) = [
        row for row in view["predictions"]
        if row["partition"] == "train" and row["fold_id"] == fold
    ]
    assert any(row["arrays_present"] and row["partition"] == "test" and row["fold_id"] == "final"
               for row in view["predictions"])
    if omit_row:
        view["predictions"].remove(row)
    else:
        _without_measurement_arrays(row)
    changed = _rewrite_experiment(tmp_path, experiment, view)
    project = _project(tmp_path)
    before = _list(project)
    with pytest.raises(RuntimeError, match=refusal):
        _import(project, changed, changed["supplement"])
    assert _list(project) == before


@pytest.mark.parametrize(
    "scope", [{"producer_node": "model:other"}, {"producer_port": "other:port"}, None],
    ids=["other-producer", "other-port", "other-score-only-producer"],
)
def test_unscored_checks_other_output_identities_when_present(tmp_path, experiment, scope):
    view = json.loads((Path(experiment["artifact"]) / "result_view.json").read_bytes())
    (test,) = [
        row for row in view["predictions"]
        if row["partition"] == "test" and row["fold_id"] == "final"
    ]
    row = copy.deepcopy(test)
    key = row["score_links"]["test"]["report"]
    (report,) = [
        report for report in view["score_set"]["reports"]
        if all(report.get(name) == value for name, value in key.items())
    ]
    replacement = scope or {"producer_node": "model:score-only"}
    row["score_links"] = {"test": {"purpose": "measurement", "report": {**key, **replacement}}}
    row["scores"] = {"test": row["scores"]["test"]}
    row["train_score"] = row["val_score"] = None
    if scope is None:
        _without_measurement_arrays(row)
    else:
        row["sample_ids"][0] = experiment["supplement"]["prediction"]["sample_labels"][0]
    view["predictions"].append(row)
    scores = view["score_set"]
    scores["reports"].append({**report, **replacement, "prediction_id": "pred:extra:measurement"})
    canonical = json.dumps(scores, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    view["manifest"]["score_set_hash"] = hashlib.sha256(canonical.encode()).hexdigest()
    changed = _rewrite_experiment(tmp_path, experiment, view)
    project = _project(tmp_path)
    if scope is None:
        assert _import(project, changed, changed["supplement"])["revision"] == 1
    else:
        before = _list(project)
        with pytest.raises(RuntimeError, match="unscored_prediction_sample_overlap"):
            _import(project, changed, changed["supplement"])
        assert _list(project) == before


def _run_without_final_training_row(root, *, stack=True, test_rows=False, splits=3):
    """Export a stack, whose refit DAG-ML does not score on the training rows, or a Ridge without a refit."""
    import nirs4all as sdk
    import numpy as np
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold, ShuffleSplit

    root.mkdir()
    rng = np.random.default_rng(42)
    X = rng.normal(size=(24, 3)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] ** 2).astype(np.float32)
    data = (X, y, {"train": 18}) if test_rows else (X, y)
    splitter = KFold(splits) if splits > 1 else ShuffleSplit(1, test_size=0.25, random_state=0)
    base = [{"branch": [[Ridge()], [Ridge(10.0)]]}, {"merge": "predictions"}] if stack else []
    steps = [splitter, *base, Ridge()]
    with sdk.run(steps, data, workspace_path=root / "original", engine="dag-ml", save_artifacts=False,
                 save_charts=False, verbose=0, refit=stack):
        (entry,) = native_workspace(root / "original", "list", read_only=True)["result"]["runs"]
    run_id, artifact = entry["run_id"], root / "experiment"
    native_workspace(root / "original", "export_run", read_only=True, run_id=run_id, destination=str(artifact))
    view = json.loads((artifact / "result_view.json").read_bytes())
    folds = [row for row in view["predictions"] if row["partition"] == "val" and row["fold_id"] == "0"]
    # The stack, or the Ridge without a refit, has no report on the final training rows.
    scored = {r["producer_node"] for r in view["score_set"]["reports"] if r["partition"] == "final"}
    (row,) = [row for row in folds if row["score_links"]["val"]["report"]["producer_node"] not in scored]
    report = row["score_links"]["val"]["report"]
    return {
        "artifact": str(artifact),
        "run_id": run_id,
        "digest": hashlib.sha256((artifact / "experiment.json").read_bytes()).hexdigest(),
        "retained": False,
        "variant_id": row["variant_id"],
        "base_nodes": sorted(scored),
        "observed_id": row["sample_ids"][0],
        "supplement": {
            "prediction_id": "unscored.stack",
            "producer_node": report["producer_node"],
            "producer_port": report.get("producer_port"),
            "prediction": {"schema_version": 1, "points": [[0.5]], "sample_labels": ["lot.Z"],
                           "target_names": row["target_names"]},
        },
    }


@pytest.mark.parametrize("case", [{"test_rows": True}, {}, {"splits": 1}], ids=["test-rows", "folds-only", "single-split"])
def test_a_stack_with_a_missing_target_is_stored(tmp_path, case):
    pytest.importorskip("nirs4all")
    experiment = _run_without_final_training_row(tmp_path / "run", **case)
    supplement, project = experiment["supplement"], _project(tmp_path)
    before = _list(project)

    def refused(value, reason):
        with pytest.raises(RuntimeError, match=reason):
            _import(project, experiment, value)
        assert _list(project) == before

    points = supplement["prediction"]
    for node in ("model:other", *experiment["base_nodes"]):
        refused({**supplement, "producer_node": node}, "unscored_prediction_producer_mismatch")
    refused({**supplement, "producer_port": "other:port"}, "unscored_prediction_producer_mismatch")
    refused({**supplement, "prediction": {**points, "sample_labels": [experiment["observed_id"]]}},
            "unscored_prediction_sample_overlap")
    refused({**supplement, "prediction": {**points, "target_names": ["other-target"]}},
            "unscored_prediction_target_mismatch")

    assert _import(project, experiment, supplement)["revision"] == 1
    (stored,) = _list(project)["result"]["predictions"]
    assert stored["experiment_output"]["producer_node"] == supplement["producer_node"]
    read = native_workspace(project, "read_prediction", read_only=True, prediction_id="unscored.stack")["result"]
    assert read["prediction"]["points"] == [[0.5]]
    assert read["prediction"]["sample_labels"] == ["lot.Z"]


def test_a_run_without_a_refit_has_no_final_output_to_store(tmp_path):
    pytest.importorskip("nirs4all")
    experiment = _run_without_final_training_row(tmp_path / "run", stack=False)
    project = _project(tmp_path)
    before = _list(project)
    with pytest.raises(RuntimeError, match="unscored_prediction_producer_mismatch"):
        _import(project, experiment, experiment["supplement"])
    assert _list(project) == before
