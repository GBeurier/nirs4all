"""Publish target-free predictions atomically with the measured experiment."""

import hashlib
import os

import pytest
from nirs4all_core import native_workspace, open_workspace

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

    for malformed in (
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
