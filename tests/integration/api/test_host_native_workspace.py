"""Dense Python host REFIT and validation evidence in the same Core transaction."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from dag_ml import DagMlRuntimeError
from nirs4all_core import native_workspace
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Binarizer, StandardScaler

import nirs4all
from nirs4all.pipeline.dagml import host_workspace
from nirs4all.pipeline.dagml.native_workspace_projection import NativeWorkspacePublicationError
from nirs4all.pipeline.dagml.rt import RtError


def _data() -> tuple[np.ndarray, np.ndarray]:
    x = np.random.default_rng(42).standard_normal((29, 7))
    return x, x[:, 0] + x[:, 3] ** 2


@pytest.fixture(scope="module")
def host_score_run(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[nirs4all.RunResult, dict[str, Any]]]:
    project = tmp_path_factory.mktemp("host-scores") / "project"
    native_workspace(project, "create", project_id="score-evidence")
    x = np.random.default_rng(42).normal(size=(24, 3)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] ** 2).astype(np.float32)
    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
        with nirs4all.run(
            [StandardScaler(), KFold(3), Ridge()], (x, y, {"train": 18}), engine="dag-ml",
            workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
        ) as result:
            metadata, = result.per_dataset.values()
            query = native_workspace(project, "query", read_only=True, run_id=metadata["run_id"])["result"]
            assert query["score_set"] == result._dagml_score_set
            yield result, query


@pytest.fixture(scope="module")
def host_score_evidence(host_score_run: tuple[nirs4all.RunResult, dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    result, query = host_score_run
    return result.predictions.filter_predictions(load_arrays=True), query


def test_host_refuses_wrong_prediction_identity_or_ambiguous_block(host_score_run: tuple[nirs4all.RunResult, dict[str, Any]]) -> None:
    from nirs4all.pipeline.dagml.native_results import _workspace_rows

    result, query = host_score_run
    producer = query["manifest"]["host_refit"]["requirement"]["node"]
    variant = query["manifest"]["selected_variant_id"]
    frame = next(frame for frame in result._dagml_node_results if frame.get("predictions"))
    block = frame["predictions"][0]
    for field in ("prediction_id", "producer_port"):
        with patch.dict(block, {field: "unrelated"}), pytest.raises(ValueError, match="does not identify"):
            _workspace_rows(result, query["score_set"], producer, variant)
    with patch.dict(frame, {"predictions": [*frame["predictions"], block]}), pytest.raises(ValueError, match="Ambiguous"):
        _workspace_rows(result, query["score_set"], producer, variant)


def test_host_score_provenance_resolves_exact_dag_reports(
    host_score_evidence: tuple[list[dict[str, Any]], dict[str, Any]],
) -> None:
    rows, query = host_score_evidence
    reports = query["score_set"]["reports"]
    producer = query["manifest"]["host_refit"]["requirement"]["node"]
    assert {(r["producer_node"], r["producer_port"], r["level"]) for r in reports} == {(producer, "oof", "sample")}
    by_scope = {(r.get("variant_id"), r["partition"], r["fold_id"]): r for r in reports}
    assert len(by_scope) == len(reports) == 20
    assert query["manifest"]["score_links"] == "dag-ml.score-links.v1"
    stored = {(r["partition"], r["fold_id"]): r for r in query["predictions"]}
    assert len(stored) == len(query["predictions"]) == len(rows)
    dangling = []
    primary = set()
    for row in rows:
        projection = row["result_metadata"]["dagml_projection"]
        links = stored[row["partition"], row["fold_id"]]["score_links"]
        assert links.keys() == row["scores"].keys() == projection["score_provenance"].keys()
        for role, ref in projection["score_provenance"].items():
            scope = (ref["variant_id"], ref["partition"], ref["fold_id"])
            if scope not in by_scope:
                dangling.append((row["partition"], row["fold_id"], role, scope))
                continue
            report = by_scope[scope]
            assert links[role] == {
                "report": {field: report.get(field) for field in ("producer_node", "producer_port", "variant_id", "partition", "fold_id", "level")},
                "purpose": ref["purpose"],
            }
            assert all(report["metrics"][name] == value for name, value in row["scores"][role].items())
            if role == row["partition"]:
                assert ref["purpose"] == "measurement"
                assert report["row_count"] == len(row["metadata"]["physical_sample_id"]) == len(row["y_pred"])
                assert report["target_names"] == projection["target_names"] == ["y"]
                primary.add(scope)
    assert not dangling, f"Score references absent from the owner ScoreSet: {dangling}"
    assert len(primary) == len(rows) == 17
    assert {by_scope[scope]["partition"] for scope in by_scope.keys() - primary} == {"train_pool"}
    assert len(by_scope.keys() - primary) == 3


def test_host_weighted_and_refit_scores_keep_distinct_provenance(
    host_score_evidence: tuple[list[dict[str, Any]], dict[str, Any]],
) -> None:
    rows, _ = host_score_evidence
    by_scope = {(row["fold_id"], row["partition"]): row for row in rows}

    def provenance(row: dict[str, Any]) -> dict[str, Any]:
        return row["result_metadata"]["dagml_projection"]["score_provenance"]

    missing = {}
    for partition in ("train", "val", "test"):
        row = by_scope["w_avg", partition]
        absent = row["scores"].keys() - provenance(row).keys()
        if absent:
            missing[partition] = sorted(absent)
    assert not missing, f"Weighted rows omit references for displayed scores: {missing}"

    weighted_train = provenance(by_scope["w_avg", "train"])
    weighted_val = provenance(by_scope["w_avg", "val"])
    weighted_test = provenance(by_scope["w_avg", "test"])
    assert weighted_train["val"]["fold_id"] == weighted_test["val"]["fold_id"] == "avg"
    assert weighted_val["val"]["fold_id"] == "w_avg"
    assert (weighted_train["test"]["partition"], weighted_train["test"]["fold_id"]) == ("test", "w_avg")
    assert (weighted_val["train"]["partition"], weighted_val["train"]["fold_id"]) == ("train", "w_avg")
    assert "train" not in weighted_test

    refit_test = provenance(by_scope["final", "test"])
    assert (refit_test["test"]["partition"], refit_test["test"]["fold_id"], refit_test["test"]["purpose"]) == ("test", None, "measurement")
    assert (refit_test["val"]["partition"], refit_test["val"]["fold_id"], refit_test["val"]["purpose"]) == ("validation", "avg", "model_selection")
    assert refit_test["val"]["variant_id"] == weighted_test["val"]["variant_id"]


def test_project_reopens_a_host_fit_with_explicit_trust(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    project = tmp_path / "source"
    created = native_workspace(project, "create", project_id="trial")
    x, y = _data()
    sizes = []
    fit = Ridge.fit

    def track(model: Ridge, X: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        sizes.append(len(X))
        return fit(model, X, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", track)
    trained = nirs4all.run(
        [StandardScaler(), KFold(3), Ridge()], (x, y, {"train": 24}),
        workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    )
    assert isinstance(trained, nirs4all.RunResult)
    with trained as result:
        metadata, = result.per_dataset.values()
        assert metadata["workspace_id"] == created["workspace_id"]
        assert metadata["workspace_revision"] == 1
        run_id = metadata["run_id"]
        final, = [r for r in result.predictions.filter_predictions(partition="test", load_arrays=True) if r["fold_id"] == "final"]
        expected = np.ravel(final["y_pred"])
        query = native_workspace(project, "query", read_only=True, run_id=run_id)["result"]
        assert query["score_set"] == result._dagml_score_set
        assert query["manifest"]["selected_variant_id"] == "variant:base"
        for row in query["predictions"]:
            assert row["variant_id"] == "variant:base"
            np.testing.assert_allclose(row["y_true"], y[row["sample_indices"]], atol=1e-6)
    assert sizes == [16, 16, 16, 24]
    for fold_id, (train, valid) in enumerate(KFold(3).split(x[:24])):
        scale = StandardScaler().fit(x[train])
        model = Ridge()
        fit(model, scale.transform(x[train]), y[train])
        row, = [r for r in query["predictions"] if r["partition"] == "val" and r["fold_id"] == str(fold_id)]
        assert row["sample_indices"] == valid.tolist()
        np.testing.assert_allclose(row["y_pred"], model.predict(scale.transform(x[valid])), atol=1e-6)
    assert not (project / "store.sqlite").exists()
    assert not (project / "native_results").exists()
    backup = tmp_path / "backup"
    native_workspace(project, "backup", destination=str(backup))
    shutil.rmtree(project)
    inspect = nirs4all.inspect_n4a

    def swapped(*args: Any, **kwargs: Any) -> Any:
        inventory = inspect(*args, **kwargs)
        for document in inventory["documents"]:
            if document["role"] == "bundle_manifest":
                document["json"]["dagml_artifact_id"] = "artifact:another-producer"
        return inventory

    with patch("joblib.load", side_effect=AssertionError("unapproved load")):
        with patch.object(nirs4all, "inspect_n4a", swapped), pytest.raises(ValueError, match="run and artifact"):
            nirs4all.predict(chain_id=run_id, workspace_path=backup, data=x[24:], trust_host_state=True)
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict(chain_id=run_id, workspace_path=backup, data=x[24:])
        with pytest.raises(ValueError, match="dag-ml"):
            nirs4all.predict(chain_id=run_id, workspace_path=backup, data=x[24:], engine="native", trust_host_state=True)
        installation = host_workspace.installation()
        wrong = tmp_path / "different"
        wrong.write_text("changed")
        installation["components"][0]["path"] = str(wrong)
    # Maintainer decision of 2026-12-22: other files of a package give a warning, not a refusal.
    with patch.object(host_workspace, "installation", return_value=installation), pytest.warns(UserWarning, match=r"nirs4all .* \(other files\)"):
        updated = nirs4all.predict(chain_id=run_id, workspace_path=backup, data=x[24:], trust_host_state=True)
    np.testing.assert_allclose(np.ravel(updated.y_pred), expected, atol=1e-6)

    np.save(tmp_path / "x.npy", x[24:][::-1])
    script = """
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler
import nirs4all

def forbidden(*args, **kwargs):
    raise AssertionError('fit during prediction')

Ridge.fit = StandardScaler.fit = forbidden
result = nirs4all.predict(chain_id=sys.argv[1], workspace_path='backup', trust_host_state=True, data=np.load('x.npy'))
np.save('pred.npy', result.y_pred)
"""
    subprocess.run([sys.executable, "-B", "-c", script, run_id], cwd=tmp_path, check=True, timeout=120)
    np.testing.assert_allclose(np.load(tmp_path / "pred.npy").ravel(), expected[::-1], atol=1e-6)
    assert native_workspace(backup, "list")["revision"] == 1


def _commit_before_each_import(project: Path, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Let another writer commit between the last check of the SDK and its publication."""
    commits: list[int] = []

    def compete(path: Path, operation: str, **fields: Any) -> dict[str, Any]:
        if operation == "import_host_experiment":
            other = f"other.{len(commits)}"
            commits.append(native_workspace(project, "register", artifact_id=other, controller="other",
                                            requirements=[{"runtime": "python", "node": other, "lock_sha256": "1" * 64}])["revision"])
        return native_workspace(path, operation, **fields)

    monkeypatch.setattr("nirs4all_core.native_workspace", compete)
    return commits


def _refuse_each_import(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(path: Path, operation: str, **fields: Any) -> dict[str, Any]:
        if operation == "import_host_experiment":
            raise RuntimeError("no space left on device")
        return native_workspace(path, operation, **fields)

    monkeypatch.setattr("nirs4all_core.native_workspace", refuse)


@pytest.mark.parametrize("recipes", [1, 2])
def test_a_run_is_stored_at_its_first_attempt_while_another_writer_commits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, recipes: int) -> None:
    """A refused attempt copies the model again: a model of 100 MB was never stored beside a few other processes."""
    project = tmp_path / "project"
    native_workspace(project, "create", project_id="trial")
    commits = _commit_before_each_import(project, monkeypatch)
    x, y = _data()
    recipe = [KFold(3), Ridge()] if recipes == 1 else [[KFold(3), Ridge()], [KFold(3), Ridge(2.0)]]
    with nirs4all.run(recipe, (x, y, {"train": 24}), workspace_path=project, verbose=0):
        pass
    assert len(commits) == len(native_workspace(project, "list")["result"]["runs"]) == recipes


def test_a_publication_that_fails_leaves_the_completed_host_fit_exportable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = tmp_path / "project"
    native_workspace(project, "create", project_id="trial")
    _refuse_each_import(monkeypatch)
    x, y = _data()
    with pytest.raises(NativeWorkspacePublicationError, match="did not store it.*no space left") as raised:
        nirs4all.run([KFold(3), Ridge()], (x, y, {"train": 24}), workspace_path=project, verbose=0)
    with raised.value.result as result, patch.object(Ridge, "fit", side_effect=AssertionError("repeated fit")):
        assert result.export(tmp_path / "recovered.n4a").is_file()
    assert not native_workspace(project, "list")["result"]["runs"]

class _LocalRidge(Ridge):
    """A caller's own estimator, defined outside the installed packages."""


@pytest.mark.parametrize(("pipeline", "message"), [
    ([KFold(3), {"y_processing": Ridge()}, Ridge()], "inverse_transform"),
    ([KFold(3), {"y_processing": Binarizer()}, Ridge()], "inverse_transform"),
    ([KFold(3), KFold(2), Ridge()], "cannot route KFold"),
])
def test_invalid_pipeline_leaves_the_project_unchanged(tmp_path: Path, pipeline: list[Any], message: str) -> None:
    workspace = tmp_path / "workspace"
    native_workspace(workspace, "create", project_id="trial")
    with pytest.raises((DagMlRuntimeError, RtError), match=message):
        nirs4all.run(pipeline, _data(), workspace_path=workspace, engine="dag-ml", verbose=0)
    assert native_workspace(workspace, "list")["revision"] == 0


@pytest.mark.parametrize(("model", "oracle", "providers"), [
    (GridSearchCV(Ridge(), {"alpha": [1., 2.]}), GridSearchCV(Ridge(), {"alpha": [1., 2.]}), set()),
    (_LocalRidge(alpha=2.), Ridge(alpha=2.), {f"python-module:{__name__}"}),
    (VotingRegressor([("a", _LocalRidge()), ("b", Ridge(alpha=3.))]), VotingRegressor([("a", Ridge()), ("b", Ridge(alpha=3.))]),
     {f"python-module:{__name__}"}),
])
def test_caller_model_is_retained_and_replayed_with_trust(tmp_path: Path, model: Any, oracle: Any, providers: set[str]) -> None:
    """A default run keeps any trained model, with the files that define its classes."""
    project = tmp_path / "project"
    x, y = _data()
    with nirs4all.run([StandardScaler(), KFold(3), model], (x, y, {"train": 24}), workspace_path=project, verbose=0) as result:
        metadata, = result.per_dataset.values()
    expected = make_pipeline(StandardScaler(), oracle).fit(x[:24], y[:24]).predict(x[24:])
    record = native_workspace(project, "read_record", read_only=True, profile="nirs4all.python.run.v1", record_id=metadata["run_id"])
    provenance = json.loads(record["result"]["payload_json"])["provenance"]
    assert set(provenance.get("python_providers", [])) == providers
    assert "python_unmeasured_modules" not in provenance
    with patch.object(Ridge, "fit", side_effect=AssertionError("repeated fit")):
        with pytest.raises(ValueError, match="trust_host_state=True"):
            nirs4all.predict(data=x[24:], chain_id=metadata["run_id"], workspace_path=project)
        replay = nirs4all.predict(data=x[24:], chain_id=metadata["run_id"], workspace_path=project, trust_host_state=True)
    np.testing.assert_allclose(np.ravel(replay.y_pred), expected, rtol=2e-6, atol=2e-6)


def test_changed_caller_source_is_refused_before_loading(tmp_path: Path) -> None:
    """Editing the module that defines a stored model invalidates its replay."""
    script = tmp_path / "train.py"
    module = tmp_path / "lab_models.py"
    module.write_text("from sklearn.linear_model import Ridge\n\nclass LabRidge(Ridge):\n    pass\n")
    script.write_text("""
import sys
import numpy as np
from sklearn.model_selection import KFold
import nirs4all

x = np.random.default_rng(42).normal(size=(30, 5)).astype("float32")
if sys.argv[1] == "train":
    from lab_models import LabRidge
    result = nirs4all.run([KFold(3), LabRidge()], (x, x[:, 0], {"train": 24}), workspace_path="project", verbose=0)
    metadata, = result.per_dataset.values()
    open("run_id", "w").write(metadata["run_id"])
else:
    prediction = nirs4all.predict(data=x[24:], chain_id=open("run_id").read(), workspace_path="project", trust_host_state=True)
    assert np.isfinite(prediction.y_pred).all()
""")

    def execute(mode: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, "-B", str(script), mode], cwd=tmp_path, capture_output=True, text=True, timeout=120)

    for mode in ("train", "predict"):
        done = execute(mode)
        assert done.returncode == 0, done.stderr
    module.write_text(module.read_text().replace("pass", "alpha_scale = 2"))
    changed = execute("predict")
    assert changed.returncode != 0
    refusal = changed.stderr.splitlines()[-1]
    assert "module 'lab_models', and its source file changed after the training" in refusal and str(module) in refusal


def test_a_class_of_the_main_script_is_taken_from_the_present_script(tmp_path: Path) -> None:
    """The present script is another file than the one that trained, so its code gives a warning and not a refusal."""
    head = "import numpy as np\nimport nirs4all\nfrom sklearn.linear_model import Ridge\n"
    data = "x = np.random.default_rng(42).normal(size=(30, 5)).astype('float32')\n"
    own = "class LabRidge(Ridge):\n    pass\n"
    train = """
result = nirs4all.run([LabRidge()], (x, x[:, 0], {"train": 24}), workspace_path="project", verbose=0)
metadata, = result.per_dataset.values()
open("run_id", "w").write(metadata["run_id"])
"""
    predict = """
prediction = nirs4all.predict(data=x[24:], chain_id=open("run_id").read(), workspace_path="project", trust_host_state=True)
np.testing.assert_allclose(np.ravel(prediction.y_pred), Ridge().fit(x[:24], x[:24, 0]).predict(x[24:]), atol=2e-6)
"""

    def execute(name: str, text: str) -> subprocess.CompletedProcess[str]:
        (tmp_path / name).write_text(text)
        return subprocess.run([sys.executable, "-B", name], cwd=tmp_path, capture_output=True, text=True, timeout=120)

    done = execute("train.py", head + data + own + train)
    assert done.returncode == 0, done.stderr
    done = execute("predict.py", head + data + own + predict)
    assert done.returncode == 0, done.stderr
    assert "trained in another script or session" in done.stderr
    missing = execute("without_class.py", head + data + predict)
    assert missing.returncode != 0 and "LabRidge" in missing.stderr.splitlines()[-1]
    for text, warned in ((head + data + own + train, False), (head + data + own + predict, True)):  # Like a notebook: no script file.
        done = subprocess.run([sys.executable, "-B"], cwd=tmp_path, input=text, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
        assert ("trained in another script or session" in done.stderr) is warned


@pytest.mark.parametrize("classes", [2, 3])
def test_host_classification_keeps_dag_labels_and_scores(tmp_path: Path, classes: int) -> None:
    from nirs4all.data import SpectroDataset

    x = np.random.default_rng(42 + classes).normal(size=(60, 7)).astype(np.float32)
    y = np.arange(len(x)) % classes
    x[:, 0] += 0.6 * y
    x[:, 1] -= 0.25 * y
    test = np.arange(2, 60, 5)
    train = np.setdiff1d(np.arange(len(x)), test)
    data = SpectroDataset(f"class{classes}")
    data.add_samples(x, {"partition": ["test" if i in test else "train" for i in range(len(x))]})
    data.add_targets(y)
    data.set_task_type("classification")
    project = tmp_path / "classification"
    native_workspace(project, "create", project_id="labels")
    folds = KFold(3, shuffle=True, random_state=27)
    run = nirs4all.run(
        [folds, StandardScaler(), LogisticRegression(max_iter=1000)], data, workspace_path=project, random_state=42, verbose=0,
    )
    assert isinstance(run, nirs4all.RunResult)
    with run:
        metadata, = run.per_dataset.values()
        run_id = metadata["run_id"]
        stored = native_workspace(project, "query", read_only=True, run_id=run_id)["result"]
        assert stored["score_set"] == run._dagml_score_set
        reports = stored["score_set"]["reports"]
        rows = stored["predictions"]
        assert len(rows) == 17 and len(reports) == 20
        assert all(row["task_type"] == "classification" for row in rows)
        for report in reports:
            assert {metric.split(":")[0] for metric in report["metrics"]} == {"accuracy", "balanced_accuracy", "f1"}
        for row in rows:
            np.testing.assert_array_equal(row["y_true"], y[row["sample_indices"]])
            assert row["y_proba_shape"] == [len(row["sample_indices"]), classes]
            matrix = np.asarray(row["y_proba"]).reshape(row["y_proba_shape"])
            np.testing.assert_allclose(matrix.sum(axis=1), 1.0, atol=1e-14)
            assert np.all((matrix >= 0.0) & (matrix <= 1.0))
        for number, (fit, valid) in enumerate(folds.split(train)):
            oracle = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x[train[fit]], y[train[fit]])
            row, = [r for r in rows if r["partition"] == "val" and r["fold_id"] == str(number)]
            indices = row["sample_indices"]
            assert set(indices) == set(train[valid])
            predicted = oracle.predict(x[indices])
            np.testing.assert_array_equal(row["y_pred"], predicted)
            np.testing.assert_allclose(np.asarray(row["y_proba"]).reshape(row["y_proba_shape"]), oracle.predict_proba(x[indices]),
                                       rtol=1e-6, atol=1e-7)
            assert row["val_score"] == pytest.approx(balanced_accuracy_score(y[indices], predicted))
        final = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x[train], y[train])
        for partition, scope in (("train", train), ("test", test)):
            (row,) = [r for r in rows if r["partition"] == partition and r["fold_id"] == "final"]
            assert set(row["sample_indices"]) == set(scope)
            np.testing.assert_allclose(np.asarray(row["y_proba"]).reshape(row["y_proba_shape"]), final.predict_proba(x[row["sample_indices"]]),
                                       rtol=1e-6, atol=1e-7)
        artifact, = run._dagml_refit_artifacts
        np.testing.assert_allclose(artifact["estimator"].predict_proba(x[test]), final.predict_proba(x[test]), rtol=1e-6, atol=1e-7)
    with patch.object(LogisticRegression, "fit", side_effect=AssertionError("fit on replay")):
        prediction = nirs4all.predict(chain_id=run_id, data=x[test[::-1]], workspace_path=project, trust_host_state=True)
    np.testing.assert_array_equal(np.ravel(prediction.y_pred), final.predict(x[test[::-1]]))


def test_session_reopens_host_refit_from_moved_core_backup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    project = tmp_path / "source"
    created = native_workspace(project, "create", project_id="trial")
    x = np.random.default_rng(42).normal(size=(24, 3)).astype(np.float32)
    y = (x[:, 0] + x[:, 1] ** 2).astype(np.float32)
    folds = list(KFold(3).split(x[:18]))
    expected_oof = [
        make_pipeline(StandardScaler(), Ridge()).fit(x[fit], y[fit]).predict(x[valid])
        for fit, valid in folds
    ]
    expected_final = make_pipeline(StandardScaler(), Ridge()).fit(x[:18], y[:18]).predict(x[18:])
    sizes: list[int] = []
    fit_ridge = Ridge.fit

    def track(model: Ridge, X: np.ndarray, *args: Any, **kwargs: Any) -> Any:
        sizes.append(len(X))
        return fit_ridge(model, X, *args, **kwargs)

    monkeypatch.setattr(Ridge, "fit", track)
    pipeline = [StandardScaler(), KFold(3), Ridge()]
    with nirs4all.Session(pipeline, workspace_path=project, engine="dag-ml", save_artifacts=True, save_charts=False, verbose=0) as session:
        result = session.run((x, y, {"train": 18}))
        assert isinstance(result, nirs4all.RunResult)
        metadata, = result.per_dataset.values()
        assert (metadata["workspace_id"], metadata["workspace_revision"]) == (created["workspace_id"], 1)
        run_id = metadata["run_id"]
        catalog = native_workspace(project, "list", read_only=True)
        assert catalog["revision"] == 1
        entry, = catalog["result"]["runs"]
        record, = catalog["result"]["records"]
        assert record["profile"] == "nirs4all.python.run.v1" and record["record_id"] == run_id
        assert record["references"] == [{"kind": "run", "run_id": run_id, "sha256": entry["sha256"]}]
        assert entry["model_retained"]
        assert session.is_trained and session.execution_engine == "dag-ml"
        assert len(session.history) == 1
        stored = native_workspace(project, "query", read_only=True, run_id=run_id)["result"]
        assert stored["score_set"] == result._dagml_score_set
    assert session.status == "closed"
    assert sizes == [12, 12, 12, 18]

    backup = tmp_path / "backup"
    native_workspace(project, "backup", read_only=True, destination=str(backup))
    project.rename(tmp_path / "offline-source")
    moved = backup.rename(tmp_path / "moved-backup")
    assert native_workspace(moved, "verify_objects", read_only=True)["revision"] == 1
    reopened = native_workspace(moved, "query", read_only=True, run_id=run_id)["result"]
    assert reopened == stored
    rows = reopened["predictions"]
    seen: set[str] = set()
    for number, ((_, valid), expected) in enumerate(zip(folds, expected_oof, strict=True)):
        row, = [r for r in rows if (r["partition"], r["fold_id"]) == ("val", str(number))]
        assert row["sample_indices"] == valid.tolist()
        assert row["y_pred_shape"] == [len(valid)]
        seen.update(row["sample_ids"])
        np.testing.assert_array_equal(row["y_true"], y[valid])
        np.testing.assert_allclose(row["y_pred"], expected, rtol=2e-6, atol=2e-6)
        report, = [
            score for score in reopened["score_set"]["reports"]
            if (score["partition"], score["fold_id"]) == ("validation", f"fold{number}")
        ]
        assert report["metrics"]["rmse"] == pytest.approx(np.sqrt(np.mean((expected - y[valid]) ** 2)), rel=2e-6)
    assert len(seen) == 18
    for aggregate in ("avg", "w_avg"):
        row, = [r for r in rows if (r["partition"], r["fold_id"]) == ("val", aggregate)]
        assert set(row["sample_ids"]) == seen
    final, = [r for r in rows if (r["partition"], r["fold_id"]) == ("test", "final")]
    assert final["sample_indices"] == list(range(18, 24))
    np.testing.assert_allclose(final["y_pred"], expected_final, rtol=2e-6, atol=2e-6)

    with (
        patch.object(Ridge, "fit", side_effect=AssertionError("fit on replay")),
        patch.object(StandardScaler, "fit", side_effect=AssertionError("fit on replay")),
    ):
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict(chain_id=run_id, workspace_path=moved, data=x[18:][::-1], engine="dag-ml")
        prediction = nirs4all.predict(chain_id=run_id, workspace_path=moved, data=x[18:][::-1], engine="dag-ml", trust_host_state=True)
    np.testing.assert_allclose(prediction.y_pred.ravel(), expected_final[::-1], rtol=2e-6, atol=2e-6)
    assert native_workspace(moved, "list", read_only=True) == catalog
    assert not (moved / "store.sqlite").exists()
    assert not (moved / "native_results").exists()


def test_session_publication_error_leaves_result_exportable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    project = tmp_path / "project"
    native_workspace(project, "create", project_id="trial")
    _refuse_each_import(monkeypatch)
    x, y = _data()
    with nirs4all.Session([KFold(3), Ridge()], workspace_path=project, engine="dag-ml", save_artifacts=True, save_charts=False, verbose=0) as session:
        with pytest.raises(NativeWorkspacePublicationError, match="no space left") as raised:
            session.run((x, y, {"train": 18}))
        assert not session.is_trained
        assert session.execution_engine is None
        assert not session.history
    with raised.value.result as result, patch.object(Ridge, "fit", side_effect=AssertionError("repeated fit")):
        assert result.export(tmp_path / "recovered.n4a").is_file()
    assert not native_workspace(project, "list", read_only=True)["result"]["runs"]
