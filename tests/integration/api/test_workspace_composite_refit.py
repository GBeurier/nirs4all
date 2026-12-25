"""Public native-workspace publication and replay of composite Ridge recipes."""

from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all

_SCORE_ID = ("producer_node", "producer_port", "variant_id", "partition", "fold_id", "level")


@pytest.mark.parametrize(
    ("stack", "row_count", "report_count", "producer"),
    [
        pytest.param(False, 17, 20, "model:compat.2", id="scaled-target"),
        pytest.param(True, 6, 158, "merge:stack", id="weighted-branch-merge"),
    ],
)
def test_composite_refit_publishes_scores_and_replays_from_moved_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stack: bool,
    row_count: int,
    report_count: int,
    producer: str,
) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    rng = np.random.default_rng(16)
    x = rng.normal(size=(64, 5))
    y = 10 + 1.2 * x[:, 0] + 1.5 * np.sin(2 * x[:, 1]) + rng.normal(0, 0.6, size=len(x))
    split = KFold(3, shuffle=True, random_state=42)
    if stack:
        pipeline = [
            split,
            {"branch": [[{"model": Ridge(alpha=a)} for a in (0.01, 4.0, 50.0)], [{"model": Ridge(alpha=1.0)}]]},
            {"merge": {"predictions": [
                {"branch": 0, "select": {"top_k": 2}, "aggregate": "weighted_mean", "metric": "rmse"},
                {"branch": 1},
            ]}},
            {"model": Ridge(alpha=0.1)},
        ]
    else:
        pipeline = [split, StandardScaler(), {"y_processing": StandardScaler()}, Ridge(alpha=1.0)]

    project = tmp_path / "source"
    created = native_workspace(project, "create", project_id="composite-refit")
    target_fit_inputs = []
    fit_scaler = StandardScaler.fit

    def observe_scaler_fit(scaler: StandardScaler, values: Any, *args: Any, **kwargs: Any) -> StandardScaler:
        matrix = np.asarray(values)
        if matrix.ndim == 2 and matrix.shape[1] == 1:
            target_fit_inputs.append(matrix.ravel().astype(np.float32))
        return fit_scaler(scaler, values, *args, **kwargs)

    with patch.object(StandardScaler, "fit", observe_scaler_fit), nirs4all.run(
        pipeline, (x, y, {"train": 48}), engine="dag-ml", refit=True,
        workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        (dataset,) = result.per_dataset.values()
        assert dataset["workspace_id"] == created["workspace_id"]
        assert dataset["workspace_revision"] == created["revision"] + 1
        run_id = dataset["run_id"]
        public_rows = result.predictions.to_dicts(load_arrays=True)
        public_reports = result.to_rt_result().reports
        if stack:
            with patch("joblib.load", side_effect=AssertionError("stack hydrated before refusal")), pytest.raises(ValueError, match="prediction only"):
                nirs4all.retrain(result.best, (x, y), engine="dag-ml", trust_host_state=True)

    permutation = np.random.default_rng(2026).permutation(np.arange(48, 64))
    backup = tmp_path / "backup"
    replay_args = {"chain_id": run_id, "data": x[permutation].astype(np.float32), "engine": "dag-ml"}
    with patch("joblib.load", side_effect=AssertionError("inert read attempted to load fitted state")):
        catalog = native_workspace(project, "list", read_only=True)
        (entry,) = catalog["result"]["runs"]
        (record,) = catalog["result"]["records"]
        assert record["record_id"] == run_id and record["profile"] == "nirs4all.python.run.v1"
        assert record["references"] == [{"kind": "run", "run_id": run_id, "sha256": entry["sha256"]}]
        assert entry["run_id"] == run_id
        assert entry["model_retained"]
        original = native_workspace(project, "query", run_id=run_id, read_only=True)["result"]
        native_workspace(project, "backup", destination=str(backup), read_only=True)
        project.rename(tmp_path / "offline-source")
        moved = backup.rename(tmp_path / "moved-backup")
        query = native_workspace(moved, "query", run_id=run_id, read_only=True)["result"]
        assert query == original
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict(workspace_path=moved, **replay_args)
        if stack:
            inspect = nirs4all.inspect_n4a

            def tampered(*args: Any, **kwargs: Any) -> Any:
                inventory = inspect(*args, **kwargs)
                (manifest,) = (document["json"] for document in inventory["documents"] if document["role"] == "bundle_manifest")
                if mutation == "drop-replay":
                    del manifest["dagml_stacking_replay"]
                elif mutation == "swap-meta":
                    manifest["dagml_stacking_replay"]["meta_artifact_id"] = "artifact:another-meta"
                else:
                    manifest["dagml_stacking_replay"]["base_producers"][0]["artifact_id"] = "artifact:another-producer"
                return inventory

            for mutation in ("swap-base", "drop-replay", "swap-meta"):
                with patch.object(nirs4all, "inspect_n4a", tampered), pytest.raises(ValueError, match="stacking dependencies"):
                    nirs4all.predict(workspace_path=moved, trust_host_state=True, **replay_args)

    reports = query["score_set"]["reports"]
    assert reports == public_reports
    assert len(reports) == report_count
    by_report = {tuple(report.get(field) for field in _SCORE_ID): report for report in reports}
    assert len(by_report) == report_count
    assert query["manifest"]["score_links"] == "dag-ml.score-links.v1"
    by_scope = {(row["partition"], str(row["fold_id"])): row for row in query["predictions"]}
    assert len(by_scope) == len(query["predictions"]) == len(public_rows) == row_count
    assert by_scope.keys() == {(row["partition"], str(row["fold_id"])) for row in public_rows}
    for row in public_rows:
        stored = by_scope[row["partition"], str(row["fold_id"])]
        assert stored["sample_ids"] == row["metadata"]["physical_sample_id"]
        for field in ("y_pred", "y_true", "sample_indices"):
            np.testing.assert_array_equal(np.ravel(stored[field]), np.ravel(row[field]))
        assert stored["score_links"].keys() == row["scores"].keys()
        for role, link in stored["score_links"].items():
            report = by_report[tuple(link["report"].get(field) for field in _SCORE_ID)]
            assert set(link["report"]) == set(_SCORE_ID)
            assert all(report["metrics"][name] == value for name, value in row["scores"][role].items())
            if role == row["partition"]:
                assert link["purpose"] == "measurement"
                assert report["producer_node"] == producer
                assert report["row_count"] == len(stored["sample_ids"])
                assert report["target_names"] == ["y"]

    final = by_scope["test", "final"]
    selection = final["score_links"]["val"]
    assert selection["purpose"] == "model_selection"
    assert (selection["report"]["producer_node"], selection["report"]["partition"], selection["report"]["fold_id"]) == (
        producer, "validation", "avg",
    )
    reference = dict(zip(final["sample_indices"], np.ravel(final["y_pred"]), strict=True))
    assert reference.keys() == set(range(48, 64))
    if stack:
        shifted_y = y.copy()
        shifted_y[48:] += np.linspace(20, 200, len(y) - 48)
        shifted_project = tmp_path / "shifted-test-targets"
        native_workspace(shifted_project, "create", project_id="shifted-test-targets")
        with nirs4all.run(
            pipeline, (x, shifted_y, {"train": 48}), engine="dag-ml", refit=True,
            workspace_path=shifted_project, save_artifacts=True, save_charts=False, verbose=0,
        ) as shifted:
            (shifted_dataset,) = shifted.per_dataset.values()
        shifted_query = native_workspace(shifted_project, "query", run_id=shifted_dataset["run_id"], read_only=True)["result"]
        assert shifted_query["manifest"]["stacking_replay"] == query["manifest"]["stacking_replay"]
        validation = {key: report for key, report in by_report.items() if report["partition"] == "validation"}
        assert validation
        assert {
            tuple(report.get(field) for field in _SCORE_ID): report
            for report in shifted_query["score_set"]["reports"] if report["partition"] == "validation"
        } == validation
        (shifted_final,) = (row for row in shifted_query["predictions"] if (row["partition"], str(row["fold_id"])) == ("test", "final"))
        assert shifted_final["sample_ids"] == final["sample_ids"]
        np.testing.assert_array_equal(shifted_final["sample_indices"], final["sample_indices"])
        np.testing.assert_allclose(np.ravel(shifted_final["y_true"]), shifted_y[final["sample_indices"]], rtol=1e-7)
        np.testing.assert_array_equal(shifted_final["y_pred"], final["y_pred"])
    else:
        # Affine target scaling cancels in Ridge predictions with an intercept.
        # Check the data supplied to the actual scaler fits as well as predictions.
        train_targets = np.sort(y[:48].astype(np.float32))
        assert any(np.array_equal(np.sort(values), train_targets) for values in target_fit_inputs)
        for values in target_fit_inputs:
            assert np.isin(values, train_targets).all()
        indices = final["sample_indices"]
        oracle_x = x.astype(np.float32)
        oracle = TransformedTargetRegressor(
            make_pipeline(StandardScaler(), Ridge(alpha=1.0)), transformer=StandardScaler(),
        ).fit(oracle_x[:48], y[:48])
        truth = np.ravel(final["y_true"])
        points = np.ravel(final["y_pred"])
        np.testing.assert_allclose(truth, y[indices], rtol=1e-7)
        np.testing.assert_allclose(points, oracle.predict(oracle_x[indices]), rtol=1e-6)
        link = final["score_links"]["test"]
        test_report = by_report[tuple(link["report"].get(field) for field in _SCORE_ID)]
        np.testing.assert_allclose(test_report["metrics"]["rmse"], np.sqrt(np.mean((truth - points) ** 2)), rtol=1e-12)
    with (
        patch.object(Ridge, "fit", side_effect=AssertionError("Ridge was fitted during replay")),
        patch.object(StandardScaler, "fit", side_effect=AssertionError("scaler was fitted during replay")),
    ):
        replay = nirs4all.predict(workspace_path=moved, trust_host_state=True, **replay_args)
        ids = [f"lot-{i}" for i in permutation]
        identified = nirs4all.predict(workspace_path=moved, trust_host_state=True, sample_ids=ids, **replay_args)
        assert identified.sample_ids == ids
        np.testing.assert_array_equal(identified.y_pred, replay.y_pred)
    assert replay.metadata["training_performed"] is False
    replay_ids = replay.metadata["sample_ids"]
    assert len(set(replay_ids)) == len(permutation)
    assert [sample_id.rsplit(".", 1)[-1] for sample_id in replay_ids] == [f"s{index}" for index in range(len(permutation))]
    np.testing.assert_allclose(np.ravel(replay.y_pred), [reference[index] for index in permutation], rtol=2e-6, atol=1e-5)
    assert native_workspace(moved, "list", read_only=True) == catalog
