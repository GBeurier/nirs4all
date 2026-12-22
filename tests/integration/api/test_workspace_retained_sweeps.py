"""Public Core publication and exact Python REFIT replay for dense CV sweeps."""

import json
from unittest.mock import patch

import numpy as np
import pytest
from n4m import roles
from nirs4all_core import native_workspace, open_workspace
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold

import nirs4all

_REPORT_SCOPE = ("producer_node", "producer_port", "variant_id", "partition", "fold_id", "level")


@pytest.mark.parametrize(
    ("case", "lane", "winner_model", "row_count"),
    [
        ("alphas", "host_callback", "Ridge", 32),
        ("estimators", "host_callback", "LinearRegression", 32),
        ("methods", "native_methods", "CPPLS", 32),
    ],
)
def test_retained_sweep_publishes_all_candidates_and_replays_only_winner(tmp_path, monkeypatch, case, lane, winner_model, row_count):
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    x = np.random.default_rng(16).normal(size=(40, 8)).astype(np.float32)
    y = (2 * x[:, 0] + np.sin(x[:, 1] + x[:, 2])).astype(np.float32)
    if case == "alphas":
        choice = {"model": {"class": "sklearn.linear_model.Ridge", "params": {"alpha": {"_or_": [50.0, 0.01]}}}}
    elif case == "estimators":
        choice = {"_or_": [{"model": Ridge(alpha=50.0)}, {"model": LinearRegression()}]}
    else:
        choice = {"_or_": [{"model": roles.CPPLS(n_components=1)}, {"model": roles.CPPLS(n_components=3)}]}
    project = tmp_path / "core"
    native_workspace(project, "create", project_id="retained-sweep")
    cv = KFold(3, shuffle=True, random_state=42)
    with nirs4all.run(
        [cv, choice], (x, y, {"train": 30}), engine="dag-ml", workspace_path=project,
        save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        metadata, = result.per_dataset.values()
        assert metadata["execution_lane"] == lane
        run_id = metadata["run_id"]
        original = result.predictions.to_dicts()
        sdk_final, = [row for row in original if row["partition"] == "test" and row["fold_id"] == "final"]
        loser = next(row for row in original if row["chain_id"] != run_id)
        artifact, = result._dagml_refit_artifacts

        with patch("joblib.load", side_effect=AssertionError("inspection must not hydrate host state")), open_workspace(project) as workspace:
            run, = workspace.runs()
            assert run["run_id"] == run_id and run["model_retained"]
            winner = run["winner_variant_id"]
            assert winner == result._dagml_selected_variant_id
            producer = run["host_refit"]["requirement"]["node"]
            assert artifact["artifact_id"] == f"artifact:{producer}:nirs4all:refit:{winner}"
            experiment = workspace.experiment(run_id)
            scores = experiment.view["score_set"]
            assert scores == result._dagml_score_set
            rows = workspace.query_predictions(run_id)
            record = workspace.record("nirs4all.python.run.v1", run_id)
            assert record["references"] == [{"kind": "run", "run_id": run_id, "sha256": run["sha256"]}]
            chains = json.loads(record["payload_json"])["chains"]
            selected_chain, = [chain for chain in chains if chain["chain_id"] == run_id]
            assert (selected_chain["variant_id"], selected_chain["producer_node"]) == (winner, producer)
            assert {row["id"] for row in original} == {
                prediction["prediction_id"] for chain in chains for prediction in chain["predictions"]
            }

            with pytest.raises(ValueError, match="no retained workspace REFIT"):
                nirs4all.predict(model=loser, data=x[30:], trust_host_state=True)
            live = nirs4all.predict(model=sdk_final, data=x[30:])
            np.testing.assert_allclose(live.y_pred.ravel(), np.ravel(sdk_final["y_pred"]), rtol=0, atol=1e-8)

        assert len(rows) == len(original) == row_count
        variants = {row["variant_id"] for row in rows}
        assert len(variants) == 2 and variants == {chain["variant_id"] for chain in chains}
        reports = {tuple(report.get(key) for key in _REPORT_SCOPE): report for report in scores["reports"]}
        for row, source in zip(rows, original, strict=True):
            assert row["variant_id"] == source["result_metadata"]["dagml_projection"]["variant_id"]
            assert row["sample_ids"] == list(source["metadata"]["physical_sample_id"])
            np.testing.assert_array_equal(row["y_pred"], np.ravel(source["y_pred"]))
            link = row["score_links"][row["partition"]]
            report = reports[tuple(link["report"].get(key) for key in _REPORT_SCOPE)]
            assert row[row["partition"] + "_score"] == report["metrics"][row["metric"]]
            if report.get("variant_id") is not None:
                assert report["variant_id"] == row["variant_id"]

        final, = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final"]
        assert final["variant_id"] == winner and final["model_name"] == winner_model
        assert final["score_links"]["test"]["report"]["producer_node"] == producer
        assert final["sample_indices"] == list(range(30, 40))
        np.testing.assert_array_equal(final["y_true"], y[30:])
        sample_ids = final["sample_ids"][::-1]
        prediction = nirs4all.predict(
            model=sdk_final, data={"X": x[30:][::-1], "sample_ids": sample_ids}, trust_host_state=True,
        )
        assert prediction.sample_ids == sample_ids
        np.testing.assert_allclose(prediction.y_pred.ravel(), final["y_pred"][::-1], rtol=0, atol=1e-8)

    with patch("joblib.load", side_effect=AssertionError("cold replay must require explicit trust")):
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict(chain_id=run_id, workspace_path=project, data=x[30:])
