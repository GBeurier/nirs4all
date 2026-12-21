"""Held-out labels cannot select an interleaved full-training checkpoint."""

from pathlib import Path

import numpy as np
import pytest
from n4m import roles
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.pipeline.dagml.full_train import NoSplitEvaluationWarning
from nirs4all.workspace.store import WorkspaceStore


def _pipeline():
    # The transform after the first checkpoint and before augmentation
    # requires distinct full-training views for the two fits.
    return [
        {"model": LinearRegression()},
        StandardScaler(),
        {"sample_augmentation": {
            "transformers": [roles.GaussianNoise(sigma=0.01)],
            "count": 1, "selection": "all", "random_state": 42,
        }},
        {"model": DummyRegressor()},
    ]


@pytest.mark.parametrize("retained", [False, True])
def test_interleaved_full_train_keeps_terminal_when_heldout_ranking_reverses(tmp_path: Path, retained: bool):
    train = np.linspace(-2, 2, 12, dtype=np.float32).reshape(-1, 1)
    train_truth = 2 * train[:, 0]
    heldout = np.array([[3.0], [4.0], [5.0]], dtype=np.float32)
    expected = {
        "LinearRegression": LinearRegression().fit(train, train_truth).predict(heldout),
        "DummyRegressor": np.full(len(heldout), np.mean(train_truth, dtype=np.float64)),
    }
    ids = ["hold.10", "hold.2", "hold.01"]
    observations = []
    for index, test_truth in enumerate((2 * heldout[:, 0], np.zeros(len(heldout), dtype=np.float32))):
        data = {"x_train": train, "y_train": train_truth, "x_test": heldout, "y_test": test_truth}
        project = tmp_path / f"project.{index}" if retained else None
        with pytest.warns(NoSplitEvaluationWarning), nirs4all.run(
            _pipeline(), data, engine="dag-ml", workspace_path=project, save_artifacts=retained, save_charts=False, verbose=0,
        ) as result:
            assert np.isnan(result.cv_best_score)
            rows = result.predictions.to_dicts()
            training_rows = [row for row in rows if row["partition"] == "train" and row["fold_id"] == "final"]
            assert len(training_rows) == 2
            assert {row["model_name"]: len(row["y_pred"]) for row in training_rows} == {
                "LinearRegression": len(train), "DummyRegressor": 2 * len(train),
            }
            test_rows = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final"]
            by_model = {row["model_name"]: row for row in test_rows}
            assert len(test_rows) == len(by_model) == 2
            assert set(by_model) == set(expected)
            for model, row in by_model.items():
                points = np.ravel(row["y_pred"])
                np.testing.assert_array_equal(row["sample_indices"], np.arange(len(train), len(train) + len(heldout)))
                np.testing.assert_array_equal(np.ravel(row["y_true"]), test_truth)
                np.testing.assert_allclose(points, expected[model], rtol=2e-6, atol=2e-6)
                score = np.sqrt(np.mean((test_truth.astype(float) - expected[model]) ** 2))
                assert row["test_score"] == pytest.approx(score, abs=2e-6)
            selected = result.best_final
            archive = result.export(tmp_path / f"interleaved-{index}.n4a")

        replay = nirs4all.predict(archive, {"X": heldout, "sample_ids": ids}, verbose=0)
        assert replay.sample_ids == ids
        if project is not None:
            with WorkspaceStore.open_readonly(project) as store:
                assert store.query_top_chains().is_empty()
                summaries = {r["model_name"]: r for r in store.query_chain_summaries().to_dicts()}
                assert set(summaries) == set(expected)
                for name, summary in summaries.items():
                    assert summary["final_test_score"] == by_model[name]["test_score"]
                    chain = store.get_chain(summary["chain_id"])
                    assert bool(chain["fold_artifacts"]) == (name == "DummyRegressor")
                assert summaries["LinearRegression"]["output_role"] == "checkpoint"
                assert summaries["DummyRegressor"]["output_role"] == "endpoint"
            restored = nirs4all.predict(selected, {"X": heldout, "sample_ids": ids}, workspace_path=project, trust_host_state=True, verbose=0)
            assert restored.sample_ids == ids
            np.testing.assert_array_equal(restored.y_pred, replay.y_pred)
        observations.append((by_model, selected, replay.y_pred.ravel()))

    first, second = observations
    assert first[0]["LinearRegression"]["test_score"] < first[0]["DummyRegressor"]["test_score"]
    assert second[0]["DummyRegressor"]["test_score"] < second[0]["LinearRegression"]["test_score"]
    for model in expected:
        np.testing.assert_array_equal(first[0][model]["y_pred"], second[0][model]["y_pred"])
    for _, selected, values in observations:
        assert selected["model_name"] == "DummyRegressor"
        evaluation = selected["result_metadata"]["evaluation"]
        assert evaluation["selection"] == "declared_terminal"
        assert evaluation["ranked"] is evaluation["test_used_for_selection"] is False
        np.testing.assert_allclose(values, expected["DummyRegressor"], rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(first[2], second[2])
