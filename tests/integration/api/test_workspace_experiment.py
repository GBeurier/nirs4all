"""The Core workspace projection must be lossless for supported dense SDK runs."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import nirs4all_core
import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.pipeline.dagml.native_results import write_workspace_experiment


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Iterator[nirs4all.RunResult]:
    x = np.random.default_rng(42).standard_normal((29, 7))
    y = x[:, 0] + x[:, 3] ** 2
    data = SpectroDataset("dense")
    data.add_samples(x[:24], {"partition": "train"})
    data.add_samples(x[24:], {"partition": "test"})
    data.add_targets(y)
    result = nirs4all.run(
        [KFold(3), StandardScaler(), Ridge()], data,
        results_path=tmp_path_factory.mktemp("sdk"), save_artifacts=False, save_charts=False, verbose=0,
    )
    assert isinstance(result, nirs4all.RunResult)
    with result:
        yield result


def _host_refit(result: nirs4all.RunResult) -> dict[str, Any]:
    assert result._dagml_score_set
    node = result._dagml_score_set["reports"][0]["producer_node"]
    return {"requirement": {"node": node}, "codec": "test.host", "controller_version": "1.0"}


def test_workspace_experiment_preserves_dense_dag_run(trained: nirs4all.RunResult, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("unexpected fit during projection"))
    sdk = trained._dagml_results_dir
    assert sdk is not None
    original = {path: path.read_bytes() for path in sdk.rglob("*") if path.is_file()}
    destination = tmp_path / "experiment"
    refit = _host_refit(trained)
    run_id = write_workspace_experiment(trained, destination, refit)
    experiment = nirs4all_core.open_experiment(destination)
    assert experiment.index["run_id"] == run_id == sdk.name
    assert experiment.model_archive is None
    assert experiment.view["manifest"]["host_refit"] == refit
    assert experiment.view["score_set"] == trained._dagml_score_set
    assert experiment.winner_variant_id == "variant:base"
    source = {(r["fold_id"], r["partition"]): r for r in trained.predictions.filter_predictions(load_arrays=True)}
    assert len(source) == len(experiment.predictions()) == 17
    for row in experiment.predictions():
        expected = source.pop((row["fold_id"], row["partition"]))
        assert row["variant_id"] == expected["result_metadata"]["dagml_projection"]["variant_id"] != row["config_name"]
        assert row["sample_ids"] == expected["metadata"]["physical_sample_id"]
        assert row["sample_indices"] == expected["sample_indices"]
        if row["partition"] == "test":
            assert row["sample_indices"] == [24, 25, 26, 27, 28]
        for field in ("scores", "train_score", "val_score", "test_score", "metric", "task_type"):
            assert row[field] == expected.get(field)
        for field in ("y_true", "y_pred", "y_proba"):
            values = np.asarray(expected[field]) if expected[field] is not None else np.array([])
            assert row[field + "_shape"] == (list(values.shape) if values.size else [])
            np.testing.assert_array_equal(row[field], values.ravel())
    assert original == {path: path.read_bytes() for path in sdk.rglob("*") if path.is_file()}


def test_workspace_experiment_retains_dense_target_shape(tmp_path: Path) -> None:
    x = np.random.default_rng(83).standard_normal((24, 5)).astype(np.float32)
    y = x[:, :2].copy()
    y[:8, 0] = 1  # The first fold has a constant first target.
    result = nirs4all.run([KFold(3), Ridge()], (x, y), save_artifacts=False, save_charts=False, verbose=0)
    assert isinstance(result, nirs4all.RunResult)
    with result:
        destination = tmp_path / "multi"
        run_id = write_workspace_experiment(result, destination, _host_refit(result))
        experiment = nirs4all_core.open_experiment(destination)
        assert experiment.index["run_id"] == run_id
        assert not experiment.predictions(partition="test")
        final, = experiment.predictions(partition="train", fold_id="final")
        assert final["target_names"] == ["y0", "y1"]
        assert final["y_true_shape"] == final["y_pred_shape"] == [24, 2]
        np.testing.assert_array_equal(np.reshape(final["y_true"], (24, 2)), y[final["sample_indices"]])
        assert result._dagml_score_set
        report = next(r for r in result._dagml_score_set["reports"] if r["partition"] == "validation" and r["fold_id"] == "fold0")
        val, = experiment.predictions(partition="val", fold_id="0")
        scores = val["scores"]["val"]
        assert scores["rmse:y0"] == report["metrics"]["rmse:y0"] and scores["r2:y1"] == report["metrics"]["r2:y1"]
        # The R2 of a constant truth is undefined, so neither side stores it.
        assert "r2:y0" not in scores and "r2:y0" not in report["metrics"]


@pytest.mark.parametrize("case", ["producer", "report", "variant", "mask", "ids", "indices", "prediction", "score", "missing"])
def test_workspace_experiment_refuses_inconsistent_evidence(
    trained: nirs4all.RunResult, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    refit = _host_refit(trained)
    assert trained._dagml_score_set
    row = trained.predictions._buffer[0]
    projection = row["result_metadata"]["dagml_projection"]
    if case == "producer":
        refit["requirement"]["node"] = "another_model"
    elif case == "report":
        monkeypatch.setitem(trained._dagml_score_set["reports"][0], "producer_node", "another_model")
    elif case == "variant":
        monkeypatch.setitem(projection, "variant_id", row["config_name"])
    elif case == "mask":
        monkeypatch.setitem(projection, "validity_masks", [False] * len(row["y_true"]))
    elif case == "ids":
        monkeypatch.setitem(row["metadata"], "physical_sample_id", row["metadata"]["physical_sample_id"][::-1])
    elif case == "indices":
        monkeypatch.setitem(row, "sample_indices", row["sample_indices"][::-1])
    elif case == "prediction":
        monkeypatch.setitem(row, "y_pred", np.asarray(row["y_pred"]) + 1)
    elif case == "score":
        monkeypatch.setitem(row, "train_score", row["train_score"] + 1)
    else:
        monkeypatch.setattr(trained.predictions, "_buffer", trained.predictions._buffer[:-1])
    destination = tmp_path / "rejected"
    with pytest.raises(ValueError):
        write_workspace_experiment(trained, destination, refit)
    assert not destination.exists()


@pytest.mark.parametrize(("fold", "partition", "scope"), [
    ("0", "val", "train"), ("0", "val", "test"), ("final", "test", "val"), ("w_avg", "train", "val"),
])
def test_workspace_experiment_checks_other_scores_on_each_row(
    trained: nirs4all.RunResult, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fold: str, partition: str, scope: str,
) -> None:
    row = next(r for r in trained.predictions._buffer if r["partition"] == partition and r["fold_id"] == fold)
    # Keep the forged scalar and its local metric consistent with each other.
    changed = row[f"{scope}_score"] + 1
    metrics = {**row["scores"][scope], row["metric"]: changed}
    monkeypatch.setitem(row, "scores", {**row["scores"], scope: metrics})
    monkeypatch.setitem(row, f"{scope}_score", changed)
    with pytest.raises(ValueError, match="scores"):
        write_workspace_experiment(trained, tmp_path / "rejected", _host_refit(trained))


@pytest.mark.parametrize("case", ["missing_fold", "wrong_scope", "missing_partition", "target_order", "target_level", "target_unit"])
def test_workspace_experiment_refuses_broken_provenance(
    trained: nirs4all.RunResult, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str,
) -> None:
    refit = _host_refit(trained)
    assert trained._dagml_score_set
    row = next(r for r in trained.predictions._buffer if r["partition"] == "val" and r["fold_id"] == "0")
    provenance = row["result_metadata"]["dagml_projection"]["score_provenance"]
    if case == "missing_fold":
        monkeypatch.delitem(provenance["val"], "fold_id")
    elif case == "wrong_scope":
        monkeypatch.setitem(provenance["test"], "fold_id", "fold1")
    elif case == "missing_partition":
        monkeypatch.delitem(trained._dagml_score_set["reports"][0], "partition")
    else:
        frames = (f.get("result", f) for f in trained._dagml_node_results)
        target = next(f["regression_targets"][0] for f in frames if f.get("regression_targets"))
        if case == "target_order":
            monkeypatch.setitem(target, "unit_ids", target["unit_ids"][::-1])
        elif case == "target_unit":
            monkeypatch.setitem(target["unit_ids"][0], "level", "observation")
        else:
            monkeypatch.setitem(target, "level", "observation")
    with pytest.raises(ValueError):
        write_workspace_experiment(trained, tmp_path / "rejected", refit)
