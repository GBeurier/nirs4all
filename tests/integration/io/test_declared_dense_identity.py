"""Declared IO sample IDs survive dense validation, REFIT and workspace reopen."""

from pathlib import Path

import numpy as np
import pytest
from nirs4all_core import open_workspace
from sklearn.linear_model import Ridge

import nirs4all
from nirs4all.data import DatasetConfigs

_ROWS = (
    ("val", "v-10", 2.0, 12.25),
    ("train", "t-9", 1.0, 11.25),
    ("test", "h-10", 3.0, 13.25),
    ("val", "v-2", 4.0, 14.25),
    ("train", "t-3", 5.0, 18.75),
    ("test", "h-1", 6.0, 26.25),
    ("train", "t-1", 8.0, 54.125),
    ("train", "t-2", 0.0, 7.375),
)


def _spec(source: Path, rows):
    source.write_text(
        "x;y;sid\n" + "".join(f"{x};{y};{sample_id}\n" for _, sample_id, x, y in rows),
        encoding="utf-8",
    )
    return {
        "task_type": "regression",
        "params": {"na": {"policy": "ignore"}},
        "sources": [{
            "id": "rows",
            "role": "mixed",
            "input": str(source),
            "columns": [
                {"role": "features", "select": ["x"]},
                {"role": "targets", "select": ["y"]},
                {"role": "metadata", "select": ["sid"]},
            ],
        }],
        "sample_index": {"by": "id", "key": "sid"},
        "partitions": {
            "by": "index",
            **{part: [i for i, row in enumerate(rows) if row[0] == part] for part in ("train", "test", "val")},
        },
    }


@pytest.mark.parametrize("reverse", [False, True], ids=["interleaved", "reversed-file"])
def test_declared_dense_ids_survive_from_io_training_and_reopen(tmp_path, reverse):
    rows = _ROWS[::-1] if reverse else _ROWS
    dataset = DatasetConfigs.from_io(_spec(tmp_path / "source.csv", rows), task_type="regression")
    model_input = dataset.get_dataset_at(0)
    ids_by_partition = {
        part: [row[1] for row in rows if row[0] == part] for part in ("train", "test", "val")
    }
    for part, ids in ids_by_partition.items():
        assert model_input.metadata_column("sid", {"partition": part}).tolist() == ids
    expected_ids = [sample_id for ids in ids_by_partition.values() for sample_id in ids]
    truth_by_id = {sample_id: y for _, sample_id, _, y in rows}
    x_by_id = {sample_id: x for _, sample_id, x, _ in rows}
    train_ids = ids_by_partition["train"]

    oracle = Ridge().fit(
        np.array([[x_by_id[sample_id]] for sample_id in train_ids], dtype=np.float32),
        [truth_by_id[sample_id] for sample_id in train_ids],
    )
    project = tmp_path / "workspace"
    with nirs4all.run(
        [Ridge()], dataset, workspace_path=project, engine="dag-ml",
        save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        live = result.predictions.to_dicts()

    with open_workspace(project) as workspace:
        run, = workspace.runs()
        saved = workspace.query_predictions(run["run_id"])

    for partition, fold_id in (("val", "0"), ("train", "final"), ("test", "final")):
        current, = [r for r in live if (r["partition"], str(r["fold_id"])) == (partition, fold_id)]
        stored, = [r for r in saved if (r["partition"], str(r["fold_id"])) == (partition, fold_id)]
        ids = stored["sample_ids"]
        assert ids == [expected_ids[index] for index in stored["sample_indices"]]
        assert set(ids) == set(ids_by_partition[partition])
        assert len(ids) == len(set(ids)) == len(ids_by_partition[partition])
        assert current["metadata"]["physical_sample_id"] == ids
        features = np.array([[x_by_id[sample_id]] for sample_id in ids], dtype=np.float32)
        np.testing.assert_array_equal(np.ravel(stored["y_true"]), [truth_by_id[sample_id] for sample_id in ids])
        np.testing.assert_allclose(np.ravel(stored["y_pred"]), oracle.predict(features), atol=2e-6, rtol=0)
        np.testing.assert_array_equal(np.ravel(current["y_pred"]), np.ravel(stored["y_pred"]))


@pytest.mark.parametrize(("bad_id", "missing_column"), [
    pytest.param("v-10", True, id="absent-column"),
    pytest.param("v-2", False, id="duplicate-observation"),
])
def test_bad_declared_dense_id_refuses_before_fit(tmp_path, monkeypatch, bad_id, missing_column):
    rows = (("val", bad_id, 2.0, 12.25), *_ROWS[1:])
    spec = _spec(tmp_path / "bad.csv", rows)
    if missing_column:
        spec["sample_index"]["key"] = "missing_sid"
    else:
        spec["sample_index"]["observation_id"] = "sid"
    project = tmp_path / "workspace"
    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("Invalid declared identity reached fitting"))
    with pytest.raises(ValueError, match=r"(?i)(identity|identifier|sample.id|missing_sid)"):
        dataset = DatasetConfigs.from_io(spec, task_type="regression")
        nirs4all.run(
            [Ridge()], dataset, workspace_path=project, engine="dag-ml",
            save_artifacts=False, save_charts=False, verbose=0,
        )
    if project.exists():
        with open_workspace(project) as workspace:
            assert workspace.runs() == []


@pytest.mark.parametrize(("name", "warning"), [("v:10", None), ("Blé dur 10", None), ("2026/10 (b)", None), ("", None), ("t-9", "1 name(s) of 'sid' are in the training data and in the test")])
def test_a_sample_name_that_is_no_wire_id_trains_as_in_1_10(tmp_path, recwarn, name, warning):
    rows = (("val", name, 2.0, 12.25), *_ROWS[1:])
    dataset = DatasetConfigs.from_io(_spec(tmp_path / "names.csv", rows), task_type="regression")
    assert dataset.get_dataset_at(0).repetition is None
    with nirs4all.run([Ridge()], dataset, workspace_path=tmp_path / "workspace", engine="dag-ml", save_artifacts=False, save_charts=False, verbose=0) as result:
        test, = [row for row in result.predictions.to_dicts() if (row["partition"], str(row["fold_id"])) == ("test", "final")]
    train = [row for row in rows if row[0] == "train"]
    oracle = Ridge().fit([[row[2]] for row in train], [row[3] for row in train])
    np.testing.assert_allclose(np.ravel(test["y_pred"]), oracle.predict([[row[2]] for row in rows if row[0] == "test"]), atol=2e-6, rtol=0)
    messages = [str(item.message) for item in recwarn if "name(s) of" in str(item.message)]
    assert len(messages) == (warning is not None)
    if warning:
        assert messages[0].startswith(warning)
