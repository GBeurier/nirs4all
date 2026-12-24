"""Declared IO observations, specimen repetitions and experimental metadata."""
import nirs4all_io as nio
import numpy as np
import pandas as pd
import pytest
from nirs4all_core import open_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

import nirs4all
from nirs4all.data.config import DatasetConfigs

_ROWS = [
    ("train", "001", "0010", "01", "g-a", 1.0, 12.25),
    ("test", "1", "0101", "01", "g-z", 12.0, 44.25),
    ("train", "001", "10", "02", "g-a", 3.0, 12.25),
    ("train", "002", "0020", "01", "g-b", 6.0, 23.75),
    ("test", "1", "0102", "02", "g-z", 15.0, 44.25),
    ("train", "002", "0021", "02", "g-b", 8.0, 23.75),
]
_ROLES = {"sample_id": "sid", "observation_id": "obs", "group_id": "group", "repetition_id": "scan"}
_COLUMNS = ["part", "sid", "obs", "scan", "group", "x", "y"]


def _spec(path, rows):
    frame = pd.DataFrame(rows, columns=_COLUMNS)
    if path.suffix == ".csv":
        frame.to_csv(path, sep=";", index=False)
    else:
        frame.astype(dict.fromkeys(_COLUMNS[:-2], "string")).to_parquet(path, index=False)
    return {
        "name": "repeated-observations",
        "task_type": "regression",
        "sources": [{
            "id": "p",
            "role": "mixed",
            "input": str(path),
            "columns": [
                {"role": "metadata", "select": _COLUMNS[:-2]},
                {"role": "features", "select": ["x"]},
                {"role": "targets", "select": ["y"]},
            ],
        }],
        "sample_index": {"by": "id", "key": "sid", **{k: v for k, v in _ROLES.items() if k != "sample_id"}},
        "partitions": {"by": "column", "column": "part", "train_values": ["train"], "test_values": ["test"]},
    }


def _config(spec, *, explicit=False):
    return DatasetConfigs.from_io(spec, task_type="regression", **({"repetition": "sid"} if explicit else {}))


def _run(config, project, *, explicit=False):
    splitter = GroupKFold(n_splits=2)
    return nirs4all.run(
        [{"split": splitter, "group_by": "group"} if explicit else splitter, Ridge()],
        config, engine="dag-ml", workspace_path=project, save_artifacts=False,
        save_charts=False, verbose=0,
    )


def test_csv_package_preserves_padded_identity_tokens(tmp_path):
    spec = _spec(tmp_path / "source.csv", _ROWS)
    package = nio.load(spec, target="dataset_package")
    assert {role: package.identity[role] for role in _ROLES} == _ROLES
    blocks = package.to_assembled().blocks
    assert blocks["train"].metadata["obs"].tolist() == ["0010", 10, "0020", "0021"]
    assert blocks["test"].metadata["sid"].tolist() == [1, 1]
    assert blocks["train"].metadata["scan"].tolist() == ["01", "02", "01", "02"]
    project = tmp_path / "project"
    with _run(_config(spec), project):
        pass
    with open_workspace(project) as workspace:
        run, = workspace.runs()
        saved = workspace.query_predictions(run["run_id"])
    val = [row for row in saved if row["partition"] == "val" and str(row["fold_id"]).isdigit()]
    assert {frozenset(row["sample_ids"]) for row in val} == {frozenset({"0010", "10"}), frozenset({"0020", "0021"})}


@pytest.mark.parametrize("explicit", [True, False], ids=["configured", "declared"])
def test_repeated_specimens_keep_distinct_observations_in_folds_and_reopen(tmp_path, explicit):
    spec = _spec(tmp_path / "source.parquet", _ROWS)
    package = nio.load(spec, target="dataset_package")
    assert {role: package.identity[role] for role in _ROLES} == _ROLES
    config = _config(spec, explicit=explicit)
    dataset = config.get_dataset_at(0)
    assert dataset.identity_columns == _ROLES
    assert dataset.repetition == "sid"
    ids_by_partition = {}
    blocks = package.to_assembled().blocks
    for part in ("train", "test"):
        original = [row for row in _ROWS if row[0] == part]
        for column in _ROLES.values():
            expected = [row[_COLUMNS.index(column)] for row in original]
            assert blocks[part].metadata[column].tolist() == expected
            assert dataset.metadata_column(column, {"partition": part}).tolist() == expected
        ids_by_partition[part] = [row[2] for row in original]

    project = tmp_path / "project"
    with _run(config, project, explicit=explicit):
        pass
    with open_workspace(project) as workspace:
        run, = workspace.runs()
        saved = workspace.query_predictions(run["run_id"])

    by_id = {row[2]: row for row in _ROWS}

    def x(ids):
        return np.array([[by_id[obs][5]] for obs in ids], dtype=np.float64)

    def truth(ids):
        return [by_id[obs][6] for obs in ids]

    def check_predictions(row, train_ids):
        ids = row["sample_ids"]
        model = Ridge().fit(x(train_ids), truth(train_ids))
        np.testing.assert_array_equal(np.asarray(row["y_true"]).ravel(), truth(ids))
        np.testing.assert_allclose(np.asarray(row["y_pred"]).ravel(), model.predict(x(ids)), rtol=0, atol=1e-10)

    train_ids = ids_by_partition["train"]
    val_rows = [row for row in saved if row["partition"] == "val" and str(row["fold_id"]).isdigit()]
    assert len(val_rows) == 2
    expected_folds = {
        frozenset(train_ids[i] for i in val): [train_ids[i] for i in train]
        for train, val in GroupKFold(n_splits=2).split(x(train_ids), truth(train_ids), [by_id[obs][4] for obs in train_ids])
    }
    assert {frozenset(row["sample_ids"]) for row in val_rows} == set(expected_folds)
    for row in val_rows:
        fold_train = expected_folds[frozenset(row["sample_ids"])]
        for col in (1, 4):
            assert {by_id[obs][col] for obs in fold_train}.isdisjoint(by_id[obs][col] for obs in row["sample_ids"])
        check_predictions(row, fold_train)

    final, = [row for row in saved if row["partition"] == "test" and row["fold_id"] == "final"]
    assert final["sample_ids"] == ids_by_partition["test"]
    check_predictions(final, train_ids)


def test_same_specimen_across_partitions_is_refused_before_fit(tmp_path, monkeypatch):
    rows = [("test", "001", *row[2:]) if row[0] == "test" else row for row in _ROWS]
    config = _config(_spec(tmp_path / "source.parquet", rows))

    def unexpected_fit(*args, **kwargs):
        pytest.fail("Fit preceded the repetition holdout check")

    monkeypatch.setattr(Ridge, "fit", unexpected_fit)
    with pytest.raises(ValueError, match="same sample in train and test"):
        _run(config, tmp_path / "project")


def test_a_group_on_both_sides_of_the_test_boundary_gives_a_warning(tmp_path):
    rows = [(*row[:4], "g-a", *row[5:]) if row[0] == "test" else row for row in _ROWS]
    config = _config(_spec(tmp_path / "group.parquet", rows))
    with pytest.warns(UserWarning, match="1 group.* of 'group' are in both the training and the test partition"), _run(config, tmp_path / "project"):
        pass


@pytest.mark.parametrize("steps", [[Ridge()], [GroupKFold(n_splits=2), Ridge()]], ids=["without a splitter", "with a splitter"])
def test_a_group_in_training_and_validation_does_not_stop_the_run(tmp_path, steps):
    """The run does not use the validation rows of grouped data, so their groups cannot change a score."""
    rows = [*_ROWS, ("val", "003", "0030", "01", "g-a", 2.0, 18.5), ("val", "004", "0040", "01", "g-c", 4.0, 21.5)]
    spec = _spec(tmp_path / "validation.parquet", rows)
    spec["partitions"]["val_values"] = ["val"]
    with pytest.warns(UserWarning, match="The 2 rows of the declared validation set are not used"), nirs4all.run(
        steps, _config(spec), workspace_path=tmp_path / "project", save_artifacts=False, save_charts=False, verbose=0,
    ):
        pass


def test_rows_without_a_sample_label_are_not_one_sample(tmp_path):
    """One empty name in training and one in test stopped the run: "the same sample in train and test"."""
    rows = [(row[0], None if row[2] in ("10", "0102") else row[1], *row[2:]) for row in _ROWS]
    with pytest.warns(UserWarning, match="1 of 4 training rows have no label in 'sid'"), _run(_config(_spec(tmp_path / "names.parquet", rows)), tmp_path / "project"):
        pass


def test_a_missing_group_or_scan_label_gives_one_block_and_a_warning(tmp_path):
    rows = [(*row[:3], None, None if row[1] == "002" else row[4], *row[5:]) for row in _ROWS]
    with pytest.warns(UserWarning, match="2 of 4 training rows have no label in 'group'"), _run(_config(_spec(tmp_path / "missing.parquet", rows)), tmp_path / "project"):
        pass


def test_group_and_scan_labels_do_not_need_to_be_wire_ids(tmp_path):
    rows = [(part, f"lot: {sid}", obs, f"scan {scan}", f"équipe {group}", x, y) for part, sid, obs, scan, group, x, y in _ROWS]
    with _run(_config(_spec(tmp_path / "labels.parquet", rows)), tmp_path / "project") as result:
        held = [row for row in result.predictions.to_dicts(load_arrays=True) if row["partition"] == "test" and row["fold_id"] == "final"]
        assert len(held) == 1
        assert list(held[0]["metadata"]["physical_sample_id"]) == ["0101", "0102"]
        assert list(held[0]["metadata"]["sid"]) == ["lot: 1", "lot: 1"]


@pytest.mark.parametrize("operation", ["reshape_reps_to_preprocessings", "reshape_reps_to_sources"])
def test_fusion_uses_the_specimen_id_instead_of_the_first_scan(tmp_path, operation):
    from nirs4all.operators.data.repetition import RepetitionConfig
    from nirs4all.pipeline.dagml.identity import mint_identity

    dataset = _config(_spec(tmp_path / "source.parquet", _ROWS)).get_dataset_at(0)
    with pytest.raises(ValueError, match="sample_id"):
        getattr(dataset, operation)(RepetitionConfig(column="scan"))
    getattr(dataset, operation)(RepetitionConfig(column="sid"))
    assert dataset.identity_columns == {"sample_id": "sid", "group_id": "group"}
    assert dataset.repetition is None
    identity = mint_identity(dataset)
    assert [identity.to_wire(i) for i in dataset.index_column("sample", {"partition": "train"})] == ["001", "002"]
    assert [identity.to_wire(i) for i in dataset.index_column("sample", {"partition": "test"})] == ["1"]
