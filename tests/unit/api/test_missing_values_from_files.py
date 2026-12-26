"""Missing values in files: IO reads them, and a run keeps the rows without a target out of the training."""

import numpy as np
import pytest

import nirs4all
from nirs4all.data.config import DatasetConfigs


@pytest.mark.parametrize("categorical", [False, True])
@pytest.mark.parametrize("policy", ["ignore", "remove_sample", "replace"])
def test_files_keep_the_alignment_of_spectra_targets_and_metadata(tmp_path, categorical, policy):
    (tmp_path / "x.csv").write_text("w\n1\n2\n3\n4\n")
    (tmp_path / "y.csv").write_text("y\na\n\nb\na\n" if categorical else "y\n10\n\n30\n40\n")
    (tmp_path / "m.csv").write_text("label\none\ntwo\nthree\nfour\n")
    config = {
        "train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv"), "train_group": str(tmp_path / "m.csv"),
        "global_params": {"has_header": True, "delimiter": ";"},
        "train_y_params": {"na": {"policy": policy, "fill": {"method": "value", "fill_value": "unknown" if categorical else 7}}},
    }
    loaded = DatasetConfigs.from_io(config).get_dataset_at(0)
    keep = [1, 3, 4] if policy == "remove_sample" else [1, 2, 3, 4]
    np.testing.assert_array_equal(loaded.x({}), np.asarray(keep).reshape(-1, 1))
    targets = np.asarray(loaded.y({"y": "raw"})).ravel()
    assert len(targets) == len(keep)
    if not categorical and policy == "remove_sample":
        np.testing.assert_array_equal(targets, [10, 30, 40])
    elif not categorical:
        # IO never imputes targets: ignore and replace keep the missing value.
        np.testing.assert_array_equal(targets, [10, np.nan, 30, 40])
    np.testing.assert_array_equal(np.asarray(loaded.metadata({})).ravel(), ["one", "three", "four"] if policy == "remove_sample" else ["one", "two", "three", "four"])


def test_files_refuse_a_missing_target_when_the_policy_is_abort(tmp_path):
    (tmp_path / "x.csv").write_text("w\n1\n2\n")
    (tmp_path / "y.csv").write_text("y\n1\n\n")
    with pytest.raises(ValueError, match="NA"):
        DatasetConfigs.from_io({"train_x": str(tmp_path / "x.csv"), "train_y": str(tmp_path / "y.csv"), "train_y_params": {"na": {"policy": "abort"}}})


def test_a_run_accepts_canonical_na_file_configuration(tmp_path, monkeypatch):
    x_path, y_path = tmp_path / "x.csv", tmp_path / "y.csv"
    x_path.write_text("w;v\n" + "".join(f"{index};{index % 2}\n" for index in range(24)))
    y_path.write_text("class\n" + "".join("\n" if index in {3, 8} else ("a\n" if index % 2 else "b\n") for index in range(24)))
    dataset = DatasetConfigs.from_io({"train_x": str(x_path), "train_y": str(y_path), "train_y_params": {"na": {"policy": "remove_sample"}}}, task_type="binary_classification")
    with nirs4all.run(
        ["sklearn.preprocessing.StandardScaler", {"class": "sklearn.model_selection.StratifiedKFold", "params": {"n_splits": 3}}, "sklearn.linear_model.LogisticRegression"],
        dataset, workspace_path=tmp_path / "workspace", verbose=0, save_charts=False,
    ) as result:
        assert np.isfinite(result.cv_best_score)
