"""The settings, labels, tags and folds of a run in Python stay with their models and samples."""

from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data import DatasetConfigs, SpectroDataset
from nirs4all.operators.filters import MetadataFilter

pytestmark = pytest.mark.sklearn

RNG = np.random.default_rng(8)
X = RNG.normal(size=(24, 6)) @ RNG.normal(size=(6, 12)) + 0.1 * RNG.normal(size=(24, 12))
Y = X[:, 1] - 0.5 * X[:, 4] + 0.2 * RNG.normal(size=24)
BATCH = np.array(["good", "bad", "good", "good", "bad", "good"] * 4)


def _dataset(y: np.ndarray = Y) -> SpectroDataset:
    dataset = SpectroDataset("lab")
    dataset.add_samples(X, {"partition": "train"})
    dataset.add_targets(y)
    dataset.add_metadata(pd.DataFrame({"batch": BATCH}))
    return dataset


@pytest.mark.parametrize("refit", [False, True])
def test_the_name_of_a_choice_belongs_to_its_parameters(refit: bool, tmp_path: Path) -> None:
    steps = [KFold(3), {"model": PLSRegression(), "n_components": {"_range_": [1, 3, 1]}}]
    with nirs4all.run(steps, _dataset(), refit=refit, workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        rows = result.predictions.filter_predictions()
    held = [row for row in rows if row["partition"] == "val" and row["fold_id"].startswith("fold")]
    assert len(held) == 9 and any(row["fold_id"] == "final" for row in rows) is refit
    counts: dict[str, set[int]] = {}
    for row in held:
        train, rest = list(KFold(3).split(X))[int(row["fold_id"][4:])]
        errors = [np.sqrt(np.mean((np.ravel(PLSRegression(count).fit(X[train], Y[train]).predict(X[rest])) - Y[rest]) ** 2)) for count in (1, 2, 3)]
        found = np.flatnonzero(np.isclose(errors, row["val_score"], rtol=1e-8)) + 1
        assert found.tolist() == [row["best_params"]["n_components"]] if row["best_params"] else len(found) == 1
        counts.setdefault(row["config_name"], set()).update(found.tolist())
    assert sorted(map(sorted, counts.values())) == [[1], [2], [3]]


@pytest.mark.parametrize("scaled", [False, True])
def test_the_weights_of_the_classes_keep_their_whole_numbers(scaled: bool, tmp_path: Path) -> None:
    kinds = (Y > np.quantile(Y, 0.4)).astype(int)
    model = LogisticRegression(class_weight={0: 1, 1: 5}, tol=1e-9, max_iter=5000)
    model = make_pipeline(StandardScaler(), model) if scaled else model
    with nirs4all.run([StratifiedKFold(3), model], _dataset(kinds), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        rows = [row for row in result.predictions.filter_predictions(partition="val") if row["fold_id"].startswith("fold")]
    assert len(rows) == 3
    for row in rows:
        at = np.asarray(row["sample_indices"])
        rest = np.setdiff1d(np.arange(24), at)
        np.testing.assert_allclose(row["y_proba"], model.fit(X[rest], kinds[rest]).predict_proba(X[at]), atol=1e-7)


def test_a_tag_of_the_metadata_follows_its_samples(tmp_path: Path) -> None:
    """The folds have some of the samples, in another order."""
    order = np.random.default_rng(1).permutation(24)[:20]
    folds = [(np.delete(order, np.s_[start : start + 5]).tolist(), order[start : start + 5].tolist()) for start in (0, 5, 10, 15)]
    path = tmp_path / "folds.json"
    path.write_text(json.dumps([{"train": train, "val": held} for train, held in folds]))
    rule = MetadataFilter("batch", values_to_exclude=["bad"], tag_name="bad_batch")
    steps = [{"split": str(path)}, {"tag": rule}, {"branch": {"by_tag": "bad_batch", "steps": {"true": [StandardScaler()], "false": [StandardScaler()]}}}, {"merge": "concat"}, Ridge()]
    with pytest.warns(UserWarning, match="4 of 24"), nirs4all.run(steps, _dataset(), workspace_path=tmp_path / "ws", save_charts=False, verbose=0) as result:
        rows = [row for row in result.predictions.filter_predictions(partition="val") if row["fold_id"].startswith("fold")]
    seen = []
    for row in rows:
        at, (train, held) = np.asarray(row["sample_indices"]), folds[int(row["fold_id"][4:])]
        assert set(at) == set(held)
        scaled = X.copy()
        for kind in ("good", "bad"):
            learned = [sample for sample in train if BATCH[sample] == kind]
            scaled[BATCH == kind] = StandardScaler().fit(X[learned]).transform(X[BATCH == kind])
        np.testing.assert_allclose(np.ravel(row["y_pred"]), Ridge().fit(scaled[train], Y[train]).predict(scaled[at]), rtol=1e-8)
        seen += at.tolist()
    assert sorted(seen) == sorted(order.tolist())


def test_a_run_leaves_the_dataset_of_the_user_as_it_was(tmp_path: Path) -> None:
    dataset = _dataset()
    dataset.set_folds([(list(range(12)), list(range(12, 24)))])
    path = tmp_path / "holdout.json"
    path.write_text(json.dumps([{"train": list(range(16)), "val": list(range(16, 24))}]))
    nirs4all.run([{"split": str(path)}, Ridge()], dataset, workspace_path=tmp_path / "ws", save_charts=False, verbose=0).close()
    np.testing.assert_array_equal(dataset.x({"partition": "train"}), X)
    assert len(dataset.x({"partition": "test"})) == 0
    assert [(list(train), list(held)) for train, held in dataset.folds] == [(list(range(12)), list(range(12, 24)))]
    assert list(dataset.metadata().columns) == ["batch"] and dataset.metadata()["batch"].tolist() == BATCH.tolist()


@pytest.mark.parametrize("with_text", [False, True])
def test_the_metadata_of_a_mapping_keep_their_types(with_text: bool) -> None:
    given = {"temperature": np.array([20.5, np.nan, 22.0]), "count": np.array([1, 2, 10]), "enabled": np.array([True, False, True])}
    given |= {"batch": np.array(["a", "b", "a"], dtype=object)} if with_text else {}
    table = DatasetConfigs({"X": np.eye(3), "y": np.arange(3.0), "metadata": given}).get_datasets()[0].metadata()
    for name, values in given.items():
        np.testing.assert_array_equal(table[name].to_numpy(), values)
        assert table[name].dtype.kind == values.dtype.kind


def test_an_import_leaves_the_root_logger() -> None:
    code = "import logging; root = logging.getLogger(); from nirs4all import run; from nirs4all_core import generator; print(root.handlers, root.level)"
    answer = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert answer.stdout.split() == ["[]", str(logging.WARNING)]
