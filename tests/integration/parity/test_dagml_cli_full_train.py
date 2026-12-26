"""No-splitter REFIT parity across DAG-ML's Python and CLI mechanisms."""

from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from nirs4all.data.config import DatasetConfigs
from tests._core_reads import predict_stored

from ._datasets import dataset_path


@pytest.mark.parity
@pytest.mark.parametrize("with_preprocessing", [False, True])
def test_by_source_auto_exports_each_explicit_fitted_model_cold(tmp_path, monkeypatch, with_preprocessing: bool) -> None:
    """Independent source archives replay cold with no held-out winner."""
    import nirs4all

    from .test_dagml_cli_runner import _two_source_distinct_dataset

    dataset = _two_source_distinct_dataset()
    train_sources = [values.copy() for values in dataset.x({"partition": "train"}, "2d", concat_source=False)]
    test_sources = [values.copy() for values in dataset.x({"partition": "test"}, "2d", concat_source=False)]
    targets = np.asarray(dataset.y({"partition": "train"})).ravel()
    prefix = [StandardScaler()] if with_preprocessing else []
    pipeline = [
        {"branch": {"by_source": True, "steps": {
            "source_0": [*prefix, {"model": Ridge(alpha=1.0)}],
            "source_1": [*prefix, {"model": Ridge(alpha=1.0)}],
        }}},
        {"merge": "auto"},
    ]

    workspace = tmp_path / "workspace"
    cases = []
    with nirs4all.run(
        pipeline, dataset, workspace_path=workspace,
        save_charts=False, verbose=0,
    ) as result:
        assert np.isnan(result.cv_best_score)
        assert not result.best
        final_rows = result.predictions.filter_predictions(partition="test", fold_id="final")
        assert len(final_rows) == 2 and {row["branch_name"] for row in final_rows} == {"source_0", "source_1"}
        for row in final_rows:
            branch = int(row["branch_name"].removeprefix("source_"))
            oracle = make_pipeline(StandardScaler(), Ridge(alpha=1.0)) if with_preprocessing else Ridge(alpha=1.0)
            oracle.fit(train_sources[branch], targets)
            expected = oracle.predict(test_sources[branch]).ravel()
            archive = result.export(tmp_path / f"source_{branch}.n4a", source=row)
            cases.append((archive, test_sources[branch], expected))

    monkeypatch.setattr(Ridge, "fit", lambda *args, **kwargs: pytest.fail("a prediction does not fit"))
    for archive, raw, expected in cases:
        np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, raw).y_pred), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parity
@pytest.mark.parametrize("with_cv", [False, True], ids=["full-train", "cv"])
@pytest.mark.parametrize("heldout", ["train-only", "only-a", "unknown"])
def test_by_metadata_concat_predicts_the_rows_of_every_trained_partition(
    tmp_path, monkeypatch, with_cv, heldout,
) -> None:
    """One retained model per training group. A warning names the held-out rows that no model can predict."""
    from nirs4all_core import native_workspace, open_workspace
    from sklearn.model_selection import KFold

    import nirs4all
    from nirs4all.data import SpectroDataset


    sequence = np.arange(24, dtype=float)
    x = np.column_stack((sequence, sequence**2))
    y = x[:, 0] + .01 * x[:, 1]
    groups = np.array(["a", "b"] * 10 + ["a"] * 3 + ["alien" if heldout == "unknown" else "a"])
    training = np.arange(20)
    testing = np.arange(20, 24) if heldout != "train-only" else np.array([], dtype=int)
    dataset = SpectroDataset("partition-coverage")
    dataset.add_samples(x[training], indexes={"partition": "train"}, headers=["X", "Y"])
    dataset.add_targets(y[training, None])
    dataset.add_metadata(groups[training, None], headers=["group"])
    if testing.size:
        dataset.add_samples(x[testing], indexes={"partition": "test"})
        dataset.add_targets(y[testing, None])
        dataset.add_metadata(groups[testing, None], headers=["group"])

    pipeline = [
        *([KFold(2)] if with_cv else []),
        {"branch": {"by_metadata": "group", "steps": [{"model": Ridge()}]}},
        {"merge": "concat"},
    ]
    workspace = tmp_path / "workspace"
    native_workspace(workspace, "create", project_id="separation-coverage")

    def run():
        return nirs4all.run(pipeline, dataset, workspace_path=workspace, save_charts=False, verbose=0)

    x_train = dataset.x({"partition": "train"}, layout="2d")
    y_train = np.asarray(dataset.y({"partition": "train"})).ravel()

    def fits(indices):
        return {
            group: Ridge().fit(x_train[local], y_train[local])
            for group in ("a", "b")
            if (local := indices[groups[indices] == group]).size
        }

    def points(models, queries, labels):
        return np.asarray([models[group].predict(query[None])[0] for group, query in zip(labels, queries, strict=True)])

    expected_ids = [f"{dataset.content_hash()}.s{index}" for index in range(len(training) + len(testing))]
    full = fits(training)
    assert set(full) == {"a", "b"}

    def compare(row, indices, expected):
        assert len(row["sample_ids"]) == len(set(row["sample_ids"])) == len(indices)
        indexed = dict(zip([expected_ids[i] for i in indices], expected, strict=True))
        assert set(row["sample_ids"]) == indexed.keys()
        np.testing.assert_allclose(np.ravel(row["y_pred"]), [indexed[sid] for sid in row["sample_ids"]], rtol=0, atol=1e-6)

    # Metadata is part of the prediction contract. This fresh request includes
    # both groups in a different order than their physical training positions.
    replay_x = np.asarray([[16.0, 256.0], [3.0, 9.0], [18.0, 324.0], [5.0, 25.0]], dtype=x_train.dtype)
    replay_groups = ["b", "a", "a", "b"]
    replay_ids = ["r.11", "r.2", "r.01", "r.9"]
    expected_replay = points(full, replay_x, replay_groups)

    if heldout == "unknown":
        with pytest.warns(UserWarning, match=r"1 of 4 test rows are in no group with training rows \('group': alien\)"), run():
            pass
    else:
        with run():
            pass
    predictable = testing[groups[testing] != "alien"]
    with open_workspace(workspace) as project:
        run_record, = project.runs()
        assert run_record["model_retained"]
        chain = run_record["run_id"]
        rows = project.query_predictions(chain)
        holdout = [row for row in rows if row["partition"] == "test" and row["fold_id"] == "final" and row.get("branch_name") is None]
        if testing.size:
            row, = holdout
            compare(row, predictable, points(full, dataset.x({"partition": "test"}, layout="2d")[predictable - len(training)], groups[predictable]))
        else:
            assert not any(row["partition"] == "test" for row in rows)
            assert not holdout
        if with_cv:
            for fold, (fit, val) in enumerate(KFold(2).split(x_train)):
                row, = [row for row in rows if row["partition"] == "val" and row["fold_id"] == f"fold{fold}" and row.get("branch_name") is None]
                compare(row, val, points(fits(fit), x_train[val], groups[val]))
        else:
            row, = [row for row in rows if row["partition"] == "train" and row["fold_id"] == "final" and row.get("branch_name") is None]
            compare(row, training, points(full, x_train, groups[training]))

    def forbid_refit(*args, **kwargs):
        pytest.fail("Retained metadata routing attempted to refit")

    monkeypatch.setattr(Ridge, "fit", forbid_refit)
    with open_workspace(workspace) as project:
        model = project.export_model(chain, tmp_path / "model.n4a")
    inputs = {"X": replay_x, "metadata": {"group": replay_groups}, "sample_ids": replay_ids}
    cold = nirs4all.predict(model, inputs)
    assert cold.sample_ids == replay_ids
    np.testing.assert_allclose(np.ravel(cold.y_pred), expected_replay, rtol=0, atol=1e-6)
    with pytest.raises(ValueError, match="(?i)partition"):
        nirs4all.predict(model, {**inputs, "metadata": {"group": [*replay_groups[:-1], "alien"]}})
