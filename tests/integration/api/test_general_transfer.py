"""Public transfer must freeze captured transforms and train only the new model."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.pipeline.dagml.general_archive import load_general_archive
from nirs4all.pipeline.dagml.host_container import open_n4a_source
from tests._runner_guard import forbid_pipeline_runner


def _source_snapshot(root: Path, bundle: Path):
    paths = [root / "catalog.sqlite", root / "objects", *root.joinpath("objects").rglob("*")]
    return {
        path.relative_to(root): (path.read_bytes() if path.is_file() else None, path.stat().st_mtime_ns, path.stat().st_ctime_ns)
        for path in paths
    }, bundle.read_bytes()


@pytest.mark.parametrize("source_kind,sweep", [("prediction", False), ("bundle", False), ("prediction", True), ("bundle", True)])
@pytest.mark.parametrize("replace", [False, True])
def test_transfer_freezes_preprocessing_and_replays_without_fit(tmp_path, monkeypatch, source_kind, sweep, replace):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(32)
    old_x = rng.normal(size=(36, 5))
    old_y = (old_x[:, 0] + 50).astype(np.float32)
    new_x = rng.normal(size=(24, 5)) + 5
    new_y = (new_x[:, 1] - 80).astype(np.float32)
    model = {"_or_": [Ridge(0.1), Ridge(1.0)]} if sweep else Ridge(0.1)
    initial = nirs4all.run([StandardScaler(), {"y_processing": MinMaxScaler()}, KFold(3), {"model": model}],
                           (old_x, old_y), verbose=0, save_charts=False)
    with initial:
        bundle = initial.export(tmp_path / "source.n4a")
        loaded = load_general_archive(bundle)["artifact"]["estimator"]
        new_model = Ridge(9) if replace else None
        expected_model = clone(new_model if replace else loaded.estimator[-1])
        expected_model.fit(loaded.estimator[:-1].transform(new_x), loaded.y_transform.transform(new_y[:, None]).ravel())
        expected = loaded.y_transform.inverse_transform(expected_model.predict(loaded.estimator[:-1].transform(new_x))[:, None]).ravel()
        source = initial.best if source_kind == "prediction" else bundle
        project = Path(initial.best["workspace_path"])
        before = _source_snapshot(project, bundle)
        trust = {"trust_host_state": True} if source_kind == "prediction" else {}

        def forbid_fit(*args, **kwargs):
            raise AssertionError("transfer fitted a captured transformation")

        monkeypatch.setattr(StandardScaler, "fit", forbid_fit)
        monkeypatch.setattr(MinMaxScaler, "fit", forbid_fit)
        forbid_pipeline_runner(monkeypatch)
        with nirs4all.retrain(source, (new_x, new_y), mode="transfer", new_model=new_model,
                             verbose=0, save_charts=False, save_artifacts=False, results_path=tmp_path / "new", **trust) as result:
            assert result.execution_engine == "dag-ml"
            assert len(result._dagml_refit_artifacts) == 1
            assert np.isnan(result.cv_best_score)
            lineage = result._retrain_lineage
            assert lineage["preprocessing_frozen"] is True
            assert lineage["model_learned_state_reused"] is False
            assert lineage["model_replaced"] is replace
            exported = result.export(tmp_path / "transferred.n4a")
            with open_n4a_source(exported) as source_archive:
                assert source_archive.require_host().bundle_manifest["retrain_lineage"] == lineage
            monkeypatch.setattr(Ridge, "fit", forbid_fit)
            actual = nirs4all.predict(exported, new_x, verbose=0).y_pred
            np.testing.assert_allclose(np.asarray(actual).ravel(), expected, rtol=1e-6, atol=1e-6)
        assert before == _source_snapshot(project, bundle)


@pytest.mark.parametrize("source_kind", ["prediction", "bundle"])
def test_full_retrain_after_transfer_relearns_preprocessing(tmp_path, monkeypatch, source_kind):
    monkeypatch.chdir(tmp_path)
    x = np.random.default_rng(7).normal(size=(30, 4))
    with (
        nirs4all.run([StandardScaler(), KFold(3), {"model": Ridge()}], (x, x[:, 0]), verbose=0, save_charts=False) as initial,
        nirs4all.retrain(initial.best, (x + 40, x[:, 1]), mode="transfer", verbose=0, save_charts=False, trust_host_state=True) as transferred,
    ):
        source = transferred.best if source_kind == "prediction" else transferred.export(tmp_path / "transfer-source.n4a")
        trust = {"trust_host_state": True} if source_kind == "prediction" else {}
        with nirs4all.retrain(source, (x - 80, x[:, 2]), verbose=0, save_charts=False, save_artifacts=False, **trust) as full:
            exported = full.export(tmp_path / "full.n4a")
            model = load_general_archive(exported)["artifact"]["estimator"].estimator
            means = [value.mean_ for value in model.get_params(deep=True).values() if isinstance(value, StandardScaler)]
            assert means
            for mean in means:
                np.testing.assert_allclose(mean, (x - 80).mean(axis=0), atol=1e-5)
            assert full._retrain_lineage["learned_state_reused"] is False


def test_cold_full_retrain_after_transfer_uses_only_declarative_recipe(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x = np.random.default_rng(42).normal(size=(30, 4)).astype(np.float32)
    y = (3 * x[:, 1] + x[:, 2]).astype(np.float64)
    with (
        nirs4all.run(
            [StandardScaler(), {"y_processing": StandardScaler()}, KFold(3), {"model": Ridge()}],
            (x, y), verbose=0, save_charts=False,
        ) as initial,
        nirs4all.retrain(
            initial.best, (x + 40, y + 500), mode="transfer", verbose=0, save_charts=False, trust_host_state=True,
        ) as transferred,
    ):
        source = transferred.export(tmp_path / "source.n4a")

    x_new, y_new = x - 80, y - 1000
    data = tmp_path / "fresh.npz"
    probes = x_new[[17, 0, 9]] + np.float32(0.25)
    np.savez(data, X=x_new, y=y_new, probes=probes, probes_y=y_new[[17, 0, 9]] + 100)
    output = tmp_path / "predictions.npy"
    subprocess.run(
        [
            sys.executable, "-c", """
import sys
import joblib
import numpy as np
import nirs4all
from nirs4all.data import SpectroDataset
from nirs4all.pipeline.dagml import general_archive

def deny_hydration(*args, **kwargs):
    raise AssertionError("cold full retrain hydrated archived estimator state")

joblib.load = deny_hydration
general_archive.load_general_archive = deny_hydration
general_archive.load_host_joblib = deny_hydration
source, data, output = sys.argv[1:]
dataset = SpectroDataset("fresh")
with np.load(data, allow_pickle=False) as fresh:
    dataset.add_samples(fresh["X"], {"partition": "train"})
    dataset.add_targets(fresh["y"])
    dataset.add_samples(fresh["probes"], {"partition": "test"})
    dataset.add_targets(fresh["probes_y"])
with nirs4all.retrain(source, dataset, verbose=0, save_artifacts=False, save_charts=False) as result:
    assert result._retrain_lineage["learned_state_reused"] is False
    row, = result.predictions.filter_predictions(partition="test", fold_id="final", load_arrays=True)
    np.save(output, np.asarray(row["y_pred"]), allow_pickle=False)
""", str(source), str(data), str(output),
        ],
        check=True,
        cwd=tmp_path,
    )
    x_scaler, y_scaler = StandardScaler().fit(x_new), StandardScaler().fit(y_new.reshape(-1, 1))
    oracle = Ridge().fit(x_scaler.transform(x_new), y_scaler.transform(y_new.reshape(-1, 1)).ravel())
    transformed_prediction = oracle.predict(x_scaler.transform(probes)).astype(np.float64).reshape(-1, 1)
    expected = y_scaler.inverse_transform(transformed_prediction).ravel()
    np.testing.assert_allclose(np.load(output, allow_pickle=False).ravel(), expected, rtol=0, atol=1e-5)


@pytest.mark.parametrize("labels", [(3, 7), ("apple", "pear")])
def test_transfer_classification_preserves_recorded_class_axis_and_probabilities(tmp_path, monkeypatch, labels):
    monkeypatch.chdir(tmp_path)
    x = np.random.default_rng(4).normal(size=(40, 4)).astype(np.float32)
    y = np.where(x[:, 0] > 0, labels[0], labels[1])
    with nirs4all.run([StandardScaler(), KFold(2), {"model": LogisticRegression()}], (x, y), verbose=0, save_charts=False) as initial:
        # Dataset classification encoding precedes estimator training. The
        # fitted model retains that encoded axis, while the captured target
        # transformer and public prediction preserve the user's labels.
        source_bundle = initial.export(tmp_path / "source-classifier.n4a")
        source_capture = load_general_archive(source_bundle)["artifact"]["estimator"]
        assert len(source_capture.estimator.classes_) == 2
        with nirs4all.retrain(initial.best, (x + 2, y), mode="transfer", verbose=0, save_charts=False, save_artifacts=False, trust_host_state=True) as result:
            exported = result.export(tmp_path / "classifier.n4a")
            captured = load_general_archive(exported)["artifact"]["estimator"]
            np.testing.assert_array_equal(captured.estimator.classes_, source_capture.estimator.classes_)
            np.testing.assert_array_equal(captured.y_transform.classes_, sorted(labels))
            np.testing.assert_allclose(captured.estimator.predict_proba(x + 2).sum(axis=1), 1)
            expected = captured.predict(x + 2)
            assert set(np.asarray(expected).ravel()) <= set(labels)
            np.testing.assert_array_equal(
                np.asarray(nirs4all.predict(exported, x + 2, verbose=0).y_pred).ravel(),
                np.asarray(expected).ravel(),
            )


def test_transfer_trains_on_the_training_rows_when_the_data_declare_validation_and_test_rows(tmp_path):
    rng = np.random.default_rng(17)
    x, new = rng.normal(size=(60, 6)), rng.normal(size=(60, 6)) + 1
    y, new_y = x[:, 0] + 3, new[:, 1] - 2
    with nirs4all.run([StandardScaler(), Ridge()], (x, y), workspace_path=tmp_path / "source", verbose=0, save_charts=False) as source:
        bundle = source.export(tmp_path / "source.n4a")
    data = {"train_x": new[:30], "train_y": new_y[:30], "val_x": new[30:40], "val_y": new_y[30:40], "test_x": new[40:], "test_y": new_y[40:]}
    with pytest.warns(UserWarning, match="10 rows of the declared validation set are not used: .*mode='transfer'"):
        result = nirs4all.retrain(bundle, data, mode="transfer", verbose=0, save_charts=False)
    with result:
        exported = result.export(tmp_path / "transfer.n4a")
    scaler = StandardScaler().fit(x)
    expected = Ridge().fit(scaler.transform(new[:30]), new_y[:30]).predict(scaler.transform(x))
    np.testing.assert_allclose(np.ravel(nirs4all.predict(exported, x, verbose=0).y_pred), expected, atol=1e-6)


def test_transfer_keeps_the_fitted_branches_of_a_feature_merge(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(8)
    old, new = rng.normal(size=(36, 5)), rng.normal(size=(24, 5)) + 1
    target = 2 * new[:, 3] - new[:, 0]
    with nirs4all.run([KFold(3), {"branch": [[StandardScaler()], [PCA(2)]]}, {"merge": "features"}, {"model": Ridge()}],
                      (old, old[:, 0]), verbose=0, save_charts=False) as first:
        source = first.export(tmp_path / "source.n4a")
    with nirs4all.retrain(source, (new, target), mode="transfer", verbose=0, save_charts=False) as result:
        archive = result.export(tmp_path / "transferred.n4a")
    scaler, pca = StandardScaler().fit(old), PCA(2).fit(old)
    merged, rows = (np.hstack([scaler.transform(x), pca.transform(x)]) for x in (new, old))
    np.testing.assert_allclose(np.ravel(nirs4all.predict(archive, old, verbose=0).y_pred), Ridge().fit(merged, target).predict(rows), rtol=1e-4, atol=1e-5)
