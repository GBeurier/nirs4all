"""Verify held-out inference from the fitted native and mixed CV models."""

import numpy as np
import pytest
from sklearn.model_selection import KFold
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.data.dataset import SpectroDataset
from nirs4all.workspace.store import WorkspaceStore

roles = pytest.importorskip("n4m.roles")
pytestmark = pytest.mark.methods


@pytest.mark.parametrize(("task", "topology"), [
    ("regression", "serial"),
    ("regression", "concat"),
    ("classification", "native"),
    ("classification", "mixed"),
])
def test_native_model_predicts_held_out_in_each_cv_fold(tmp_path, task, topology):
    """Cold predictions must match the fold fits even if all external targets change."""
    classification = task == "classification"
    rng = np.random.default_rng(945 if classification else 907)
    x = rng.normal(size=(36, 7)).astype(np.float32)
    train, test = np.arange(27), np.arange(27, len(x))
    if classification:
        y = (x[:, 0] + x[:, 2] + rng.normal(size=len(x)) / 5 > 0).astype(int)
        changed = 1 - y[test]
    else:
        y = (x[:, 0] - x[:, 2] + rng.normal(size=len(x)) / 5).astype(np.float32)
        changed = 50.0 - 4.0 * y[test]
    ids = np.asarray([f"scan.{(i * 13 + 19) % 97:02d}" for i in range(len(x))])
    by_id = {sample_id: index for index, sample_id in enumerate(ids)}

    def transforms(*, oracle=False):
        if topology == "serial":
            return [roles.SNV(), StandardScaler(), roles.VarianceFilter(top_k=5)]
        if topology == "concat":
            if oracle:
                return [FeatureUnion([("snv", roles.SNV()), ("scaled", StandardScaler())])]
            return [{"concat_transform": [roles.SNV(), StandardScaler()]}]
        return [roles.SNV(), StandardScaler()] if topology == "mixed" else [roles.SNV()]

    def model():
        return roles.PLSLogistic(n_components=2) if classification else roles.CPPLS(n_components=2)

    folds = list(KFold(3).split(train))
    oracles = [make_pipeline(*transforms(oracle=True), model()).fit(x[fit].astype(float), y[fit] if classification else y[fit].astype(float))
               for fit, _ in folds]
    if classification:
        assert all(np.array_equal(oracle.classes_, [0, 1]) for oracle in oracles)
    else:
        assert np.ptp([pred.predict(x[test].astype(float)).ravel()[0] for pred in oracles]) > 0.01

    observed = []
    for variation, held_out in enumerate((y[test], changed)):
        targets = y.copy()
        targets[test] = held_out
        dataset = SpectroDataset("mixed_holdout")
        for partition, positions in (("train", train), ("test", test)):
            dataset.add_samples(x[positions], {"partition": partition})
            dataset.add_targets(targets[positions])
        dataset.set_task_type(task)
        dataset.add_metadata(ids[:, None], headers=["observation"])
        dataset.set_identity_columns(observation_id="observation")
        project = tmp_path / f"held-out-{variation}"
        with nirs4all.run(
            [*transforms(), KFold(3), {"model": model()}], dataset,
            workspace_path=project, refit=False, save_artifacts=False, save_charts=False, verbose=0,
        ) as result:
            assert result.execution_lane == ("native_methods" if topology == "native" else "mixed")
            chain_id = result.best["chain_id"]
        with WorkspaceStore.open_readonly(project) as workspace:
            (chain,) = workspace.query_chain_summaries(chain_id=chain_id).to_dicts()
            assert chain["cv_fold_count"] == 3
            published = list(workspace.iter_prediction_records(run_id=chain["native_run_id"]))
        assert not any(row["fold_id"] == "final" for row in published)
        fold_rows = [row for row in published if row["fold_id"].isdigit()]
        expected_keys = {(part, fold) for part in ("train", "val", "test") for fold in range(3)}
        assert len(fold_rows) == len(expected_keys)
        predictions = {}
        for row in fold_rows:
            partition, fold = row["partition"], int(row["fold_id"])
            fit, val = folds[fold]
            expected_indices = {"train": fit, "val": val, "test": test}[partition]
            assert len(row["sample_ids"]) == len(expected_indices)
            assert set(row["sample_ids"]) == set(ids[expected_indices])
            positions = [by_id[sample] for sample in row["sample_ids"]]
            features = x[positions].astype(float)
            np.testing.assert_array_equal(row["y_true"].ravel(), targets[positions])
            points = row["y_pred"].ravel()
            oracle = oracles[fold]
            if classification:
                np.testing.assert_array_equal(points, oracle.predict(features).ravel())
                axis = row["result_metadata"]["dagml_projection"]["classification_axis"]
                assert axis["class_labels"] == [0, 1]
                probabilities = row["y_proba"]
                assert probabilities.shape == (len(positions), 2)
                np.testing.assert_allclose(probabilities, oracle.predict_proba(features), rtol=1e-10, atol=1e-10)
                values = zip(points, map(tuple, probabilities), strict=True)
            else:
                np.testing.assert_allclose(points, oracle.predict(features).ravel(), rtol=1e-10, atol=1e-10)
                values = points
            predictions[partition, fold] = dict(zip(row["sample_ids"], values, strict=True))
        assert set(predictions) == expected_keys
        observed.append(predictions)
    assert observed[0] == observed[1]
