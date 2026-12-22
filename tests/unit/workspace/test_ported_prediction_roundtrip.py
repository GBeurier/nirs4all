"""Data written by a run is read back exactly from its project.

Replaces the 1.10.0 checks of the SQLite ``WorkspaceStore`` and of the
``Predictions`` flush. The expected rows, folds and targets come from the
arrays given to the run, and the predictions from scikit-learn.
"""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold

import nirs4all
from nirs4all.data import Predictions, SpectroDataset
from nirs4all.workspace.store import WorkspaceStore

N_TRAIN = 30
N_ROWS = 38
ARRAYS = ("sample_indices", "y_true", "y_pred", "y_proba", "weights")


def _spectra() -> np.ndarray:
    """Return single precision spectra, the precision a dataset keeps."""
    return np.random.default_rng(71).normal(size=(N_ROWS, 5)).astype(np.float32)


def _problem(name: str):
    """Return targets, splitter, estimator and specimen labels of one profile."""
    x = _spectra()
    signal = 2.0 * x[:, 0].astype(float) - x[:, 3]
    groups = np.array([f"plant-{i // 2:02d}" for i in range(N_ROWS)])
    if name == "regression":
        # A large baseline does not survive a float32 round trip.
        return signal + 123456.789, KFold(3, shuffle=True, random_state=1), Ridge(alpha=0.5), groups
    if name == "multi_target":
        return np.column_stack([signal, 100.0 * x[:, 1], x[:, 2] - 7.0]).astype(float), KFold(3), PLSRegression(2), groups
    if name == "grouped":
        return signal, GroupKFold(3), Ridge(alpha=0.5), groups
    if name == "text_classes":
        labels = np.array(["thé \U0001f33f", "blé dur", "42"])
        return labels[np.digitize(signal, [-1.0, 1.0])], StratifiedKFold(3), LogisticRegression(), groups
    labels = np.array([(1 << 53) + 1, -7], dtype=np.int64)
    return labels[(signal > 0).astype(int)], StratifiedKFold(3), LogisticRegression(), groups


def _dataset(name: str, y: np.ndarray, groups: np.ndarray) -> SpectroDataset:
    x = _spectra()
    dataset = SpectroDataset(name)
    dataset.set_task_type("classification" if name.endswith("classes") else "regression")
    dataset.add_samples(x[:N_TRAIN], {"partition": "train"})
    dataset.add_samples(x[N_TRAIN:], {"partition": "test"})
    dataset.add_targets(y)
    dataset.add_metadata(groups[:, None], headers=["plant"])
    if name == "grouped":
        dataset.set_repetition("plant")
    return dataset


def _files(project: Path) -> dict[Path, tuple[str, int]]:
    return {
        path.relative_to(project): (sha256(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)
        for path in project.rglob("*") if path.is_file()
    }


def _absent(value) -> bool:
    return value is None or np.size(value) == 0


def _assert_same_arrays(actual: dict, expected: dict) -> None:
    for field in ARRAYS:
        if _absent(expected[field]):
            assert _absent(actual[field]), f"{field} was invented when it was read back"
            continue
        left, right = np.asarray(actual[field]), np.asarray(expected[field])
        assert left.shape == right.shape
        np.testing.assert_array_equal(left, right)


@pytest.mark.parametrize("name", ["regression", "multi_target", "grouped", "text_classes", "integer_classes"])
def test_every_stored_partition_returns_the_declared_rows(tmp_path: Path, name: str) -> None:
    x = _spectra()
    y, splitter, estimator, groups = _problem(name)
    folds = list(splitter.split(x[:N_TRAIN], y[:N_TRAIN], groups[:N_TRAIN]))
    project = tmp_path / "project"
    with nirs4all.run(
        [splitter, clone(estimator)], _dataset(name, y, groups), engine="dag-ml",
        workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        live = {row["id"]: row for row in result.predictions.filter_predictions(load_arrays=True)}
    before = _files(project)

    def values(row: dict, field: str) -> np.ndarray:
        return Predictions.classification_labels(row, field) if name.endswith("classes") else np.asarray(row[field])

    with Predictions.from_workspace(project) as reopened, WorkspaceStore.open_readonly(project) as store:
        restored = {row["id"]: row for row in reopened.filter_predictions(load_arrays=True)}
        assert restored.keys() == live.keys()
        assert {row["prediction_id"] for row in store.query_predictions().to_dicts()} == live.keys()
        for prediction_id, row in restored.items():
            _assert_same_arrays(row, live[prediction_id])
            _assert_same_arrays(store.get_prediction(prediction_id, load_arrays=True), live[prediction_id])
            for field in ("partition", "fold_id", "metric", "task_type", "train_score", "val_score", "test_score", "scores"):
                assert row[field] == live[prediction_id][field], field
            # The truth is the declared target of each listed row, at full precision.
            np.testing.assert_array_equal(np.squeeze(values(row, "y_true")), y[row["sample_indices"]])

        by_scope = {(row["partition"], row["fold_id"]): row for row in restored.values()}
        assert len(by_scope) == len(restored)
        scopes = {("val", str(fold)): (fit, held) for fold, (fit, held) in enumerate(folds)}
        scopes |= {("train", str(fold)): (fit, fit) for fold, (fit, _) in enumerate(folds)}
        scopes |= {("test", str(fold)): (fit, np.arange(N_TRAIN, N_ROWS)) for fold, (fit, _) in enumerate(folds)}
        scopes[("test", "final")] = (np.arange(N_TRAIN), np.arange(N_TRAIN, N_ROWS))
        scopes[("train", "final")] = (np.arange(N_TRAIN), np.arange(N_TRAIN))
        for scope, (fit, scored) in scopes.items():
            row = by_scope[scope]
            ids = np.asarray(row["sample_indices"])
            np.testing.assert_array_equal(np.sort(ids), np.sort(scored))
            fitted = clone(estimator).fit(x[fit], y[fit])
            expected = fitted.predict(x[ids])
            if name.endswith("classes"):
                np.testing.assert_array_equal(np.ravel(values(row, "y_pred")), expected)
                axis = row["result_metadata"]["dagml_projection"]["classification_axis"]
                columns = [axis["label_names"].index(str(label)) for label in fitted.classes_]
                np.testing.assert_allclose(row["y_proba"][:, columns], fitted.predict_proba(x[ids]), rtol=1e-6, atol=1e-6)
            else:
                assert _absent(row["y_proba"])
                np.testing.assert_allclose(np.squeeze(row["y_pred"]), np.squeeze(expected), rtol=1e-6, atol=1e-6)
    assert _files(project) == before


def test_filters_and_metadata_reads_select_whole_predictions(tmp_path: Path) -> None:
    project = tmp_path / "project"
    live = {}
    for name in ("regression", "grouped"):
        y, splitter, _, groups = _problem(name)
        pipeline = [splitter, {"branch": {"ridge": [Ridge()], "pls": [PLSRegression(2)]}}]
        with nirs4all.run(
            pipeline, _dataset(name, y, groups), engine="dag-ml", workspace_path=project, save_charts=False, verbose=0,
        ) as result:
            live |= {row["id"]: row for row in result.predictions.filter_predictions(load_arrays=True)}
    with WorkspaceStore.open_readonly(project) as store:
        def select(**filters) -> set[str]:
            return {row["prediction_id"] for row in store.query_predictions(**filters).to_dicts()}

        def expected(**fields) -> set[str]:
            return {key for key, row in live.items() if all(row[field] == value for field, value in fields.items())}

        assert select() == live.keys()
        for dataset in ("regression", "grouped"):
            assert select(dataset_name=dataset) == expected(dataset_name=dataset)
            for partition in ("train", "val", "test"):
                assert select(dataset_name=dataset, partition=partition) == expected(dataset_name=dataset, partition=partition)
        assert select(fold_id="final") == expected(fold_id="final")
        assert select(dataset_name="other").union(select(partition="val", fold_id="final")) == set()
        chains = {row["chain_id"] for row in live.values()}
        assert len(chains) == 4  # Two datasets and two models.
        for chain_id in chains:
            rows = store.get_chain_predictions(chain_id).to_dicts()
            assert {row["prediction_id"] for row in rows} == expected(chain_id=chain_id)
            assert len({(row["dataset_name"], row["model_class"]) for row in rows}) == 1
    with Predictions.from_workspace(project, dataset_name="grouped", load_arrays=False) as light:
        rows = light.filter_predictions(load_arrays=False)
        assert {row["id"] for row in rows} == expected(dataset_name="grouped")
        for row in rows:
            assert row["val_score"] == live[row["id"]]["val_score"]
            assert not np.size(row.get("y_pred", ()))


@pytest.mark.parametrize("missing", ["absent", "empty"])
def test_a_location_without_a_project_is_not_an_empty_history(tmp_path: Path, missing: str) -> None:
    location = tmp_path / "typo"
    if missing == "empty":
        location.mkdir()
    for read in (Predictions.from_workspace, WorkspaceStore.open_readonly):
        with pytest.raises(FileNotFoundError):
            read(location)
    assert location.exists() is (missing == "empty")
    assert not list(location.glob("*"))


def test_training_on_every_row_keeps_one_final_prediction_after_reopening(tmp_path: Path) -> None:
    """The final model has no held-out score, live or reopened."""
    x = np.array([[31.0], [30.1], [33.0], [35.0], [36.0], [37.0]])
    with nirs4all.run(
        [KFold(2), {"model": PLSRegression(1), "name": "identity"}], (x, x.ravel()), engine="dag-ml",
        workspace_path=tmp_path / "project", save_charts=False, verbose=0,
    ) as result:
        (final,) = result.predictions.filter_predictions(fold_id="final", load_arrays=True)
        assert final["partition"] == "train"
        assert result.best["id"] == result.final["id"] == final["id"]
        assert result.final_score is None
        assert final["test_score"] is None
    with Predictions.from_workspace(tmp_path / "project") as reopened:
        (stored,) = reopened.filter_predictions(fold_id="final", load_arrays=True)
    assert stored["id"] == final["id"]
    np.testing.assert_array_equal(np.sort(stored["sample_indices"]), np.arange(6))
    np.testing.assert_allclose(np.ravel(stored["y_pred"]), x[stored["sample_indices"]].ravel(), rtol=0, atol=1e-6)
    np.testing.assert_array_equal(stored["y_pred"], final["y_pred"])


def test_deleting_one_run_keeps_an_identical_sibling_usable(tmp_path: Path) -> None:
    """Two runs of one recipe store the same bytes; deleting one keeps the other."""
    x = _spectra()
    y, splitter, estimator, groups = _problem("regression")
    project = tmp_path / "project"
    chains, live = [], []
    for name in ("first", "second"):
        with nirs4all.run(
            [splitter, clone(estimator)], _dataset("regression", y, groups), name=name, engine="dag-ml",
            workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
        ) as result:
            chains.append(result.best["chain_id"])
            live.append({row["id"]: row for row in result.predictions.filter_predictions(load_arrays=True)})
    with WorkspaceStore(project) as store:
        deleted = store.get_chain(chains[0])["run_id"]
        store.delete_run(deleted)
    with Predictions.from_workspace(project) as reopened:
        restored = {row["id"]: row for row in reopened.filter_predictions(load_arrays=True)}
    assert restored.keys() == live[1].keys()
    for prediction_id, row in restored.items():
        _assert_same_arrays(row, live[1][prediction_id])
    replay = nirs4all.predict(chain_id=chains[1], data=x[N_TRAIN:], workspace_path=project, trust_host_state=True, verbose=0)
    expected = clone(estimator).fit(x[:N_TRAIN], y[:N_TRAIN]).predict(x[N_TRAIN:])
    np.testing.assert_allclose(np.ravel(replay.y_pred), expected, rtol=1e-6)
    with pytest.raises((KeyError, ValueError, RuntimeError)):
        nirs4all.predict(chain_id=chains[0], data=x[N_TRAIN:], workspace_path=project, trust_host_state=True, verbose=0)
