"""Removals, linked results, exports and interruptions of a workspace, on runs made by ``nirs4all.run``."""

import tempfile
import traceback
from unittest.mock import Mock

import numpy as np
import polars as pl
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
import nirs4all.api._native_prediction  # noqa: F401  (binds the Core functions before a test replaces them)
from nirs4all.cli.main import main
from nirs4all.data import SpectroDataset
from nirs4all.pipeline.bundle import BundleGenerator, BundleLoader
from nirs4all.pipeline.config.context import MapArtifactProvider
from nirs4all.pipeline.dagml.rt import RtError
from nirs4all.pipeline.resolver import ResolvedPrediction
from nirs4all.pipeline.storage import WorkspaceStore
from nirs4all.pipeline.storage.model_catalogue import read_model_catalogue

# A dataset holds spectra in single precision, so scikit-learn fits the same numbers.
X = np.random.default_rng(4).normal(size=(30, 4)).astype(np.float32)
Y = X[:, 0].astype(float) + X[:, 1].astype(float) ** 2
TRAIN = 21


def _run(path, model, dataset="wheat", **options):
    data = SpectroDataset(dataset)
    data.add_samples(X[:TRAIN], {"partition": "train"})
    data.add_samples(X[TRAIN:], {"partition": "test"})
    data.add_targets(Y)
    return nirs4all.run([StandardScaler(), KFold(3), model], data, workspace_path=path, save_charts=False, verbose=0, **options)


def _expected(alpha):
    scaler = StandardScaler().fit(X[:TRAIN])
    return Ridge(alpha).fit(scaler.transform(X[:TRAIN]), Y[:TRAIN]).predict(scaler.transform(X[TRAIN:]))


def _predict(path, chain_id):
    return nirs4all.predict(chain_id=chain_id, data=X[TRAIN:], workspace_path=path, trust_host_state=True, verbose=0).y_pred.ravel()


@pytest.fixture
def workspace(tmp_path):
    """Two runs on the same data, with an equal scaler, and one run on another dataset."""
    path = tmp_path / "workspace"
    _run(path, Ridge(1.0), name="weak")
    _run(path, Ridge(50.0), name="strong")
    _run(path, LinearRegression(), "corn", name="corn")
    return path


def _ids(store, name):
    """Return the IDs of the run, the pipeline, the chain and the final test prediction of a named run."""
    (run_id,) = store.list_runs(limit=100).filter(pl.col("name") == name)["run_id"]
    chain = store.query_chain_summaries(run_id=run_id).row(0, named=True)
    (prediction_id,) = store.query_predictions(run_id=run_id, fold_id="final", partition="test")["prediction_id"]
    return {"run_id": run_id, "pipeline_id": chain["pipeline_id"], "chain_id": chain["chain_id"], "prediction_id": prediction_id}


def test_a_removed_run_leaves_the_model_of_a_run_with_the_same_scaler(workspace, tmp_path):
    with WorkspaceStore(workspace) as store:
        removed, kept = _ids(store, "weak"), _ids(store, "strong")
        np.testing.assert_allclose(_predict(workspace, removed["chain_id"]), _expected(1.0), rtol=1e-5)
        rows = store.query_predictions(run_id=removed["run_id"]).height
        assert store.delete_run(removed["run_id"]) == 3 + rows
        assert store.delete_run(removed["run_id"]) == 0
        np.testing.assert_allclose(_predict(workspace, kept["chain_id"]), _expected(50.0), rtol=1e-5)
        archive = store.export_chain(kept["chain_id"], tmp_path / "kept.n4a")
        np.testing.assert_allclose(nirs4all.predict(archive, X[TRAIN:], verbose=0).y_pred.ravel(), _expected(50.0), rtol=1e-5)

        with pytest.raises(KeyError, match="Chain not found"):
            store.replay_chain(removed["chain_id"], X[TRAIN:], trust_host_state=True)
        with pytest.raises(KeyError, match="Chain not found"):
            store.export_chain(removed["chain_id"], tmp_path / "removed.n4a")
        assert not (tmp_path / "removed.n4a").exists()
    with WorkspaceStore(workspace) as store:
        assert set(store.list_runs()["name"]) == {"strong", "corn"}
        assert store.get_run(removed["run_id"]) is None
        assert store.get_pipeline(removed["pipeline_id"]) is None
        assert store.get_chain(removed["chain_id"]) is None
        assert store.get_run_log_summary(removed["run_id"]).is_empty()
        assert store.get_studio_run_detail_v1(workspace, removed["run_id"]) is None


@pytest.mark.parametrize("name", ["nonexistent", "removed"])
def test_an_unknown_model_is_named_in_the_error(workspace, name):
    with WorkspaceStore(workspace) as store:
        chain_id = "nonexistent"
        if name == "removed":
            removed = _ids(store, "weak")
            chain_id = removed["chain_id"]
            store.delete_run(removed["run_id"])
    source = {"chain_id": chain_id, "workspace_path": str(workspace)}
    with pytest.raises(RtError, match=chain_id):
        _predict(workspace, chain_id)
    with pytest.raises(RtError, match=chain_id):
        nirs4all.retrain(source, (X, Y), verbose=0, trust_host_state=True)
    with pytest.raises(ValueError, match=chain_id):
        nirs4all.explain(source, X[TRAIN:], verbose=0, trust_host_state=True)


def test_a_result_exports_its_model_after_its_run_was_removed(tmp_path):
    path = tmp_path / "workspace"
    with _run(path, Ridge(1.0), name="weak") as result:
        with WorkspaceStore(path) as store:
            store.delete_run(_ids(store, "weak")["run_id"])
        archive = result.export(tmp_path / "model.n4a")
    np.testing.assert_allclose(nirs4all.predict(archive, X[TRAIN:], verbose=0).y_pred.ravel(), _expected(1.0), rtol=1e-5)


def test_an_open_store_removes_after_another_writer_committed(workspace):
    with WorkspaceStore(workspace) as store, WorkspaceStore(workspace) as other:
        weak, strong = _ids(store, "weak"), _ids(store, "strong")
        rows = store.query_predictions(run_id=weak["run_id"]).height
        other.begin_run("first", {}, [])
        assert store.delete_run(weak["run_id"]) == 3 + rows
        other.begin_run("second", {}, [])
        assert store.delete_prediction(strong["prediction_id"])
        other.begin_run("third", {}, [])
        assert store.delete_dataset_predictions("wheat") == rows - 1
        assert set(store.list_runs()["name"]) == {"strong", "corn", "first", "second", "third"}
        assert set(store.query_predictions()["dataset_name"]) == {"corn"}


@pytest.mark.parametrize("scope", ["run", "prediction"])
def test_a_removal_that_fails_changes_nothing(workspace, monkeypatch, scope):
    with WorkspaceStore(workspace) as store:
        owner = _ids(store, "weak")
        rows = store.query_predictions().height
        with monkeypatch.context() as patch:
            patch.setattr("nirs4all_core.native_workspace", Mock(side_effect=OSError("disk full")))
            with pytest.raises(OSError, match="disk full"):
                store.delete_run(owner["run_id"]) if scope == "run" else store.delete_prediction(owner["prediction_id"])
        assert _ids(store, "weak") == owner
        assert store.query_predictions().height == rows
    np.testing.assert_allclose(_predict(workspace, owner["chain_id"]), _expected(1.0), rtol=1e-5)


@pytest.fixture(scope="module")
def calibrated():
    return nirs4all.calibrate(
        y_true=[1.0, 2.0, 3.0, 4.0], y_pred_calibration=[0.5, 2.0, 3.0, 4.0], y_pred=[12.0, 3.0], coverage=0.5,
        calibration_sample_ids=["c1", "c2", "c3", "c4"], prediction_sample_ids=["n1", "n2"],
    )


@pytest.mark.parametrize("link", ["run_id", "pipeline_id", "chain_id", "prediction_id"])
@pytest.mark.parametrize("scope", ["run", "dataset", "prediction"])
def test_linked_results_go_with_what_they_name(workspace, calibrated, scope, link):
    """The scopes and links are those of SDK 1.10.0, where they were foreign keys."""
    removed = link == "prediction_id" or scope == "run" or (scope == "dataset" and link != "run_id")
    report = nirs4all.robustness(calibrated.to_predict_result(), y_true=[12.0, 3.5])
    with WorkspaceStore(workspace) as store:
        owner, other = _ids(store, "weak"), _ids(store, "corn")
        linked = store.save_conformal_result(calibrated, name="linked", **{link: owner[link]})
        reported = store.save_robustness_result(report, name="linked", conformal_id=linked)
        free = store.save_conformal_result(calibrated, name="free")
        store.save_conformal_result(calibrated, name="other", **{link: other[link]})
        store.save_robustness_result(report, name="free")
        if scope == "run":
            assert store.delete_run(owner["run_id"])
        elif scope == "dataset":
            assert store.delete_dataset_predictions("wheat")
        else:
            assert store.delete_prediction(owner["prediction_id"])

        kept = set() if removed else {"linked"}
        assert set(store.list_conformal_results()["name"]) == {"free", "other"} | kept
        assert set(store.list_robustness_results()["name"]) == {"free"} | kept
        # A page has the rows that remain, without holes.
        names = [store.list_conformal_results(limit=1, offset=i) for i in range(4)]
        assert [page.height for page in names] == [1] * (2 + len(kept)) + [0] * (2 - len(kept))
        assert store.load_conformal_result(free).to_dict() == calibrated.to_dict()
        if removed:
            with pytest.raises(KeyError, match=linked):
                store.load_conformal_result(linked)
            with pytest.raises(KeyError, match=reported):
                nirs4all.load_workspace_robustness_report(workspace, reported)
        else:
            assert store.load_robustness_result(reported).to_dict() == report.to_dict()
        # The same content is still found by its fingerprint in the results that remain.
        assert nirs4all.load_workspace_calibrated_result(workspace, calibrated.fingerprint).to_dict() == calibrated.to_dict()


def test_a_result_names_only_what_the_workspace_has(workspace, calibrated):
    report = nirs4all.robustness(calibrated.to_predict_result(), y_true=[12.0, 3.5])
    with WorkspaceStore(workspace) as store:
        for link in ("run_id", "pipeline_id", "chain_id", "prediction_id"):
            with pytest.raises(ValueError, match=f"{link}.*'nope'"):
                store.save_conformal_result(calibrated, **{link: "nope"})
        with pytest.raises(ValueError, match="conformal_id.*'nope'"):
            store.save_robustness_result(report, conformal_id="nope")
        assert store.list_conformal_results().is_empty() and store.list_robustness_results().is_empty()


def test_the_catalogue_lists_a_model_whose_final_rows_were_removed(workspace):
    with WorkspaceStore(workspace) as store:
        chain_id = _ids(store, "weak")["chain_id"]
        for prediction_id in store.get_chain_predictions(chain_id, fold_id="final")["prediction_id"]:
            assert store.delete_prediction(prediction_id)
    models = {entry["chain"]["chain_id"]: entry["chain"] for entry in read_model_catalogue(workspace)}
    assert len(models) == 3 and {chain["fold_strategy"] for chain in models.values()} == {"refit_only"}
    assert [key for key, chain in models.items() if not chain.get("replay")] == [chain_id]


def test_the_catalogue_checks_its_arguments_and_writes_nothing(tmp_path):
    path = tmp_path / "workspace"
    WorkspaceStore(path).close()
    before = {item: item.read_bytes() for item in path.rglob("*") if item.is_file()}
    for bound in (None, 1_000_000):
        assert read_model_catalogue(path, max_models=bound) == []
    for bound in (True, 0):
        with pytest.raises(ValueError, match="max_models"):
            read_model_catalogue(path, max_models=bound)
    assert {item: item.read_bytes() for item in path.rglob("*") if item.is_file()} == before
    with pytest.raises(FileNotFoundError):
        read_model_catalogue(tmp_path / "absent")
    assert not (tmp_path / "absent").exists()


class StoppingRidge(RegressorMixin, BaseEstimator):
    """Stop in the first fit that has more than ``rows`` training rows."""

    def __init__(self, error="KeyboardInterrupt", rows=0):
        self.error = error
        self.rows = rows

    def fit(self, X, y):
        if len(X) > self.rows:
            raise {"KeyboardInterrupt": KeyboardInterrupt, "SystemExit": SystemExit}[self.error]("stop now")
        self.model_ = Ridge().fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


@pytest.mark.parametrize("rows", [0, 20], ids=["in a fold", "in the refit"])
@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_an_interrupted_run_stores_nothing_and_the_next_one_works(tmp_path, error, rows):
    path = tmp_path / "workspace"
    _run(path, Ridge(1.0), name="before")
    with pytest.raises(error, match="stop now"):
        _run(path, StoppingRidge(error.__name__, rows), name="stopped")
    with WorkspaceStore(path) as store:
        assert store.list_runs()["name"].to_list() == ["before"]
        rows_of_one_run = store.query_predictions().height
    _run(path, Ridge(3.0), name="after")
    with WorkspaceStore(path) as store:
        assert set(store.list_runs()["name"]) == {"before", "after"}
        assert store.query_predictions().height == 2 * rows_of_one_run


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_a_stop_after_a_native_step_ends_the_loop_of_the_caller(tmp_path, error):
    """``except Exception`` around a run does not catch the stop, and an error of ``fit`` keeps its own line."""
    from nirs4all.operators.transforms import StandardNormalVariate

    def run(model):
        return nirs4all.run([StandardNormalVariate(), KFold(3), model], (X, Y), workspace_path=tmp_path / "workspace", verbose=0)

    with pytest.raises(error, match="stop now"):
        run(StoppingRidge(error.__name__))
    with pytest.raises(Exception, match="unknown") as failure:
        run(StoppingRidge("unknown"))
    cause = failure.value if isinstance(failure.value, KeyError) else failure.value.__cause__
    assert isinstance(cause, KeyError) and traceback.extract_tb(cause.__traceback__)[-1].name == "fit"


def test_a_stored_result_leaves_no_folder_in_the_temporary_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    result = nirs4all.run([KFold(3), Ridge()], (X, Y), workspace_path=tmp_path / "workspace", verbose=0)
    assert not list(tmp_path.glob("n4a-export-*"))
    expected = Ridge().fit(X, Y).predict(X[:4])
    np.testing.assert_allclose(np.ravel(nirs4all.predict(result.export(tmp_path / "model.n4a"), X[:4]).values), expected, rtol=1e-6)


class _Unserializable:
    def __reduce__(self):
        raise ValueError("injected serialization failure")


def test_a_model_that_cannot_be_written_leaves_the_earlier_archive(tmp_path):
    folder = tmp_path / "exports"
    folder.mkdir()
    model, path = Ridge().fit(X, Y), folder / "model.n4a"

    def resolved(name, artifact):
        return ResolvedPrediction(model_step_index=1, artifact_provider=MapArtifactProvider({1: [(name, artifact)]}))

    generator = BundleGenerator(tmp_path)
    generator._export_n4a(resolved("pipeline$good:final", model), path, True)
    original = path.read_bytes()
    with pytest.raises(RuntimeError, match=r"pipeline\$broken:final") as error:
        generator._export_n4a(resolved("pipeline$broken:final", _Unserializable()), path, True)
    assert isinstance(error.value.__cause__, ValueError)
    assert path.read_bytes() == original
    assert [item.name for item in folder.iterdir()] == ["model.n4a"]
    np.testing.assert_allclose(BundleLoader(path).predict(X), model.predict(X))


def test_a_failed_export_of_a_stored_model_leaves_the_earlier_archive(workspace, tmp_path):
    folder = tmp_path / "exports"
    folder.mkdir()
    path = folder / "model.n4a"
    with WorkspaceStore(workspace) as store:
        chain_id = _ids(store, "strong")["chain_id"]
        original = store.export_chain(chain_id, path).read_bytes()
        for item in (workspace / "objects").rglob("*"):
            if item.is_file():
                item.rename(tmp_path / f"moved-{item.name}")
        with pytest.raises(RuntimeError, match=r"os error 2\)"):
            store.export_chain(chain_id, path)
    assert path.read_bytes() == original
    assert [item.name for item in folder.iterdir()] == ["model.n4a"]


def test_the_cleanup_commands_change_no_file_of_a_workspace(workspace, monkeypatch):
    with WorkspaceStore(workspace) as store:
        store.delete_run(_ids(store, "weak")["run_id"])
        kept = _ids(store, "strong")["chain_id"]
    before = {item: item.read_bytes() for item in workspace.rglob("*") if item.is_file()}
    for command in (["cleanup", "--force"], ["purge", "--dataset", "wheat", "--force", "--yes"]):
        monkeypatch.setattr("sys.argv", ["nirs4all", "artifacts", *command, "--workspace", str(workspace)])
        main()
    assert {item: item.read_bytes() for item in workspace.rglob("*") if item.is_file()} == before
    np.testing.assert_allclose(_predict(workspace, kept), _expected(50.0), rtol=1e-5)
