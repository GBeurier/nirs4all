"""Batch composition retains independently executed DAG results and ownership."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import Lasso, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from nirs4all.api.result import RunResult
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.dagml.named_stacking import NamedStackingResult
from nirs4all.pipeline.dagml.public_batch import DagMLBatchResult, run_dagml_public
from tests._runner_guard import forbid_pipeline_runner


def _named_stacking_leaf(name: str, role: str, score: float) -> RunResult:
    predictions = Predictions()
    predictions.add_prediction(
        dataset_name="dataset",
        model_name=name,
        fold_id="final",
        partition="test",
        val_score=score,
        test_score=score,
        metric="rmse",
        result_metadata={"dagml_projection": {
            "schema": "nirs4all.dagml-result-projection.v1",
            "config_name": name,
            "variant_id": "variant:base",
            "producer_node": name,
        }},
    )
    predictions._buffer[-1]["stacking_role"] = role  # noqa: SLF001 - construct an exact composite fixture.
    result = RunResult(predictions, {})
    result._dagml_refit_artifacts = [{"artifact_id": f"artifact:{name}:nirs4all:refit:variant:base"}]  # noqa: SLF001
    return result


def test_nested_batch_propagates_explicit_source_until_named_stacking_leaf(tmp_path, monkeypatch):
    branch = _named_stacking_leaf("high", "base", 0.1)
    meta = _named_stacking_leaf("meta", "meta", 0.2)
    nested = NamedStackingResult([branch, meta])
    outer = DagMLBatchResult([nested])
    source = branch.best
    assert nested.best["model_name"] == "meta"

    calls: list[tuple[str, object, object]] = []

    def export_branch(output_path, format="n4a", source=None, chain_id=None, *, compatibility=None):
        calls.append(("archive", source, chain_id))
        return output_path

    def export_branch_model(output_path, source=None, format=None, fold=None, *, compatibility=None):
        calls.append(("model", source, fold))
        return output_path

    monkeypatch.setattr(branch, "export", export_branch)
    monkeypatch.setattr(branch, "export_model", export_branch_model)
    monkeypatch.setattr(meta, "export", lambda *_args, **_kwargs: pytest.fail("meta archive exported"))
    monkeypatch.setattr(meta, "export_model", lambda *_args, **_kwargs: pytest.fail("meta model exported"))

    assert outer.export(tmp_path / "high.n4a", source=source) == tmp_path / "high.n4a"
    assert outer.export_model(tmp_path / "high.joblib", source=source) == tmp_path / "high.joblib"
    assert calls == [("archive", None, None), ("model", None, None)]


def test_batch_refuses_a_non_winner_variant_without_substituting_its_artifact(tmp_path):
    """A loser prediction id must never export the winner captured by its leaf run."""
    import nirs4all

    rng = np.random.default_rng(20260905)
    X = rng.normal(size=(36, 5))
    y = 3 * X[:, 0] - 2 * X[:, 1] + rng.normal(scale=0.01, size=36)
    child = nirs4all.run(
        [KFold(3, shuffle=True, random_state=42), {"model": {"_or_": [Ridge(alpha=0.1), Lasso(alpha=100.0)]}}],
        (X, y),
        engine="dag-ml",
        verbose=0,
        random_state=42,
        workspace_path=tmp_path / "workspace",
    )
    batch = DagMLBatchResult([child])
    loser_rows = child.predictions.filter_predictions(model_name="Lasso", load_arrays=False)
    assert child.best["model_name"] == "Ridge"
    assert loser_rows

    from nirs4all.pipeline.dagml.errors import DagMlExportRefusal

    with pytest.raises(DagMlExportRefusal, match="does not own the leaf's captured refit artifact"):
        batch.export_model(tmp_path / "must-not-be-ridge.joblib", source=loser_rows[0])
    assert not (tmp_path / "must-not-be-ridge.joblib").exists()

    loser_chain, = {row["chain_id"] for row in loser_rows}
    winner_chain = child.best["chain_id"]
    assert loser_chain != winner_chain
    from nirs4all.workspace.store import WorkspaceStore

    with WorkspaceStore.open_readonly(tmp_path / "workspace") as store:
        assert store.get_chain(loser_chain)["fold_artifacts"] == {}
        assert "final" in store.get_chain(winner_chain)["fold_artifacts"]

    with pytest.raises(ValueError, match="Chain has no retained Python host REFIT"):
        batch.export(tmp_path / "must-not-be-ridge.n4a", chain_id=loser_chain)
    assert not (tmp_path / "must-not-be-ridge.n4a").exists()

    winner = batch.export(tmp_path / "selected-ridge.n4a", chain_id=winner_chain)
    prediction = nirs4all.predict(winner, X[:5], verbose=0)
    expected = Ridge(alpha=0.1).fit(X.astype(np.float32), y).predict(X[:5].astype(np.float32))
    np.testing.assert_allclose(np.asarray(prediction.y_pred).ravel(), expected, rtol=2e-6, atol=2e-6)


@pytest.mark.parametrize("pipeline_count,dataset_count", [(1, 2), (2, 1), (2, 2)])
def test_cartesian_batch_runs_real_dag_and_retains_children(pipeline_count, dataset_count, tmp_path, monkeypatch):
    import nirs4all

    forbid_pipeline_runner(monkeypatch)
    rng = np.random.default_rng(314159)
    X = rng.normal(size=(36, 12))
    y = 2 * X[:, 0] - X[:, 1]
    pipelines = [[StandardScaler(), KFold(3, shuffle=True, random_state=42), {"model": Ridge(index + 1)}] for index in range(pipeline_count)]
    datasets = [(X + index * 0.1, y + index * 0.2) for index in range(dataset_count)]
    result = nirs4all.run(
        pipelines if pipeline_count > 1 else pipelines[0], datasets if dataset_count > 1 else datasets[0],
        verbose=0, random_state=42, name="batch", workspace_path=tmp_path,
    )
    assert isinstance(result, DagMLBatchResult)
    assert len(result.runs) == pipeline_count * dataset_count
    assert result.num_predictions == sum(child.num_predictions for child in result.runs)
    assert result.execution_engine == "dag-ml"
    assert result._dagml_score_set is None  # No invented combined native identity.
    assert all(child._dagml_score_set is not None and child._dagml_refit_artifacts for child in result.runs)
    assert all(np.isfinite(child.cv_best_score) for child in result.runs)
    for child in result.runs:
        assert result._source_run(child.best) is child
    assert sum(len(info["runs"]) for info in result.per_dataset.values()) == len(result.runs)
    before = [child.num_predictions for child in result.runs]
    assert result.num_predictions == sum(before)  # Aggregation did not mutate child buffers.
    import joblib

    exported = result.export_model(tmp_path / "batch-model.joblib")
    selected = result._source_run(None).export_model(tmp_path / "selected-model.joblib")
    np.testing.assert_allclose(joblib.load(exported).predict(X[:5]), joblib.load(selected).predict(X[:5]), rtol=0, atol=0)
    result.close()
    result.close()


def test_singleton_list_unwraps_without_constructing_a_batch(monkeypatch):
    import nirs4all.pipeline.dagml.run_backend as backend

    marker = object()
    calls = []

    def execute(pipeline, dataset, **options):
        calls.append((pipeline, dataset, options))
        return marker

    monkeypatch.setattr(backend, "run_via_dagml", execute)
    pipeline = [KFold(3), {"model": Ridge()}]
    dataset = (np.ones((9, 2)), np.arange(9))
    assert run_dagml_public([pipeline], [dataset], name="single") is marker
    assert len(calls) == 1
    assert calls[0][0] is pipeline and calls[0][1] is dataset


def test_runtime_error_closes_prior_children_without_retry(monkeypatch):
    import nirs4all.pipeline.dagml.run_backend as backend

    calls = []

    class Completed:
        def close(self):
            calls.append("close")

    def execute(*args, **kwargs):
        calls.append("execute")
        if calls.count("execute") == 2:
            raise RuntimeError("scientific failure")
        return Completed()

    monkeypatch.setattr(backend, "run_via_dagml", execute)
    with pytest.raises(RuntimeError, match="scientific failure"):
        run_dagml_public([KFold(3), {"model": Ridge()}], [(np.ones((9, 2)), np.arange(9))] * 3)
    assert calls == ["execute", "execute", "close"]


def test_caller_scratch_is_disjoint_for_every_child(monkeypatch, tmp_path):
    import nirs4all.pipeline.dagml.run_backend as backend
    from nirs4all.api.result import RunResult
    from nirs4all.data.predictions import Predictions

    scratch = []

    def execute(*args, **kwargs):
        scratch.append(kwargs["workdir"])
        return RunResult(Predictions(), {})

    monkeypatch.setattr(backend, "run_via_dagml", execute)
    dataset = (np.ones((9, 2)), np.arange(9))
    for _ in range(2):
        run_dagml_public([KFold(3), {"model": Ridge()}], [dataset, dataset], workdir=tmp_path)
    assert len(set(scratch)) == 4
    assert all(path.is_relative_to(tmp_path) and path != tmp_path for path in scratch)
