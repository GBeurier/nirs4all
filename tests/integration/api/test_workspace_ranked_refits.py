"""Replay each measured member of an ordered DAG selection without fitting again."""

import json
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import open_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

import nirs4all
from nirs4all.pipeline.dagml.host_container import BUNDLE_MANIFEST_MEMBER, open_n4a_source
from nirs4all.pipeline.storage import WorkspaceStore
from nirs4all.sklearn import NIRSPipeline
from tests.unit.pipeline.dagml.host_container_helpers import reseal_host_member


@pytest.mark.parametrize("operators", [False, True], ids=["parameters", "operators"])
def test_replay_ranked_refits_by_run_chain_and_archive(tmp_path: Path, operators: bool) -> None:
    rng = np.random.default_rng(29)
    x, y = rng.normal(size=(16, 8)).astype(np.float32), rng.normal(size=16).astype(np.float32)
    pipeline = (
        [{"_or_": [StandardScaler(), MinMaxScaler(), RobustScaler()]}, KFold(2), Ridge(alpha=0.5)]
        if operators else [KFold(2), {"model": Ridge, "_grid_": {"alpha": [0.01, 1.0, 1000.0]}}]
    )
    project = tmp_path / "workspace"
    outputs = ["output:rank_1", "output:rank_2"]
    with nirs4all.run(
        pipeline, (x, y), workspace_path=project, refit={"top_k": 2}, engine="dag-ml", verbose=0, save_charts=False,
    ) as result:
        (run,) = result.per_dataset.values()
        run_id = run["run_id"]
        variants = tuple(run["selected_refit_variant_ids"])
        assert len(set(variants)) == 2
        with open_workspace(project) as workspace:
            (published,) = workspace.runs()
            assert published["model_retained"] and published["run_id"] == run_id
        rows = result.predictions.filter_predictions(fold_id="final", partition="train", load_arrays=True)
        measured = {row["result_metadata"]["dagml_projection"]["variant_id"]: row for row in rows}
        assert len(rows) == 2 and set(measured) == set(variants)
        expected = {}
        for output, variant in zip(outputs, variants, strict=True):
            row = measured[variant]
            assert sorted(row["sample_indices"]) == list(range(len(x)))
            expected[output] = np.asarray(row["y_pred"])[np.argsort(row["sample_indices"])]
        assert not np.array_equal(*expected.values())
        # A caller editing presentation metadata cannot retarget the captured winner.
        run["selected_refit_variant_ids"].reverse()
        with patch("joblib.load", side_effect=AssertionError("a live result should reuse its fitted members")):
            archive = result.export(tmp_path / "all.n4a")
            for output in [None, *outputs]:
                live = nirs4all.predict(data=x, chain_id=run_id, workspace_path=project, output=output, verbose=0)
                np.testing.assert_array_equal(live.y_pred, expected[output or outputs[0]])

    with WorkspaceStore.open_readonly(project) as store:
        chains = {item["output_binding_id"]: item for item in store.query_chain_summaries(run_id=run_id).to_dicts()
                  if item["output_binding_id"] is not None}
        assert set(chains) == set(outputs)
        assert [chains[name]["variant_id"] for name in outputs] == list(variants)
        copy = store.export_run_archive(run_id, tmp_path / "again.n4a")
        assert copy.read_bytes() == archive.read_bytes()
        with pytest.raises(ValueError, match="shares its fitted archive"):
            store.export_chain(chains[outputs[1]]["chain_id"], tmp_path / "single.n4a")
    options = {"workspace_path": project, "trust_host_state": True, "verbose": 0}
    with patch.object(Ridge, "fit", side_effect=AssertionError("replay attempted another fit")):
        for output in [None, *outputs]:
            key = output or outputs[0]
            separate = nirs4all.predict(archive, x, output=output, verbose=0)
            assert separate.metadata["selected_output"] == key
            restored = nirs4all.predict(data=x, chain_id=run_id, output=output, **options)
            via_chain = nirs4all.predict(data=x, chain_id=chains[key]["chain_id"], **options)
            for actual in [separate, restored, via_chain]:
                np.testing.assert_array_equal(actual.y_pred, expected[key])

    with open_n4a_source(archive) as source:
        manifest = source.require_host().bundle_manifest
    with patch("joblib.load", side_effect=AssertionError("invalid binding reached model hydration")):
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict(data=x, chain_id=run_id, workspace_path=project, verbose=0)
        with pytest.raises(ValueError, match="output"):
            nirs4all.predict(data=x, chain_id=chains[outputs[1]]["chain_id"], output=outputs[0], **options)
        with pytest.raises(ValueError, match="output"):
            nirs4all.predict(archive, x, output="output:rank_3", verbose=0)
        for fault in ("order", "variant_id", "artifact_id", "binding", "winner"):
            changed = deepcopy(manifest)
            bindings = changed["dagml_ranked_refits"]
            if fault == "order":
                bindings.reverse()
            elif fault == "binding":
                bindings[0]["output_binding_id"] = outputs[1]
            elif fault == "winner":
                changed["dagml_selected_variant_id"] = variants[1]
            else:
                bindings[0][fault] = bindings[1][fault]
            bad = reseal_host_member(archive, tmp_path / f"bad-{fault}.n4a", BUNDLE_MANIFEST_MEMBER, json.dumps(changed).encode())
            with pytest.raises(ValueError, match="[Rr]anked REFIT"):
                nirs4all.predict(bad, x, verbose=0)


def test_an_archive_of_several_final_models_retrains_the_best_one(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(29)
    x, new = rng.normal(size=(30, 8)), rng.normal(size=(24, 8)) * 3
    y, new_y = x[:, 0] + rng.normal(size=30), new[:, 1] + rng.normal(size=24)
    with nirs4all.run([KFold(2), {"model": Ridge, "_grid_": {"alpha": [0.01, 30.0]}}], (x, y), refit={"top_k": 2}, verbose=0, save_charts=False) as result:
        best = result.best["model_params"]["alpha"] if "model_params" in result.best else None
        archive = result.export(tmp_path / "all.n4a")
    with nirs4all.retrain(archive, (new, new_y), mode="full", verbose=0, save_charts=False) as again:
        predicted = np.ravel(nirs4all.predict(again.export(tmp_path / "again.n4a"), x, verbose=0).y_pred)
    scores = {alpha: np.mean([np.mean((Ridge(alpha).fit(x[a], y[a]).predict(x[b]) - y[b]) ** 2) for a, b in KFold(2).split(x)]) for alpha in (0.01, 30.0)}
    winner = min(scores, key=scores.__getitem__)
    assert best in (None, winner)
    np.testing.assert_allclose(predicted, Ridge(winner).fit(new, new_y).predict(x), rtol=1e-4)


def test_a_file_and_a_ranking_of_several_final_models_use_the_best_one(tmp_path: Path) -> None:
    x = np.random.default_rng(1).normal(3.0, 2.0, (40, 6))
    y = x @ np.arange(1.0, 7.0)
    recipe = [KFold(3), {"_or_": [StandardScaler(), MinMaxScaler()]}, Ridge(1.0)]
    with nirs4all.run(recipe, (x, y), refit={"top_k": 2}, workspace_path=tmp_path, verbose=0, save_charts=False) as result:
        best = result.best["preprocessings"]
        archive = result.export(tmp_path / "several.n4a")
        ranked = {metric: result.top(20, rank_metric=metric) for metric in ("rmse", "r2")}
    assert [sum(row["fold_id"] == "final" for row in rows) for rows in ranked.values()] == [2, 2]
    scaler = StandardScaler() if "Standard" in best else MinMaxScaler()
    model = NIRSPipeline.from_bundle(archive)
    np.testing.assert_allclose(model.transform(x), scaler.fit_transform(x), atol=1e-6)
    assert isinstance(model.model_, Ridge)
    explained = nirs4all.explain(archive, x, explainer_type="linear", plots_visible=False)
    np.testing.assert_allclose(np.asarray(explained.shap_values).sum(1) + explained.base_value, model.predict(x).ravel(), rtol=1e-5)
