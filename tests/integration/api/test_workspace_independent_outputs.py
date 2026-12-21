"""Replay ranked independent source outputs by their public workspace bindings."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import open_workspace

import nirs4all
from nirs4all.pipeline.storage import WorkspaceStore
from tests.integration.api.test_attested_by_source_packages import _data, _pipeline


def test_workspace_replays_each_ranked_source_by_named_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    cohort = _data("regression")
    project = tmp_path / "independent"
    outputs = ("output:source_0", "output:source_1", "output:source_0:rank:2", "output:source_1:rank:2")
    indices = [83, 74, 81, 72, 79]
    ids = [cohort.sample_ids[index] for index in indices]
    source_order = indices[::-1]
    request = {
        "sample_ids": ids,
        "sources": {
            name: {
                "sample_ids": [cohort.sample_ids[index] for index in source_order],
                "values": source.values[source_order],
            }
            for name, source in cohort.sources.items()
        },
    }
    with nirs4all.run(
        _pipeline(cohort, "top_k"), cohort, engine="dag-ml", random_state=43, refit={"top_k": 2},
        workspace_path=project, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        reference = result.export(tmp_path / "named-reference.n4a")
        (live_row,) = [row for row in result.predictions.to_dicts(load_arrays=True)
                       if row["partition"] == "test" and row["fold_id"] == "final"
                       and row["result_metadata"]["dagml_projection"].get("output_binding_id") == outputs[-1]]
        with patch("joblib.load", side_effect=AssertionError("live replay loaded stored model bytes")):
            live = nirs4all.predict(live_row, request, verbose=0)

    with pytest.raises(ValueError, match="trust_host_state"):
        nirs4all.predict(live_row, request, verbose=0)
    with open_workspace(project) as workspace:
        (run,) = workspace.runs()
        assert run["model_retained"]
        run_id = run["run_id"]

    with WorkspaceStore.open_readonly(project) as store:
        chains = [
            row for row in store.query_chain_summaries(run_id=run_id).to_dicts()
            if row["output_binding_id"] is not None
        ]
        assert len(chains) == len({row["chain_id"] for row in chains}) == 4
        by_output = {row["output_binding_id"]: row for row in chains}
        assert set(by_output) == set(outputs)
        rank_one = {by_output[name]["variant_id"] for name in outputs[:2]}
        rank_two = {by_output[name]["variant_id"] for name in outputs[2:]}
        assert len(rank_one) == len(rank_two) == 1 and rank_one.isdisjoint(rank_two)
        for name, row in by_output.items():
            chain = store.get_chain(row["chain_id"])
            assert chain is not None and chain["output_binding_id"] == name
            assert chain["variant_id"] == row["variant_id"]
            assert chain["fold_artifacts"].keys() == {"final"}
        last = by_output[outputs[-1]]["chain_id"]
        (measurement,) = store.get_chain_predictions(last, partition="test", fold_id="final").to_dicts()
        selected = store.get_prediction(measurement["prediction_id"], load_arrays=True)

    options = {"chain_id": run_id, "workspace_path": project, "trust_host_state": True, "verbose": 0}
    with patch("joblib.load", side_effect=AssertionError("ambiguous replay must refuse before loading fitted state")):
        with pytest.raises(ValueError, match=r"output"):
            nirs4all.predict(data=request, **options)
        with pytest.raises(ValueError, match=r"output"):
            nirs4all.predict(data=request, output="output:source_0:rank:3", **options)
        with pytest.raises(ValueError, match=r"output"):
            nirs4all.predict(data=request, output=outputs[0], **{**options, "chain_id": last})
    expected = {}
    for output in outputs:
        separate = nirs4all.predict(reference, request, output=output, verbose=0)
        restored = nirs4all.predict(data=request, output=output, **options)
        assert restored.metadata["selected_output"] == output
        assert restored.metadata["source_sample_ids"] == separate.metadata["source_sample_ids"] == ids
        assert list(restored.sample_ids) == list(separate.sample_ids) == ids
        assert restored.y_pred.shape == separate.y_pred.shape
        assert len(restored.y_pred) == len(ids) and np.isfinite(restored.y_pred).all()
        np.testing.assert_array_equal(restored.y_pred, separate.y_pred)
        expected[output] = separate.y_pred
    assert not np.allclose(expected[outputs[0]], expected[outputs[1]])
    assert any(not np.allclose(expected[first], expected[second])
               for first, second in zip(outputs[:2], outputs[2:], strict=True))
    via_selection = nirs4all.predict(selected, request, trust_host_state=True, workspace_path=project, verbose=0)
    np.testing.assert_array_equal(live.y_pred, expected[outputs[-1]])
    np.testing.assert_array_equal(via_selection.y_pred, expected[outputs[-1]])
    saved = nirs4all.predict(data=request, save_to_workspace=True, **{**options, "chain_id": last})
    reloaded = nirs4all.load_workspace_predict_result(project, saved.metadata["workspace_prediction_id"])
    assert list(reloaded.sample_ids) == ids
    assert reloaded.metadata["native_prediction"]["source_run"] == {
        "run_id": run_id, "sha256": run["sha256"], "output_binding_id": outputs[-1],
    }
    np.testing.assert_array_equal(reloaded.y_pred, expected[outputs[-1]])
