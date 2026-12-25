"""Explicit row IDs survive dense Python host archive and catalog replay."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

import nirs4all


def test_dense_host_replay_uses_explicit_ids_in_native_dag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    project = tmp_path / "project"
    native_workspace(project, "create", project_id="prediction-ids")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 3)).astype(np.float32)
    y = (2 * x[:, 0] - x[:, 1] + x[:, 2] ** 2).astype(np.float32)
    order = [23, 18, 21, 20, 19, 22]
    held_out = x[order]
    ids = ["scan-10", "scan-2", "scan-01", "scan-4", "scan-3", "scan-11"]
    expected = Ridge().fit(x[:18], y[:18]).predict(held_out)
    with nirs4all.run(
        [KFold(3), Ridge()], (x, y, {"train": 18}), workspace_path=project, engine="dag-ml",
        save_artifacts=True, save_charts=False, verbose=0,
    ) as trained:
        (dataset,) = trained.per_dataset.values()
        archive = trained.export(tmp_path / "fitted.n4a")

    for route in (
        {"model": archive},
        {"workspace_path": project, "chain_id": dataset["run_id"], "trust_host_state": True},
    ):
        with patch.object(Ridge, "fit", side_effect=AssertionError("replay attempted to fit")):
            generated = nirs4all.predict(data=held_out, engine="dag-ml", **route)
            assert len(set(generated.sample_ids)) == len(ids)
            np.testing.assert_allclose(np.ravel(generated.y_pred), expected, rtol=2e-6, atol=2e-6)
            for request in ({"data": held_out, "sample_ids": ids}, {"data": {"X": held_out, "sample_ids": ids}}):
                result = nirs4all.predict(engine="dag-ml", **route, **request)
                assert result.sample_ids == ids
                assert result.metadata["sample_ids"] == ids
                (block,) = [block for node in result.metadata["node_results"] for block in node["predictions"]]
                by_id = dict(zip(block["sample_ids"], np.ravel(block["values"]), strict=True))
                assert by_id.keys() == set(ids)
                np.testing.assert_array_equal(np.ravel(result.y_pred), [by_id[sample_id] for sample_id in ids])
                np.testing.assert_allclose(np.ravel(result.y_pred), expected, rtol=2e-6, atol=2e-6)

            with pytest.raises(ValueError, match="sample_ids"):
                nirs4all.predict(data={"X": held_out, "sample_ids": ids}, sample_ids=ids, engine="dag-ml", **route)
            # SDK 1.10.0 predicted with every dictionary below.
            groups = ["a", "a", "b", "b", "c", "c"]
            for names, extra in ((ids, {"groups": groups}), ([10, *ids[1:]], {}), (ids, {"metadata": {"site": groups}})):
                result = nirs4all.predict(data={"X": held_out, "sample_ids": names, **extra}, engine="dag-ml", **route)
                assert result.sample_ids == [str(name) for name in names]
                np.testing.assert_allclose(np.ravel(result.y_pred), expected, rtol=2e-6, atol=2e-6)
            for unusable in (ids[:-1], [ids[0]] * len(ids), ["a\tb", *ids[1:]], set(ids)):
                with pytest.warns(UserWarning, match="keep generated IDs"):
                    result = nirs4all.predict(data={"X": held_out, "sample_ids": unusable}, engine="dag-ml", **route)
                assert len(set(result.sample_ids)) == len(ids)
                np.testing.assert_allclose(np.ravel(result.y_pred), expected, rtol=2e-6, atol=2e-6)
            unnamed = nirs4all.predict(data={"X": held_out, "sample_ids": None}, engine="dag-ml", **route)
            np.testing.assert_allclose(np.ravel(unnamed.y_pred), expected, rtol=2e-6, atol=2e-6)
