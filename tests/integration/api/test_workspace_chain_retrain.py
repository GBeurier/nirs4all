"""Trusted prediction and retraining from a selected Core workspace row."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all
from nirs4all.data.predictions import Predictions


@pytest.mark.parametrize("mode", ["full", "transfer"])
def test_selected_workspace_row_retrains_only_the_intended_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    monkeypatch.setenv("N4A_DAGML_INPROCESS", "1")
    project = tmp_path / "source"
    native_workspace(project, "create", project_id="chain-retrain")
    rng = np.random.default_rng(42)
    x = rng.normal(size=(24, 4)).astype(np.float32)
    y = (30 + x[:, 0] + x[:, 1] ** 2).astype(np.float32)
    new_x = (5 + 2 * rng.normal(size=(19, 4))).astype(np.float32)
    new_y = (-80 + new_x[:, 1] - new_x[:, 2] ** 2).astype(np.float32)
    held_out = new_x[[18, 15, 17, 16]]
    ids = ["scan-10", "scan-2", "scan-01", "scan-4"]
    new_data = (new_x[:15], new_y[:15])

    # The distribution shift makes a frozen X/y transform distinguishable
    # from a freshly fitted one. The independent oracles use sklearn only.
    old_x_scale = StandardScaler().fit(x[:18])
    old_y_scale = MinMaxScaler().fit(y[:18, None])
    old_ridge = Ridge(alpha=1.5).fit(old_x_scale.transform(x[:18]), old_y_scale.transform(y[:18, None]).ravel())
    source_expected = old_y_scale.inverse_transform(old_ridge.predict(old_x_scale.transform(held_out))[:, None]).ravel()
    transfer = mode == "transfer"
    feature_scale = old_x_scale if transfer else StandardScaler().fit(new_data[0])
    target_scale = old_y_scale if transfer else MinMaxScaler().fit(new_data[1][:, None])
    ridge = Ridge(alpha=7.0 if transfer else 1.5).fit(feature_scale.transform(new_data[0]), target_scale.transform(new_data[1][:, None]).ravel())
    expected = target_scale.inverse_transform(ridge.predict(feature_scale.transform(held_out))[:, None]).ravel()

    with nirs4all.run(
        [StandardScaler(), {"y_processing": MinMaxScaler()}, KFold(3), Ridge(alpha=1.5)],
        (x, y, {"train": 18}), workspace_path=project, engine="dag-ml",
        save_artifacts=True, save_charts=False, verbose=0,
    ) as trained:
        (dataset,) = trained.per_dataset.values()
        selected = trained.best
    catalog = native_workspace(project, "list", read_only=True)
    (entry,) = catalog["result"]["runs"]
    assert entry["run_id"] == dataset["run_id"]
    assert entry["model_retained"]
    retrain_args = {
        "mode": mode, "engine": "dag-ml", "save_artifacts": False, "save_charts": False,
        "results_path": tmp_path / "new-results", "verbose": 0,
    }
    if transfer:
        retrain_args["new_model"] = Ridge(alpha=7.0)

    with patch("joblib.load", side_effect=AssertionError("unapproved hydration")):
        stored, = Predictions.from_workspace(project).top(1, score_scope="refit")
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.retrain({**stored, "trust_host_state": True}, new_data, **retrain_args)
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict(stored, held_out, engine="dag-ml")
        incomplete = {key: selected[key] for key in ("workspace_path", "chain_id")}
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.retrain(incomplete, new_data, **retrain_args)
        with pytest.raises(ValueError, match="trust_host_state"):
            nirs4all.predict(incomplete, held_out, engine="dag-ml")
        metadata = selected["result_metadata"]
        forged = {**selected, "result_metadata": {
            **metadata, "workspace_run": {**metadata["workspace_run"], "sha256": "0" * 64},
        }}
        with pytest.raises(ValueError, match="does not identify"):
            nirs4all.predict(forged, held_out, trust_host_state=True)
        with pytest.raises(ValueError, match="does not identify"):
            nirs4all.retrain(forged, new_data, trust_host_state=True, **retrain_args)

    with patch.object(Ridge, "fit", side_effect=AssertionError("source replay attempted to fit")):
        replay = nirs4all.predict(selected, held_out, sample_ids=ids, trust_host_state=True, engine="dag-ml")
    assert replay.sample_ids == ids
    np.testing.assert_allclose(np.ravel(replay.y_pred), source_expected, rtol=2e-6, atol=1e-5)

    fits: list[tuple[str, int]] = []
    ridge_fit, feature_fit, target_fit = Ridge.fit, StandardScaler.fit, MinMaxScaler.fit

    def track_ridge(self, X, y, **kwargs):
        fits.append(("model", len(X)))
        return ridge_fit(self, X, y, **kwargs)

    def track_features(self, X, *args, **kwargs):
        fits.append(("features", len(X)))
        return feature_fit(self, X, *args, **kwargs)

    def track_targets(self, X, *args, **kwargs):
        fits.append(("targets", len(X)))
        return target_fit(self, X, *args, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(Ridge, "fit", track_ridge)
        scoped.setattr(StandardScaler, "fit", track_features)
        scoped.setattr(MinMaxScaler, "fit", track_targets)
        with nirs4all.retrain(selected, new_data, trust_host_state=True, **retrain_args) as retrained:
            assert retrained.execution_engine == "dag-ml"
            assert np.isnan(retrained.cv_best_score)
            (metadata,) = retrained.per_dataset.values()
            lineage = metadata["retrain_lineage"]
            assert lineage["operation"] == "retrain"
            assert lineage["source_kind"] == "workspace_chain"
            assert lineage["source_chain_id"] == entry["run_id"]
            assert lineage["source_workspace_id"] == catalog["workspace_id"]
            assert lineage["source_run_sha256"] == entry["sha256"]
            assert lineage["source_artifact_fingerprint"] == "sha256:" + entry["members"]["host_state"]["sha256"]
            assert lineage["source_integrity_verified"] is True
            assert lineage["mode"] == mode
            assert lineage["learned_state_reused"] is transfer
            assert lineage["parameter_search_repeated"] is False
            if transfer:
                assert lineage["preprocessing_frozen"] is True
                assert lineage["model_learned_state_reused"] is False
                assert lineage["model_replaced"] is True
            archive = retrained.export(tmp_path / "new-model.n4a")

    expected_fits = [("model", 15)] if transfer else [("features", 15), ("model", 15), ("targets", 15)]
    assert sorted(fits) == sorted(expected_fits)
    with patch.object(Ridge, "fit", side_effect=AssertionError("new archive replay attempted to fit")):
        prediction = nirs4all.predict(archive, held_out, sample_ids=ids, engine="dag-ml")
    assert prediction.sample_ids == ids
    np.testing.assert_allclose(np.ravel(prediction.y_pred), expected, rtol=2e-6, atol=1e-5)
    assert native_workspace(project, "list", read_only=True) == catalog

    fitted_bytes = project / "objects" / entry["members"]["host_state"]["sha256"]
    assert fitted_bytes.is_file()
    fitted_bytes.write_bytes(b"corrupted fitted archive")
    with patch("joblib.load", side_effect=AssertionError("corrupted state was hydrated")):
        with pytest.raises(RuntimeError, match="object_integrity"):
            nirs4all.predict(selected, held_out, trust_host_state=True, engine="dag-ml")
        with pytest.raises(RuntimeError, match="object_integrity"):
            nirs4all.retrain(selected, new_data, trust_host_state=True, **retrain_args)


def test_score_only_selection_never_hydrates_a_model(tmp_path: Path) -> None:
    project = tmp_path / "report"
    native_workspace(project, "create", project_id="score-only")
    x = np.random.default_rng(42).normal(size=(30, 4))
    with nirs4all.run(
        [KFold(3), Ridge()], (x, x[:, 0]), workspace_path=project, engine="dag-ml",
        save_artifacts=False, save_charts=False, verbose=0,
    ) as result:
        selected = result.best
        # A report has a stable presentation chain but no replayable run ID.
        assert selected["chain_id"] and selected["chain_id"] != selected["result_metadata"]["workspace_run"]["run_id"]
    with patch("joblib.load", side_effect=AssertionError("unexpected state loading")):
        with pytest.raises(ValueError, match="no retained workspace REFIT"):
            nirs4all.predict(selected, x, trust_host_state=True)
        with pytest.raises(ValueError, match="no retained workspace REFIT"):
            nirs4all.retrain(selected, (x, x[:, 0]), trust_host_state=True, engine="dag-ml")
