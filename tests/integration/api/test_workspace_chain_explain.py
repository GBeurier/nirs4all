"""Explain the exact Core-captured REFIT under the workspace trust policy."""

import json
from copy import deepcopy

import joblib
import numpy as np
import pytest
from nirs4all_core import native_workspace
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import nirs4all


@pytest.mark.parametrize("model_type", [Ridge, PLSRegression], ids=["ridge", "pls"])
def test_workspace_chain_explain_reuses_exact_refit(tmp_path, monkeypatch, model_type):
    """Use a live REFIT first, then reopen with explicit permission to hydrate."""
    rng = np.random.default_rng(42)
    X = rng.normal(size=(27, 5)) * [1.0, 3.0, 2.0, 0.1, 0.5] + [10.0, -4.0, 3.0, 1.0, 7.0]
    y = 110 + 2 * X[:, 0] - 3 * X[:, 3] + rng.normal(0, 0.1, len(X))
    eval_rows = [13, 0, 21]
    target = StandardScaler().fit(y[:, None])
    params = {"alpha": 2.0} if model_type is Ridge else {"n_components": 2}
    independent = make_pipeline(StandardScaler(), model_type(**params)).fit(X, target.transform(y[:, None]).ravel())

    reference = X.mean(axis=0)
    rows = X[eval_rows]
    replaced = np.repeat(rows, X.shape[1], axis=0)
    columns = np.tile(np.arange(X.shape[1]), len(rows))
    replaced[np.arange(len(replaced)), columns] = reference[columns]
    output = independent.predict(np.vstack([rows, replaced, reference[None]])).reshape(-1, 1)
    exact = target.inverse_transform(output).ravel()
    expected = exact[:len(rows)]
    attributions = expected[:, None] - exact[len(rows):-1].reshape(rows.shape)

    workspace = tmp_path / "workspace"
    native_workspace(workspace, "create", project_id="explain-captured-refit")
    recipe = [StandardScaler(), {"y_processing": StandardScaler()}, KFold(3), model_type(**params)]
    options = {
        "visualizations": [], "plots_visible": False, "verbose": 0, "explainer_type": "linear",
        "sample_indices": eval_rows, "background_samples": len(X),
    }

    def forbid_fit(*args, **kwargs):
        pytest.fail("Explanation retrained the captured predictor or preprocessing")

    def forbid_load(*args, **kwargs):
        pytest.fail("Explanation deserialized host state without a verified trust boundary")

    with nirs4all.run(
        recipe, (X, y), engine="dag-ml", workspace_path=workspace, save_artifacts=True, save_charts=False, verbose=0,
    ) as result:
        selected = result.best_final
        fold_row = result.predictions.filter_predictions(partition="val", fold_id="0")[0]
        chain_id = selected["chain_id"]
        catalog = native_workspace(workspace, "list", read_only=True)
        entry, = (run for run in catalog["result"]["runs"] if run["run_id"] == chain_id)
        digest = entry["members"]["host_state"]["sha256"]
        for estimator in (model_type, StandardScaler):
            monkeypatch.setattr(estimator, "fit", forbid_fit)
        with monkeypatch.context() as scoped:
            scoped.setattr(joblib, "load", forbid_load)
            live = nirs4all.explain(model=selected, data=X, output_dir=tmp_path / "live", **options)
        np.testing.assert_allclose(live.values.sum(axis=1) + live.base_value, expected, rtol=0, atol=2e-6)

    with monkeypatch.context() as scoped:
        scoped.setattr(joblib, "load", forbid_load)
        with pytest.raises(ValueError, match="trust_host_state=True"):
            nirs4all.explain(model={"chain_id": chain_id, "workspace_path": workspace}, data=X, output_dir=tmp_path / "untrusted", **options)
        wrong_locator = deepcopy(selected)
        wrong_locator["result_metadata"]["workspace_run"]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match=r"(?i)(locator|identify|fingerprint|digest)"):
            nirs4all.explain(model=wrong_locator, data=X, trust_host_state=True, output_dir=tmp_path / "wrong-locator", **options)

    folder = tmp_path / "reopened"
    reopened = nirs4all.explain(model=selected, data=X, trust_host_state=True, output_dir=folder, **options)
    assert reopened.explainer_type == "LinearExplainer"
    assert reopened.explanation["exactness"] == "exact"
    np.testing.assert_allclose(reopened.values, attributions, rtol=0, atol=2e-6)
    np.testing.assert_allclose(reopened.base_value, exact[-1], rtol=0, atol=2e-6)
    np.testing.assert_allclose(reopened.values.sum(axis=1) + reopened.base_value, expected, rtol=0, atol=2e-6)
    # As in 1.10.0, the final model answers a row of a fold model.
    with pytest.warns(UserWarning, match="Fold models are not stored"):
        answered = nirs4all.explain(model=fold_row, data=X, trust_host_state=True, output_dir=tmp_path / "fold-row", **options)
    np.testing.assert_allclose(answered.values, attributions, rtol=0, atol=2e-6)
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    assert provenance["source_type"] == "workspace"
    assert provenance["artifact_scope"] == "full_training_refit"
    assert provenance["artifact_fingerprint"] == f"sha256:{digest}"
    assert provenance["workspace_id"] == catalog["workspace_id"]
    assert provenance["chain_id"] == chain_id
    assert provenance["run_sha256"] == entry["sha256"]
    assert provenance["training_performed"] is False
    assert "archive_fingerprint" not in provenance

    member = workspace / "objects" / digest
    member.write_bytes(b"corrupted captured REFIT")
    monkeypatch.setattr(joblib, "load", forbid_load)
    with pytest.raises(RuntimeError, match="object_integrity"):
        nirs4all.explain(model=selected, data=X, trust_host_state=True, output_dir=tmp_path / "corrupt", **options)
    for refused in ("untrusted", "wrong-locator", "corrupt"):
        assert not (tmp_path / refused).exists()
