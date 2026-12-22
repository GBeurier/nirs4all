"""The linear explainer explains a complete captured chain exactly or refuses it."""

import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

import nirs4all
from nirs4all.operators.transforms import SavitzkyGolay, StandardNormalVariate
from nirs4all.pipeline.storage.workspace_store import WorkspaceStore


def _chain(tmp_path, preprocessing):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 24)).cumsum(axis=1)
    y = X[:, 4] - 0.5 * X[:, 15] + rng.normal(scale=0.1, size=40)
    with nirs4all.run([*preprocessing, KFold(3), PLSRegression(3)], {"X": X, "y": y}, engine="dag-ml",
                      allow_fallback=False, workspace_path=str(tmp_path), save_artifacts=True, verbose=0) as result:
        model = result.best
        assert model["fold_id"] == "final"
        with WorkspaceStore.open_readonly(tmp_path) as store:
            chain = store.get_chain(model["chain_id"])
            assert chain is not None
            assert "final" in chain["fold_artifacts"]
    return model, X


def _explain(model, X, explainer_type, tmp_path, *, trust_host_state=True):
    return nirs4all.explain(model=model, data=X, engine="dag-ml", verbose=0, plots_visible=False,
                            explainer_type=explainer_type, background_samples=40, workspace_path=str(tmp_path),
                            visualizations=[], sample_indices=list(range(8)), trust_host_state=trust_host_state)


def test_linear_explainer_is_exact_for_a_linear_chain(tmp_path):
    model, X = _chain(tmp_path, [StandardScaler(), SavitzkyGolay(window_length=7, polyorder=2)])
    with pytest.raises(ValueError, match="Reopening a Python workspace REFIT requires trust_host_state=True"):
        _explain({"chain_id": model["chain_id"], "workspace_path": str(tmp_path)}, X, "linear", tmp_path, trust_host_state=False)
    linear = _explain(model, X, "linear", tmp_path)
    assert linear.explainer_type == "LinearExplainer"
    assert linear.explanation["exactness"] == "exact"
    scale = max(1.0, float(np.abs(linear.shap_values).sum(axis=1).max()))
    assert linear.explanation["additivity_max_abs_error"] < 1e-6 * scale
    # Interventional SHAP of feature j: f(x) - f(x with x_j at its background mean).
    reference = X.mean(axis=0)
    rows = X[:8]
    replaced = np.repeat(rows, X.shape[1], axis=0)
    columns = np.tile(np.arange(X.shape[1]), len(rows))
    replaced[np.arange(len(replaced)), columns] = reference[columns]
    predict = nirs4all.predict(model=model, data=np.vstack([rows, replaced, reference[None]]), engine="dag-ml",
                               verbose=0, trust_host_state=True)
    predicted = np.asarray(predict.y_pred).reshape(-1)
    expected = predicted[:8, None] - predicted[8:-1].reshape(8, X.shape[1])
    np.testing.assert_allclose(linear.shap_values, expected, atol=1e-6 * scale)
    np.testing.assert_allclose(linear.base_value, predicted[-1], atol=1e-6 * scale)


def test_linear_explainer_is_reproducible_with_a_subsampled_background(tmp_path):
    model, X = _chain(tmp_path, [StandardScaler(), SavitzkyGolay(window_length=7, polyorder=2)])
    runs = [nirs4all.explain(model=model, data=X, engine="dag-ml", verbose=0, plots_visible=False, explainer_type="linear",
                             background_samples=10, workspace_path=str(tmp_path), visualizations=[], sample_indices=list(range(8)), trust_host_state=True)
            for _ in range(2)]
    np.testing.assert_array_equal(runs[0].shap_values, runs[1].shap_values)
    assert runs[0].base_value == runs[1].base_value
    assert runs[0].explanation["settings"]["background_selection"] == "seeded_without_replacement"


def test_linear_explainer_refuses_a_nonlinear_chain(tmp_path):
    model, X = _chain(tmp_path, [StandardNormalVariate()])
    with pytest.raises(ValueError, match="linear in its raw inputs"):
        _explain(model, X, "linear", tmp_path)


def test_chain_locator_names_the_same_fitted_model_as_the_selection(tmp_path):
    """The chain ID and workspace path are enough to predict, explain and retrain."""
    model, X = _chain(tmp_path, [StandardScaler()])
    locator = {"chain_id": model["chain_id"], "workspace_path": str(tmp_path)}
    with pytest.raises(ValueError, match="trust_host_state=True"):
        nirs4all.predict(locator, X[:8])
    for call in (nirs4all.explain, nirs4all.retrain):
        with pytest.raises(ValueError, match="trust_host_state=True"):
            call(locator, X[:8])
    selected, located = (nirs4all.predict(source, X[:8], trust_host_state=True) for source in (model, locator))
    np.testing.assert_array_equal(located.y_pred, selected.y_pred)
    np.testing.assert_array_equal(_explain(locator, X, "linear", tmp_path).values, _explain(model, X, "linear", tmp_path).values)
    fits = [
        nirs4all.retrain(source, (X, X[:, 2]), mode="transfer", trust_host_state=True, save_artifacts=False, save_charts=False, verbose=0)
        for source in (model, locator)
    ]
    rows = [fit.predictions.filter_predictions(load_arrays=True)[0]["y_pred"] for fit in fits]
    np.testing.assert_array_equal(rows[1], rows[0])
