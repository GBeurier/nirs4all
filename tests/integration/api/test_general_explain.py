"""SHAP explains the captured predictor in original units without retraining."""

import json

import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression, Ridge, RidgeClassifier
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from nirs4all import explain, run
from nirs4all.pipeline.dagml.general_archive import load_general_archive
from tests._runner_guard import forbid_pipeline_runner


def test_affine_explanation_does_not_certify_arbitrary_wrappers_or_clipping():
    from types import SimpleNamespace

    from sklearn.preprocessing import MinMaxScaler

    from nirs4all.api.general_explain import _is_affine_predictor

    assert not _is_affine_predictor(SimpleNamespace(estimator=Ridge()))
    assert not _is_affine_predictor(Pipeline([("scale", MinMaxScaler(clip=True)), ("model", Ridge())]))


def _capture_archive(tmp_path, steps, X, y):
    from nirs4all import run

    with run(steps, (X, y), workspace_path=tmp_path / "workspace", save_charts=False, verbose=0) as result:
        return result.export(tmp_path / "captured.n4a")


def _forbid_explain_fit(monkeypatch, estimator_type):
    def forbidden(*args, **kwargs):
        pytest.fail("predictor retrained")

    monkeypatch.setattr(Pipeline, "fit", forbidden)
    monkeypatch.setattr(estimator_type, "fit", forbidden)
    forbid_pipeline_runner(monkeypatch)


def test_explicit_linear_shap_preserves_scaled_pls_target_units(tmp_path, monkeypatch):
    from sklearn.cross_decomposition import PLSRegression

    X = np.random.default_rng(12).normal(size=(24, 64)) + 50
    y = 100 + X[:, 0] - X[:, 3]
    archive = _capture_archive(tmp_path, [StandardScaler(), {"y_processing": StandardScaler()}, PLSRegression(n_components=3)], X, y)
    predictor = load_general_archive(archive)["artifact"]["estimator"]
    assert predictor.y_transform is not None
    _forbid_explain_fit(monkeypatch, PLSRegression)
    explanation = explain(archive, X, sample_indices=[1, 8], explainer_type="linear", visualizations=[], plots_visible=False, verbose=0)
    assert explanation.explainer_type == "LinearExplainer"
    np.testing.assert_allclose(explanation.values.sum(axis=1) + explanation.base_value, predictor.predict(X[[1, 8]]).reshape(-1), atol=1e-7)


def test_explicit_tree_shap_reuses_unchanged_forest_predictor(tmp_path, monkeypatch):
    import shap
    from sklearn.ensemble import RandomForestRegressor

    X = np.random.default_rng(63).normal(size=(20, 8))
    archive = _capture_archive(tmp_path, [RandomForestRegressor(n_estimators=3, max_depth=3, random_state=42)], X, X[:, 0] ** 2 - X[:, 2])
    predictor = load_general_archive(archive)["artifact"]["estimator"]
    _forbid_explain_fit(monkeypatch, RandomForestRegressor)
    monkeypatch.setattr(shap, "KernelExplainer", lambda *args, **kwargs: pytest.fail("tree must not become kernel"))
    explanation = explain(archive, X[:3], explainer_type="tree", visualizations=[], plots_visible=False, verbose=0)
    assert explanation.explainer_type == "TreeExplainer"
    assert explanation.explanation["settings"]["baseline"] == "tree_path_dependent"
    assert "n_background" not in explanation.explanation["settings"]
    np.testing.assert_allclose(explanation.values.sum(axis=1) + explanation.base_value, predictor.predict(X[:3]), atol=1e-7)


@pytest.mark.parametrize("nonlinear", [False, True])
def test_auto_shap_on_spectral_axis_avoids_kernel_regression_and_keeps_additivity(tmp_path, monkeypatch, nonlinear):
    import shap
    from sklearn.preprocessing import Normalizer

    X = np.random.default_rng(32).normal(size=(12, 128))
    archive = _capture_archive(tmp_path, [Normalizer() if nonlinear else StandardScaler(), Ridge()], X, X[:, 0] - 2 * X[:, 7])
    predictor = load_general_archive(archive)["artifact"]["estimator"]
    _forbid_explain_fit(monkeypatch, Ridge)
    monkeypatch.setattr(shap, "KernelExplainer", lambda *args, **kwargs: pytest.fail("unbounded kernel regression"))
    explained = explain(archive, X, n_samples=4, sample_indices=[2, 8], visualizations=[], verbose=0, plots_visible=False)
    assert explained.explainer_type == ("PermutationExplainer" if nonlinear else "LinearExplainer")
    np.testing.assert_allclose(explained.values.sum(axis=1) + explained.base_value, predictor.predict(X[[2, 8]]), atol=1e-5)


@pytest.mark.parametrize("backend", ["shap", "methods"])
@pytest.mark.parametrize("labels", [[0, 1, 2], [10, 20, 40], ["barley", "oat", "wheat"]], ids=["consecutive", "numbers", "text"])
def test_classifier_shap_sums_to_the_probability_of_the_selected_class(labels, backend, tmp_path):
    """Compared with a scikit-learn classifier fitted without the package."""
    rng = np.random.default_rng(61)
    codes = np.arange(36) % 3
    X = (np.eye(3, 4)[codes] * 2 + rng.normal(size=(36, 4))).astype(np.float32)
    y = np.array(labels)[codes]
    if backend == "methods":
        pytest.importorskip("n4m.explain")
    reference = LogisticRegression().fit(X, y)
    archive = _capture_archive(tmp_path, [LogisticRegression()], X, y)
    options = {"verbose": 0, "plots_visible": False, "visualizations": [], "explainer_backend": backend,
               "explainer_type": "kernel" if backend == "shap" else "permutation"}
    for index, label in enumerate(reference.classes_):
        explained = explain(archive, X[:6], n_samples=20, output_index=index, **options)
        np.testing.assert_allclose(explained.values.sum(axis=1) + explained.base_value,
                                   reference.predict_proba(X[:6])[:, index], atol=1e-5)
        output = explained.to_explanation_v1()["output"]
        assert output["space"] == "class_probability"
        assert output["label"] == (label if isinstance(labels[0], str) else output["label"])
        if not isinstance(labels[0], str):
            assert float(output["label"]) == label
    with pytest.raises(ValueError, match="output_index"):
        explain(archive, X[:6], n_samples=20, output_index=3, **options)


@pytest.mark.parametrize("backend", ["shap", "methods"])
def test_classifier_without_probabilities_warns_about_class_numbers(backend, tmp_path):
    """The same model gives other values under another numbering, so nothing but a warning is right."""
    if backend == "methods":
        pytest.importorskip("n4m.explain")
    rng = np.random.default_rng(61)
    codes = np.arange(36) % 3
    X = (np.eye(3, 4)[codes] * 2 + rng.normal(size=(36, 4))).astype(np.float32)
    options = {"verbose": 0, "plots_visible": False, "visualizations": [], "explainer_backend": backend, "n_samples": 20,
               "explainer_type": "kernel" if backend == "shap" else "permutation"}
    archive = _capture_archive(tmp_path / "numbers", [RidgeClassifier()], X, np.array([10, 20, 40])[codes])
    with pytest.warns(UserWarning, match="number of the predicted class"):
        explained = explain(archive, X[:6], **options)
    predicted = RidgeClassifier().fit(X, np.array([10, 20, 40])[codes]).predict(X[:6])
    np.testing.assert_allclose(explained.values.sum(axis=1) + explained.base_value, predicted, atol=1e-5)

    labels = np.array(["barley", "oat", "wheat"])[codes]
    archive = _capture_archive(tmp_path / "text", [RidgeClassifier()], X, labels)
    with pytest.raises(ValueError, match="CalibratedClassifierCV"):
        explain(archive, X[:6], **options)
    archive = _capture_archive(tmp_path / "calibrated", [CalibratedClassifierCV(RidgeClassifier(), cv=3)], X, labels)
    explained = explain(archive, X[:6], output_index=2, **options)
    expected = CalibratedClassifierCV(RidgeClassifier(), cv=3).fit(X, labels).predict_proba(X[:6])[:, 2]
    np.testing.assert_allclose(explained.values.sum(axis=1) + explained.base_value, expected, atol=1e-5)


@pytest.mark.parametrize("kind", ["regression", "multi_target", "classification"])
def test_captured_shap_additivity_and_no_predictor_fit(kind, tmp_path, monkeypatch):
    import nirs4all

    rng = np.random.default_rng(192)
    X = rng.normal(size=(24, 4)).astype(np.float32)
    y = X @ np.array([1.0, -2.0, 3.0, 0.5])
    pipeline = [StandardScaler()]
    output_index = 0
    if kind == "classification":
        y = (y > 0).astype(int)
        pipeline.append(LogisticRegression())
        output_index = 1
    else:
        if kind == "multi_target":
            y = np.column_stack([y, -2 * y + 3])
            output_index = 1
        pipeline.extend([{"y_processing": StandardScaler()}, Ridge()])
    result = nirs4all.run(pipeline, (X, y), verbose=0, save_charts=False, workspace_path=tmp_path / "workspace")
    try:
        archive = result.export(tmp_path / "model.n4a")
        captured = load_general_archive(archive)["artifact"]["estimator"]
        expected = captured.estimator.predict_proba(X[:4])[:, output_index] if kind == "classification" else np.asarray(captured.predict(X[:4])).reshape(4, -1)[:, output_index]
        monkeypatch.setattr(Pipeline, "fit", lambda *args, **kwargs: pytest.fail("predictor retrained"))
        forbid_pipeline_runner(monkeypatch)
        explanation = explain(
            archive, X[:4], name="samples", session=None, verbose=0, plots_visible=False,
            n_samples=4, explainer_type="auto", visualizations=[], output_index=output_index,
        )
        np.testing.assert_allclose(explanation.values.sum(axis=1) + explanation.base_value, expected, rtol=1e-5, atol=1e-5)
        assert explanation.shape == (4, 4)
        assert explanation.explanation_level == "raw_observation"
        assert f"output {output_index}" in explanation.lineage_warning
    finally:
        result.close()


def test_general_explain_best_dict_reopens_workspace_without_training(tmp_path, monkeypatch):
    from unittest.mock import patch

    import nirs4all
    from nirs4all.pipeline.dagml import general_archive

    X = np.random.default_rng(28).normal(size=(24, 3)).astype(np.float32)
    result = nirs4all.run(
        [StandardScaler(), {"y_processing": StandardScaler()}, Ridge()], (X, 2 * X[:, 0] + 12),
        save_charts=False, verbose=0, workspace_path=tmp_path / "workspace",
    )
    selected = result.best
    expected = nirs4all.predict(selected, X[:3]).y_pred
    result.close()
    _forbid_explain_fit(monkeypatch, Ridge)
    output = tmp_path / "explanation"
    with patch.object(general_archive, "load_host_joblib", wraps=general_archive.load_host_joblib) as hydrate:
        with pytest.raises(ValueError, match="If you trust the workspace .*, add trust_host_state=True"):
            explain({"chain_id": selected["chain_id"], "workspace_path": tmp_path / "workspace"}, X[:3], verbose=0, plots_visible=False,
                    n_samples=3, visualizations=[], output_dir=output)
        hydrate.assert_not_called()
        explanation = explain(selected, X[:3], trust_host_state=True, verbose=0, plots_visible=False,
                              n_samples=3, visualizations=[], output_dir=output)
        hydrate.assert_called_once()
    np.testing.assert_allclose(explanation.values.sum(axis=1) + explanation.base_value, expected, rtol=1e-5, atol=1e-5)
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["source_type"] == "workspace"
    assert provenance["artifact_scope"] == "full_training_refit"
    assert "archive_fingerprint" not in provenance
    assert provenance["chain_id"] == selected["chain_id"]
    assert provenance["artifact_integrity_verified"] is True
    assert provenance["training_performed"] is False


def test_general_explain_preflight_selects_callable_builtin(monkeypatch):
    monkeypatch.delenv("N4A_ENGINE", raising=False)
    monkeypatch.delenv("N4A_EXPLAIN_PLUGIN", raising=False)
    decision = explain.preflight()
    assert decision.executable and decision.lane == "plugin"
    assert decision.contract == "nirs4all.python.shap.v1"


@pytest.mark.parametrize("relation_level", [None, "per_source_aggregate", "sample_aggregate"])
def test_general_explain_preserves_headers_and_relation_level(tmp_path, relation_level):
    import nirs4all
    from nirs4all.data.dataset import SpectroDataset

    X = np.random.default_rng(72).normal(size=(20, 3)).astype(np.float32)
    result = nirs4all.run([Ridge()], (X, X[:, 0]), save_charts=False, verbose=0, workspace_path=tmp_path / "workspace")
    dataset = SpectroDataset("held-out")
    names = ["MIR:1000", "MIR:1100", "MIR:1200"]
    dataset.add_samples(X[:3], headers=names, header_unit="text", indexes={"partition": "test"})
    if relation_level is not None:
        dataset._relation_materialization_manifest = {
            "representation": relation_level, "headers": names, "shape": [3, 3],
            "source_ids": ["MIR"], "fingerprint": "recorded-materialization",
        }
    try:
        explained = explain(result, dataset, visualizations=[], plots_visible=False, verbose=0, n_samples=3)
        assert explained.feature_names == names
        expected_level = {None: "raw_observation", "per_source_aggregate": "source_aggregate", "sample_aggregate": "sample_aggregate"}[relation_level]
        assert explained.explanation_level == expected_level
        if relation_level is not None:
            assert explained.feature_lineage[names[0]]["source_id"] == "MIR"
            assert explained.feature_lineage[names[0]]["materialization_fingerprint"] == "recorded-materialization"
    finally:
        result.close()


@pytest.mark.parametrize("source", ["archive", "workspace"])
def test_general_explain_restores_training_relation_provenance_for_plain_new_arrays(tmp_path, source):
    import nirs4all
    from nirs4all.data.dataset import SpectroDataset

    X = np.random.default_rng(24).normal(size=(20, 3)).astype(np.float32)
    dataset = SpectroDataset("aggregated-training")
    names = ["MIR:1000", "MIR:1100", "MIR:1200"]
    dataset.add_samples(X, headers=names, header_unit="text", indexes={"partition": "train"})
    dataset.add_targets(X[:, 0])
    dataset._relation_materialization_manifest = {
        "representation": "per_source_aggregate", "headers": names, "shape": [20, 3],
        "source_ids": ["MIR"], "fingerprint": "persisted-training-materialization",
    }
    result = nirs4all.run([Ridge()], dataset, save_charts=False, verbose=0, workspace_path=tmp_path / "workspace")
    try:
        model = result.export(tmp_path / "model.n4a") if source == "archive" else result.best
        explained = explain(model, X[:3], visualizations=[], plots_visible=False, verbose=0, n_samples=3)
        assert explained.explanation_level == "source_aggregate"
        assert explained.feature_names == names
        assert explained.feature_lineage[names[0]]["materialization_fingerprint"] == "persisted-training-materialization"
    finally:
        result.close()


def test_general_explain_session_rejects_replaced_archive_before_pickle(tmp_path, monkeypatch):
    import joblib

    import nirs4all

    X = np.random.default_rng(13).normal(size=(20, 3)).astype(np.float32)
    result = nirs4all.run([Ridge()], (X, X[:, 0]), save_charts=False, verbose=0, workspace_path=tmp_path / "workspace")
    try:
        archive = result.export(tmp_path / "model.n4a")
        with nirs4all.load_session(archive) as session:
            explained = explain(archive, X[:2], session=session, n_samples=3, visualizations=[], plots_visible=False, verbose=0)
            assert explained.shape == (2, 3)
            # Replace the archive with another valid container: Core accepts it, so the
            # Session's own source binding is the check that must refuse it.
            with nirs4all.run([Ridge(alpha=5.0)], (X, X[:, 1]), save_charts=False, verbose=0, workspace_path=tmp_path / "other") as other:
                replacement = other.export(tmp_path / "other.n4a")
            archive.write_bytes(replacement.read_bytes())
            monkeypatch.setattr(joblib, "load", lambda *args, **kwargs: pytest.fail("changed archive was deserialized"))
            with pytest.raises(ValueError, match="source archive changed"):
                explain(archive, X[:2], session=session, plots_visible=False)
            archive.write_bytes(b"replaced archive")
            with pytest.raises(ValueError, match="n4a physical refusal"):
                explain(archive, X[:2], session=session, plots_visible=False)
    finally:
        result.close()


def test_general_explain_scientific_error_never_retries_legacy(tmp_path, monkeypatch):
    from sklearn.preprocessing import Normalizer

    import nirs4all
    from nirs4all.visualization.analysis.shap import ShapAnalyzer

    X = np.random.default_rng(41).normal(size=(20, 3)).astype(np.float32)
    result = nirs4all.run([Normalizer(), Ridge()], (X, X[:, 0]), save_charts=False, verbose=0, workspace_path=tmp_path / "workspace")
    calls = []

    def fail_once(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("scientific SHAP failure")

    monkeypatch.setattr(ShapAnalyzer, "explain_model", fail_once)
    forbid_pipeline_runner(monkeypatch)
    try:
        with pytest.raises(RuntimeError, match="scientific SHAP failure"):
            explain(result, X[:2], plots_visible=False, visualizations=[])
        assert calls == [1]
    finally:
        result.close()


@pytest.mark.parametrize("visualization_options", [{"visualizations": ["summary"]}, {}])
def test_general_explain_writes_table_and_provenance_before_optional_plot(tmp_path, monkeypatch, visualization_options):
    import nirs4all

    rng = np.random.default_rng(10)
    X = rng.normal(size=(18, 3)).astype(np.float32)
    result = nirs4all.run([Ridge()], (X, X[:, 0]), save_charts=False, verbose=0, workspace_path=tmp_path / "workspace")
    output = tmp_path / "explanation"
    from nirs4all.visualization.analysis.shap import ShapAnalyzer
    original_plot = ShapAnalyzer.plot_summary

    def checked_plot(self, **kwargs):
        assert (output / "summary.html").is_file()
        assert (output / "shap_values.csv").is_file()
        return original_plot(self, **kwargs)

    monkeypatch.setattr(ShapAnalyzer, "plot_summary", checked_plot)
    try:
        explanation = explain(
            result, X[:3], name="samples", session=None, verbose=0, plots_visible=False,
            n_samples=3, explainer_type="auto", output_dir=output,
            feature_names=["a, quoted", "b", "c"], **visualization_options,
        )
        assert explanation.visualizations["summary"].is_file()
        assert "<table" in explanation.visualizations["summary_table"].read_text()
        provenance = json.loads((output / "provenance.json").read_text())
        assert provenance["training_performed"] is False
        assert provenance["artifact_integrity_verified"] is True
        import pandas as pd

        assert pd.read_csv(output / "input_features.csv").columns.tolist() == ["a, quoted", "b", "c"]
    finally:
        result.close()


@pytest.mark.parametrize("explainer_type", ["kernel", "auto"])
def test_sampled_shap_repeats_and_leaves_the_global_generator(tmp_path, explainer_type):
    """With 20 columns, SHAP draws the coalitions, and its summary plot draws a jitter."""
    from sklearn.svm import SVR

    X = np.random.default_rng(5).normal(size=(40, 20))
    archive = _capture_archive(tmp_path, [SVR()], X, X[:, 0] - X[:, 3] ** 2)
    np.random.seed(11)
    expected = np.random.rand(3)
    values = []
    for seed in (11, 12):
        np.random.seed(seed)
        values.append(explain(archive, X[:4], n_samples=4, explainer_type=explainer_type, plots_visible=False, verbose=0, output_dir=tmp_path / str(seed)).values)
        if seed == 11:
            np.testing.assert_array_equal(np.random.rand(3), expected)
    np.testing.assert_array_equal(values[0], values[1])


def test_a_result_with_branches_explains_its_best_model(tmp_path):
    x = np.random.default_rng(3).normal(size=(40, 5))
    y = x @ [1.0, 2.0, 0.0, -1.0, 0.5]
    branches = {"weak": [StandardScaler(), Ridge(1000.0)], "good": [StandardScaler(), Ridge(1e-3)]}
    options = {"n_samples": 6, "explainer_type": "linear", "plots_visible": False}
    with run([KFold(3), {"branch": branches}], (x, y), workspace_path=tmp_path, save_charts=False, verbose=0) as result:
        explained, expected = (explain(source, x, **options) for source in (result, result.best))
    np.testing.assert_array_equal(explained.shap_values, expected.shap_values)
