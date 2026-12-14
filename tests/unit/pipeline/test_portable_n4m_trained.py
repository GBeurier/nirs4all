"""Native trained-pipeline envelope tests independent of an R runtime."""

from __future__ import annotations

import base64
import hashlib
import json

import numpy as np
import pytest

from nirs4all.pipeline.portable_n4m_trained import PortableN4MTrainedPipeline


@pytest.fixture
def native_inputs() -> tuple[np.ndarray, np.ndarray]:
    pytest.importorskip("pls4all")
    pytest.importorskip("n4m")
    X = np.fromfunction(
        lambda i, j: np.sin((i + 1) * (j + 1) / 7) + (i + 1) * (j + 1) / 50,
        (24, 8), dtype=float,
    )
    return X, X[:, 1] - 0.3 * X[:, 4]


@pytest.mark.methods
@pytest.mark.parametrize("preprocessing", [
    [],
    [{"class": "n4m.SNV"}, {"class": "n4m.Detrend", "params": {"polyorder": 1}}],
    [{"class": "n4m.MSC"}, {"class": "n4m.EMSC", "params": {"degree": 2}}],
    [{"branch": {
        "msc": [{"class": "n4m.MSC"}],
        "emsc": [{"class": "n4m.EMSC", "params": {"degree": 2}}],
    }}, {"merge": "features"}],
])
def test_native_trained_pipeline_roundtrip(
    native_inputs: tuple[np.ndarray, np.ndarray],
    preprocessing: list[dict[str, object]],
) -> None:
    X, y = native_inputs
    recipe = {"name": "native", "pipeline": [
        *preprocessing,
        {"model": {"class": "n4m.PLS", "params": {"n_components": 2}}},
    ]}
    with PortableN4MTrainedPipeline.fit_recipe(recipe, X[:17], y[:17]) as fitted:
        expected = fitted.predict(X[17:])
        text = fitted.to_json()
        with PortableN4MTrainedPipeline.from_json(text) as restored:
            np.testing.assert_allclose(restored.predict(X[17:]), expected, rtol=0, atol=1e-12)
            np.testing.assert_allclose(restored.retrain(X[:17], y[:17]).predict(X[17:]),
                                       expected, rtol=0, atol=1e-8)
        document = json.loads(text)
        document["manifest_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="manifest hash"):
            PortableN4MTrainedPipeline(document)
        document = json.loads(text)
        document["model"]["sha256"] = "0" * 64
        with pytest.raises(ValueError, match="payload hash"):
            PortableN4MTrainedPipeline(document)


@pytest.mark.methods
def test_native_trained_pipeline_refuses_mismatched_width(
    native_inputs: tuple[np.ndarray, np.ndarray],
) -> None:
    X, y = native_inputs
    recipe = {"pipeline": [
        {"model": {"class": "n4m.PLS", "params": {"n_components": 2}}},
    ]}
    with PortableN4MTrainedPipeline.fit_recipe(recipe, X[:17], y[:17]) as fitted:
        with pytest.raises(ValueError, match="samples-by-features"):
            fitted.predict(X[17:, :-1])
        with pytest.raises(ValueError, match="aligned training"):
            fitted.retrain(X[:17], y[:16])


@pytest.mark.methods
@pytest.mark.parametrize("preprocessing", [[], [{"class": "n4m.SNV"}], [{"class": "n4m.MSC"}]])
def test_sparse_plsda_trained_envelope_roundtrip(
    preprocessing: list[dict[str, object]],
) -> None:
    pytest.importorskip("pls4all")
    pytest.importorskip("n4m")
    from sklearn.datasets import load_iris

    iris = load_iris()
    rows = np.asarray([*range(12), *range(50, 62), *range(100, 112)])
    held = np.asarray([*range(12, 15), *range(62, 65), *range(112, 115)])
    X = np.asarray(iris.data, dtype=np.float64)
    labels = np.asarray(iris.target_names[iris.target], dtype=str)
    recipe = {"pipeline": [
        *preprocessing,
        {"model": {"class": "n4m.SparsePLSDA", "params": {
            "n_components": 2, "sparsity_lambda": 0.05,
        }}},
    ]}
    with PortableN4MTrainedPipeline.fit_recipe(recipe, X[rows], labels[rows]) as fitted:
        assert fitted.task == "classification"
        assert fitted.classes == iris.target_names.tolist()
        expected = fitted.predict(X[held])
        scores = fitted.predict_scores(X[held])
        assert scores.shape == (len(held), 3)
        proba = fitted.predict_proba(X[held])
        np.testing.assert_allclose(proba.sum(axis=1), 1, rtol=0, atol=1e-12)
        with PortableN4MTrainedPipeline.from_json(fitted.to_json()) as loaded:
            np.testing.assert_array_equal(loaded.predict(X[held]), expected)
            np.testing.assert_allclose(loaded.predict_scores(X[held]), scores, rtol=0, atol=1e-12)
            np.testing.assert_array_equal(loaded.retrain(X[rows], labels[rows]).predict(X[held]), expected)
            with pytest.raises(ValueError, match="classes differ"):
                loaded.retrain(X[rows], np.where(labels[rows] == "setosa", "unknown", labels[rows]))
        document = json.loads(fitted.to_json())
        manifest = json.loads(document["manifest_json"])
        manifest["classes"] = manifest["classes"][:-1]
        document["manifest_json"] = json.dumps(manifest, separators=(",", ":"))
        import hashlib
        document["manifest_sha256"] = hashlib.sha256(document["manifest_json"].encode()).hexdigest()
        with pytest.raises(ValueError, match="descriptor"):
            PortableN4MTrainedPipeline(document)


@pytest.mark.methods
@pytest.mark.parametrize("preprocessing", [
    [{"class": "n4m.SPA", "params": {"preset": "auswahl_0_9", "top_k": 5, "n_components": 2}}],
    [{"class": "n4m.SPA", "params": {"m_min": 5, "m_max": 5, "elimination": False}}],
    [{"class": "n4m.SNV"},
     {"class": "n4m.SPA", "params": {"m_min": 5, "m_max": 5, "elimination": False}},
     {"class": "n4m.MSC"}],
    [{"branch": {
        "selected": [{"class": "n4m.SPA", "params": {"m_min": 5, "m_max": 5, "elimination": False}}],
        "original": [{"class": "n4m.MSC"}],
    }}, {"merge": "features"}],
])
def test_spa_trained_envelope_uses_fitted_train_only_selection(
    preprocessing: list[dict[str, object]],
) -> None:
    pytest.importorskip("pls4all")
    pytest.importorskip("n4m.feature_selection.wrapper")
    samples = np.arange(1, 38, dtype=np.float64)[:, None]
    bands = np.arange(1, 13, dtype=np.float64)[None, :]
    X = np.sin(samples * bands / 11) + np.cos(samples / 3 + bands / 7) + samples * bands / 170
    y = 0.9 + 0.6 * X[:, 2] - 0.4 * X[:, 8]
    recipe = {"pipeline": [*preprocessing, {"model": {"class": "n4m.PLS", "params": {"n_components": 2}}}]}
    with PortableN4MTrainedPipeline.fit_recipe(recipe, X[:28], y[:28]) as fitted:
        expected = fitted.predict(X[28:])
        document = json.loads(fitted.to_json())
        assert document["schema"] == "nirs4all.n4m.trained_pipeline.v3"
        manifest = json.loads(document["manifest_json"])
        state = manifest["step_states"][0 if "branch" in preprocessing[0] else next(
            index for index, node in enumerate(preprocessing) if node.get("class") == "n4m.SPA")]
        if state["kind"] == "branch":
            state = state["branches"]["selected"][0]
        selected = state["selected_indices"]
        assert state["kind"] == "selector"
        assert len(selected) == 5 and len(set(selected)) == 5
        if "branch" in preprocessing[0]:
            from pls4all import inspect_n4mm

            descriptor = inspect_n4mm(base64.b64decode(document["model"]["payload"]))
            assert descriptor.n_features == 5 + X.shape[1]
        with PortableN4MTrainedPipeline.from_json(fitted.to_json()) as loaded:
            np.testing.assert_allclose(loaded.predict(X[28:]), expected, rtol=0, atol=1e-12)
            np.testing.assert_allclose(loaded.retrain(X[:28], y[:28]).predict(X[28:]),
                                       expected, rtol=0, atol=1e-8)


@pytest.mark.methods
def test_spa_trained_envelope_refuses_invalid_selector_state_and_old_schema() -> None:
    pytest.importorskip("pls4all")
    pytest.importorskip("n4m.feature_selection.wrapper")
    samples = np.arange(1, 38, dtype=np.float64)[:, None]
    bands = np.arange(1, 13, dtype=np.float64)[None, :]
    X = np.sin(samples * bands / 11) + np.cos(samples / 3 + bands / 7) + samples * bands / 170
    y = 0.9 + 0.6 * X[:, 2] - 0.4 * X[:, 8]
    recipe = {"pipeline": [
        {"class": "n4m.SPA", "params": {"m_min": 5, "m_max": 5, "elimination": False}},
        {"model": {"class": "n4m.PLS", "params": {"n_components": 2}}},
    ]}
    with PortableN4MTrainedPipeline.fit_recipe(recipe, X[:28], y[:28]) as fitted:
        baseline = json.loads(fitted.to_json())
    for invalid in ([0, 0, 1, 2, 3], [0, 1, 2, 3, 12], [0, 1, 2, 3], [True, 1, 2, 3, 4]):
        document = json.loads(json.dumps(baseline))
        manifest = json.loads(document["manifest_json"])
        manifest["step_states"][0]["selected_indices"] = invalid
        document["manifest_json"] = json.dumps(manifest, separators=(",", ":"))
        document["manifest_sha256"] = hashlib.sha256(document["manifest_json"].encode()).hexdigest()
        with pytest.raises(ValueError, match="SPA selected_indices"):
            PortableN4MTrainedPipeline(document)
    for params in ({"preset": "auswahl_0_9", "top_k": 4}, {"preset": "auswahl_0_9", "top_k": 5, "m_min": 2}):
        manifest = json.loads(baseline["manifest_json"])
        manifest["recipe"]["pipeline"][0]["params"] = params
        text = json.dumps(manifest, separators=(",", ":"))
        with pytest.raises(ValueError, match="SPA"):
            PortableN4MTrainedPipeline({**baseline, "manifest_json": text, "manifest_sha256": hashlib.sha256(text.encode()).hexdigest()})
    baseline["schema"] = "nirs4all.n4m.trained_pipeline.v1"
    with pytest.raises(ValueError, match="v3 envelope"):
        PortableN4MTrainedPipeline(baseline)


@pytest.mark.methods
def test_spa_trained_envelope_refuses_malformed_branch_before_config_resolution() -> None:
    pytest.importorskip("pls4all")
    pytest.importorskip("n4m.feature_selection.wrapper")
    samples = np.arange(1, 38, dtype=np.float64)[:, None]
    bands = np.arange(1, 13, dtype=np.float64)[None, :]
    X = np.sin(samples * bands / 11) + np.cos(samples / 3 + bands / 7) + samples * bands / 170
    y = 0.9 + 0.6 * X[:, 2] - 0.4 * X[:, 8]
    recipe = {"pipeline": [
        {"branch": {
            "selected": [{"class": "n4m.SPA", "params": {"m_min": 5, "m_max": 5, "elimination": False}}],
            "original": [{"class": "n4m.MSC"}],
        }},
        {"merge": "features"},
        {"model": {"class": "n4m.PLS", "params": {"n_components": 2}}},
    ]}
    with PortableN4MTrainedPipeline.fit_recipe(recipe, X[:28], y[:28]) as fitted:
        document = json.loads(fitted.to_json())
    manifest = json.loads(document["manifest_json"])
    manifest["recipe"]["pipeline"][0]["branch"] = []
    document["manifest_json"] = json.dumps(manifest, separators=(",", ":"))
    document["manifest_sha256"] = hashlib.sha256(document["manifest_json"].encode()).hexdigest()
    with pytest.raises(ValueError, match="invalid feature branch"):
        PortableN4MTrainedPipeline(document)


@pytest.mark.methods
@pytest.mark.parametrize("preprocessing", [
    [{"class": "n4m.Selector", "params": {
        "method": "selection.wvc", "method_params": {"top_k": 5, "n_components": 2},
    }}],
    [{"class": "n4m.Selector", "params": {
        "method": "selection.wvc", "n_components": 2,
        "method_params": {"top_k": 5, "normalize": False},
    }}],
    [{"class": "n4m.SNV"}, {"class": "n4m.Selector", "params": {
        "method": "selection.interval_select", "n_components": 2,
        "method_params": {"interval_width": 3, "interval_step": 1},
    }}],
    [{"branch": {
        "selected": [{"class": "n4m.Selector", "params": {
            "method": "selection.wvc", "n_components": 2,
            "method_params": {"top_k": 5, "normalize": False},
        }}],
        "original": [{"class": "n4m.SNV"}],
    }}, {"merge": "features"}],
])
def test_generic_selector_v4_trained_envelope_replays_native_selection(
    preprocessing: list[dict[str, object]],
) -> None:
    pytest.importorskip("n4m.roles")
    rows = np.arange(1, 38, dtype=np.float64)[:, None]
    bands = np.arange(1, 13, dtype=np.float64)[None, :]
    X = np.sin(rows * bands / 11) + np.cos(rows / 3 + bands / 7) + rows * bands / 170
    y = 0.9 + 0.6 * X[:, 2] - 0.4 * X[:, 8]
    recipe = {"pipeline": [*preprocessing, {"model": {
        "class": "n4m.PLS", "params": {"n_components": 2},
    }}]}
    with PortableN4MTrainedPipeline.fit_recipe(recipe, X[:28], y[:28]) as fitted:
        baseline = fitted.predict(X[28:])
        document = json.loads(fitted.to_json())
        assert document["schema"] == "nirs4all.n4m.trained_pipeline.v4"
        manifest = json.loads(document["manifest_json"])
        state = manifest["step_states"][0 if "branch" in preprocessing[0] else
                                        next(i for i, node in enumerate(preprocessing)
                                             if node.get("class") == "n4m.Selector")]
        if state["kind"] == "branch":
            state = state["branches"]["selected"][0]
        assert state["kind"] == "selector"
        assert len(state["selected_indices"]) == len(set(state["selected_indices"]))
        assert all(0 <= index < X.shape[1] for index in state["selected_indices"])
        with PortableN4MTrainedPipeline.from_json(fitted.to_json()) as loaded:
            np.testing.assert_allclose(loaded.predict(X[28:]), baseline, rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                loaded.retrain(X[:28], y[:28]).predict(X[28:]),
                baseline, rtol=0, atol=1e-8,
            )


@pytest.mark.methods
def test_generic_selector_v4_refuses_old_schema_and_malformed_state() -> None:
    pytest.importorskip("n4m.roles")
    rows = np.arange(1, 38, dtype=np.float64)[:, None]
    bands = np.arange(1, 13, dtype=np.float64)[None, :]
    X = np.sin(rows * bands / 11) + np.cos(rows / 3 + bands / 7) + rows * bands / 170
    y = 0.9 + 0.6 * X[:, 2] - 0.4 * X[:, 8]
    recipe = {"pipeline": [
        {"class": "n4m.Selector", "params": {
            "method": "selection.wvc", "n_components": 2,
            "method_params": {"top_k": 5, "normalize": False},
        }},
        {"model": {"class": "n4m.PLS", "params": {"n_components": 2}}},
    ]}
    with PortableN4MTrainedPipeline.fit_recipe(recipe, X[:28], y[:28]) as fitted:
        baseline = json.loads(fitted.to_json())
    for schema in ("v1", "v2", "v3"):
        document = json.loads(json.dumps(baseline))
        document["schema"] = f"nirs4all.n4m.trained_pipeline.{schema}"
        with pytest.raises(ValueError):
            PortableN4MTrainedPipeline(document)
    for invalid in ([], [0, 0], [12], [True, 1]):
        document = json.loads(json.dumps(baseline))
        manifest = json.loads(document["manifest_json"])
        manifest["step_states"][0]["selected_indices"] = invalid
        document["manifest_json"] = json.dumps(manifest, separators=(",", ":"))
        document["manifest_sha256"] = hashlib.sha256(document["manifest_json"].encode()).hexdigest()
        with pytest.raises(ValueError, match="generic selected_indices"):
            PortableN4MTrainedPipeline(document)


_GENERIC_SELECTOR_CASES = {
    "filters.correlation": {"top_k": 5},
    "filters.variance": {"top_k": 5},
    "selection.enpls_fs": {"top_k": 5, "n_runs": 8, "max_components": 2},
    "selection.swpa_pls": {"n_runs": 50, "window_size": 3},
    "selection.variable_select": {"top_k": 5},
    "selection.spa": {"m_min": 5, "m_max": 5, "elimination": False},
    "selection.cars": {"n_runs": 8},
    "selection.interval_select": {"interval_width": 3},
    "selection.stability": {"top_k": 5},
    "selection.uve": {"noise_seed": 7},
    "selection.random_frog": {"top_k": 5, "seed": 7, "n_iterations": 8,
                           "initial_size": 6},
    "selection.scars": {"seed": 7, "n_loops": 8},
    "selection.ga": {"seed": 7, "n_evaluations": 40, "population_size": 8},
    "selection.pso": {"seed": 7, "n_iterations": 5, "n_swarm": 8},
    "selection.vissa": {"seed": 7, "n_submodels": 8, "ratio": 0.25},
    "selection.shaving": {},
    "selection.bve": {"seed": 7},
    "selection.t2": {"alpha_thresholds": [0.1, 0.3, 0.5]},
    "selection.wvc": {"top_k": 5},
    "selection.wvc_threshold": {},
    "selection.emcuve": {"noise_seed": 7, "n_ensembles": 3},
    "selection.randomization": {"randomization_seed": 7},
    "selection.bipls": {"n_intervals": 4},
    "selection.sipls": {"interval_width": 3},
    "selection.rep": {},
    "selection.ipw": {"n_iterations": 5},
    "selection.st": {"seed": 7},
    "selection.iriv": {"seed": 1},
    "selection.irf": {"seed": 7, "n_iterations": 8,
                   "window_size": 3, "initial_intervals": 3},
    "selection.vip_spa": {"m_min": 1, "m_max": 5, "elimination": False},
}


@pytest.mark.methods
def test_generic_selector_v4_uses_catalog_selectors() -> None:
    from n4m.roles import NativeSelector, manifest, method_class

    assert set(_GENERIC_SELECTOR_CASES) == {
        entry["method_id"] for entry in manifest()["methods"] if issubclass(method_class(entry["method_id"]), NativeSelector)
    }


def _selector_case(method, method_params):
    rows = np.arange(1, 38, dtype=np.float64)[:, None]
    bands = np.arange(1, 13, dtype=np.float64)[None, :]
    X = np.sin(rows * bands / 11) + np.cos(rows / 3 + bands / 7) + rows * bands / 170
    y = 0.9 + 0.6 * X[:, 2] - 0.4 * X[:, 8]
    recipe = {"pipeline": [
        {"class": "n4m.Selector", "params": {
            "method": method, "n_components": 2,
            "method_params": method_params,
        }},
        {"model": {"class": "n4m.PLS", "params": {"n_components": 1}}},
    ]}
    return recipe, X, y


@pytest.mark.methods
def test_iriv_seed_seven_refuses_four_variable_round() -> None:
    from n4m import N4MError

    recipe, X, y = _selector_case("selection.iriv", {"seed": 7})
    with pytest.raises(N4MError, match="IRIV round with 4 retained variables"):
        PortableN4MTrainedPipeline.fit_recipe(recipe, X[:28], y[:28])


@pytest.mark.methods
@pytest.mark.parametrize(("method", "method_params"), _GENERIC_SELECTOR_CASES.items(), ids=list(_GENERIC_SELECTOR_CASES))
def test_generic_selector_v4_replays_native_selector_family(method: str, method_params: dict) -> None:
    recipe, X, y = _selector_case(method, method_params)
    with PortableN4MTrainedPipeline.fit_recipe(recipe, X[:28], y[:28]) as fitted:
        if method == "selection.random_frog":
            manifest = json.loads(json.loads(fitted.to_json())["manifest_json"])
            assert manifest["step_states"][0]["selected_indices"] == [7, 11, 2, 10, 4]
            np.testing.assert_allclose(
                fitted.predict(X[28:]),
                [0.5046673648208179, 0.4405053703988786, 0.45640680598701927,
                 0.524715166670465, 0.5558530421996397, 0.4931644298743205,
                 0.3778155298842516, 0.3079515646727177, 0.3351007343964356],
                rtol=0, atol=1e-12,
            )
        with PortableN4MTrainedPipeline.from_json(fitted.to_json()) as restored:
            np.testing.assert_allclose(
                restored.predict(X[28:]), fitted.predict(X[28:]),
                rtol=0, atol=1e-12, err_msg=f"v4 replay differs for {method}",
            )
