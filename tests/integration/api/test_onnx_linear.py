"""Public SDK ONNX export and Core CPU inference against fitted sklearn models."""

from __future__ import annotations

import hashlib
import pickle

from nirs4all_core import _onnx_linear
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler

import nirs4all

_FEATURES = ("age", "pressure", "temperature")
_TARGETS = ("response", "reference")
_REPRESENTATION = "raw"
_OUTPUT_REPRESENTATION = "original"


@pytest.fixture
def data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(42)
    x = (rng.normal(size=(24, 3)) * [1.0, 4.0, 0.2] + [4.0, -2.0, 1.0]).astype(np.float32)
    y = (x @ np.array([[2.0, -1.0], [0.75, 0.0], [-4.0, 3.0]], dtype=np.float32) + [2.0, 4.0]).astype(np.float32)
    return x, y


@pytest.mark.parametrize(
    ("estimator_type", "fit_intercept", "scaler_flags", "n_targets"),
    [
        pytest.param(Ridge, True, None, 2, id="ridge-raw-two"),
        pytest.param(LinearRegression, False, None, 1, id="ols-raw-one-no-intercept"),
        pytest.param(LinearRegression, False, None, 2, id="ols-raw-two-no-intercept"),
        pytest.param(Ridge, True, (True, True), 1, id="ridge-scaled-one"),
        pytest.param(LinearRegression, True, (True, False), 2, id="ols-center-only-two"),
        pytest.param(Ridge, False, (False, True), 2, id="ridge-scale-only-two-no-intercept"),
        pytest.param(LinearRegression, False, (False, False), 1, id="ols-identity-scaler-one-no-intercept"),
    ],
)
def test_export_onnx_linear_replays_fitted_sklearn_on_unseen_rows(data, estimator_type, fit_intercept, scaler_flags, n_targets) -> None:
    pytest.importorskip("skl2onnx", exc_type=ModuleNotFoundError)
    ort = pytest.importorskip("onnxruntime", exc_type=ModuleNotFoundError)
    x, y = data
    estimator = estimator_type(fit_intercept=fit_intercept)
    if scaler_flags is not None:
        with_mean, with_std = scaler_flags
        estimator = make_pipeline(StandardScaler(with_mean=with_mean, with_std=with_std), estimator)
    fitted = estimator.fit(x[:18], y[:18, 0] if n_targets == 1 else y[:18])
    target_names = _TARGETS[:n_targets]
    fitted_state = pickle.dumps(fitted)
    archive = nirs4all.export_onnx_linear(
        fitted, feature_names=_FEATURES, target_names=target_names, input_representation=_REPRESENTATION, output_representation=_OUTPUT_REPRESENTATION,
    )
    assert pickle.dumps(fitted) == fitted_state
    info = _onnx_linear.inspect_onnx_linear(archive)
    assert info["feature_names"] == list(_FEATURES)
    assert info["target_names"] == list(target_names)
    assert info["input_representation"] == _REPRESENTATION
    assert info["output_representation"] == _OUTPUT_REPRESENTATION
    assert info["container_sha256"] == hashlib.sha256(archive).hexdigest()

    for order in ([18, 19, 20, 21, 22, 23], [23, 19, 21, 18, 22, 20]):
        held_out = x[order]
        ids = [f"sample:{i}" for i in order]
        predicted = _onnx_linear.predict_onnx_linear(
            archive, held_out, feature_names=list(_FEATURES), sample_ids=ids, input_representation=_REPRESENTATION, ort=ort,
        )
        assert predicted["sample_ids"] == ids
        assert predicted["target_names"] == list(target_names)
        assert predicted["output_representation"] == _OUTPUT_REPRESENTATION
        assert predicted["runtime"] == {"version": ort.__version__, "provider": "CPUExecutionProvider"}
        for field in ("container_sha256", "graph_sha256", "model_fingerprint"):
            assert predicted[field] == info[field]
        values = predicted["values"]
        assert values.shape == (len(order), n_targets)
        assert predicted["shape"] == [len(order), n_targets]
        assert values.dtype == np.float32
        np.testing.assert_allclose(values, fitted.predict(held_out).reshape(len(order), n_targets), rtol=2e-6, atol=3e-5)


def test_export_onnx_linear_refuses_invalid_axes(data) -> None:
    pytest.importorskip("skl2onnx", exc_type=ModuleNotFoundError)
    x, y = data
    named = Ridge().fit(pd.DataFrame(x, columns=_FEATURES), y)
    with pytest.raises(ValueError):
        nirs4all.export_onnx_linear(
            named, feature_names=_FEATURES[::-1], target_names=_TARGETS, input_representation=_REPRESENTATION, output_representation=_OUTPUT_REPRESENTATION,
        )

    fitted = Ridge().fit(x, y)
    for features, targets, representation in (
        (_FEATURES[:-1], _TARGETS, _REPRESENTATION),
        (("age", "age", "temperature"), _TARGETS, _REPRESENTATION),
        (_FEATURES, _TARGETS[:1], _REPRESENTATION),
        (_FEATURES, ("response", "response"), _REPRESENTATION),
        (_FEATURES, ("response", ""), _REPRESENTATION),
        (_FEATURES, _TARGETS, ""),
    ):
        with pytest.raises(ValueError):
            nirs4all.export_onnx_linear(
                fitted, feature_names=features, target_names=targets, input_representation=representation, output_representation=_OUTPUT_REPRESENTATION,
            )
    with pytest.raises(ValueError):
        nirs4all.export_onnx_linear(
            fitted, feature_names=_FEATURES, target_names=_TARGETS, input_representation=_REPRESENTATION, output_representation="",
        )


class _RidgeSubclass(Ridge):
    pass


def test_export_onnx_linear_refuses_unsupported_or_unfitted_estimators(data) -> None:
    x, y = data
    options = {
        "feature_names": _FEATURES,
        "target_names": _TARGETS,
        "input_representation": _REPRESENTATION,
        "output_representation": _OUTPUT_REPRESENTATION,
    }
    for estimator in (Lasso(), _RidgeSubclass(), make_pipeline(MinMaxScaler(), Ridge())):
        with pytest.raises(TypeError):
            nirs4all.export_onnx_linear(estimator.fit(x, y), **options)
    with pytest.raises(NotFittedError):
        nirs4all.export_onnx_linear(Ridge(), **options)


def test_export_onnx_linear_refuses_a_scaler_of_another_width(data) -> None:
    pytest.importorskip("skl2onnx", exc_type=ModuleNotFoundError)
    x, y = data
    pipeline = make_pipeline(StandardScaler().fit(x), Ridge().fit(x[:, :2], y))
    with pytest.raises(ValueError):
        nirs4all.export_onnx_linear(
            pipeline, feature_names=_FEATURES, target_names=_TARGETS, input_representation=_REPRESENTATION, output_representation=_OUTPUT_REPRESENTATION,
        )


def test_export_onnx_linear_float64_collinear_nirs() -> None:
    pytest.importorskip("skl2onnx", exc_type=ModuleNotFoundError)
    ort = pytest.importorskip("onnxruntime", exc_type=ModuleNotFoundError)
    rng = np.random.default_rng(413)
    wavelengths = np.linspace(1100.0, 2000.0, 512)
    centers = np.array([1190.0, 1435.0, 1665.0, 1920.0])
    widths = np.array([32.0, 64.0, 42.0, 55.0])
    bands = np.exp(-0.5 * ((wavelengths - centers[:, None]) / widths[:, None]) ** 2)
    concentrations = rng.uniform(0.02, 0.15, size=(192, len(centers)))
    drift = rng.normal(0.0, 0.008, size=(192, 1))
    spectra = 0.5 + concentrations @ bands + drift + rng.normal(0.0, 0.0003, size=(192, wavelengths.size))
    labels = 10.0 + concentrations @ [24.0, -18.0, 13.0, 31.0] + rng.normal(0.0, 0.15, size=len(spectra))
    train = spectra[:160]
    centered = train - train.mean(axis=0)
    normalized = centered / np.linalg.norm(centered, axis=0)
    adjacent_correlation = float(np.median(np.sum(normalized[:, :-1] * normalized[:, 1:], axis=0)))
    assert adjacent_correlation > 0.99

    fitted = Ridge(alpha=0.01).fit(train, labels[:160])
    assert fitted.coef_.dtype == np.float64
    held_out = spectra[160:]
    features = [f"nm:{wavelength:.3f}" for wavelength in wavelengths]
    archive = nirs4all.export_onnx_linear(
        fitted, feature_names=features, target_names=["content_pct"], input_representation=_REPRESENTATION, output_representation=_OUTPUT_REPRESENTATION,
    )
    assert _onnx_linear.inspect_onnx_linear(archive)["output_representation"] == _OUTPUT_REPRESENTATION
    x32 = held_out.astype(np.float32)
    result = _onnx_linear.predict_onnx_linear(
        archive, x32, feature_names=features, sample_ids=[f"holdout:{i}" for i in range(len(x32))], input_representation=_REPRESENTATION, ort=ort,
    )
    reference = fitted.predict(held_out)
    cast_inputs = fitted.predict(x32.astype(np.float64))
    cast_model = x32 @ fitted.coef_.astype(np.float32) + np.float32(fitted.intercept_)
    assert result["output_representation"] == _OUTPUT_REPRESENTATION
    assert result["values"].dtype == np.float32
    assert result["values"].shape == (len(held_out), 1)
    actual = result["values"][:, 0]
    rmse = float(np.sqrt(np.mean((reference - labels[160:]) ** 2)))
    errors = {
        "input_cast": float(np.max(np.abs(cast_inputs - reference))),
        "float32_inputs_and_model": float(np.max(np.abs(cast_model - reference))),
        "ort_vs_float32": float(np.max(np.abs(actual - cast_model))),
        "ort_vs_sklearn": float(np.max(np.abs(actual - reference))),
    }
    print(f"median adjacent correlation={adjacent_correlation:.12g}, held-out sklearn RMSE={rmse:.12g}")
    fractions_of_rmse = {key: value / rmse for key, value in errors.items()}
    print(f"maximum absolute errors in content percentage points={errors}, fractions of sklearn RMSE={fractions_of_rmse}")
    # The 0.0001 percentage-point budget is 100 times finer than reporting to 0.01%.
    assert max(errors.values()) <= 1e-4
