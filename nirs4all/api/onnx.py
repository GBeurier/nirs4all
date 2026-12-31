"""Export fitted models through the Core ONNX profiles."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from nirs4all_core._run_result import RunResult
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import Pipeline


def export_onnx_linear(
    estimator: Ridge | LinearRegression | Pipeline,
    *,
    feature_names: Sequence[str],
    target_names: Sequence[str],
    input_representation: str,
    output_representation: str,
) -> bytes:
    """Export a fitted scikit-learn linear model as a Core V1 archive.

    The admitted estimators are Ridge and LinearRegression, optionally as the
    final step of a two-step Pipeline preceded by StandardScaler. Conversion
    uses a float32 input tensor and coefficients, even for float64 fits.
    Verify the exported model against held-out data in your response units.

    Args:
        estimator: Fitted estimator or scaler and estimator pipeline.
        feature_names: Raw input feature names in fitted order.
        target_names: Output target names in fitted order.
        input_representation: Input representation declared to Core.
        output_representation: Scale of the fitted targets, e.g. "original"
            or "standardized". Prediction does not invert target transforms.

    Returns:
        The validated Core V1 archive bytes.
    """
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.utils.validation import check_is_fitted

    input_estimator = linear = estimator
    if type(estimator) is Pipeline:
        if len(estimator.steps) != 2 or type(estimator.steps[0][1]) is not StandardScaler:
            raise TypeError("ONNX linear export requires a two-step Pipeline with StandardScaler followed by Ridge or LinearRegression")
        input_estimator, linear = estimator.steps[0][1], estimator.steps[1][1]
    if type(linear) not in (Ridge, LinearRegression):
        raise TypeError("ONNX linear export requires a fitted Ridge or LinearRegression")
    check_is_fitted(linear, ("coef_", "intercept_", "n_features_in_"))
    if input_estimator is not linear:
        check_is_fitted(input_estimator, ("mean_", "scale_", "n_features_in_"))

    if isinstance(feature_names, (str, bytes)) or isinstance(target_names, (str, bytes)):
        raise TypeError("feature_names and target_names must be sequences of strings")
    features = list(feature_names)
    fitted_names = getattr(input_estimator, "feature_names_in_", None)
    if fitted_names is not None and features != list(fitted_names):
        raise ValueError("feature_names must match feature_names_in_ in fitted order")

    import numpy as np
    from nirs4all_core._onnx_linear import write_onnx_linear
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    # sklearn uses a scalar zero when fit_intercept=False. skl2onnx serializes
    # it literally, but ONNX LinearRegressor needs one intercept per target.
    if not linear.fit_intercept and linear.coef_.ndim == 2 and np.ndim(linear.intercept_) == 0:
        from copy import copy

        adapted = copy(linear)
        adapted.intercept_ = np.full(linear.coef_.shape[0], linear.intercept_, dtype=linear.coef_.dtype)
        if type(estimator) is Pipeline:
            estimator = Pipeline([estimator.steps[0], (estimator.steps[1][0], adapted)])
        else:
            estimator = adapted

    graph = convert_sklearn(
        estimator,
        name="nirs4all.linear",
        initial_types=[("features", FloatTensorType([None, len(features)]))],
        target_opset={"": 17, "ai.onnx.ml": 1},
    )
    archive: bytes = write_onnx_linear(
        graph.SerializeToString(deterministic=True),
        feature_names=features,
        target_names=list(target_names),
        input_representation=input_representation,
        output_representation=output_representation,
    )
    return archive


def export_onnx_neural(
    estimator: RunResult | torch.nn.Module | bytes,
    *,
    feature_names: Sequence[str],
    target_names: Sequence[str],
    input_representation: str,
    output_representation: str,
) -> bytes:
    """Export a fitted dense regression pipeline as a prediction-only Core archive.

    Args:
        estimator: A trusted run of a single PyTorch regressor optionally preceded
            by StandardScaler, a CPU float32 module in evaluation mode, or
            complete ONNX bytes. Include any fitted input standardization in
            the graph. The supported network has dense ReLU hidden layers and
            a linear output with shape (batch, targets).
        feature_names: Input columns in physical training order.
        target_names: Outputs in physical training order.
        input_representation: Representation of the values before the graph.
        output_representation: Units or scale after the graph. No inverse
            transformation is inferred.

    Returns:
        Archive bytes for the onnx-neural-regression@1 profile. Check the
        predictions on held-out rows against the trained pipeline.
    """
    from nirs4all_core import write_onnx_neural

    if isinstance(feature_names, (str, bytes)) or isinstance(target_names, (str, bytes)):
        raise TypeError("feature_names and target_names must be sequences of strings")
    features = list(feature_names)
    targets = list(target_names)
    if isinstance(estimator, bytes):
        graph = estimator
    else:
        import warnings
        from pathlib import Path
        from tempfile import TemporaryDirectory

        import torch
        from nirs4all_core._run_result import RunResult

        input_dtype = torch.float32
        if isinstance(estimator, RunResult):
            estimator, input_dtype = _from_run(estimator, features, targets)
        if not isinstance(estimator, torch.nn.Module):
            raise TypeError("expected a fitted PyTorch module or ONNX bytes")
        if any(layer.training for layer in estimator.modules()):
            raise ValueError("call eval() on the trained network before exporting")
        with TemporaryDirectory() as folder, warnings.catch_warnings(), torch.no_grad():
            path = Path(folder) / "pipeline.onnx"
            warnings.simplefilter("error", torch.jit.TracerWarning)
            torch.onnx.export(
                estimator,
                (torch.zeros((2, len(features)), dtype=input_dtype, device="cpu"),),
                path,
                input_names=["features"],
                output_names=["prediction"],
                dynamic_axes={"features": {0: "batch"}, "prediction": {0: "batch"}},
                opset_version=18,
                dynamo=False,
                external_data=False,
            )
            graph = path.read_bytes()
    return write_onnx_neural(
        graph, feature_names=features, target_names=targets,
        input_representation=input_representation, output_representation=output_representation,
    )


def _from_run(result: RunResult, features: list[str], targets: list[str]) -> tuple[torch.nn.Module, torch.dtype]:
    """Lower the refitted input scaler and network together, preserving their order."""
    import torch
    from sklearn.preprocessing import StandardScaler

    from nirs4all.hosts.pytorch import TorchNetwork

    fitted, scaler = result._neural_pipeline(features, targets)
    if type(fitted) is not TorchNetwork or hasattr(fitted, "classes_") or fitted.channels != 1:
        raise TypeError("expected a single PyTorch regression network")
    if not fitted.table and fitted.template is None:
        raise ValueError("a network factory must use force_layout='2d' for neural export")
    network = fitted.model.cpu().eval()
    if scaler is None:
        return network, torch.float32
    if type(scaler) is not StandardScaler or not scaler.with_mean or not scaler.with_std:
        raise ValueError("neural export supports only a fitted StandardScaler with centering and scaling")

    class Standardized(torch.nn.Module):
        center: torch.Tensor
        scale: torch.Tensor

        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("center", torch.as_tensor(scaler.mean_, dtype=torch.float64))
            self.register_buffer("scale", torch.as_tensor(scaler.scale_, dtype=torch.float64))
            self.network = network

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Match the fitted pipeline. Rounding before centering can collapse
            # a whole band when its variation is small relative to its mean.
            return self.network(((x - self.center) / self.scale).float())

    return Standardized().eval(), torch.float64
