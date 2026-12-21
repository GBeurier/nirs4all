"""Export an explicitly selected fitted linear model through the Core ONNX profile."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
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
        if input_estimator.n_features_in_ != linear.n_features_in_:
            raise ValueError("The fitted scaler and linear estimator have different feature counts")

    if isinstance(feature_names, (str, bytes)) or isinstance(target_names, (str, bytes)):
        raise TypeError("feature_names and target_names must be sequences of strings")
    features = list(feature_names)
    if len(features) != input_estimator.n_features_in_:
        raise ValueError("feature_names must match the fitted input feature count")
    fitted_names = getattr(input_estimator, "feature_names_in_", None)
    if fitted_names is not None and features != list(fitted_names):
        raise ValueError("feature_names must match feature_names_in_ in fitted order")

    import numpy as np
    from nirs4all_core import write_onnx_linear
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
