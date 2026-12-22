"""
Module-level explain() function for nirs4all.

This module provides a simple interface for generating SHAP explanations
for trained nirs4all models. General execution explains a captured predictor.

Example:
    >>> import nirs4all
    >>> result = nirs4all.explain(
    ...     model="exports/best_model.n4a",
    ...     data=X_test,
    ...     verbose=1
    ... )
    >>> print(f"Top features: {result.top_features[:5]}")
"""

from pathlib import Path
from typing import Any, TypeAlias

import numpy as np

from nirs4all.data import DatasetConfigs
from nirs4all.data.dataset import SpectroDataset

from .advanced_capabilities import AdvancedApiCapabilityDecision, preflight_advanced_api
from .result import ExplainResult, RunResult
from .session import Session

# Type aliases for clarity
ModelSpec: TypeAlias = (
    dict[str, Any]               # Prediction dict from previous run
    | str                          # Path to bundle (.n4a) or config
    | Path                          # Path to bundle or config
    | RunResult                     # Captured DAG training result
)

DataSpec: TypeAlias = (
    str                          # Path to data folder
    | Path                         # Path to data folder
    | np.ndarray                   # X array
    | dict[str, Any]               # Dict with X key
    | SpectroDataset               # Direct SpectroDataset instance
    | DatasetConfigs                # Backward compat
)


def explain_preflight(
    *,
    engine: str | None = None,
    plugin: str | None = None,
    allow_fallback: bool = False,
) -> AdvancedApiCapabilityDecision:
    """Return the side-effect-free API-005 decision for ``explain``."""
    return preflight_advanced_api(
        "explain",
        engine=engine,
        plugin=plugin,
        allow_fallback=allow_fallback,
    )

def explain(
    model: ModelSpec,
    data: DataSpec,
    *,
    name: str = "explain_dataset",
    session: Session | None = None,
    verbose: int = 1,
    plots_visible: bool = True,
    # SHAP-specific parameters
    n_samples: int | None = None,
    explainer_type: str = "auto",
    **shap_params: Any
) -> ExplainResult:
    """Generate SHAP explanations for a trained model.

    This function provides a simple interface for computing SHAP values
    to explain model predictions. It supports various SHAP explainer types
    and generates visualizations.

    Args:
        model: Captured training result, exported host archive or intact final
            prediction row identifying a retained Core workspace REFIT.
            A row of a run of this process needs no option. For a row read
            from a workspace, pass ``trust_host_state=True`` only if you trust
            the workspace. Loading Python fitted state can execute code.

        data: Data to explain. Can be:
            - Path to data folder: ``"test_data/"``
            - Numpy array: ``X_test`` (n_samples, n_features)
            - Dict: ``{"X": X, "metadata": meta}``
            - SpectroDataset instance

        name: Name for the explanation dataset (for logging).
            Default: "explain_dataset"

        session: Optional Session for resource reuse.
            If provided, uses the session's runner.

        verbose: Verbosity level (0=quiet, 1=info, 2=debug).
            Default: 1

        plots_visible: Whether to display plots interactively.
            Default: True

        n_samples: Number of background samples for SHAP.
            If None, uses default (typically 100-200).

        explainer_type: SHAP explainer type. Options:
            - "auto": Automatically select best explainer
            - "tree": TreeExplainer (for tree-based models)
            - "kernel": KernelExplainer (model-agnostic)
            - "deep": DeepExplainer (for neural networks)
            - "linear": LinearExplainer (for linear models)
            Default: "auto"

        **shap_params: Additional SHAP configuration parameters.  The stable
            catch-all also accepts the API-005 control keys ``engine``,
            ``plugin``, and ``allow_fallback`` without changing this frozen
            signature. General execution selects the installed scientific SHAP
            adapter and explains the frozen REFIT predictor in raw input space.
            Common options:
            - feature_names: List of feature names
            - background_samples: Number of background samples
            - max_display: Max features to show in plots
            - sample_indices: Rows of ``data`` to explain (default all)
            - output_index: Explained target or class-probability column
              (classes in the order of their sorted labels)
            - explainer_backend: ``"shap"`` (default, the ``shap`` package)
              or ``"methods"`` (nirs4all-methods kernels; general lane only).
              With ``"methods"``, ``explainer_type`` accepts ``"auto"``,
              ``"permutation"``, ``"exact"``, ``"kernel"``, ``"lime"``,
              ``"occlusion"``, ``"linear"`` and ``"tree"``, together with
              ``baseline`` (``"background"``, ``"mean"``, ``"interpolate"``),
              ``group_width``, ``group_ranges`` (half-open feature-index
              ranges), ``n_permutations``, ``n_coalitions``, ``seed`` and
              ``attribution_space`` (``"raw_input"`` or
              ``"transformed_features"``). See the SHAP user guide.

    Returns:
        ExplainResult containing:
            - shap_values: SHAP values array or Explanation object
            - feature_names: Names/labels of features
            - base_value: Expected value (baseline prediction)
            - visualizations: Paths to generated plots
            - mean_abs_shap: Mean absolute SHAP per feature
            - top_features: Features sorted by importance

        Use ``result.get_feature_importance()`` for importance ranking,
        or ``result.to_dataframe()`` for pandas DataFrame output.

    Raises:
        ValueError: If model specification is invalid.
        FileNotFoundError: If model bundle or data path doesn't exist.
        ImportError: If SHAP is not installed.

    Examples:
        Explain an exported model:

        >>> import nirs4all
        >>>
        >>> result = nirs4all.explain(
        ...     model="exports/wheat_model.n4a",
        ...     data=X_test
        ... )
        >>> print(f"Top 5 features: {result.top_features[:5]}")
        >>> importance = result.get_feature_importance(top_n=10)

        Explain using a result from a previous run:

        >>> # Training
        >>> train_result = nirs4all.run(pipeline, train_data)
        >>>
        >>> # Explain best model
        >>> explain_result = nirs4all.explain(
        ...     model=train_result.best,
        ...     data=X_test,
        ...     explainer_type="kernel"
        ... )

        Get SHAP values as DataFrame:

        >>> result = nirs4all.explain(model, data)
        >>> df = result.to_dataframe()
        >>> df.to_csv("shap_values.csv")

        Get per-sample explanations:

        >>> result = nirs4all.explain(model, data)
        >>> sample_0_shap = result.get_sample_explanation(0)
        >>> for feature, value in list(sample_0_shap.items())[:5]:
        ...     print(f"{feature}: {value:.4f}")

    See Also:
        - :func:`nirs4all.run`: Train a pipeline
        - :func:`nirs4all.predict`: Make predictions
        - :class:`nirs4all.api.result.ExplainResult`: Result class
    """
    full_shap_params = dict(shap_params)
    requested_engine = full_shap_params.pop("engine", None)
    requested_plugin = full_shap_params.pop("plugin", None)
    allow_fallback = full_shap_params.pop("allow_fallback", False)
    decision = explain_preflight(
        engine=requested_engine,
        plugin=requested_plugin,
        allow_fallback=allow_fallback,
    ).require()
    if decision.lane == "plugin":
        from .general_explain import explain_general

        return explain_general(
            model, data, name=name, session=session, verbose=verbose,
            plots_visible=plots_visible, n_samples=n_samples,
            explainer_type=explainer_type, options=full_shap_params,
        )
    raise AssertionError(f"unhandled explanation lane {decision.lane!r}")


explain.preflight = explain_preflight  # type: ignore[attr-defined]
