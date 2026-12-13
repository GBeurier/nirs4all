"""
Sklearn Model Controller - Controller for scikit-learn models

This controller handles sklearn models with support for:
- Training on 2D data (samples x features)
- Cross-validation and hyperparameter tuning with Optuna
- Model persistence and prediction storage
- Integration with the nirs4all pipeline

Matches any sklearn model object (estimators with fit/predict methods).
"""

import contextlib
import copy
import inspect
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, is_classifier, is_regressor
from sklearn.metrics import mean_squared_error

from nirs4all.controllers.registry import register_controller
from nirs4all.core.exceptions import MethodsFitInputError
from nirs4all.core.logging import get_logger
from nirs4all.pipeline.storage.artifacts.artifact_persistence import ArtifactMeta

from ..models.base_model import BaseModelController, n4m_fit_inputs
from .factory import ModelFactory
from .pipeline_cv import PrecomputedFoldSplitter, apply_pipeline_folds_to_aom_estimator
from .utilities import ModelControllerUtils as ModelUtils

logger = get_logger(__name__)

def _reset_gpu_memory() -> bool:
    """Reset GPU memory using PyTorch CUDA.

    Clears cached memory and synchronizes GPU operations.
    Useful for preventing memory leaks with GPU-based models like CatBoost.

    Returns:
        bool: True if GPU was successfully reset, False if torch/CUDA unavailable.
    """
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            return True
    except ImportError:
        pass
    return False

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.config.context import ExecutionContext, RuntimeContext
    from nirs4all.pipeline.runner import PipelineRunner
    from nirs4all.pipeline.steps.parser import ParsedStep

@register_controller
class SklearnModelController(BaseModelController):
    """Controller for scikit-learn models.

    This controller handles sklearn models with support for training on 2D data,
    cross-validation, hyperparameter tuning with Optuna, model persistence,
    and integration with the nirs4all pipeline.

    Attributes:
        priority (int): Controller priority (6) - higher than TransformerMixin to
            prioritize supervised models over transformers.
    """

    priority = 6  # Higher priority than TransformerMixin (10) to win matching

    def _constrain_finetune_params(
        self,
        dataset: 'SpectroDataset',
        model_config: dict[str, Any],
        X_train: Any,
        finetune_params: dict[str, Any],
    ) -> dict[str, Any]:
        """Keep PLS component trials inside the current branch dimensions."""
        params = copy.deepcopy(finetune_params)
        try:
            model = self._get_model_instance(dataset, copy.deepcopy(model_config))
        except (ImportError, TypeError, ValueError):
            return params
        if model.__class__.__name__ != "PLSRegression":
            return params

        shape = np.shape(X_train)
        if len(shape) < 2:
            return params
        component_cap = max(1, min(int(shape[0]) - 1, int(shape[-1])))
        spec = params.get("model_params", {}).get("n_components")
        if not isinstance(spec, dict):
            return params

        high_key = "high" if "high" in spec else "max" if "max" in spec else None
        low_key = "low" if "low" in spec else "min" if "min" in spec else None
        if high_key is None:
            return params

        spec[high_key] = min(int(spec[high_key]), component_cap)
        if low_key is not None and int(spec[low_key]) > int(spec[high_key]):
            spec[low_key] = spec[high_key]
        return params

    @classmethod
    def matches(cls, step: Any, operator: Any, keyword: str) -> bool:
        """Match sklearn estimators and model dictionaries with sklearn models.

        Prioritizes supervised models (regressors and classifiers) over transformers
        by checking for predict methods and using sklearn's is_regressor/is_classifier.

        Args:
            step (Any): Pipeline step to check, can be a dict with 'model' key or
                BaseEstimator instance.
            operator (Any): Optional operator object to check if it's a BaseEstimator.
            keyword (str): Pipeline keyword (unused in this implementation).

        Returns:
            bool: True if the step matches a sklearn estimator (regressor, classifier,
                or has predict method), False otherwise.
        """
        # Check if it is an explicit model configuration
        is_explicit_model = isinstance(step, dict) and 'model' in step

        # Extract the model object/config
        model = step.get('model') if is_explicit_model else step

        # Use Factory to detect framework
        framework = ModelFactory.detect_framework(model)

        # If framework is unknown but we have an operator, try to detect from operator
        if framework == 'unknown' and operator is not None:
            framework = ModelFactory.detect_framework(operator)

        # 1. Safety Net: Explicitly reject other specific frameworks
        # This prevents the controller from "stealing" models if priorities are messed up later
        if framework in ['tensorflow', 'pytorch', 'jax']:
            return False

        # 2. Explicitly accept known libraries that follow sklearn API
        # But for sklearn, we must be strict to avoid transformers
        if framework == 'sklearn':
             # If it's a raw object, it MUST have predict
             if not is_explicit_model:
                 if hasattr(model, 'predict'):
                     return True
                 # Also check the operator if available (handles dict steps where operator is instantiated)
                 return bool(operator is not None and hasattr(operator, 'predict'))
             # If it's explicit {"model": ...}, we accept it
             return True

        # 3. For other frameworks (xgboost, etc), accept them
        if framework in ['xgboost', 'lightgbm', 'catboost']:
            return True

        # 4. Accept generic objects with fit/predict methods (Duck Typing)
        return bool(hasattr(model, 'fit') and hasattr(model, 'predict'))

    def _instantiate_from_model_instance(self, dataset: 'SpectroDataset', model: Any, force_params: dict[str, Any] | None) -> BaseEstimator:
        """Instantiate a model from a ``model_instance`` config entry.

        Returns a live estimator directly only when no ``force_params`` override
        is requested; otherwise (and for class/function/config entries) routes
        through ``ModelFactory`` so raw config dicts never reach ``clone()``.

        Args:
            dataset (SpectroDataset): Dataset for context-aware parameter building.
            model (Any): The ``model_config['model_instance']`` value (live estimator,
                class reference, function, or serialized config dict).
            force_params (Optional[Dict[str, Any]]): Parameters to override/merge.

        Returns:
            BaseEstimator: Instantiated sklearn model.

        Raises:
            ValueError: If the model cannot be built via ``ModelFactory``.
        """
        is_live_model_instance = (
            not isinstance(model, (dict, str))
            and not inspect.isclass(model)
            and not inspect.isfunction(model)
            and not inspect.isbuiltin(model)
            and hasattr(model, 'fit')
            and hasattr(model, 'predict')
        )

        if is_live_model_instance and not force_params:
            return model

        try:
            return ModelFactory.build_single_model(model, dataset, force_params)
        except Exception as e:
            raise ValueError(
                "Could not instantiate sklearn model from 'model_instance' "
                f"configuration: {model!r}"
            ) from e

    def _get_model_instance(self, dataset: 'SpectroDataset', model_config: dict[str, Any], force_params: dict[str, Any] | None = None) -> BaseEstimator:
        """Create sklearn model instance from configuration.

        Handles multiple configuration formats:
        - Direct model_instance (class or instance)
        - New serialization format with 'function', 'class', or 'import' keys
        - Legacy format with nested 'model' dict containing 'class' key

        Args:
            dataset (SpectroDataset): Dataset for context-aware parameter building.
            model_config (Dict[str, Any]): Model configuration containing model class,
                instance, or serialization info with optional params.
            force_params (Optional[Dict[str, Any]]): Parameters to override or merge
                with existing model parameters. Defaults to None.

        Returns:
            BaseEstimator: Instantiated sklearn model with configured parameters.

        Raises:
            ValueError: If model instance cannot be created from the configuration.
        """
        # model_instance can be:
        # - a live estimator instance
        # - a class reference
        # - a serialized config dict that parse-time deserialization could not instantiate
        #
        # Only return live estimator instances directly. Everything else should go
        # back through ModelFactory so we never hand raw config dicts to clone().
        if 'model_instance' in model_config:
            return self._instantiate_from_model_instance(dataset, model_config['model_instance'], force_params)

        # Handle new serialization formats: {'function': ..., 'params': ...} or {'class': ..., 'params': ...}
        if any(key in model_config for key in ('function', 'class', 'import')):
            params = model_config.get('params', {})
            if force_params:
                params.update(force_params)
            return ModelFactory.build_single_model(model_config, dataset, params)

        # Handle old format: model_config['model']['class']
        if 'model' in model_config and 'class' in model_config['model']:
            model_class = model_config['model']['class']
            model_params = model_config.get('model_params', {})
            if force_params:
                model_params.update(force_params)
            model = ModelFactory.build_single_model(model_class, dataset, model_params)
            return model

        # Fallback: if model_config itself is a model instance (e.g. XGBRegressor)
        # This happens when we pass {"model": XGBRegressor()} and _extract_model_config returns it wrapped or unwrapped
        # Actually, _extract_model_config returns {'model_instance': ...} usually.
        # But if something slipped through, we can try to use it directly.

        # Check if model_config has 'model' key which is an instance
        if 'model' in model_config:
             model = model_config['model']
             if force_params:
                 return ModelFactory.build_single_model(model, dataset, force_params)
             return model

        raise ValueError(f"Could not create model instance from configuration: {model_config.keys()}")

    def _train_model(
        self,
        model: BaseEstimator,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        **kwargs
    ) -> BaseEstimator:
        """Train sklearn model with score tracking.

        Trains the model on training data, validates parameters against model's
        available parameters, and optionally calculates training and validation
        scores based on verbosity level.

        Args:
            model (BaseEstimator): Sklearn model instance to train (already cloned).
            X_train (np.ndarray): Training features, shape (n_samples, n_features).
            y_train (np.ndarray): Training targets, shape (n_samples, n_targets).
            X_val (Optional[np.ndarray]): Validation features for score calculation.
                Defaults to None.
            y_val (Optional[np.ndarray]): Validation targets for score calculation.
                Defaults to None.
            **kwargs: Training parameters including 'verbose' level for output control
                and 'task_type' for metric calculation.

        Returns:
            BaseEstimator: Trained sklearn model instance.

        Note:
            - y_train is automatically raveled to 1D for sklearn compatibility
            - Only valid model parameters are applied from kwargs
            - Training and validation scores are displayed when verbose > 1
        """

        train_params = kwargs.copy()

        # Extract controller-specific parameters that shouldn't be passed to the model
        # task_type is injected by launch_training and conflicts with CatBoost's task_type (CPU/GPU)
        task_type = train_params.pop('task_type', None)
        sample_weight = train_params.pop('_sample_weight', None)
        methods_fit = train_params.pop('_methods_fit', None)
        pipeline_fold_splitter: PrecomputedFoldSplitter | None = train_params.pop('_pipeline_fold_splitter_for_aom', None)
        pipeline_fold_policy = train_params.pop('_pipeline_fold_policy_for_aom', 'auto')
        pipeline_fold_unavailable_reason = train_params.pop('_pipeline_fold_unavailable_reason_for_aom', None)
        # verbose controls controller output, we don't want to force it on the model
        verbose = train_params.pop('verbose', 0)
        # reset_gpu: if True, reset GPU memory before/after training (helps with CatBoost GPU memory leaks)
        reset_gpu = train_params.pop('reset_gpu', False)

        # Reset GPU memory BEFORE training to ensure clean state
        if reset_gpu:
            if _reset_gpu_memory():
                if verbose > 1:
                    logger.debug(f"GPU memory cleared before training {model.__class__.__name__}")
            elif verbose > 0:
                logger.warning("reset_gpu=True but PyTorch/CUDA not available")

        # if verbose > 1 and train_params:
            # print(f"🔧 Training {model.__class__.__name__} with params: {train_params}")
        # elif verbose > 1:
            # print(f"🔧 Training {model.__class__.__name__}")        # Model is already cloned in base class, just use it directly
        trained_model = model

        # Set additional parameters if provided
        self._apply_train_params(trained_model, train_params)
        apply_pipeline_folds_to_aom_estimator(
            trained_model,
            pipeline_fold_splitter,
            policy=pipeline_fold_policy,
            unavailable_reason=pipeline_fold_unavailable_reason,
        )

        # Fit the model
        try:
            fit_inputs = n4m_fit_inputs(trained_model, *methods_fit) if methods_fit is not None else None
        except ValueError as exc:
            # Search may penalize bad hyperparameters, but a missing dataset
            # input invalidates the study, even if another fold succeeds.
            raise MethodsFitInputError(str(exc)) from exc
        self._fit_sklearn_model(trained_model, X_train, y_train, X_val, y_val, sample_weight=sample_weight, fit_inputs=fit_inputs)

        # Reset GPU memory AFTER training as well to free model's training buffers
        if reset_gpu:
            _reset_gpu_memory()

        # Always calculate and display final test scores, regardless of verbose level
        # But control the detail level based on verbose
        if verbose > 1:
            self._display_training_scores(trained_model, X_train, y_train, X_val, y_val, kwargs)

        return trained_model

    def _supports_fit_sample_weight(self, model: Any) -> bool:
        """Return whether the estimator's fit signature accepts sample_weight."""
        requirements = getattr(model, "fit_input_requirements", None)
        if callable(requirements):
            return requirements().get("sample_weight") in {"required", "optional"}
        with contextlib.suppress(TypeError, ValueError):
            return "sample_weight" in inspect.signature(model.fit).parameters
        return False

    def _apply_train_params(self, trained_model: BaseEstimator, train_params: dict[str, Any]) -> None:
        """Apply training kwargs that map to valid model parameters, in place.

        Filters ``train_params`` to keys present in the model's ``get_params()``
        and calls ``set_params`` only when at least one valid parameter remains.
        Parameters not recognized by the model are silently ignored.

        Args:
            trained_model (BaseEstimator): Model whose params are updated in place.
            train_params (Dict[str, Any]): Candidate parameters (controller-only
                keys such as ``task_type``/``verbose``/``reset_gpu`` already popped).
        """
        if train_params:
            # Filter out parameters that don't exist in the model
            valid_params = {}
            model_params = trained_model.get_params()
            for key, value in train_params.items():
                if key in model_params:
                    valid_params[key] = value
                # else:
                    # print(f"{WARNING}Parameter {key} not found in model {model.__class__.__name__}")

            if valid_params:
                trained_model.set_params(**valid_params)

    def _fit_sklearn_model(
        self,
        trained_model: BaseEstimator,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None,
        y_val: np.ndarray | None,
        *,
        sample_weight: np.ndarray | None = None,
        fit_inputs: dict[str, Any] | None = None,
    ) -> None:
        """Fit the model, passing validation data to estimators that accept it.

        Ravels single-column targets to 1D and routes validation data into ``fit``
        only when the estimator's signature exposes ``X_val``/``y_val`` and both
        validation arrays are provided. Routes N7 fit-influence ``sample_weight``
        only when the estimator accepts it. Annotates invalid-hyperparameter
        ``ValueError`` messages (n_components / upper bound) before re-raising.

        Args:
            trained_model (BaseEstimator): Model to fit in place.
            X_train (np.ndarray): Training features.
            y_train (np.ndarray): Training targets.
            X_val (Optional[np.ndarray]): Validation features (forwarded only when
                the estimator accepts them).
            y_val (Optional[np.ndarray]): Validation targets.
            sample_weight (Optional[np.ndarray]): Per-row training weights.
            fit_inputs: Extra inputs resolved from the Methods fit manifest.

        Raises:
            ValueError: Re-raised (annotated when hyperparameter-related).
        """
        # Handle y shape: sklearn expects (n_samples,) for single-output, (n_samples, n_outputs) for multi-output
        y_fit = y_train.ravel() if y_train.ndim == 2 and y_train.shape[1] == 1 else y_train

        try:
            # Pass validation data to models that accept it (e.g. AOMPLSRegressor)
            fit_params = inspect.signature(trained_model.fit).parameters
            fit_kwargs = dict(fit_inputs or {})
            if sample_weight is not None and 'sample_weight' in fit_params:
                fit_kwargs["sample_weight"] = sample_weight
            if 'X_val' in fit_params and 'y_val' in fit_params and X_val is not None and y_val is not None:
                y_val_fit = y_val.ravel() if y_val.ndim == 2 and y_val.shape[1] == 1 else y_val
                fit_kwargs.update({"X_val": X_val, "y_val": y_val_fit})
            if fit_kwargs:
                trained_model.fit(X_train, y_fit, **fit_kwargs)
            else:
                trained_model.fit(X_train, y_fit)
        except ValueError as e:
            # Catch and annotate invalid hyperparameter errors for better diagnostics
            error_msg = str(e)
            if 'n_components' in error_msg or 'upper bound' in error_msg:
                # Add context and re-raise (will be caught by orchestrator)
                raise ValueError(
                    f"Invalid hyperparameters for {trained_model.__class__.__name__} with current dataset: {error_msg}"
                ) from e
            else:
                raise

    def _display_training_scores(
        self,
        trained_model: BaseEstimator,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None,
        y_val: np.ndarray | None,
        kwargs: dict[str, Any],
    ) -> None:
        """Compute and display train/validation scores (verbose > 1 path).

        Reads ``task_type`` from the original ``kwargs`` (not the popped copy) and
        raises if it is missing. Computes training scores and, when validation data
        is present, validation scores via ``_calculate_and_print_scores``.

        Args:
            trained_model (BaseEstimator): Fitted model to score.
            X_train (np.ndarray): Training features.
            y_train (np.ndarray): Training targets.
            X_val (Optional[np.ndarray]): Validation features.
            y_val (Optional[np.ndarray]): Validation targets.
            kwargs (Dict[str, Any]): Original training kwargs; ``task_type`` is read
                from here.

        Raises:
            ValueError: If ``task_type`` is not present in ``kwargs``.
        """
        # Get task_type from train_params (passed by base controller)
        task_type = kwargs.get('task_type')
        if task_type is None:
            raise ValueError("task_type must be provided in train_params")

        # Show detailed training scores at verbose > 1
        y_train_pred = self._predict_model(trained_model, X_train)
        train_scores = self._calculate_and_print_scores(
            y_train, y_train_pred, task_type, "train",
            trained_model.__class__.__name__, show_detailed_scores=False
        )
        # Display concise training summary
        if train_scores:
            best_metric, higher_is_better = ModelUtils.get_best_score_metric(task_type)
            best_score = train_scores.get(best_metric)
            if best_score is not None:
                from nirs4all.core.logging.formatters import get_symbols
                direction = get_symbols().direction(higher_is_better)
                all_scores_str = ModelUtils.format_scores(train_scores)
                # Commented out - using logger instead when needed

        # Validation scores if available
        if X_val is not None and y_val is not None:
            y_val_pred = self._predict_model(trained_model, X_val)
            val_scores = self._calculate_and_print_scores(
                y_val, y_val_pred, task_type, "validation",
                trained_model.__class__.__name__, show_detailed_scores=False
            )
            # Display concise validation summary
            if val_scores:
                best_metric, higher_is_better = ModelUtils.get_best_score_metric(task_type)
                best_score = val_scores.get(best_metric)
                if best_score is not None:
                    from nirs4all.core.logging.formatters import get_symbols
                    direction = get_symbols().direction(higher_is_better)
                    all_scores_str = ModelUtils.format_scores(val_scores)
                    # Commented out - using logger instead when needed

    def _predict_model(self, model: BaseEstimator, X: np.ndarray) -> np.ndarray:
        """Generate predictions with sklearn model.

        Args:
            model (BaseEstimator): Trained sklearn model instance.
            X (np.ndarray): Input features for prediction, shape (n_samples, n_features).

        Returns:
            np.ndarray: Model predictions, reshaped to (n_samples, n_outputs) format
                for consistency with pipeline expectations.
        """
        predictions = model.predict(X)

        # Ensure predictions are in the correct shape
        if predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)

        return np.asarray(predictions)

    def _predict_proba_model(self, model: BaseEstimator, X: np.ndarray) -> np.ndarray | None:
        """Get class probabilities for sklearn classification models.

        Supports all sklearn classifiers with predict_proba, plus XGBoost,
        LightGBM, and CatBoost classifiers.

        Args:
            model (BaseEstimator): Trained sklearn classifier.
            X (np.ndarray): Input features, shape (n_samples, n_features).

        Returns:
            np.ndarray: Class probabilities, shape (n_samples, n_classes),
                or None if model doesn't support probability predictions.
        """
        if not hasattr(model, 'predict_proba'):
            return None
        if isinstance(getattr(model, "classes_", None), (list, tuple)):
            # Multi-output probabilities describe independent targets, not
            # mutually exclusive classes. Vote on labels per output instead.
            return None

        try:
            proba = model.predict_proba(X)

            # Ensure 2D array (some models return 1D for binary classification)
            if proba.ndim == 1:
                proba = np.column_stack([1 - proba, proba])

            return np.asarray(proba)
        except Exception:
            # Some models may have predict_proba but fail (e.g., SVC without probability=True)
            return None

    def _prepare_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        context: 'ExecutionContext'
    ) -> tuple[np.ndarray, np.ndarray]:
        """Prepare data for sklearn (ensure 2D X and 2D y for consistency).

        Reshapes input data to ensure proper dimensionality for sklearn models:
        - X is reshaped to 2D (n_samples, n_features)
        - y is reshaped to 2D (n_samples, n_targets) for consistency

        Args:
            X (np.ndarray): Input features, can be 1D, 2D, or higher dimensional.
            y (np.ndarray): Target values, can be None for prediction-only scenarios.
            context (ExecutionContext): Pipeline context (unused in this implementation).

        Returns:
            Tuple[np.ndarray, np.ndarray]: Prepared (X, y) arrays in proper format,
                or (None, None) if X is None.

        Note:
            - Extra dimensions in X are flattened to (n_samples, n_features)
            - y can be None for prediction-only scenarios
        """
        if X is None:
            return None, None

        # Ensure X is 2D
        if X.ndim > 2:
            # Flatten extra dimensions
            X = X.reshape(X.shape[0], -1)
        elif X.ndim == 1:
            X = X.reshape(-1, 1)

        # Handle y (can be None for prediction-only scenarios)
        if y is not None:
            # Ensure y is 2D for consistency with predictions
            if y.ndim == 1:
                y = y.reshape(-1, 1)
            elif y.ndim > 2:
                y = y.reshape(y.shape[0], -1)

        return X, y

    def _evaluate_model(self, model: BaseEstimator, X_val: np.ndarray, y_val: np.ndarray, metric: str | None = None, direction: str = "minimize") -> float:
        """Evaluate sklearn model on validation data using direct prediction.

        When ``metric`` is provided, uses ``nirs4all.core.metrics.eval()`` for
        unified metric computation.  Otherwise falls back to legacy behavior
        (MSE for regressors, -balanced_accuracy for classifiers).

        Args:
            model: Trained sklearn model to evaluate.
            X_val: Validation features, shape (n_samples, n_features).
            y_val: Validation targets, shape (n_samples, n_targets).
            metric: Optional metric name (e.g. 'rmse', 'r2', 'accuracy').
            direction: Optimization direction ('minimize' or 'maximize').

        Returns:
            float: Evaluation score. Returns inf on error.
        """
        y_val_1d = y_val.ravel() if y_val.ndim > 1 else y_val

        # Check for NaN in inputs before prediction
        if np.isnan(X_val).any():
            model_name = type(model).__name__
            nan_count = np.isnan(X_val).sum()
            nan_ratio = nan_count / X_val.size
            logger.warning(f"NaN in X_val for {model_name}: {nan_count} NaN values ({nan_ratio:.2%}). Model params: {model.get_params() if hasattr(model, 'get_params') else 'N/A'}")
            return float('inf')

        if np.isnan(y_val).any():
            logger.warning(f"NaN in y_val: {np.isnan(y_val).sum()} NaN values")
            return float('inf')

        try:
            y_pred = model.predict(X_val)
            if y_pred.ndim > 1:
                y_pred = y_pred.ravel()

            if metric is not None:
                from nirs4all.core import metrics as evaluator_mod
                result = evaluator_mod.eval(y_val_1d, y_pred, metric)
                return float(result) if isinstance(result, (int, float)) else float('inf')

            # Legacy behavior when no metric specified
            is_clf = is_classifier(model) or isinstance(model, ClassifierMixin)

            if is_clf:
                from sklearn.metrics import balanced_accuracy_score
                return float(-balanced_accuracy_score(y_val_1d, y_pred))
            else:
                return float(mean_squared_error(y_val_1d, y_pred))

        except Exception as e:
            logger.warning(f"Error in model evaluation: {e}")
            return float('inf')

    def get_preferred_layout(self) -> str:
        """Return the preferred data layout for sklearn models.

        Returns:
            str: Data layout preference, always '2d' for sklearn models which
                expect (n_samples, n_features) input format.
        """
        return "2d"

    def _clone_model(self, model: BaseEstimator) -> BaseEstimator:
        """Clone sklearn model using sklearn's clone function.

        Uses sklearn.base.clone() which creates a new instance with the same
        parameters but without fitted attributes. This is the recommended way
        to clone sklearn estimators.

        For meta-estimators (StackingRegressor, VotingClassifier, etc.) and
        boosting libraries (XGBoost, LightGBM, CatBoost), deepcopy is used
        to preserve all nested structures properly.

        Args:
            model (BaseEstimator): Sklearn model instance to clone.

        Returns:
            BaseEstimator: Cloned sklearn model with same parameters but fresh state.

        Raises:
            RuntimeError: If sklearn is not available.
        """
        # For boosting libraries, deepcopy might be safer to preserve all params
        # especially if they don't perfectly adhere to sklearn API
        framework = ModelFactory.detect_framework(model)
        if framework in ['xgboost', 'lightgbm', 'catboost']:
            return copy.deepcopy(model)

        # Meta-estimators (stacking/voting) need deepcopy to preserve nested estimators
        if ModelFactory.is_meta_estimator(model):
            return copy.deepcopy(model)

        try:
            from sklearn.base import clone as sklearn_clone
            return sklearn_clone(model)
        except ImportError as e:
            raise RuntimeError("sklearn is required to clone sklearn models") from e

    def _apply_warm_start(
        self,
        model: Any,
        source_model: Any,
        runtime_context: Any,
    ) -> Any:
        """Apply warm-start for sklearn models.

        If the model supports the ``warm_start`` parameter (e.g.,
        GradientBoostingRegressor, RandomForestRegressor), sets it to True
        and copies the fitted state from the source model.

        Args:
            model: Fresh sklearn model to warm-start.
            source_model: Trained fold model with fitted state.
            runtime_context: Runtime context.

        Returns:
            Model with warm_start enabled and fitted state copied.
        """
        if hasattr(model, 'warm_start'):
            model.warm_start = True
            # Copy fitted attributes from source_model
            for attr in dir(source_model):
                if attr.endswith('_') and not attr.startswith('__'):
                    with contextlib.suppress(AttributeError, TypeError):
                        setattr(model, attr, getattr(source_model, attr))
            return model
        return model

    def execute(
        self,
        step_info: 'ParsedStep',
        dataset: 'SpectroDataset',
        context: 'ExecutionContext',
        runtime_context: 'RuntimeContext',
        source: int = -1,
        mode: str = "train",
        loaded_binaries: list[tuple[str, bytes]] | None = None,
        prediction_store: Any | None = None
    ) -> tuple['ExecutionContext', list['ArtifactMeta']]:
        """Execute sklearn model controller with score management.

        Main entry point for sklearn model execution in the pipeline. Sets the
        preferred data layout to '2d' and delegates to parent execute method.

        Args:
            step_info: Parsed step containing model configuration and operator.
            dataset (SpectroDataset): Dataset containing features and targets.
            context (ExecutionContext): Pipeline execution context with state info.
            runtime_context (RuntimeContext): Runtime context managing execution state.
            source (int): Source index for multi-source pipelines. Defaults to -1.
            mode (str): Execution mode ('train' or 'predict'). Defaults to 'train'.
            loaded_binaries (Optional[List[Tuple[str, bytes]]]): Pre-loaded model
                binaries for prediction mode. Defaults to None.
            prediction_store (Optional[Any]): Store for managing predictions.
                Defaults to None.

        Returns:
            Tuple[ExecutionContext, List[Tuple[str, bytes]]]: Updated context and
                list of model binaries (name, serialized_model) for persistence.

        Note:
            - Automatically sets context['layout'] = '2d' for sklearn compatibility
            - Inherits full training, evaluation, and prediction logic from BaseModelController
            - Respects force_layout if specified in step configuration
        """
        # Set layout preference for sklearn models (force_layout overrides preferred)
        context = context.with_layout(self.get_effective_layout(step_info))

        # Call parent execute method
        return super().execute(step_info, dataset, context, runtime_context, source, mode, loaded_binaries, prediction_store)
