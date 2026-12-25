"""
PyTorch Model Controller - Controller for PyTorch models

This controller handles PyTorch models with support for:
- Training on tensor data with proper device management (CPU/GPU)
- Custom training loops with loss functions and optimizers
- Learning rate scheduling and model checkpointing
- Integration with Optuna for hyperparameter tuning
- Model persistence and prediction storage

Matches PyTorch nn.Module objects and model configurations.

Lazy loading pattern: PyTorch is only imported when actually needed
for training or prediction, not at module import time.
"""

import copy
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from nirs4all.controllers.registry import register_controller
from nirs4all.core.exceptions import RunRefusal
from nirs4all.core.logging import get_logger
from nirs4all.utils.backend import is_available, is_gpu_available, require_backend

from ..models.base_model import BaseModelController

logger = get_logger(__name__)

# Fast availability check at module level - no imports
PYTORCH_AVAILABLE = is_available('torch')

if TYPE_CHECKING:
    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.config.context import ExecutionContext
    try:
        import torch
        import torch.nn as nn
        import torch.optim as optim
        from torch.utils.data import DataLoader, TensorDataset
    except ImportError:
        pass

# Lazy-loaded module cache
_torch_modules: dict[str, Any] = {}

def _get_torch():
    """Lazy load PyTorch with caching."""
    if 'torch' not in _torch_modules:
        require_backend('torch', feature='PyTorch neural networks')
        import torch
        _torch_modules['torch'] = torch
        _torch_modules['nn'] = torch.nn
        _torch_modules['optim'] = torch.optim
    return _torch_modules['torch']

def _get_nn():
    """Lazy load torch.nn with caching."""
    if 'nn' not in _torch_modules:
        _get_torch()
    return _torch_modules['nn']

def _resolve_loss_function(loss_config: Any, nn: Any) -> Any:
    """Resolve a configured PyTorch loss without silently changing intent."""
    if not isinstance(loss_config, str):
        return loss_config

    aliases = {
        'mse': nn.MSELoss,
        'mae': nn.L1Loss,
        'crossentropy': nn.CrossEntropyLoss,
    }
    loss_class = aliases.get(loss_config.lower())
    if loss_class is None and hasattr(nn, loss_config):
        loss_class = getattr(nn, loss_config)
    if loss_class is None:
        raise ValueError(
            f"Unknown PyTorch loss {loss_config!r}. "
            "Use a torch.nn loss class name, one of the aliases "
            "'mse', 'mae', or 'crossentropy', or pass a callable."
        )
    return loss_class()

def _classification_loss(model: Any, outputs: Any, loss: Any, num_classes: int | None, nn: Any) -> Any:
    """Choose the loss of a classifier from its first outputs, and record how to read these outputs.

    Args:
        model: Network in training. It keeps whether its outputs are probabilities.
        outputs: Outputs of the first training batch, with their gradient graph.
        loss: Loss written by the user, or None.
        num_classes: Number of classes of the training rows, or None when the caller does not know it.
        nn: The ``torch.nn`` module.

    Returns:
        A function of the outputs and the column of class numbers.

    Raises:
        RunRefusal: If the network has several outputs, but fewer than classes, or one output with ``CrossEntropyLoss``.
    """
    width = outputs.shape[1] if outputs.ndim == 2 else 0
    if num_classes and width != 1 and width < num_classes:
        raise RunRefusal(f"The network gives outputs of shape {tuple(outputs.shape)} for {len(outputs)} rows, and the training rows have {num_classes} classes. Give it one output "
                         "per class, with the loss 'CrossEntropyLoss'. For two classes, one output with the loss 'BCEWithLogitsLoss' is also possible.")
    if width == 1 and (num_classes or 2) > 1 and isinstance(loss, nn.CrossEntropyLoss):
        raise RunRefusal(f"CrossEntropyLoss needs one output per class. The network has one output, and the training rows have {num_classes or 'several'} classes. Give it one output per class"
                         f"{', or keep one output with the loss BCEWithLogitsLoss' if num_classes == 2 else ''}")
    model._nirs4all_classes = num_classes
    if num_classes and width > num_classes:
        warnings.warn(f"The network has {width} outputs and the training rows have {num_classes} classes: the predictions use the first {num_classes} outputs only.",
                      UserWarning, stacklevel=2)
    one_output_for_all = width == 1 and (num_classes or 0) > 2  # It can only learn the class number.
    if one_output_for_all and loss is None:
        loss = nn.MSELoss()
    # The last operation says it, also for a sigmoid that is written in forward().
    normalized = type(outputs.grad_fn).__name__.startswith(("Sigmoid", "Softmax"))
    measured = isinstance(loss, (nn.MSELoss, nn.L1Loss, nn.SmoothL1Loss, nn.HuberLoss))
    if measured:
        warnings.warn(f"{type(loss).__name__} fits every output of the network to the class number (0, 1, 2...), as if it were a measured value. For a classification, "
                      "use 'CrossEntropyLoss' with one output per class, or 'BCEWithLogitsLoss' with one output for two classes.", UserWarning, stacklevel=2)
    if one_output_for_all:  # Its predictions are the nearest class numbers, without probabilities.
        return loss
    model._nirs4all_probabilities = normalized or (width == 1 and (measured or isinstance(loss, nn.BCELoss)))
    if loss is not None:
        return loss
    if width == 1:
        return nn.BCELoss() if normalized else nn.BCEWithLogitsLoss()
    # CrossEntropyLoss applies a softmax: a network that ends with its own softmax gives it the logarithms.
    return lambda values, y: nn.functional.cross_entropy(values.clamp_min(1e-12).log() if normalized else values, y.reshape(-1).long())

def _refuses_one_row(model: Any, inputs: list[Any], targets: Any, names: tuple[str, ...] | None) -> bool:
    """Whether a batch normalization of this network stops the training on a batch of one row. Neither the network nor the random numbers change."""
    torch, trial = _get_torch(), copy.deepcopy(model).train()
    if hasattr(trial, 'set_targets'):
        trial.set_targets(targets)
    with torch.no_grad(), torch.random.fork_rng():
        try:
            trial(**dict(zip(names, inputs, strict=True))) if names is not None else trial(inputs[0])
        except ValueError as error:
            return "more than 1 value per channel" in str(error)
    return False

@register_controller
class PyTorchModelController(BaseModelController):
    """Controller for PyTorch models.

    Uses lazy loading pattern - PyTorch is only imported when
    training or prediction is actually performed.
    """

    priority = 4  # Higher priority than Sklearn (6)

    @classmethod
    def matches(cls, step: Any, operator: Any, keyword: str) -> bool:
        """Match PyTorch models and model configurations."""
        if not PYTORCH_AVAILABLE:
            return False

        # Check if step contains a PyTorch model
        if isinstance(step, dict) and 'model' in step:
            model = step['model']
            if cls._is_pytorch_model(model):
                return True
            # Handle dictionary config for model
            if isinstance(model, dict) and 'class' in model:
                class_name = model['class']
                if isinstance(class_name, str) and 'torch' in class_name:
                    return True

        # Check direct PyTorch objects
        if cls._is_pytorch_model(step):
            return True

        # Check operator if provided
        return bool(operator is not None and cls._is_pytorch_model(operator))

    @classmethod
    def _is_pytorch_model(cls, obj: Any) -> bool:
        """Check if object is a PyTorch model.

        Uses module introspection first to avoid importing PyTorch
        for non-PyTorch objects.
        """
        if not PYTORCH_AVAILABLE:
            return False

        if obj is None:
            return False

        # Check for framework attribute first (no import needed)
        if hasattr(obj, 'framework') and obj.framework == 'pytorch':
            return True

        # Check for dict format from deserialize_component
        if isinstance(obj, dict) and obj.get('type') == 'function' and obj.get('framework') == 'pytorch':
            return True

        # Quick check via module name (no import needed)
        module = getattr(type(obj), '__module__', '')
        if 'torch' not in module:
            return False

        try:
            nn = _get_nn()
            return isinstance(obj, nn.Module)
        except Exception:
            return False

    def _get_model_instance(self, dataset: 'SpectroDataset', model_config: dict[str, Any], force_params: dict[str, Any] | None = None) -> Any:
        """Create PyTorch model instance from configuration."""
        require_backend('torch', feature='PyTorch models')

        # Import factory here to avoid circular imports at module level
        from .factory import ModelFactory

        return ModelFactory.build_single_model(
            model_config,
            dataset,
            force_params or {}
        )

    def _train_model(
        self,
        model: Any,
        X_train: Any,
        y_train: Any,
        X_val: Any | None = None,
        y_val: Any | None = None,
        *,
        device: str | None = None,
        **kwargs
    ) -> Any:
        """Train PyTorch model with custom training loop."""
        require_backend('torch', feature='PyTorch training')

        # Import PyTorch here (lazy loading)
        torch = _get_torch()
        nn = _get_nn()
        optim = _torch_modules['optim']
        from torch import Tensor
        from torch.utils.data import BatchSampler, DataLoader, RandomSampler, TensorDataset

        train_params = kwargs
        verbose = train_params.get('verbose', 0)

        if not is_gpu_available('torch') and verbose > 0:
            logger.warning("No GPU detected. Training PyTorch model on CPU may be slow.")

        # Setup device
        device = torch.device(device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu'))
        model = model.to(device)

        # Data is already prepared as tensors by _prepare_data, just move to device
        input_names = tuple(X_train) if isinstance(X_train, Mapping) else None
        X_train = (
            {name: X_train[name].to(device) for name in input_names}
            if input_names is not None else X_train.to(device)
        )
        y_train = y_train.to(device)

        # Keep the training contract with the fitted artifact so workspace and
        # bundle replay can distinguish class logits from regression targets and
        # restore the feature layout used by convolutional models.
        task_type = train_params.get('task_type')
        model._nirs4all_task_type = getattr(task_type, 'value', task_type)
        if input_names is None:
            model._nirs4all_input_shape = tuple(X_train.shape[1:])
        else:
            model._nirs4all_input_shapes = {name: tuple(X_train[name].shape[1:]) for name in input_names}

        if X_val is not None:
            if input_names is not None:
                if not isinstance(X_val, Mapping) or set(X_val) != set(input_names):
                    raise ValueError("Validation inputs must contain the same named Torch sources as training.")
                X_val = {name: X_val[name].to(device) for name in input_names}
            else:
                X_val = X_val.to(device)
        if y_val is not None:
            y_val = y_val.to(device)

        # Setup optimizer
        optimizer_config = train_params.get('optimizer', 'Adam')
        lr = train_params.get('lr', train_params.get('learning_rate', 0.001))

        if isinstance(optimizer_config, str):
            optimizer_class = getattr(optim, optimizer_config)
            optimizer = optimizer_class(model.parameters(), lr=lr)
        elif isinstance(optimizer_config, dict):
            # A pipeline can reuse one train_params mapping across CV folds.
            # Consuming its type would silently switch later folds to Adam.
            optimizer_options = optimizer_config.copy()
            opt_type = optimizer_options.pop('type', 'Adam')
            optimizer_class = getattr(optim, opt_type)
            optimizer = optimizer_class(model.parameters(), **optimizer_options)
        else:
            optimizer = optimizer_config

        # Setup loss function
        classifies = 'classification' in str(model._nirs4all_task_type)
        loss_fn = _resolve_loss_function(train_params.get('loss', None if classifies else 'MSELoss'), nn)
        if isinstance(loss_fn, nn.CrossEntropyLoss):
            # The shared data preparer emits float column targets. PyTorch's
            # multiclass cross-entropy expects integer class indices (N,).
            if y_train.ndim == 2 and y_train.shape[1] == 1:
                y_train = y_train.reshape(-1).long()
            if y_val is not None and y_val.ndim == 2 and y_val.shape[1] == 1:
                y_val = y_val.reshape(-1).long()

        # Training parameters
        epochs = train_params.get('epochs', 100)
        batch_size = train_params.get('batch_size', 32)
        patience = train_params.get('patience', 10)

        # Create data loaders
        train_inputs = [X_train[name] for name in input_names] if input_names is not None else [X_train]
        train_dataset = TensorDataset(*train_inputs, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        if batch_size and (batch_size == 1 or len(y_train) % batch_size == 1) and _refuses_one_row(model, [value[:1] for value in train_inputs], y_train[:1], input_names):
            if batch_size == 1 or len(y_train) == 1:
                raise ValueError(f"This network has a batch normalization that cannot learn from one row: with batch_size={batch_size} and {len(y_train)} training rows, a batch has only one. "
                                 "Set 'batch_size' in train_params to 2 or more, and give at least 2 training rows.")

            class JoinedLastRow(BatchSampler):  # The single last row joins the batch before it.
                def __iter__(self) -> Any:
                    *batches, before, last = super().__iter__()
                    return iter([*batches, before + last])

                def __len__(self) -> int:
                    return super().__len__() - 1

            train_loader = DataLoader(train_dataset, batch_sampler=JoinedLastRow(RandomSampler(train_dataset), batch_size, drop_last=False))

        val_loader = None
        if (
            X_val is not None
            and y_val is not None
            and (len(next(iter(X_val.values()))) if input_names is not None else getattr(X_val, "shape", (0,))[0]) > 0
            and getattr(y_val, "shape", (0,))[0] > 0
        ):
            if input_names is not None:
                assert isinstance(X_val, Mapping)
                val_inputs = [X_val[name] for name in input_names]
            else:
                assert isinstance(X_val, Tensor)
                val_inputs = [X_val]
            val_dataset = TensorDataset(*val_inputs, y_val)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        # Training loop with early stopping
        best_val_loss = float('inf')
        best_model_state = None
        patience_counter = 0

        for epoch in range(epochs):
            # Training phase
            model.train()
            train_loss = 0.0

            for *batch_inputs, batch_y in train_loader:
                optimizer.zero_grad()

                # Support for models that need targets during forward (e.g., FCK-PLS)
                if hasattr(model, 'set_targets'):
                    model.set_targets(batch_y)

                outputs = model(**dict(zip(input_names, batch_inputs, strict=True))) if input_names is not None else model(batch_inputs[0])
                if input_names is not None and (not isinstance(outputs, torch.Tensor) or outputs.shape != batch_y.shape or not torch.isfinite(outputs).all()):
                    raise ValueError("Named Torch regression must return finite predictions with the target shape.")
                if classifies:
                    loss_fn, classifies = _classification_loss(model, outputs, loss_fn, train_params.get('num_classes'), nn), False
                loss = loss_fn(outputs, batch_y)

                # Support for models with custom regularization
                if hasattr(model, 'kernel_regularization'):
                    loss = loss + model.kernel_regularization()

                loss.backward()
                optimizer.step()
                train_loss += loss.item()

            if len(train_loader) > 0:
                train_loss /= len(train_loader)

            # Validation phase
            val_loss = 0.0
            if val_loader is not None:
                model.eval()
                with torch.no_grad():
                    for *batch_inputs, batch_y in val_loader:
                        # Support for models that need targets during forward
                        if hasattr(model, 'set_targets'):
                            model.set_targets(batch_y)

                        outputs = model(**dict(zip(input_names, batch_inputs, strict=True))) if input_names is not None else model(batch_inputs[0])
                        if input_names is not None and (not isinstance(outputs, torch.Tensor) or outputs.shape != batch_y.shape or not torch.isfinite(outputs).all()):
                            raise ValueError("Named Torch regression must return finite predictions with the target shape.")
                        loss = loss_fn(outputs, batch_y)
                        val_loss += loss.item()
                if len(val_loader) > 0:
                    val_loss /= len(val_loader)

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = copy.deepcopy(model.state_dict())
                    patience_counter = 0
                else:
                    patience_counter += 1

                if verbose > 1 and (epoch + 1) % 10 == 0:
                    logger.debug(f"Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

                if patience_counter >= patience:
                    if verbose > 0:
                        logger.info(f"Early stopping at epoch {epoch+1}")
                    break
            else:
                if verbose > 1 and (epoch + 1) % 10 == 0:
                    logger.debug(f"Epoch [{epoch+1}/{epochs}], Train Loss: {train_loss:.4f}")

        # Load best model weights if we have them
        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        # Stays with a copied or stored network, so that a later run can say that its weights saw data.
        model._nirs4all_trained = True
        return model

    def _predict_model(self, model: Any, X: Any) -> np.ndarray:
        """Generate predictions with PyTorch model."""
        torch = _get_torch()

        # Import data prep here (lazy)
        from .torch.data_prep import PyTorchDataPreparation

        device = next(model.parameters()).device

        # Legacy bundle replay receives a flat matrix even when training used
        # (samples, channels, features). Fitted artifacts record that shape.
        # Older one-channel Conv1d artifacts can also be restored unambiguously.
        input_shape = getattr(model, '_nirs4all_input_shape', None)
        if input_shape is None:
            nn = _get_nn()
            first_conv = next((layer for layer in model.modules() if isinstance(layer, nn.Conv1d)), None)
            if first_conv is not None and first_conv.in_channels == 1:
                input_shape = (1, X.shape[1])
        if X.ndim == 2 and input_shape is not None and len(input_shape) == 2:
            if X.shape[1] != input_shape[0] * input_shape[1]:
                raise ValueError(
                    f"PyTorch model expects {input_shape[0]} x {input_shape[1]} features, got {X.shape[1]}"
                )
            X = X.reshape(X.shape[0], *input_shape)

        # Ensure X is a tensor
        X = PyTorchDataPreparation.prepare_features(X, str(device)) if not isinstance(X, torch.Tensor) else X.to(device)

        model.eval()
        with torch.no_grad():
            raw_predictions = model(X)
            predictions: np.ndarray = raw_predictions.cpu().numpy()

        # Multiple columns are also valid regression targets. Only explicit
        # classification context authorizes converting logits to class labels.
        task_type = getattr(model, '_nirs4all_task_type', None)
        classes = getattr(model, '_nirs4all_classes', None)
        if task_type in ('binary_classification', 'multiclass_classification') and predictions.ndim == 2 and predictions.shape[1] > 1:
            predictions = np.argmax(predictions[:, :classes], axis=1).reshape(-1, 1).astype(np.float32)
        elif task_type == 'binary_classification' and hasattr(model, '_nirs4all_probabilities'):  # One output for two classes.
            predictions = (predictions > (0.5 if model._nirs4all_probabilities else 0.0)).astype(np.float32)
        elif task_type == 'multiclass_classification' and classes:  # One output for all classes: the nearest class number.
            predictions = np.clip(np.rint(predictions), 0, classes - 1) + 0.0  # 0, not -0
        elif predictions.ndim == 1:
            predictions = predictions.reshape(-1, 1)

        return predictions

    def _predict_proba_model(self, model: Any, X: Any) -> np.ndarray | None:
        """Get class probabilities from PyTorch classification model.

        Returns softmax probabilities for classification models.
        For binary classification with single output, converts to 2-column format.

        Args:
            model: Trained PyTorch model.
            X: Input features.

        Returns:
            Class probabilities as (n_samples, n_classes) array,
            or None for regression models.
        """
        torch = _get_torch()
        import torch.nn.functional as F

        # Import data prep here (lazy)
        from .torch.data_prep import PyTorchDataPreparation

        device = next(model.parameters()).device

        # Ensure X is a tensor
        X = PyTorchDataPreparation.prepare_features(X, str(device)) if not isinstance(X, torch.Tensor) else X.to(device)

        model.eval()
        with torch.no_grad():
            logits = model(X)
            logits = logits.cpu().double()

            # Check if this looks like classification output
            if logits.ndim == 1:
                logits = logits.unsqueeze(1)
            logits = logits[:, :getattr(model, '_nirs4all_classes', None)]

            normalized = getattr(model, '_nirs4all_probabilities', False)
            if logits.shape[1] == 1:
                # Binary classification with single output
                probs = (logits.clamp(0, 1) if normalized else torch.sigmoid(logits)).numpy()
                return np.column_stack([1 - probs, probs])
            else:
                # Multiclass: apply softmax to get probabilities
                probs = logits / logits.sum(1, keepdim=True) if normalized else F.softmax(logits, dim=1)
                return np.asarray(probs.numpy())

    def _prepare_data(
        self,
        X: np.ndarray,
        y: np.ndarray | None,
        context: 'ExecutionContext'
    ) -> tuple[Any, Any | None]:
        """Prepare data for PyTorch (convert to tensors)."""
        # Import here to avoid loading PyTorch at module import time
        from .torch.data_prep import PyTorchDataPreparation
        return PyTorchDataPreparation.prepare_data(X, y)

    def _evaluate_model(self, model: Any, X_val: Any, y_val: Any, metric: str | None = None, direction: str = "minimize") -> float:
        """Evaluate PyTorch model."""
        try:
            torch = _get_torch()
            nn = _get_nn()
            device = next(model.parameters()).device
            X_val = X_val.to(device)
            y_val = y_val.to(device)

            model.eval()
            with torch.no_grad():
                predictions = model(X_val)

                if metric is not None:
                    y_val_np = y_val.cpu().numpy()
                    y_pred_np = predictions.cpu().numpy()
                    from nirs4all.core import metrics as evaluator_mod
                    score = evaluator_mod.eval(y_val_np, y_pred_np, metric)
                    return float(score) if isinstance(score, (int, float)) else score.get(metric, float('inf'))

                mse_loss = nn.MSELoss()
                loss = mse_loss(predictions, y_val)
                return float(loss.item())

        except Exception as e:
            logger.warning(f"Error in PyTorch model evaluation: {e}")
            return float('inf')

    def get_preferred_layout(self) -> str:
        """Return the preferred data layout for PyTorch models.

        PyTorch typically expects (samples, channels, features) for 1D convs.
        We use '3d' which gives (samples, processings, features) -> (N, C, L).
        """
        return "3d"

    def _clone_model(self, model: Any) -> Any:
        """Clone PyTorch model."""
        # For PyTorch, we can use deepcopy to get a fresh model with same architecture
        # But we need to reset parameters to ensure fresh weights
        cloned = copy.deepcopy(model)

        # Reset parameters
        def weight_reset(m):
            if hasattr(m, 'reset_parameters'):
                m.reset_parameters()

        cloned.apply(weight_reset)
        return cloned

    def _apply_warm_start(
        self,
        model: Any,
        source_model: Any,
        runtime_context: Any,
    ) -> Any:
        """Apply warm-start by copying PyTorch state dict from source model.

        Args:
            model: Fresh model to warm-start.
            source_model: Trained fold model with weights to transfer.
            runtime_context: Runtime context.

        Returns:
            Model with weights from source_model.
        """
        if not PYTORCH_AVAILABLE:
            return model

        nn = _get_nn()
        if isinstance(source_model, nn.Module) and isinstance(model, nn.Module):
            try:
                model.load_state_dict(source_model.state_dict())
            except (RuntimeError, KeyError):
                logger.warning(
                    "Warm-start weight transfer failed (architecture mismatch). "
                    "Training from scratch."
                )
        return model

    def process_hyperparameters(self, params: dict[str, Any]) -> dict[str, Any]:
        """Process hyperparameters for PyTorch model tuning."""
        torch_params: dict[str, Any] = {}

        for key, value in params.items():
            if key.startswith('optimizer_'):
                # Parameters for optimizer
                opt_key = key.replace('optimizer_', '')
                if 'optimizer' not in torch_params:
                    torch_params['optimizer'] = {}
                torch_params['optimizer'][opt_key] = value
            else:
                # Model or training parameters
                torch_params[key] = value

        return torch_params if torch_params else params
