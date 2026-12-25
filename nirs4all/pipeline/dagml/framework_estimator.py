"""DAG host adapter for TensorFlow and JAX model factories."""

from __future__ import annotations

import base64
import importlib
import inspect
import warnings
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.utils.metaestimators import available_if


def framework_model_params(model: Any) -> dict[str, Any] | None:
    """Encode a TensorFlow/JAX factory or template for DAG reconstruction."""
    if isinstance(model, dict) and model.get("framework") in {"tensorflow", "jax"} and model.get("type") == "function":
        function = model.get("func")
        if isinstance(function, dict):
            function = function.get("func")
        spec = framework_model_params(function)
        if spec is None:
            raise TypeError("Framework function configuration has no callable factory")
        spec["factory_params"] = dict(model.get("params") or {})
        return spec

    framework = getattr(model, "framework", None)
    if framework in {"tensorflow", "jax"} and (inspect.isfunction(model) or inspect.isclass(model)):
        path = f"{model.__module__}.{model.__qualname__}"
        module_name, _, name = path.rpartition(".")
        try:
            resolved: Any = importlib.import_module(module_name)
            for part in name.split("."):
                resolved = getattr(resolved, part)
        except (ImportError, AttributeError) as exc:
            raise ValueError(f"{framework} factory {path!r} must be importable for DAG execution") from exc
        if resolved is not model:
            raise ValueError(f"{framework} factory {path!r} must be importable for DAG execution")
        return {"framework": framework, "factory_path": path}

    from .framework_templates import describe_template, template_framework

    framework = template_framework(model)
    if framework is None:
        return None
    # Exact built-in templates lower to an inert declaration. Any other
    # template keeps its opaque form, which measured admission refuses.
    template = describe_template(framework, model)
    if template is not None:
        return {"framework": framework, "template": template}
    import cloudpickle

    return {"framework": framework, "template_blob": base64.b64encode(cloudpickle.dumps(model)).decode("ascii")}


class DagMLFrameworkEstimator(BaseEstimator):
    """Cloneable host estimator that delegates training to the legacy controller."""

    def __init__(
        self,
        framework: str = "tensorflow",
        factory_path: str | None = None,
        template_blob: str | None = None,
        template: dict[str, Any] | None = None,
        factory_params: dict[str, Any] | None = None,
        input_layout: str = "channels_first",
        force_layout: str | None = None,
        task_type: str | None = None,
        num_classes: int | None = None,
        epochs: int = 100,
        batch_size: int = 32,
        patience: int = 10,
        optimizer: Any = None,
        lr: float | None = None,
        learning_rate: float | None = None,
        loss: Any = None,
        metrics: Any = None,
        validation_split: float = 0.2,
        compile_params: dict[str, Any] | None = None,
        fit_params: dict[str, Any] | None = None,
        early_stopping: dict[str, Any] | None = None,
        reduce_lr_on_plateau: bool = False,
        reduce_lr_on_plateau_params: dict[str, Any] | None = None,
        best_model_memory: bool = True,
    ) -> None:
        self.framework = framework
        self.factory_path = factory_path
        self.template_blob = template_blob
        self.template = template
        self.factory_params = factory_params
        self.input_layout = input_layout
        self.force_layout = force_layout
        self.task_type = task_type
        self.num_classes = num_classes
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.optimizer = optimizer
        self.lr = lr
        self.learning_rate = learning_rate
        self.loss = loss
        self.metrics = metrics
        self.validation_split = validation_split
        self.compile_params = compile_params
        self.fit_params = fit_params
        self.early_stopping = early_stopping
        self.reduce_lr_on_plateau = reduce_lr_on_plateau
        self.reduce_lr_on_plateau_params = reduce_lr_on_plateau_params
        self.best_model_memory = best_model_memory

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        params: dict[str, Any] = dict(super().get_params(deep=deep))
        if deep:
            params.update(self.factory_params or {})
        return params

    def set_params(self, **params: Any) -> DagMLFrameworkEstimator:
        own = super().get_params(deep=False)
        for key, value in params.items():
            if key in own:
                setattr(self, key, value)
            else:
                factory_params = dict(self.factory_params or {})
                factory_params[key] = value
                self.factory_params = factory_params
        return self

    def _new_model(self, input_shape: tuple[int, ...]) -> Any:
        if self.template is not None:
            if self.factory_path is not None or self.template_blob is not None or self.factory_params:
                raise ValueError("A declared framework template excludes factories, opaque templates and model_params")
            from .framework_templates import build_template

            return build_template(self.framework, self.template)
        if self.template_blob is not None:
            import cloudpickle

            return cloudpickle.loads(base64.b64decode(self.template_blob))
        if self.factory_path is None:
            raise ValueError("DAG framework model requires a factory or a model template")
        module_name, _, name = self.factory_path.rpartition(".")
        factory: Any = importlib.import_module(module_name)
        for part in name.split("."):
            factory = getattr(factory, part)
        from nirs4all.controllers.models.factory import ModelFactory

        params = dict(self.factory_params or {})
        params["input_shape"] = input_shape
        if self.num_classes is not None:
            params["num_classes"] = self.num_classes
        return ModelFactory.prepare_and_call(factory, params)

    def _features(self, X: Any) -> np.ndarray:
        raw = np.asarray(X, dtype=np.float32)
        if raw.ndim not in (2, 3):
            raise ValueError(f"{self.framework} model requires 2D or 3D features, got {raw.shape}")
        if self.force_layout == "2d_interleaved" and raw.ndim == 3:
            return np.transpose(raw, (0, 2, 1)).reshape(raw.shape[0], -1)
        if self.force_layout in {"2d", "2d_interleaved"}:
            return raw.reshape(raw.shape[0], -1)
        if self.force_layout == "3d":
            return raw[:, np.newaxis, :] if raw.ndim == 2 else raw
        if self.force_layout == "3d_transpose":
            return raw[:, :, np.newaxis] if raw.ndim == 2 else np.transpose(raw, (0, 2, 1))
        if raw.ndim == 2:
            return raw[:, :, np.newaxis]
        if self.input_layout == "channels_first":
            return np.transpose(raw, (0, 2, 1))
        if self.input_layout != "channels_last":
            raise ValueError("input_layout must be 'channels_first' or 'channels_last'")
        return raw

    def fit(self, X: Any, y: Any) -> DagMLFrameworkEstimator:
        from nirs4all.core.task_type import TaskType

        features = self._features(X)
        task_type = TaskType(self.task_type or "regression")
        if task_type.is_classification and (self.num_classes is None or self.num_classes < 2):
            raise ValueError("A framework classifier requires the declared training class axis")
        controls: dict[str, Any] = {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "patience": self.patience,
            "optimizer": "Adam" if self.optimizer is None else self.optimizer,
            "lr": next((rate for rate in (self.learning_rate, self.lr) if rate is not None), 0.001),
            "task_type": task_type,
            "verbose": 0,
        }
        if self.loss is not None:
            controls["loss"] = self.loss
        controller: Any
        if self.framework == "tensorflow":
            from nirs4all.controllers.models.tensorflow_model import TensorFlowModelController

            controller = TensorFlowModelController()
            x_train, y_train = controller._prepare_data(features, np.asarray(y), {})
            if self.compile_params is not None:
                controls["compile"] = dict(self.compile_params)
                for key in ("optimizer", "lr", "loss"):
                    controls.pop(key, None)
            elif self.metrics is not None:
                controls["metrics"] = self.metrics
            if self.fit_params is not None:
                controls["fit"] = dict(self.fit_params)
                for key in ("epochs", "batch_size", "verbose"):
                    controls.pop(key, None)
            else:
                controls["validation_split"] = self.validation_split
            if self.early_stopping is not None:
                controls["early_stopping"] = dict(self.early_stopping)
            if self.reduce_lr_on_plateau:
                controls["reduce_lr_on_plateau"] = True
            if self.reduce_lr_on_plateau_params is not None:
                controls["reduce_lr_on_plateau_params"] = dict(self.reduce_lr_on_plateau_params)
            controls["best_model_memory"] = self.best_model_memory
        elif self.framework == "jax":
            from nirs4all.controllers.models.jax_model import JaxModelController

            controller = JaxModelController()
            x_train, y_train = controller._prepare_data(features, np.asarray(y), {})
        else:
            raise ValueError(f"unsupported framework {self.framework!r}")
        assert y_train is not None
        model = self._new_model(tuple(x_train.shape[1:]))
        if self.framework == "tensorflow" and getattr(model, "compiled", False):
            self._keep_compiled_settings(model, controls, task_type.is_classification)
        self.model_ = controller._train_model(model, x_train, y_train, **controls)
        if task_type.is_classification:
            assert self.num_classes is not None
            self.classes_ = np.arange(self.num_classes)
        self.n_features_in_ = int(np.prod(np.asarray(X).shape[1:]))
        return self

    def _keep_compiled_settings(self, model: Any, controls: dict[str, Any], classification: bool) -> None:
        """Use what ``model.compile(...)`` chose, except what ``train_params`` names."""
        given = {key: controls.pop(key, None) for key in ("optimizer", "loss", "metrics", "lr")}
        kept = {"metrics": ["accuracy"] if classification else ["mae", "mse"], **{key: value for key, value in model._compile_config.config.items() if value is not None}}
        named = self.compile_params
        if named is None:
            named = {key: given[key] for key in ("optimizer", "loss", "metrics") if getattr(self, key) is not None}
            if (self.optimizer, self.lr, self.learning_rate) != (None, None, None):
                named["learning_rate"] = given["lr"]
        if (rate := named.get("learning_rate", named.get("lr"))) is not None:
            kept["optimizer"] = type(kept["optimizer"]).from_config({**kept["optimizer"].get_config(), "learning_rate": rate})
        loss = kept.get("loss")
        if classification and "sparse" not in str(loss).lower() and (getattr(model, "output_shape", None) or [0])[-1] != 1:
            if loss not in (None, "categorical_crossentropy") and "loss" not in named:
                warnings.warn(f"The targets of a run are class numbers, so the network is trained with 'sparse_categorical_crossentropy' and not with {loss!r} of "
                              "model.compile(). To choose the loss, write 'loss' in train_params.", stacklevel=2)
            kept.update(loss="sparse_categorical_crossentropy", metrics=["accuracy"], weighted_metrics=None)
        controls["compile"] = {**kept, **named}

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        if self.framework == "jax" and "model_" in state:
            import cloudpickle

            state["_jax_model_bytes"] = cloudpickle.dumps(state.pop("model_"))
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        model_bytes = state.pop("_jax_model_bytes", None)
        # nirs4all 1.10 and older saved neither the declared template nor the class axis.
        self.template = None
        if state.get("num_classes") and state.get("task_type") in {"binary_classification", "multiclass_classification"}:
            self.classes_ = np.arange(state["num_classes"])
        self.__dict__.update(state)
        if model_bytes is not None:
            import cloudpickle

            self.model_ = cloudpickle.loads(model_bytes)

    @available_if(lambda self: self.task_type in {"binary_classification", "multiclass_classification"})
    def predict_proba(self, X: Any) -> np.ndarray:
        """Return the controller's distributions in encoded training-class order."""
        if not hasattr(self, "model_"):
            raise ValueError("DAG framework estimator is not fitted")
        features = self._features(X)
        if self.framework == "tensorflow":
            from nirs4all.controllers.models.tensorflow_model import TensorFlowModelController

            values = TensorFlowModelController()._predict_proba_model(self.model_, features)
        else:
            from nirs4all.controllers.models.jax.data_prep import JaxDataPreparation
            from nirs4all.controllers.models.jax_model import JaxModelController

            values = JaxModelController()._predict_proba_model(self.model_, JaxDataPreparation.prepare_features(features))
        if values is None or values.shape != (len(features), len(self.classes_)):
            raise ValueError("Framework classifier probabilities do not match the declared training class axis")
        return values

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "model_"):
            raise ValueError("DAG framework estimator is not fitted")
        if self.framework == "tensorflow":
            from nirs4all.controllers.models.tensorflow.data_prep import TensorFlowDataPreparation

            if hasattr(self, "predict_proba"):
                return np.asarray(np.argmax(self.predict_proba(X), axis=1)).reshape(-1, 1)
            features = TensorFlowDataPreparation.prepare_features(self._features(X))
            predictions = np.asarray(self.model_.predict(features, verbose=0))
            return predictions.reshape(-1, 1) if predictions.ndim == 1 else predictions

        from nirs4all.controllers.models.jax.data_prep import JaxDataPreparation
        from nirs4all.controllers.models.jax_model import JaxModelController

        return JaxModelController()._predict_model(self.model_, JaxDataPreparation.prepare_features(self._features(X)))
