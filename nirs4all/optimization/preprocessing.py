"""Fold-local preprocessing for legacy model hyperparameter evaluation."""

from typing import Any

import numpy as np


def finetune_inputs(dataset: Any, context: Any, controller: Any, X: Any) -> tuple[Any, Any]:
    """Capture sample IDs before splitting raw input for a tuning study."""
    from nirs4all.controllers.models.base_model import BaseModelController

    custom = getattr(context, "custom", None)
    if not isinstance(custom, dict) or custom.get("meta_operator") or not isinstance(controller, BaseModelController):
        return X, context
    ids, _ = controller._get_partition_sample_indices(dataset, context, "finetune", include_augmented=True)
    if len(ids) != len(X):
        ids, _ = controller._get_partition_sample_indices(dataset, context, "finetune", include_augmented=False)
    if len(ids) != len(X):
        raise ValueError("Finetuning preprocessing requires aligned training sample IDs")
    local = context.copy()
    local.custom["finetune_sample_ids"] = np.asarray(ids)
    plan = custom.get("cv_preprocessing")
    if plan is None or not plan.active:
        return X, local
    local.custom["finetune_preprocessing_cache"] = {}
    return plan.raw_features(ids, context.selector.layout or "2d"), local


def finetune_holdout(dataset: Any, context: Any, controller: Any, X: Any) -> tuple[Any, Any]:
    """Split original observations and expand only training origins to children."""
    from sklearn.model_selection import train_test_split

    custom = getattr(context, "custom", None)
    if not isinstance(custom, dict) or "finetune_sample_ids" not in custom or custom.get("meta_operator"):
        train, val = train_test_split(np.arange(len(X)), test_size=0.2, random_state=42)
        return train, val
    ids = custom["finetune_sample_ids"]
    origins = dataset._indexer.get_origins_for_samples(ids.tolist())
    train, val = train_test_split(ids[ids == origins], test_size=0.2, random_state=42)
    train_positions, val_positions = controller._remap_folds_to_positions(dataset, context, "finetune", raw_folds=[(train, val)], train_sample_ids=ids)[0]
    return train_positions, val_positions


def finetune_fold(dataset: Any, context: Any, X: Any, train_indices: Any, val_indices: Any) -> tuple[Any, Any]:
    """Fit preprocessing on training IDs and replay on held-out features."""
    X_train, X_val = X[train_indices], X[val_indices]
    custom = getattr(context, "custom", None)
    if not isinstance(custom, dict) or "finetune_preprocessing_cache" not in custom or custom.get("meta_operator"):
        return X_train, X_val
    plan = custom["cv_preprocessing"]
    ids = custom["finetune_sample_ids"][train_indices]
    key = tuple(int(i) for i in ids)
    cache = custom["finetune_preprocessing_cache"]
    if key not in cache:
        cache[key] = plan.fit_fold(dataset, context, ids)
    replay, _ = cache[key]
    return replay.transform(X_train), replay.transform(X_val)


def _train_trial(controller, dataset, model_config, context, model, X_train, y_train, X_val, y_val, train_indices, params):
    """Keep trial inputs aligned with the actual training subset."""
    from nirs4all.controllers.models.base_model import BaseModelController

    if isinstance(controller, BaseModelController) and (
        callable(getattr(model, "fit_input_requirements", None)) or "physical_sample_id" in dataset.metadata_columns
    ):
        config = {**model_config, "train_params": {**model_config.get("train_params", {}), **params}}
        ids = context.custom.get("finetune_sample_ids")
        local = None
        cache = context.custom.get("finetune_preprocessing_cache")
        if cache is not None and not context.custom.get("meta_operator"):
            _, local = cache[tuple(ids[train_indices])]
        return controller._fit_training_slice(
            dataset, config, context, model, X_train, y_train, X_val, y_val, train_indices,
            train_sample_ids=ids, methods_dataset=local,
        )
    return controller._train_model(model, X_train, y_train, X_val, y_val, **params)
