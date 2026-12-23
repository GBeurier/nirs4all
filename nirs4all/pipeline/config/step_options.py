"""The options that pipeline steps accept."""

from __future__ import annotations

import warnings
from typing import Any

# Options that each step keyword reads beside its own value. No other key has an effect.
_STEP_OPTIONS: dict[str, frozenset[str]] = {
    "model": frozenset({
        "name", "model_params", "train_params", "refit_params", "finetune_params", "fit_inputs",
        "force_layout", "na_policy", "fill_value", "allow_training_rows_in_artifact",
    }),
    "preprocessing": frozenset({"fit_on_all", "fit_inputs", "force_layout", "na_policy", "fill_value"}),
    "split": frozenset({"name", "group", "group_by", "group_required", "ignore_repetition", "aggregation", "y_aggregation"}),
    "exclude": frozenset({"name", "mode", "keep_in_oof", "cascade_to_augmented"}),
    "feature_augmentation": frozenset({"name", "action"}),
    "branch": frozenset({"name", "parallel", "n_jobs"}),
    "auto_transfer_preproc": frozenset(),
    **dict.fromkeys(("y_processing", "tag", "sample_augmentation", "concat_transform", "merge", "merge_sources",
                     "rep_to_sources", "rep_to_pp", "residual"), frozenset({"name"})),
}
# Labels that a recipe carries for its reader, on a step or on a component.
_DESCRIPTIVE = frozenset({"name", "description", "metadata", "_metadata_", "_tags_"})
_BRANCH_CRITERIA = ("by_source", "by_metadata", "by_tag", "by_filter")
_AUGMENTATION_OPTIONS = frozenset({
    "transformers", "count", "selection", "random_state", "variation_scope", "balance", "target_size", "max_factor",
    "ref_percentage", "bins", "binning_strategy", "bin_balancing", "prepared_rows",
})


def warn_unused_step_keys(steps: Any) -> None:
    """Warn about every key of a recipe that has no effect, with the keys that have one.

    The recipe runs as if the key were absent. Other keys beside ``model`` are
    parameters of the estimator, which refuses the unknown ones.

    Raises:
        NotImplementedError: If a step has no known step keyword.
    """
    if isinstance(steps, list):
        for step in steps:
            warn_unused_step_keys(step)
        return
    if not isinstance(steps, dict):
        return
    keywords = [key for key in steps if key in _STEP_OPTIONS]
    if not keywords:
        _refuse_unknown_keyword(steps)
        _warn_component_keys(steps)
        for key, value in steps.items():
            # The alternatives and stages of a generator are steps; the mapping of a grid holds parameters.
            if str(key).startswith("_") and isinstance(value, list):
                warn_unused_step_keys(value)
        return
    if len(keywords) > 1:
        _warn(f"One step holds several step keywords: {keywords}. Only one of them runs. Write one step for each, in the order they must run.")
        return
    keyword, = keywords
    accepted = _STEP_OPTIONS[keyword]
    if keyword == "model":
        unknown = [key for key in ("params", "steps", "fit_on_all") if key in steps]
        accepted_text = f"{sorted(accepted)}, or a parameter of the model"
        if "params" in steps:
            accepted_text += ". Write 'model_params' to set the parameters of the model"
    else:
        generated = any(str(key).startswith("_") for key in steps.keys() - _DESCRIPTIVE)
        unknown = [] if generated else [key for key in steps if key != keyword and key not in accepted | _DESCRIPTIVE]
        accepted_text = str(sorted(accepted))
    if unknown:
        _warn(f"Keys without effect beside {keyword!r}: {unknown}. Accepted keys: {accepted_text}.")
    if "fill_value" in steps and "na_policy" not in steps:
        _warn("'fill_value' has no effect without 'na_policy': 'replace'.")
    value = steps[keyword]
    _warn_component_keys(value)
    if keyword == "sample_augmentation" and isinstance(value, dict):
        inner = [key for key in value if key not in _AUGMENTATION_OPTIONS and not str(key).startswith("_")]
        if inner:
            _warn(f"Keys without effect in 'sample_augmentation': {inner}. Accepted keys: {sorted(_AUGMENTATION_OPTIONS - {'prepared_rows'})}.")
    if keyword == "branch":
        if {"parallel", "n_jobs"} & steps.keys():
            _warn("'parallel' and 'n_jobs' beside 'branch' have no effect: DAG-ML schedules the branches.")
        if isinstance(value, dict):
            bodies = value.get("steps") if any(key in value for key in _BRANCH_CRITERIA) else value
            value = list(bodies.values()) if isinstance(bodies, dict) else bodies
        warn_unused_step_keys(value)


def _refuse_unknown_keyword(step: dict[str, Any]) -> None:
    """Accept a component, a generator, a chart or an AutoGluon step, and refuse any other step without a step keyword."""
    from nirs4all.pipeline.dagml.run_backend import _is_chart_step

    unknown = [key for key in step if key not in _DESCRIPTIVE]
    known = {"class", "function", "instance"} & step.keys() or any(str(key).startswith("_") for key in unknown)
    if unknown and not known and step.get("framework") != "autogluon" and not _is_chart_step(step):
        raise NotImplementedError(f"Unknown step keyword(s) {unknown}. Step keywords: {sorted(_STEP_OPTIONS)}.")


def _warn(message: str) -> None:
    warnings.warn(message, UserWarning, stacklevel=2)


def _warn_component_keys(value: Any) -> None:
    """A component is written ``{"class": path, "params": {...}}``; a generator may complete it."""
    if not isinstance(value, dict) or "class" not in value or any(str(key).startswith("_") for key in value.keys() - _DESCRIPTIVE):
        return
    unknown = [key for key in value if key not in {"class", "params", "fit_inputs"} | _DESCRIPTIVE]
    if unknown:
        _warn(f"Keys without effect beside 'class': {unknown}. Accepted keys: ['class', 'params'].")
