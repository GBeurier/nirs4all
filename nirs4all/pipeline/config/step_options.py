"""The options that pipeline steps accept."""

from __future__ import annotations

import warnings
from pathlib import Path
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
_BALANCE_OPTIONS = ("target_size", "max_factor", "ref_percentage", "bins", "binning_strategy", "bin_balancing")
# Mappings that hold a value, with the keys that they read.
_VALUE_KEYS: dict[Any, frozenset[str]] = {
    "_range_": frozenset({"from", "to", "step"}),
    "_log_range_": frozenset({"from", "to", "num", "base"}),
    "concat_transform": frozenset({"operations", "name", "source_processing"}),
}
_SEARCH_KEYS = frozenset({"type", "min", "low", "max", "high", "step", "log", "length", "element_type", "when", "when_not"})


def _names_splitter_class(step: dict[str, Any]) -> bool:
    """Whether ``split`` holds a class, which takes ``params``, and not an instance or a file of folds."""
    from nirs4all.controllers.splitters.fold_file_loader import FoldFileParser

    splitter = step.get("split")
    return isinstance(splitter, type) or isinstance(splitter, str) and Path(splitter).suffix.lower() not in FoldFileParser.SUPPORTED_EXTENSIONS


def join_splitter_params(step: dict[Any, Any]) -> dict[Any, Any]:
    """Write ``{"split": KFold, "params": {...}}`` as ``{"split": {"class": path of KFold, "params": {...}}}``."""
    from .component_serialization import serialize_component

    if not _names_splitter_class(step):
        return step
    params = {**(step.get("params") or {}), **(step.get("split_params") or {})}
    component = {"class": serialize_component(step["split"]), "params": params} if params else serialize_component(step["split"])
    return {**{key: value for key, value in step.items() if key not in ("params", "split_params")}, "split": component}


def warn_unused_step_keys(steps: Any) -> None:
    """Warn about every key and every constraint member of a recipe that has no effect, with those that have one.

    The recipe runs as if the key were absent. Other keys beside ``model`` are
    parameters of the estimator, which refuses the unknown ones.

    Raises:
        NotImplementedError: If a step has no known step keyword.
    """
    _warn_step_keys(steps)
    _warn_constraint_members(steps)
    _warn_value_keys(steps)


def warn_unused_root_keys(recipe: dict[str, Any]) -> None:
    """Warn about the keys beside ``pipeline`` or ``steps`` that a run does not read."""
    known = {"pipeline", "steps", "random_state", "has_generators", "num_configurations", "id", "title", "tags", "version"} | _DESCRIPTIVE
    if unknown := [key for key in recipe if key not in known]:
        _warn(f"Keys without effect beside the steps of the recipe: {unknown}. A recipe sets 'name' and 'random_state'. Give the other options to run().")


def _warn_value_keys(node: Any, search: bool = False) -> None:
    """Warn about the unknown keys of a range, of the space of a search and of ``concat_transform``."""
    for key, value in node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, (list, tuple)) else ():
        accepted = _SEARCH_KEYS if search and isinstance(value, dict) and {"min", "low"} & value.keys() else _VALUE_KEYS.get(key)
        if accepted and isinstance(value, dict) and (unknown := [name for name in value if name not in accepted and not str(name).startswith("_")]):
            _warn(f"Keys without effect in {key!r}: {unknown}. Accepted keys: {sorted(accepted)}.")
        _warn_value_keys(value, search or key == "finetune_params")


def _warn_constraint_members(node: Any) -> None:
    """Warn about a member of ``_mutex_``, ``_requires_`` or ``_exclude_`` that is no choice of the generator."""
    from ._generator.constraints import parse_constraints, validate_constraints
    from .component_serialization import deserialize_component, serialize_component
    from .pipeline_config import PipelineConfigs

    for child in node.values() if isinstance(node, dict) else node if isinstance(node, (list, tuple)) else ():
        _warn_constraint_members(child)
    if not isinstance(node, dict) or not any(parse_constraints(node).values()):
        return
    # A run compares the operators that it creates, so a class, its import path and its default parameters are equal.
    node = deserialize_component({key: value for key, value in node.items() if str(key).startswith("_")})
    node = serialize_component(PipelineConfigs._preprocess_steps(node))
    choices = _constraint_choices(node.get("_or_", node.get("_cartesian_")))
    if choices is None:
        return
    unknown = [error for error in validate_constraints(parse_constraints(node), choices) if error.endswith("not in choices")]
    if unknown:
        listed = [choice for index, choice in enumerate(choices) if choice not in choices[:index]]
        _warn(f"Constraint members without effect, because they match no choice of the generator: {'; '.join(unknown)}. Possible members: {listed}.")


def _constraint_choices(options: Any) -> list[Any] | None:
    """List every value that a constraint can name, or return None if a choice is itself computed."""
    from ._generator.keywords import has_nested_generator_keywords

    if not isinstance(options, (list, tuple)):
        return None
    choices: list[Any] = []
    for option in options:
        if isinstance(option, dict) and "_or_" in option:
            nested = _constraint_choices(option["_or_"])
        elif has_nested_generator_keywords(option):
            nested = None
        else:
            nested = [option, *option] if isinstance(option, (list, tuple)) else [option]
        if nested is None:
            return None
        choices.extend(nested)
    return choices


def _warn_step_keys(steps: Any) -> None:
    if isinstance(steps, list):
        for step in steps:
            _warn_step_keys(step)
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
                _warn_step_keys(value)
        return
    if len(keywords) > 1:
        _warn(f"One step holds several step keywords: {keywords}. Only one of them runs. Write one step for each, in the order they must run.")
        return
    keyword, = keywords
    accepted = _STEP_OPTIONS[keyword]
    if _names_splitter_class(steps):
        accepted |= {"params", "split_params"}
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
        if "balance" not in value and (inner := [key for key in _BALANCE_OPTIONS if key in value]):
            _warn(f"Options of 'sample_augmentation' without effect because 'balance' is not set: {inner}.")
        for entry in value.get("transformers") or ():
            if isinstance(entry, dict) and "transformer" in entry and (inner := [key for key in entry if key not in {"transformer", "variation_scope"} | _DESCRIPTIVE]):
                _warn(f"Keys without effect beside 'transformer': {inner}. Accepted keys: ['transformer', 'variation_scope'].")
    if keyword == "branch":
        if {"parallel", "n_jobs"} & steps.keys():
            _warn("'parallel' and 'n_jobs' beside 'branch' have no effect: DAG-ML schedules the branches.")
        if isinstance(value, dict):
            bodies = value.get("steps") if any(key in value for key in _BRANCH_CRITERIA) else value
            value = list(bodies.values()) if isinstance(bodies, dict) else bodies
        _warn_step_keys(value)


def _refuse_unknown_keyword(step: dict[str, Any]) -> None:
    """Accept a component, a generator, a chart or an AutoGluon step, and refuse any other step without a step keyword."""
    from nirs4all.pipeline.dagml.run_backend import _is_chart_step

    from ._generator.keywords import GENERATION_KEYWORDS

    unknown = [key for key in step if key not in _DESCRIPTIVE] or list(step)
    known = ({"class", "function", "instance"} | GENERATION_KEYWORDS) & step.keys()
    if unknown and not known and step.get("framework") != "autogluon" and not _is_chart_step(step):
        raise NotImplementedError(f"Unknown step keyword(s) {unknown}. Step keywords: {sorted(_STEP_OPTIONS)}.")


def _warn(message: str) -> None:
    warnings.warn(message, UserWarning, stacklevel=2)


def _warn_component_keys(value: Any) -> None:
    """A component is written ``{"class": path, "params": {...}}``, also inside ``params``; a generator may complete it."""
    if isinstance(value, (list, tuple)):
        for item in value:
            _warn_component_keys(item)
    if not isinstance(value, dict) or any(str(key).startswith("_") for key in value.keys() - _DESCRIPTIVE):
        return
    word = next((key for key in ("class", "function", "instance") if key in value), None)
    if word is None:
        return
    accepted = [word, "params", *(("args", "framework") if word == "function" else ())]
    if unknown := [key for key in value if key not in {*accepted, *_DESCRIPTIVE}]:
        _warn(f"Keys without effect beside {word!r}: {unknown}. Accepted keys: {accepted}.")
    if isinstance(value.get("params"), dict):
        _warn_component_keys(list(value["params"].values()))
