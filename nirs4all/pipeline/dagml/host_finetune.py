"""Scoped host-optimizer proposals evaluated by native DAG, not a Python CV loop."""

from __future__ import annotations

import json
import warnings
from collections.abc import Callable, Iterable, Sequence
from hashlib import sha256
from itertools import accumulate
from math import prod
from numbers import Real
from typing import Any, cast

import numpy as np

from .tuning_contracts import DagMLTuningSpec, TrialResult, TuningResult

_HOST_KEYS = {"n_trials", "sampler", "sample", "verbose", "seed", "storage", "phases", "pruner", "n_jobs"}
_N4M_ENGINE_NAMES = {"n4m", "native", "methods", "libn4m"}
TRIAL_TRAIN_PREFIX = "nirs4all_trial_fit__"
_NATIVE_CHECKPOINT_ATTR = "nirs4all_dagml_host_hpo_checkpoint_v1"
_NATIVE_PREPARED_ATTR = "nirs4all_dagml_host_hpo_prepared_v1"
_NATIVE_PENDING_ATTR = "nirs4all_dagml_host_hpo_pending_v1"
_NATIVE_RERUN_ATTR = "nirs4all_dagml_host_hpo_rerun_v1"


def _content_fingerprint(values: np.ndarray) -> str:
    """Bind actual host array bytes to the native checkpoint's data envelope."""
    array = np.ascontiguousarray(np.asarray(values))
    if array.dtype.hasobject:
        raise TypeError("Host HPO checkpoint content must have a numeric array dtype")
    digest = sha256()
    digest.update(array.dtype.str.encode())
    digest.update(json.dumps(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _recover_interrupted_optuna_study(study: Any, saved: dict[str, Any]) -> dict[str, Any]:
    """Pair a prepared native terminal and leave the unfinished trials to the resumed search, which runs them again.

    A trial runs again once only. If it also stops the second search, for example for lack of memory, it counts as failed.
    """
    import dag_ml
    from optuna.trial import TrialState

    terminal = saved["trials"]
    prepared = study.user_attrs.get(_NATIVE_PREPARED_ATTR)
    if isinstance(prepared, dict):
        prepared_count = len(prepared.get("trials", []))
        if prepared_count <= len(terminal):
            prepared = None  # Checkpoint publication won the crash race.
        elif prepared_count != len(terminal) + 1:
            raise RuntimeError("Optuna native prepared terminal has a non-contiguous trial index")
    elif prepared is not None:
        raise RuntimeError("Optuna native prepared terminal is malformed")
    if prepared is not None and prepared["trials"][-1]["state"] == "failed" and study.trials[-1].state == TrialState.RUNNING:
        prepared = None  # Ctrl-C stopped this trial: a model that fails also fails the Optuna trial.
    first_orphan = len(terminal) + int(prepared is not None)
    again = set(study.user_attrs.get(_NATIVE_RERUN_ATTR) or [])
    for trial in study.trials[first_orphan:]:
        if trial.state == TrialState.RUNNING and trial.number in again:
            study.tell(trial.number, state=TrialState.FAIL)
    study.set_user_attr(_NATIVE_RERUN_ATTR, [trial.number for trial in study.trials[first_orphan:] if trial.state == TrialState.RUNNING])
    observed = study.trials
    if len(observed) < first_orphan:
        raise RuntimeError("Optuna study is shorter than its native terminal journal")
    pending = study.user_attrs.get(_NATIVE_PENDING_ATTR) or {}
    if not isinstance(pending, dict):
        raise RuntimeError("Optuna native pending proposal journal is malformed")
    interrupted = []
    for index in range(first_orphan, len(observed)):
        trial = observed[index]
        if trial.number != index or trial.state not in (TrialState.RUNNING, TrialState.FAIL):
            raise RuntimeError("Optuna has an unpaired completed trial without native score evidence")
        if trial.state == TrialState.RUNNING:
            continue
        values = pending.get(str(index), trial.params)
        if not isinstance(values, dict):
            raise RuntimeError("Optuna native pending proposal is malformed")
        interrupted.append({"trial_index": index, "params": values})
    recovered = cast(dict[str, Any], dag_ml.recover_host_hpo_checkpoint(saved, prepared, interrupted))  # type: ignore[attr-defined]
    if prepared is not None:
        index = len(terminal)
        trial = observed[index]
        event = prepared["trials"][-1]
        state = event["state"]
        expected = {"complete": TrialState.COMPLETE, "pruned": TrialState.PRUNED,
                    "failed": TrialState.FAIL}[state]
        if trial.state == TrialState.RUNNING:
            if state == "complete":
                study.tell(index, event["evidence"]["score"])
            else:
                study.tell(index, state=expected)
        elif trial.state != expected:
            raise RuntimeError("Optuna prepared terminal disagrees with optimizer trial state")
        elif state == "complete" and trial.value != event["evidence"]["score"]:
            raise RuntimeError("Optuna prepared terminal disagrees with optimizer trial score")
    study.set_user_attr(_NATIVE_CHECKPOINT_ATTR, recovered)
    study.set_user_attr(_NATIVE_PREPARED_ATTR, None)
    study.set_user_attr(_NATIVE_PENDING_ATTR, {})
    return recovered


def _replay_optuna_sampler(study: Any, sampler_at: Callable[[int], Any], sample: Callable[[Any], Any]) -> None:
    """Bring the new sampler of a resumed study to its state after the stored trials.

    Optuna stores the trials but not the random stream of the sampler, which would
    propose its first values a second time. The trials are asked and told again on
    a copy in memory, without any fit.
    """
    import optuna

    copy = optuna.create_study(study_name=study.study_name, direction=study.direction, pruner=study.pruner)
    copy.stop = lambda: None  # type: ignore[method-assign]  # a full grid asks to stop the search
    for past in study.trials:
        copy.sampler = sampler_at(past.number)
        if "fixed_params" in past.system_attrs:
            copy.enqueue_trial(past.system_attrs["fixed_params"])
        trial = copy.ask()
        sample(trial)
        if past.state.is_finished():
            for step, value in past.intermediate_values.items():
                trial.report(value, step)
            copy.tell(trial, past.value if past.state == optuna.trial.TrialState.COMPLETE else None, state=past.state)
    if hasattr(getattr(study.sampler, "_search_space", None), "_study_id"):
        study.sampler._search_space._study_id = None  # The sampler accepts one study only: release it from the copy.


def split_trial_fit_overrides(params: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Separate sampled fit controls from model-constructor candidates."""
    from .operator_parameters import decode_constructor_value

    model_params = {key: value for key, value in params.items() if not key.startswith(TRIAL_TRAIN_PREFIX)}
    fit_params = {key[len(TRIAL_TRAIN_PREFIX):]: decode_constructor_value(value) for key, value in params.items() if key.startswith(TRIAL_TRAIN_PREFIX)}
    return model_params, fit_params


def finetune_results(artifacts: Iterable[dict[str, Any]]) -> list[TuningResult]:
    """Return the searches of ``finetune_params`` as ``tuning`` studies. Each trial names its model, phase and fold."""
    from .operator_parameters import _COMPONENT
    from .result import _legacy_fold_id

    def grouped(values: dict[str, Any], paths: tuple[str, ...], prefix: str = "") -> dict[str, Any]:
        flat = {}
        for key, value in values.items():
            path = f"{prefix}{key.removeprefix(TRIAL_TRAIN_PREFIX)}".replace("__", ".")
            if path not in paths and isinstance(value, dict):
                # A mapping with number keys is stored as a list of pairs.
                nested = {str(key): item for key, item in value[_COMPONENT]["value"]} if _COMPONENT in value else value
                flat.update(grouped(nested, paths, f"{path}."))
            else:
                flat[path] = value
        return flat

    results = []
    for artifact in artifacts:
        for evidence in getattr(artifact.get("estimator"), "_nirs4all_host_hpo_history", []):
            spec = DagMLTuningSpec(**evidence["search"])
            paths = spec.ordered_search_space.paths
            scope = {key: evidence["scope"][key] for key in ("node_id", "variant_id", "phase", "fold_id")}
            if scope["fold_id"] is not None:
                scope["fold_id"] = _legacy_fold_id(scope["fold_id"])  # As in the rows of the predictions.
            trials = {trial["trial_index"]: TrialResult(
                number=trial["trial_index"], params=grouped(trial["params"], paths), value=trial.get("score"),
                state="COMPLETE" if "score" in trial else "FAIL" if "error" in trial else "PRUNED",
                diagnostics={**scope, "error": trial["error"]} if "error" in trial else scope,
            ) for trial in (*evidence["trials"], *evidence.get("pruned_trials", []), *evidence.get("failed_trials", []))}
            best = trials[evidence["selected_trial_index"]]
            results.append(TuningResult(tuning=spec, best_params=best.params, best_value=cast(float, best.value),
                                        trials=tuple(trials.values()), optimizer=evidence["optimizer"]["name"]))
    return results


def trial_error(text: str) -> str:
    """The first line of the error of a trial, without the traceback that DAG-ML writes before it."""
    lines = text.strip().rpartition("Traceback (most recent call last):\n")[2].splitlines()
    return next((line for line in lines if not line.startswith(" ")), lines[-1]).removeprefix("runtime validation failed: ")


def _estimator_proposal(model: Any, values: dict[str, Any]) -> dict[str, Any]:
    """Restore optimizer groups as real sklearn paths, preserving dict parameters."""
    from .framework_estimator import DagMLFrameworkEstimator
    from .torch_estimator import DagMLTorchEstimator

    if not hasattr(model, "get_params"):
        return values
    available = model.get_params(deep=True)
    # A proposal may replace a pipeline step and configure that new
    # estimator in the same trial. Resolve paths against the proposed step.
    for key, candidate in values.items():
        if key in available and callable(getattr(candidate, "get_params", None)):
            available.update({f"{key}__{name}": val for name, val in candidate.get_params(deep=True).items()})
    result: dict[str, Any] = {}

    def visit(path: str, value: Any) -> None:
        if isinstance(value, dict) and any(key.startswith(f"{path}__") for key in available):
            for key, child in value.items():
                visit(f"{path}__{key}", child)
        else:
            owner_path, _, _ = path.rpartition("__")
            owner = available.get(owner_path) if owner_path else model
            # These adapters route unconfigured arguments to their factory.
            # get_params() lists only arguments already supplied to it.
            if path not in available and not isinstance(owner, (DagMLFrameworkEstimator, DagMLTorchEstimator)):
                raise ValueError(f"Host HPO parameter {path!r} is not supported by {type(model).__name__}")
            if path in result:
                raise ValueError(f"Host HPO parameter {path!r} has conflicting proposals")
            result[path] = value

    for key, value in values.items():
        visit(key, value)
    return result


def is_host_finetune(config: dict[str, Any]) -> bool:
    """Choose the host optimizer before execution, never after native failure."""
    engine = str(config.get("engine", "")).lower()
    return engine == "optuna" or engine in _N4M_ENGINE_NAMES or (not engine and (bool(_HOST_KEYS & config.keys()) or config.get("approach") == "single"))


def validate_host_finetune(config: dict[str, Any], *, internal: bool = False) -> dict[str, Any]:
    """Normalize the first restored host profile without ignoring controls."""
    from nirs4all.pipeline.config.component_serialization import _preserve_finetune_ranges

    values = dict(config)
    inner_splitter = values.pop("__dagml_inner_splitter", None) if internal else None
    engine = str(values.get("engine", "optuna")).strip().lower()
    if engine in _N4M_ENGINE_NAMES:
        engine = "n4m"
        values["engine"] = engine
    manager: Any
    params: dict[str, Any]
    if engine == "n4m":
        from nirs4all.optimization.n4m_engine import N4MFinetuneManager

        manager = N4MFinetuneManager()
        if not manager.is_available:
            raise ImportError("finetune_params.engine='n4m' requires the n4m optimizer bindings")
        params = manager._normalize(values)  # noqa: SLF001 -- native optimizer owns its grammar
        manager._native_sampler(params.get("sampler", "auto"))  # noqa: SLF001 -- refuse a missing sampler before the run
    else:
        from nirs4all.optimization.optuna import OptunaManager

        manager = OptunaManager()
        if not manager.is_available:
            raise ImportError("General finetuning requires the optuna installation extra")
        params = manager._validate_and_normalize_finetune_params(values)  # noqa: SLF001 -- optimizer owns its grammar
    allowed = {"model_params", "train_params", "n_trials", "sampler", "verbose", "seed", "approach", "metric", "direction", "eval_mode", "engine", "pruner", "n_jobs"}
    if engine == "n4m":
        allowed.update({"force_params", "n_startup_trials", "reduction_factor"})
    else:
        allowed.update({"storage", "study_name", "resume", "force_params", "phases"})
    unknown = params.keys() - allowed
    if unknown:
        raise NotImplementedError(f"DAG host finetuning controls not wired yet: {sorted(unknown)}")
    if engine == "optuna" and params.get("n_jobs", 1) != 1:
        n_jobs = params["n_jobs"]
        if type(n_jobs) is not int or n_jobs == 0 or n_jobs < -1:
            raise ValueError("DAG host Optuna n_jobs must be positive or -1")
    if engine == "optuna":
        if "storage" in params and (not isinstance(params["storage"], str) or not params["storage"].strip()):
            raise TypeError("DAG host finetune_params.storage requires a nonempty Optuna storage URL")
        if "study_name" in params and (not isinstance(params["study_name"], str) or not params["study_name"].strip()):
            raise TypeError("DAG host finetune_params.study_name requires a nonempty string")
        if "resume" in params and not isinstance(params["resume"], bool):
            raise TypeError("DAG host finetune_params.resume must be a boolean")
        if params.get("resume") and not params.get("storage"):
            raise ValueError("DAG host finetune_params.resume requires durable storage")
        if params.get("resume") and not params.get("study_name"):
            raise ValueError("DAG host finetune_params.resume requires study_name")
    budget = params.get("n_trials", 50)
    if type(budget) is not int or not 0 < budget <= 2**32 - 1:
        raise ValueError("finetune_params.n_trials must be a positive u32 integer")
    if engine == "optuna" and "phases" in params:
        phase_budgets = [phase["n_trials"] for phase in params["phases"]]
        if any(type(value) is not int or value <= 0 for value in phase_budgets) or sum(phase_budgets) > 2**32 - 1:
            raise ValueError("finetune_params.phases require positive u32 trial budgets")
    if not isinstance(params.get("model_params"), dict) or not params["model_params"]:
        raise ValueError("finetune_params.model_params must be a nonempty mapping")
    params["model_params"] = {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in params["model_params"].items()}
    if "train_params" in params and not isinstance(params["train_params"], dict):
        raise TypeError("finetune_params.train_params must be a parameter mapping")
    # The graph keeps lists only, so a range such as (1, 6) needs its own form before a list makes two choices of it.
    params["model_params"] = _preserve_finetune_ranges(params["model_params"], parameters=True)
    if "train_params" in params:
        # A tuple inside a nested dictionary, such as the options of an optimizer, is a value: only the parameters themselves are searched.
        params["train_params"] = {key: _preserve_finetune_ranges(value) if isinstance(value, tuple) else value for key, value in params["train_params"].items()}
    for key, spec in params["model_params"].items():
        if not isinstance(spec, dict) or spec.keys() != {"type", "min", "max"} or spec["type"] not in ("int", "float"):
            continue
        low, high = spec["min"], spec["max"]
        if isinstance(low, Real) and isinstance(high, Real) and low > high:
            raise ValueError(f"The search range ({low}, {high}) of {key!r} must give its smallest value first. Write the list [{low}, {high}] to try these two values only.")
    if engine == "optuna" and params.get("sampler") == "grid" and not params.get("phases") and not internal:
        points = prod(len(choices) for choices in manager._create_grid_search_space(params).values())  # noqa: SLF001
        if budget < points:
            warnings.warn(f"The grid of finetune_params has {points} combinations and n_trials is {budget}: {points - budget} are not tried. "
                          f"Set n_trials={points} to try them all.", UserWarning, stacklevel=2)
    params["n_trials"] = budget
    params["engine"] = engine
    if inner_splitter is not None:
        params["__dagml_inner_splitter"] = inner_splitter
    return params


def meta_search_params(space: dict[str, Any], model: Any) -> dict[str, Any]:
    """Bind the public wrapper namespace to the bare merge estimator."""
    if not isinstance(space, dict):
        raise TypeError("MetaModel finetune_space must be a mapping")
    controls: dict[str, Any] = {"engine": "optuna", "eval_mode": "mean"}
    parameters = {}
    available = model.get_params(deep=True)
    for key, value in space.items():
        if key in {"n_trials", "sampler", "seed", "metric"}:
            controls[key] = value
        elif isinstance(key, str) and key.startswith("model__") and key[7:] in available:
            parameters[key[7:]] = value
        else:
            raise ValueError(f"Unknown MetaModel finetune_space key {key!r}, expected model__<parameter> or an Optuna control")
    return validate_host_finetune({**controls, "model_params": parameters})


def attach_host_finetune_splitter(pipeline: list[Any]) -> list[Any]:
    """Carry the original split policy into fingerprinted host model metadata.

    Called after public validation and naming, never accepts an injected private
    config key from user input. A frozen outer FoldSet is not reused on new rows:
    only its original splitter policy is cloned for an inner training scope.
    Folds declared row by row keep their rows, see ``declared_inner_folds``.
    """
    from nirs4all.controllers.splitters.fold_file_loader import FoldFileParser
    from nirs4all.pipeline.config.component_serialization import serialize_component

    from .steps import DagMlSplitStep, _split_pipeline

    _, splitter = _split_pipeline(pipeline)
    if splitter is None:
        return pipeline
    split_options = {}
    distance_prefix = ()
    declared_folds = None
    if isinstance(splitter, DagMlSplitStep):
        if isinstance(splitter.splitter, str):  # A fold file or set_folds: the folds name their rows.
            declared_folds = splitter.folds if hasattr(splitter, "folds") else FoldFileParser().parse(splitter.splitter)
        distance_prefix = splitter.distance_prefix
        split_options = {key: getattr(splitter, key) for key in (
            "group_by", "legacy_group", "ignore_repetition", "group_required", "aggregation", "y_aggregation",
        )}
        splitter = splitter.splitter
    # Opaque JSON prevents the public pipeline expansion from interpreting this
    # nested configuration document as another executable operator component.
    context: dict[str, Any] = {"options": split_options}
    if declared_folds is None:
        context["operator_json"] = json.dumps(serialize_component(splitter))
    else:
        context["folds_json"] = json.dumps([[[int(row) for row in rows] for rows in fold] for fold in declared_folds])

    def attach(step: Any) -> Any:
        if isinstance(step, list):
            steps = [attach(item) for item in step]
            return steps if any(new is not old for new, old in zip(steps, step, strict=True)) else step
        if not isinstance(step, dict):
            return step
        # The model step can be a choice of a generator, or belong to a branch.
        nested = {key: attach(value) for key, value in step.items() if key != "finetune_params"}
        if any(nested[key] is not step[key] for key in nested):
            step = {**step, **nested}
        config = step.get("finetune_params")
        if isinstance(config, dict) and is_host_finetune(config) and config.get("approach", "grouped") == "grouped":
            if distance_prefix and "distance_prefix_json" not in context:
                # This metadata is captured before the main run strips charts
                # and unwraps preprocessing. Keep only the unfitted declarations.
                from .run_backend import _strip_chart_steps, _unwrap_preprocessing_steps

                prefix = _unwrap_preprocessing_steps(_strip_chart_steps(list(distance_prefix)))
                context["distance_prefix_json"] = json.dumps(serialize_component(prefix))
            return {**step, "finetune_params": {**config, "__dagml_inner_splitter": context}}
        if isinstance(config, dict) and is_host_finetune(config) and (split_options.get("group_by") or split_options.get("legacy_group")):
            # One holdout replaces the folds, but it still may not separate the declared groups.
            return {**step, "finetune_params": {**config, "__dagml_inner_splitter": {**context, "single_holdout": True}}}
        return step

    return [attach(step) for step in pipeline]


def _holdout_splitter(engine: str, seed: int) -> Any:
    """The historical search without a splitter holds out 20 % of the training rows once."""
    from sklearn.model_selection import ShuffleSplit

    return ShuffleSplit(1, test_size=0.2, random_state=42 if engine == "n4m" else seed)


def scoped_inner_cv(config: dict[str, Any], resolver: Any, train_ids: list[str]) -> dict[str, Any] | None:
    """Split the native outer-training rows for tuning, without separating related rows.

    Return ``None`` for the ordinary holdout of independent rows: no splitter is
    configured, or the declared folds leave one inner fold.
    """
    from nirs4all.pipeline.config.component_serialization import deserialize_component

    from .folds import _split_group_grain, declared_inner_folds, names_its_rows, plan_folds
    from .steps import AttachedFoldsDagMlSplitStep, DagMlSplitStep

    pool = [resolver._identity.to_int(sample) for sample in train_ids]  # noqa: SLF001
    dataset = resolver._dataset  # noqa: SLF001
    context = config.get("__dagml_inner_splitter")
    holdout = context is None or context.get("single_holdout", False)
    declared = None
    if context is not None and not holdout:
        if "folds_json" in context:
            splitter: Any = AttachedFoldsDagMlSplitStep(splitter="set_folds", folds=json.loads(context["folds_json"]))
        else:
            splitter = deserialize_component(json.loads(context["operator_json"]))
            if context["options"]:
                prefix = deserialize_component(json.loads(context["distance_prefix_json"])) if "distance_prefix_json" in context else ()
                splitter = DagMlSplitStep(splitter=splitter, distance_prefix=tuple(prefix), **context["options"])
        if names_its_rows(splitter):
            declared = declared_inner_folds(splitter, dataset, pool)
            holdout = declared is None
    if holdout:
        params = validate_host_finetune(config, internal=True)
        splitter = _holdout_splitter(params["engine"], params.get("seed", 0 if params["engine"] == "n4m" else 42))
        if context is not None:
            splitter = DagMlSplitStep(splitter=splitter, **{**context["options"], "group_required": None})
    folds, groups = plan_folds(splitter, dataset, pool) if declared is None else (declared, _split_group_grain(splitter, dataset, pool))
    if holdout and groups is None:
        return None
    positions = {sample: index for index, sample in enumerate(pool)}
    return {
        "folds": [([positions[sample] for sample in train], [positions[sample] for sample in val]) for train, val in folds],
        "group_by_sample": {positions[sample]: group for sample, group in groups.items()} if groups is not None else None,
        "splitter": None if holdout else context,
        "source_fold_rows": [{"train": [train_ids[positions[sample]] for sample in train],
                              "validation": [train_ids[positions[sample]] for sample in val]} for train, val in folds],
    }


def run_scoped_finetune(
    model: Any, upstream: list[Any], x: np.ndarray | None, y: np.ndarray,
    config: dict[str, Any], *, scope: dict[str, Any], task_type: Any,
    target_steps: Sequence[Any] = (), inner_cv: dict[str, Any] | None = None,
    training_controls: dict[str, Any] | None = None,
    scoped_dataset: Any = None, source_index: int | None = None,
    stack_steps: list[dict[str, Any]] | None = None,
    source_concat_preprocessing: dict[str, Any] | None = None,
    binary_indicators: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Tune raw rows from one outer-training scope; no external targets enter.

    The optimizer owns sampling only. DAG owns the bounded ask/evaluate/tell
    loop, every candidate's fold-train preprocessing, scores and selection.
    The outer caller subsequently fits its chosen estimator on its own train.
    """
    import dag_ml
    from sklearn.base import clone

    from nirs4all.data.dataset import SpectroDataset
    from nirs4all.pipeline.dagml_bridge import _canonical_branch_step, controller_manifests, pipeline_to_dsl

    from .cli_runner import data_bindings_for_fitted_x_chain, split_invocation_for
    from .envelope import build_envelope, source_ids
    from .identity import mint_identity
    from .methods_classification import BINARY_TARGETS_PROFILE
    from .node_runner import bind_target_inputs, run_node
    from .operator_failure import is_operator_failure
    from .operator_parameters import decode_constructor_value, encode_constructor_value
    from .resolver import MaterializationResolver
    from .target_capture import pipeline_task_type

    params = validate_host_finetune(config, internal=True)
    engine = params["engine"]
    seed = params.setdefault("seed", 0 if engine == "n4m" else 42)
    # As in the run: whole numbers look like classes, but the task of a model that declares one decides.
    task = pipeline_task_type([{"model": model}], str(task_type))
    metric = params.get("metric", "balanced_accuracy" if task == "classification" else "rmse")
    if metric not in {"rmse", "mse", "mae", "r2", "accuracy", "balanced_accuracy"}:
        raise ValueError(f"DAG host finetuning metric {metric!r} is not supported by native scoring")
    direction = params.setdefault("direction", "maximize" if metric in {"r2", "accuracy", "balanced_accuracy"} else "minimize")
    if scoped_dataset is None:
        dataset = SpectroDataset(name="host_hpo_inner")
        if task_type is not None:
            dataset.set_task_type(task_type)
        dataset.add_samples(np.asarray(x), indexes={"partition": "train"})
        dataset.add_targets(np.asarray(y))
    else:
        if not isinstance(scoped_dataset, SpectroDataset):
            raise TypeError("Local HPO requires a source-aware training-scope dataset")
        dataset = scoped_dataset
        if dataset.num_samples != len(y) or len(dataset.index_column("sample", {"partition": "train"})) != len(y):
            raise ValueError("Local HPO scoped dataset must contain only the native task's training rows")
    identity = mint_identity(dataset)
    pool = dataset.index_column("sample", {"partition": "train"})
    splitter = _holdout_splitter(engine, seed)
    folds = inner_cv["folds"] if inner_cv is not None else [(train.tolist(), val.tolist()) for train, val in splitter.split(np.arange(len(y)), y)]
    pipeline = [*upstream]
    pipeline.extend({"y_processing": clone(step)} for step in target_steps)
    model_step = {"model": clone(model)}
    if training_controls:
        model_step["train_params"] = training_controls
    pipeline.append(model_step)
    envelope = build_envelope(dataset, identity, sample_ints=pool, group_by_sample=inner_cv["group_by_sample"] if inner_cv is not None else None)
    envelope["data_content_fingerprint"] = (sha256(json.dumps({
        "buffers": dataset.content_hash(), "axes": envelope.get("_host_feature_axes", {}),
    }, sort_keys=True).encode()).hexdigest() if scoped_dataset is not None else _content_fingerprint(cast(np.ndarray, x)))
    envelope["target_content_fingerprint"] = _content_fingerprint(y)
    native_sources = source_ids(dataset)
    binding_source = native_sources[source_index] if source_index is not None else native_sources[0]
    dsl: dict[str, Any]
    graph_metadata: dict[str, Any] | None = None
    if stack_steps is not None:
        from .cli_runner import data_bindings_for_nodes
        from .run_paths import _stacking_inner_cv

        if inner_cv is None or inner_cv["splitter"] is None:
            raise ValueError("MetaModel tuning requires a splitter for whole-stack CV")
        groups = inner_cv["group_by_sample"]
        target = stack_steps[-1]["id"]
        split = split_invocation_for(identity, folds, n_splits=len(folds))
        if groups:
            split["fold_set"]["sample_groups"] = {identity.to_wire(sample): group for sample, group in groups.items()}
        dsl = {
            "id": "stack-search", "steps": stack_steps, "split_invocation": split,
            "inner_cv": _stacking_inner_cv(task,
                                           dataset, pool, folds, identity, seed, groups),
        }
        graph = dag_ml.compile_pipeline_dsl_artifact_with_controllers(dsl, controller_manifests(dsl)).graph.to_dict()
        bases = [node["id"] for node in graph["nodes"] if node["kind"] == "model" and node["id"] != target]
        dsl["data_bindings"] = data_bindings_for_nodes(bases, envelope)
    else:
        dsl = pipeline_to_dsl(pipeline, "nirs4all-host-hpo")
        # Source-local transforms and post-join steps belong to the controller.
        # Each candidate must fit them on its own inner training rows.
        if source_concat_preprocessing is not None:
            dsl["pipeline"][-1].setdefault("metadata", {})["source_concat_preprocessing"] = source_concat_preprocessing
        # The declared upstream role is authoritative: an encoder may live in a
        # models namespace, where a bare compat alias would infer the wrong kind.
        # Keep the public model/y-processing lowering and its training metadata.
        for index in range(len(upstream)):
            dsl["pipeline"][index] = _canonical_branch_step(dsl["pipeline"][index], f"inner_transform{index}")
        dsl["split_invocation"] = split_invocation_for(identity, folds, n_splits=len(folds))
        if source_index is not None:
            for step in dsl["pipeline"]:
                step.setdefault("metadata", {})["source_index"] = source_index
        graph = json.loads(dag_ml.compile_pipeline_dsl_graph_json(json.dumps(dsl)))
        target = next(node["id"] for node in graph["nodes"] if node["kind"] == "model")
        dsl["data_bindings"] = data_bindings_for_fitted_x_chain(graph, target, envelope, source_id=binding_source, force=bool(upstream))
        if binary_indicators:
            # Trials are ranked by the score of the outer model: the mean of the binary targets.
            graph_metadata = {"classification_report": {"profile": BINARY_TARGETS_PROFILE, "node_id": target}}
            dsl.setdefault("metadata", {}).update(graph_metadata)
    nodes = {node["id"]: node for node in graph["nodes"]}
    target_inputs = bind_target_inputs(nodes, graph)
    resolver = MaterializationResolver(dataset, identity)
    store: dict[Any, Any] = {}
    manager: Any
    study: Any = None
    optimizer = None
    interrupted: dict[int, Any] = {}
    failed_trials: list[dict[str, Any]] = []
    if engine == "n4m":
        from nirs4all.optimization import n4m_engine

        manager = n4m_engine.N4MFinetuneManager()
        space, slots, static_model, static_train = manager._compile_space(params)  # noqa: SLF001
        flat_heads = {slot.origin_name for slot in slots if not slot.is_train and "__" not in slot.origin_name}
        flat_heads.update(key for key in static_model if "__" not in key)
        pruner_name = n4m_engine._PRUNER_MAP[params.get("pruner", "none")]  # noqa: SLF001 -- optimizer owns token grammar
        optimizer = n4m_engine.Optimizer(
            space,
            sampler=manager._native_sampler(params["sampler"]),  # noqa: SLF001
            pruner=n4m_engine.Pruner[pruner_name.upper()],
            direction=n4m_engine.Direction.MAXIMIZE if direction == "maximize" else n4m_engine.Direction.MINIMIZE,
            n_startup_trials=int(params.get("n_startup_trials", 10)),
            seed=int(seed or 0),
            max_resource=len(folds) if pruner_name == "hyperband" else 0,
            reduction_factor=int(params.get("reduction_factor", 0)),
        )
        if params.get("force_params"):
            manager._enqueue_force_params(optimizer, slots, params["force_params"])  # noqa: SLF001
        study = None
    else:
        from nirs4all.core.exceptions import RunRefusal
        from nirs4all.optimization.optuna import OptunaManager, optuna

        manager = OptunaManager()
        manager._configure_logging(params.get("verbose", 0))  # noqa: SLF001
        study_params = dict(params)
        if params.get("study_name"):
            # Every outer fold and REFIT owns a separate training universe. A
            # shared Optuna study would mix candidates evaluated on different
            # rows, so suffix the requested name with a stable scope identity.
            # Keep the same study when its scientific binding changes: the
            # native checkpoint must reject that change, rather than silently
            # opening another study. Budget/resume switches are not identities.
            study_scope = {key: scope[key] for key in ("node_id", "variant_id", "phase", "fold_id", "training_sample_ids") if key in scope}
            scope_key = sha256(json.dumps(study_scope, sort_keys=True).encode()).hexdigest()[:16]
            study_params["study_name"] = f"{params['study_name']}:scope:{scope_key}"
        # Enqueue a forced baseline only after distinguishing a new study
        # from a resume. A WAITING trial has no DAG checkpoint yet.
        forced = study_params.pop("force_params", None)
        try:
            study = manager._create_study(study_params)  # noqa: SLF001 -- reuse optimizer-owned sampler grammar
        except optuna.exceptions.DuplicatedStudyError:
            raise RunRefusal(f"The storage already holds the study {params['study_name']!r}. Write \"resume\": True in finetune_params to continue it, or give another study_name.") from None
        saved_checkpoint = study.user_attrs.get(_NATIVE_CHECKPOINT_ATTR)
        if study.trials:
            if not params.get("resume") or not isinstance(saved_checkpoint, dict):
                raise NotImplementedError(
                    "DAG host Optuna resume requires a paired native DAG trial checkpoint; "
                    "an existing optimizer study cannot be replayed as new candidate evidence"
                )
            saved_checkpoint = _recover_interrupted_optuna_study(study, saved_checkpoint)
            interrupted = {trial.number: trial for trial in study.trials if trial.state.name == "RUNNING"}
            terminal = saved_checkpoint.get("trials", [])
            failed_trials = [{"trial_index": trial["trial_index"], "params": trial["params"], "error": trial_error(trial["error"])}
                             for trial in terminal if trial["state"] == "failed"]
            if len(terminal) + len(interrupted) != len(study.trials) or any(
                observed.number != index or observed.state.name.lower() != {"failed": "fail"}.get(native.get("state"), native.get("state"))
                for index, (observed, native) in enumerate(zip(study.trials, terminal, strict=False))
            ):
                raise RuntimeError("Optuna study and native DAG trial checkpoint terminal states disagree")
        elif forced:
            study.enqueue_trial(forced)
    pending: dict[int, Any] = {}
    proposals: dict[int, dict[str, Any]] = {}
    causes: list[BaseException | None] = []
    stopped = False

    def stop_search() -> None:
        # GridSampler.after_trial signals exhaustion via Study.stop(), whose
        # built-in implementation assumes Study.optimize owns the loop. Here
        # native DAG owns it, so translate that signal into the next ask=None.
        nonlocal stopped
        stopped = True

    if study is not None:
        study.stop = stop_search

    phases = params.get("phases", [])
    active_phase: int | None = None

    def sampler_at(index: int) -> Any:
        nonlocal active_phase
        phase = next((phase for phase, end in enumerate(accumulate(item["n_trials"] for item in phases)) if index < end), None)
        if phase not in (None, active_phase):
            # Another seed for each phase: with the same one, a phase starts with the values of the phase before.
            study.sampler = manager._create_sampler(phases[phase].get("sampler", "tpe"), params, None if seed is None else seed + phase)  # noqa: SLF001
            active_phase = phase
        return study.sampler

    if study is not None and params.get("resume"):
        _replay_optuna_sampler(study, sampler_at, lambda trial: manager.sample_hyperparameters(trial, params))

    def optimizer_callback(request: dict[str, Any]) -> Any:
        index = request["trial_index"]
        if request["operation"] == "report_intermediate":
            trial = pending[index]
            if optimizer is not None:
                return bool(optimizer.tell_intermediate(trial.id, request["step"], request["score"]))
            if index not in interrupted or request["step"] not in interrupted[index].intermediate_values:
                trial.report(request["score"], request["step"])
            return bool(trial.should_prune())
        if request["operation"] == "pruned":
            trial = pending.pop(index)
            if optimizer is not None:
                optimizer.tell_result(trial.id, n4m_engine.TrialStatus.PRUNED)
            else:
                from optuna.trial import TrialState

                study.tell(trial, state=TrialState.PRUNED)
            return None
        if request["operation"] == "fail":
            failed_trials.append({"trial_index": index, "params": proposals[index], "error": trial_error(request["error"])})
            if optimizer is None:
                from optuna.trial import TrialState

                study.tell(pending.pop(index), state=TrialState.FAIL)
            else:
                optimizer.tell_result(pending.pop(index).id, n4m_engine.TrialStatus.FAILED, error=failed_trials[-1]["error"][:200])
            return None
        if request["operation"] == "ask":
            if optimizer is None:
                sampler_at(index)
                if phases and request.get("phase_index") != active_phase:
                    raise ValueError("Native DAG optimizer phase index is missing or invalid")
                if index in interrupted:
                    from optuna.trial import Trial

                    trial = Trial(study, interrupted[index]._trial_id)  # noqa: SLF001 -- same trial, with its stored parameters
                elif stopped or (hasattr(study.sampler, "is_exhausted") and study.sampler.is_exhausted(study)):
                    return None
                else:
                    trial = study.ask()
                values, train_params = manager.sample_hyperparameters(trial, params)
            else:
                trial = optimizer.ask()
                if trial.id != index:
                    raise ValueError("Native DAG and n4m optimizer trial IDs disagree")
                values, train_params = manager._resolve(trial, slots, static_model, static_train, flat_heads)  # noqa: SLF001
            pending[index] = trial
            values = _estimator_proposal(model, values)
            if train_params:
                available = model.get_params(deep=True) if hasattr(model, "get_params") else {}
                # "verbose" only changes the messages, so a model without it still runs.
                train_params = {key: value for key, value in train_params.items() if key != "verbose" or key in available}
                unknown = sorted(set(train_params) - set(available))
                if unknown:
                    raise ValueError(f"Host HPO training controls are not supported by {type(model).__name__}: {unknown}")
                # The host adapter exposes training controls as estimator
                # parameters, so one native variant carries both architecture
                # and fit choices through every inner fit and final refit.
                values = {
                    **{f"{TRIAL_TRAIN_PREFIX}{key}": value for key, value in train_params.items() if key not in values},
                    **values,
                }
            # Canonical JSON restoration preserves tuple/type-token grammars in
            # configuration; concrete proposed parameters are ordinary JSON.
            values = proposals[index] = cast(dict[str, Any], encode_constructor_value(values))
            if study is not None and params.get("storage") and params.get("n_jobs", 1) != 1:
                journal = dict(study.user_attrs.get(_NATIVE_PENDING_ATTR) or {})
                journal[str(index)] = values
                study.set_user_attr(_NATIVE_PENDING_ATTR, journal)
            return values
        if request["operation"] != "tell" or index not in pending:
            raise ValueError("Unexpected native optimizer transition")
        trial = pending.pop(index)
        if optimizer is None:
            study.tell(trial, request["score"])
        else:
            optimizer.tell(trial.id, request["score"])
        return None

    def op_callback(task: dict[str, Any], resolver: MaterializationResolver = resolver, store: dict[Any, Any] = store) -> dict[str, Any]:
        try:
            return cast(dict[str, Any], run_node(task, resolver, nodes.__getitem__, store, graph.get("edges", []), target_inputs(task),
                                                 graph_metadata=graph_metadata))
        except dag_ml.OperatorFailure as failure:
            causes.append(failure.__cause__)
            raise

    def candidate_callback_factory(_trial_index: int) -> Any:
        candidate_resolver = MaterializationResolver(dataset, identity)
        candidate_store: dict[Any, Any] = {}
        return lambda task: op_callback(task, candidate_resolver, candidate_store)

    import importlib

    # The source facade is additive; installed dependency stubs may predate it.
    native = importlib.import_module("dag_ml")
    optimizer_descriptor = encode_constructor_value(params)
    if engine == "n4m":
        # The legacy N4M manager accepts n_jobs but evaluates its native
        # ask/tell optimizer serially. Preserve that observable contract.
        optimizer_descriptor["n_jobs"] = 1
    request = {"target_node": target, "trial_budget": sum(phase["n_trials"] for phase in phases) if phases else params["n_trials"], "metric": metric,
               "direction": direction, "optimizer_descriptor": optimizer_descriptor}
    if stack_steps is not None:
        request["parameter_bindings"] = {key: {"node_id": target, "param_path": key} for key in params["model_params"]}
    if phases:
        request["phase_trial_budgets"] = [phase["n_trials"] for phase in phases]
    if engine == "optuna" and params.get("approach", "grouped") == "grouped" and params.get("pruner", "none") != "none":
        request["progressive_pruning"] = True
    if engine == "n4m" and len(folds) > 1 and params.get("pruner", "none") != "none":
        request["progressive_pruning"] = True
    if (optimizer_descriptor.get("n_jobs", 1) != 1 and "random_state" not in params["model_params"]
            and hasattr(model, "get_params") and model.get_params().get("random_state", 0) is None):
        warnings.warn(
            f"finetune_params with n_jobs={params['n_jobs']}: {type(model).__name__} has no random_state. If it draws random numbers, the same "
            "search can choose other values each time. Give the model a random_state, or use n_jobs=1.",
            UserWarning, stacklevel=2,
        )
    if inner_cv is not None:
        reduction = request["fold_score_reduction"] = params.get("eval_mode", "mean")
        if reduction != "mean" and len(folds) > 1:
            warnings.warn(
                f"finetune_params eval_mode={reduction!r} ranks each candidate by the best of its {len(folds)} fold scores, not by their mean. "
                "A candidate that is good on one easy fold can win.",
                UserWarning, stacklevel=2,
            )
    try:
        native_kwargs: dict[str, Any] = {"candidate_callback_factory": candidate_callback_factory}
        if study is not None and params.get("storage"):
            if saved_checkpoint is not None and params.get("resume"):
                native_kwargs["resume_checkpoint"] = saved_checkpoint

            def checkpoint_callback(event: dict[str, Any]) -> bool:
                if event["operation"] == "prepare_terminal":
                    study.set_user_attr(_NATIVE_PREPARED_ATTR, event["checkpoint"])
                    return True
                study.set_user_attr(_NATIVE_CHECKPOINT_ATTR, event["checkpoint"])
                study.set_user_attr(_NATIVE_PREPARED_ATTR, None)
                if params.get("n_jobs", 1) != 1:
                    terminal_count = len(event["checkpoint"]["trials"])
                    journal = {key: value for key, value in (study.user_attrs.get(_NATIVE_PENDING_ATTR) or {}).items()
                               if int(key) >= terminal_count}
                    study.set_user_attr(_NATIVE_PENDING_ATTR, journal)
                return True

            native_kwargs["progress_callback"] = checkpoint_callback
        evidence: dict[str, Any] = native.run_host_hpo_search_in_process(
            dsl, envelope, controller_manifests(),
            request,
            op_callback, optimizer_callback,
            **native_kwargs,
        )
        if optimizer is None:
            best_trial_number = study.best_trial.number
            sampler_class = type(study.sampler).__name__
        else:
            best = optimizer.best()
            if best is None:
                raise RuntimeError("n4m optimizer completed without a best trial")
            best_trial_number = best[0].id
            sampler_class = params["sampler"]
    except dag_ml.DagMlError as error:
        if causes and is_operator_failure(error):  # No trial worked. DAG-ML keeps only the text of the first error.
            raise error from causes[0]
        raise
    finally:
        if optimizer is not None:
            optimizer.close()
    evidence["scope"] = scope
    # A fixed value of train_params serves the trials only. A searched one belongs to the winner.
    winner = dict(decode_constructor_value(evidence["selected_params"]))
    for key, spec in (params.get("train_params") or {}).items():
        if (name := f"{TRIAL_TRAIN_PREFIX}{key}") in winner and winner[name] != spec:
            winner[key] = winner.pop(name)
    if failed_trials:
        evidence["failed_trials"] = failed_trials
    if training_controls:
        from .training_controls import encode_training_controls

        evidence["training_controls"] = encode_training_controls(training_controls, name="training controls")
        model_overrides = {key: value for key, value in evidence["training_controls"].items() if key != "verbose"}
        for candidate in evidence["trials"]:
            model_params, sampled_fit = split_trial_fit_overrides(candidate["params"])
            candidate["effective_model_params"] = {**model_params, **model_overrides, **sampled_fit}
        selected_model_params, _ = split_trial_fit_overrides(encode_constructor_value(winner))
        evidence["effective_selected_model_params"] = {**selected_model_params, **model_overrides}
    evidence["evaluation"] = {"role": "inner_parameter_selection", "outer_validation_used": False, "test_used": False}
    evidence["evaluation"].update({"approach": params.get("approach", "grouped"),
                                  "inner_fold_count": len(folds),
                                  "score_reduction": request.get("fold_score_reduction", "native_holdout")})
    if inner_cv is not None:
        evidence["inner_cv"] = inner_cv
    evidence["optimizer"] = {"name": engine, "sampler_class": sampler_class, "best_trial_number": best_trial_number}
    flatten = manager._flatten if engine == "n4m" else manager._flatten_nested_params  # noqa: SLF001 -- optimizer owns nested parameter grammar
    space = {**flatten(params.get("train_params") or {}), **flatten(params["model_params"])}
    forced_values = {key: value for key, value in flatten(params.get("force_params") or {}).items() if key in space}
    # No storage address here: it can hold a password.
    evidence["search"] = encode_constructor_value({
        "engine": engine, "space": space, "force_params": forced_values or None, "metric": metric, "direction": direction,
        "n_trials": request["trial_budget"], "n_jobs": optimizer_descriptor.get("n_jobs", 1), "sampler": params.get("sampler"),
        "pruner": params.get("pruner"), "seed": seed, "study_name": params.get("study_name"),
    })
    if phases:
        evidence["optimizer"]["phase_trial_budgets"] = request["phase_trial_budgets"]
    if study is not None and params.get("storage"):
        evidence["optimizer"]["study_name"] = study.study_name
    if evidence["selected_trial_index"] != best_trial_number:
        raise RuntimeError("Native selection and optimizer incumbent disagree")
    return winner, evidence
