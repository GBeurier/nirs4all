"""Lower mixed branch features and selected predictions to one nested DAG join."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from nirs4all.api.result import RunResult, _DagmlExportedModel, _DagmlNativeStackingModel
from nirs4all.controllers.data.sample_augmentation import _augmentation_is_leakage_free
from nirs4all.pipeline.dagml_bridge import _META_MODEL_CONTROLLER_ID, _META_MODEL_REF, _json_safe_params, _qualname, controller_manifests

from .cli_runner import data_bindings_for_nodes, declare_task, split_invocation_for
from .dataset import _dataset_inputs
from .detect import _DUPLICATION_BRANCH_CONFIG_KEYS, _branch_local_meta_model_step, _duplication_branch_bodies, _generation_kind, _is_augmentation_step
from .envelope import build_envelope
from .errors import DagMlUnsupported, _raise_run_failure
from .exclude import _resolve_tags
from .folds import _split_base_samples, plan_folds
from .identity import mint_identity
from .in_process_runner import _dagml_extension_loads, in_process_enabled, run_cv_refit_bundle_router
from .native_results import _producer_node_from_artifact_id
from .result import _scores_to_run_result
from .run_paths import _apply_sample_augmentation, _augmentation_grain, _augmentation_label, _canonical_branch, _canonical_branch_step, _record_augmentation_seeds, _stacking_inner_cv
from .steps import _is_split_step, _split_pipeline


def _mixed_refit(outcome: dict[str, Any], branches: list[dict[str, Any]], target: str) -> list[dict[str, Any]]:
    """Close the selected prediction producers and the fitted feature ports over raw X."""
    artifacts = {_producer_node_from_artifact_id(a["artifact_id"]): a for a in outcome["refit_artifacts"]}
    variant, = outcome["selected_refit_variant_ids"]
    order = outcome["mixed_columns"][variant]["merge:mixed"]
    members: dict[Any, Any] = {node: _DagmlExportedModel(a["estimator"], a.get("y_transform")) for node, a in artifacts.items()}
    for branch in branches:
        for step in branch["steps"]:
            if step["kind"] == "merge_model":
                members[step["id"]] = _DagmlNativeStackingModel([members[src] for src in step["sources"]], members[step["id"]])
    final = artifacts[target]
    stack = _DagmlNativeStackingModel([members[node] for node in order], members[target])
    # The scores of an unselected branch model belong to the same training as those of the selected ones.
    trained = [step["id"] for branch in branches for step in branch["steps"] if step["kind"] in {"model", "merge_model"}]
    return [{**final, "estimator": stack, "y_transform": None, "mixed_producers": order, "mixed_trained": trained}]


def run_mixed_merge(
    pipeline: list[Any], spectro: Any, dataset_path: str, cli: str, venv_python: str, workdir: Path,
    *, dataset_pickle: str | None, metric: str, task_type: str, config_name: str, random_state: int | None, refit: bool,
    features_first: bool = False,
) -> RunResult:
    """Bind feature handles to their outer fold and leave selection and OOF to DAG."""
    import dag_ml

    from nirs4all.pipeline.config.component_serialization import serialize_component

    # Independent augmentation adds training observations only. Even a distance
    # splitter after this step must operate on the original observations.
    _, splitter = _split_pipeline([step for step in pipeline if not _is_augmentation_step(step)])
    steps = [step for step in pipeline if not _is_split_step(step)]
    if splitter is None or sum(_is_split_step(step) for step in pipeline) != 1 or len(steps) < 3 or task_type != "regression":
        raise DagMlUnsupported("Mixed stacking requires regression and one CV splitter")
    final = steps[-1]
    spec = steps[-2].get("merge") if isinstance(steps[-2], dict) else None
    meta = _branch_local_meta_model_step(steps[-3]) if isinstance(steps[-3], dict) else None
    index = len(steps) - (4 if meta else 3)
    branch_step = steps[index]
    # The features that enter the branches are one more feature branch, without steps.
    original = isinstance(spec, dict) and spec.get("include_original", False)
    if not isinstance(original, bool):
        raise DagMlUnsupported("include_original must be true or false")
    branches = _duplication_branch_bodies(branch_step, minimum=1 if original else 2)
    if not branches or index < 0:
        raise DagMlUnsupported("Mixed stacking requires duplication branches and an optional branch-local MetaModel")
    if features_first:
        if spec != "all" or meta:
            raise DagMlUnsupported("Feature-first stacking requires a duplication merge='all'")
        # Every branch contributes its X port and its own nested OOF prediction.
        spec = {
            "features": list(range(len(branches))),
            "predictions": [{"branch": i, "select": "all", "metric": metric} for i in range(len(branches))],
        }
    # Published order of a merge: original features, branch features, predictions. A mixed merge without
    # include_original keeps the order of its published results, with the predictions in front.
    predictions_last = features_first or original
    stacking_only = features_first
    if original:
        assert isinstance(spec, dict)
        stacking_only = "features" not in spec
        spec = {"features": [], **{key: value for key, value in spec.items() if key != "include_original"}}
        if spec["predictions"] == "all":
            spec["predictions"] = list(range(len(branches)))
    if (not isinstance(spec, dict) or set(spec) - {"predictions", "features", "on_missing", "output_as", "feature_widths", "include_original"}
            or spec.get("output_as", "features") != "features" or not isinstance(final, dict) or "model" not in final):
        raise DagMlUnsupported("Mixed stacking requires output_as=features followed by one model")
    names = [name for name in branch_step["branch"] if isinstance(name, str) and not name.startswith("_")
             and name not in _DUPLICATION_BRANCH_CONFIG_KEYS] if isinstance(branch_step["branch"], dict) else []

    n_branches = len(branches)

    def branch_id(value: Any) -> str:
        if isinstance(value, str) and value in names:
            value = names.index(value)
        if type(value) is not int or not 0 <= value < n_branches:
            raise DagMlUnsupported(f"Unknown mixed branch {value!r}")
        return f"branch_{value}"

    if not isinstance(spec["predictions"], list) or not isinstance(spec["features"], list):
        raise DagMlUnsupported("Mixed stacking requires lists of prediction selectors and feature branches")
    selectors = []
    for item in spec["predictions"]:
        # A position alone asks for every model of that branch.
        item = {"branch": item} if type(item) is int else item
        if isinstance(item, dict) and item.get("aggregate", "separate") != "separate":
            raise DagMlUnsupported("DAG-ML does not average predictions that join features. Use one prediction column per model, or merge predictions only")
        if not isinstance(item, dict) or "branch" not in item or set(item) - {"branch", "metric", "select", "aggregate"}:
            raise DagMlUnsupported("Mixed selectors accept branch, metric and select")
        item = {"select": "all", "metric": "rmse", **{key: value for key, value in item.items() if key != "aggregate"}}
        selectors.append({**item, "branch": branch_id(item["branch"])})
    features = [branch_id(value) for value in spec["features"]]
    if original:
        from sklearn.preprocessing import FunctionTransformer

        features.insert(0, f"branch_{len(branches)}")
        branches = [*branches, [FunctionTransformer()]]
    capacities = spec.get("feature_widths")
    if capacities is not None and (not isinstance(capacities, list) or len(capacities) != len(features)
                                   or any(type(n) is not int or n < 1 for n in capacities)):
        raise DagMlUnsupported("feature_widths requires one positive per-source width for each mixed feature branch")
    pool = list(spectro.index_column("sample", {"partition": "train"}))
    prefix = steps[:index]
    augmentation = next((step for step in steps if _is_augmentation_step(step)), None)
    if augmentation is not None:
        if len(prefix) != 1 or prefix[0] is not augmentation or set(augmentation) != {"sample_augmentation"} or meta:
            raise DagMlUnsupported("Mixed stacking requires sample_augmentation alone on raw X before ordinary branches")
        if not _augmentation_is_leakage_free(augmentation):
            raise DagMlUnsupported("Mixed stacking requires independent sample_augmentation without balancing")
        # A deterministic finetune declaration may already be a native grid.
        if any(_generation_kind(body) != "none" for body in [*branches, [final]]):
            raise DagMlUnsupported("Mixed stacking with sample_augmentation requires fixed models without HPO or generators")
        if spectro.features_sources() != 1 or pool != _split_base_samples(spectro):
            raise DagMlUnsupported("Mixed stacking with sample_augmentation requires one source and unmodified training rows")
        prefix = []
    folds, groups = plan_folds(splitter, spectro, pool)
    children: list[int] = []
    labels = None
    if augmentation is not None:
        if groups:
            raise DagMlUnsupported("Mixed stacking with sample_augmentation requires ungrouped samples")
        spectro = copy.deepcopy(spectro)
        _apply_sample_augmentation(augmentation, spectro)
        children, labels = _augmentation_grain(spectro, _augmentation_label(augmentation))
        if not in_process_enabled() or not _dagml_extension_loads():
            dataset_path, dataset_pickle = _dataset_inputs(None, spectro, workdir)
    # One post-materialization identity for the base FoldSet, origins, resolver and scores.
    identity = mint_identity(spectro)
    prefix, tags = _resolve_tags(prefix, spectro, pool)
    exclusions = [step for step in prefix if isinstance(step, dict) and "exclude" in step]
    if any(set(step) != {"exclude"} for step in exclusions):
        raise DagMlUnsupported("Mixed stacking supports only training-scope exclude declarations")
    prefix = [step for step in prefix if not (isinstance(step, dict) and "exclude" in step)]
    envelope = build_envelope(spectro, identity, sample_ints=pool + children, augmentation_by_sample=labels, group_by_sample=groups, tags_by_sample=tags)
    split = split_invocation_for(identity, folds, n_splits=len(folds))
    if groups:
        split["fold_set"]["sample_groups"] = {identity.to_wire(sample): group for sample, group in groups.items()}
    nested = {"stacking_oof_execution": "nested_oof_v1", "stacking_oof_refit_contract": {"policy": "require_full_coverage"}}
    if stacking_only and split["fold_set"].get("partition_mode") == "resampled":
        # A resampled outer split cannot provide a complete OOF matrix for REFIT.
        nested["stacking_refit_oof"] = "partitioned_inner_v1"
    canonical = []
    base_model_ids = []
    for i, body in enumerate(branches):
        branch = _canonical_branch(body, i)
        branch["metadata"] = {"retain_model_predictions": True}
        models = [step["id"] for step in branch["steps"] if step["kind"] == "model"]
        if features_first:
            if len(models) != 1 or branch["steps"][-1]["kind"] != "model":
                raise DagMlUnsupported("merge='all' requires one terminal model per branch")
            base_model_ids.extend(models)
            if len(branch["steps"]) == 1:
                # The mixed join consumes an explicit feature port, even for raw X.
                from sklearn.preprocessing import FunctionTransformer

                branch["steps"].insert(0, _canonical_branch_step(FunctionTransformer(), f"branch:{i}.identity"))
        if meta and models:
            learner = meta["model"].model
            branch["steps"].append({
                "kind": "merge_model", "id": f"branch:{i}.meta", "sources": models, "include_original_data": False,
                "operator": {"class": _qualname(learner), "ref": _META_MODEL_REF}, "params": _json_safe_params(learner),
                "metadata": {**nested, "controller_id": _META_MODEL_CONTROLLER_ID, "stacking_features": "ordered_v1"},
            })
        canonical.append(branch)
    target = "model:mixed"
    dsl: dict[str, Any] = {
        "id": "mixed-stacking", "root_seed": random_state or 0, "split_invocation": split,
        "inner_cv": _stacking_inner_cv(task_type, spectro, pool, folds, identity, random_state, groups),
        "steps": [
            *[_canonical_branch_step(step, f"prefix:{i}") for i, step in enumerate(prefix)],
            {"kind": "branch", "mode": "duplication", "branches": canonical},
            {"kind": "merge", "id": "merge:mixed", "merge_mode": "mixed", "output_as": "features", "include_original_data": False,
             "selectors": selectors, "on_missing": spec.get("on_missing", "error"),
             "metadata": {**nested, "feature_branches": features, "prediction_feature_execution": "native_oof_v1",
                          **({"nirs4all_features_first": True} if predictions_last else {}),
                          "nirs4all_feature_widths": capacities, "controller_id": "controller:nirs4all.mixed_join"}},
            _canonical_branch_step(final, target),
        ],
    }
    dsl["metadata"] = {"nirs4all_refit_test_only": True, "nirs4all_mixed_exclusions": [serialize_component(step["exclude"]) for step in exclusions]}
    graph = dag_ml.compile_pipeline_dsl_artifact_with_controllers(dsl, controller_manifests(dsl)).graph.to_dict()
    if any(node.get("metadata", {}).get("nirs4all_fit_on_all") for node in graph["nodes"]):
        raise DagMlUnsupported("Mixed stacking requires training-only transforms")
    bound = [node["id"] for node in graph["nodes"] if node["kind"] in {"model", "transform"}
             and node.get("metadata", {}).get("controller_id") != _META_MODEL_CONTROLLER_ID]
    dsl["data_bindings"] = data_bindings_for_nodes(bound, envelope)
    if augmentation is not None:
        # Only producers train on children. The mixed join attests exactly one
        # OOF row per base observation and no prediction for a synthetic child.
        terminal, = [binding for binding in dsl["data_bindings"] if binding["node_id"] == target]
        terminal["view_policy"] = {"include_augmented_train": False}
    declare_task(dsl, task_type)
    outcome = run_cv_refit_bundle_router(
        dsl=dsl, envelope=envelope, graph=graph, dataset_path=dataset_path, workdir=workdir, dagml_cli=cli,
        venv_python=venv_python, selection_metric=metric, dataset_pickle=dataset_pickle, dataset=spectro, random_state=random_state, refit=refit,
    )
    if outcome["returncode"] != 0:
        _raise_run_failure(outcome, "DAG mixed merge failed")
    widths = {}
    for frame in outcome["results"]:
        lineage = frame.get("result", frame).get("lineage", {})
        if lineage.get("node_id") == target and "n_features" in lineage["metrics"]:
            widths[(lineage.get("fold_id") or "final").removeprefix("fold")] = int(lineage["metrics"]["n_features"])
    if len(widths) != len(folds) + int(refit):
        raise DagMlUnsupported("Mixed stacking requires the downstream fit width from every fold and requested refit")
    if len(set(widths.values())) > 1:
        raise DagMlUnsupported(f"Mixed feature branches changed width across training populations: {widths}")
    width = next(iter(widths.values()))
    captures = _mixed_refit(outcome, canonical, target) if refit else []
    if features_first:
        from .named_stacking import project_named_stacking
        from .run_paths import _duplication_branch_names

        return project_named_stacking(
            outcome, branches=branches, branch_names=_duplication_branch_names(pipeline, len(branches)),
            base_model_ids=base_model_ids, meta_node_id=target, meta_learner=final["model"],
            spectro=spectro, identity=identity, metric=metric, task_type=task_type, config_name=config_name,
            pipeline=pipeline, random_state=random_state, meta_captures=captures, meta_width=width,
        )
    result = _scores_to_run_result(
        outcome["scores"], spectro.name, final.get("name") or type(final["model"]).__name__, metric, task_type,
        producer=target, config_name=config_name, results=outcome["results"], identity=identity, refit_artifacts=captures,
    )
    for row in result.predictions._buffer:
        row["n_features"] = width
    if augmentation is not None:
        _record_augmentation_seeds(result, [augmentation])
    return result
