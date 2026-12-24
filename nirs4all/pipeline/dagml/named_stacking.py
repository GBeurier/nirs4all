"""Named model views of one native nested-stacking execution outcome."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .public_batch import DagMLBatchResult


class NamedStackingResult(DagMLBatchResult):
    """Preserve named base/meta predictions and select their own fitted artifacts.

    The children are producer views of ONE DAG execution, not independently
    trained pipelines. Their canonical ScoreSet is the exact shared outcome.
    """

    def export(
        self, output_path: str | Path, format: str = "n4a", source: dict[str, Any] | None = None,
        chain_id: str | None = None, *, compatibility: str | None = None,
    ) -> Path:
        """Resolve a producer identity, then export that view's captured REFIT."""
        return self._source_run(source, chain_id).export(output_path, format, compatibility=compatibility)

    def export_model(
        self, output_path: str | Path, source: dict[str, Any] | None = None,
        format: str | None = None, fold: int | None = None, *, compatibility: str | None = None,
    ) -> Path:
        """Choose the actual producer before delegating model-format validation."""
        return self._source_run(source).export_model(output_path, format=format, fold=fold, compatibility=compatibility)


def meta_model_label(step: Any, default: str) -> str:
    """Return the name the user gave to a meta-model step, or ``default`` when there is none."""
    from nirs4all.operators.models.meta import MetaModel

    if not isinstance(step, dict):
        return default
    model = step.get("model")
    given = step.get("name") or (model.get_params(deep=False)["name"] if isinstance(model, MetaModel) else None)
    return str(given) if given else default


def add_branch_meta_models(dsl: dict[str, Any], learner: Any) -> None:
    """Expose both levels of every branch to DAG's fold-local best selector."""
    from nirs4all.pipeline.dagml_bridge import _META_MODEL_CONTROLLER_ID, _META_MODEL_REF, _json_safe_params, _qualname

    from .errors import DagMlUnsupported

    duplication, terminal = dsl["steps"]
    selected = [selector["branch"] for selector in terminal["selectors"]]
    if len(set(selected)) != len(selected):
        raise DagMlUnsupported("Prediction-feature selection requires distinct branches")
    candidates = []
    for index, branch in enumerate(duplication["branches"]):
        steps = branch["steps"]
        models = [step["id"] for step in steps if step["kind"] == "model"]
        if len(models) != 1 or steps[-1]["kind"] != "model":
            raise DagMlUnsupported("Branch-local MetaModel requires one terminal base estimator per branch")
        producer = f"branch:{index}.meta"
        steps.append({
            "kind": "merge_model", "id": producer, "sources": models, "include_original_data": False,
            "operator": {"class": _qualname(learner), "ref": _META_MODEL_REF}, "params": _json_safe_params(learner),
            "metadata": {
                **{k: v for k, v in terminal["metadata"].items() if k.startswith("stacking_") and k != "stacking_column_projection"},
                "controller_id": _META_MODEL_CONTROLLER_ID,
            },
        })
        if branch["id"] in selected:
            candidates.extend([models[0], producer])
    # Without explicit sources only the last producer in each branch is eligible.
    terminal["sources"] = candidates
    terminal["metadata"]["stacking_branch_order"] = selected


def _branch_stack_captures(
    artifacts: dict[str, dict[str, Any]], base_ids: list[str], terminal: str,
) -> dict[str, dict[str, Any]]:
    """Close each branch and the exact REFIT column selection over raw inputs."""
    from nirs4all.api.result import _DagmlExportedModel, _DagmlNativeStackingModel

    def member(node: str) -> _DagmlExportedModel:
        artifact = artifacts[node]
        return _DagmlExportedModel(artifact["estimator"], artifact.get("y_transform"))

    members: dict[str, Any] = {node: member(node) for node in base_ids}
    for node in base_ids:
        producer = node.split(".node:")[0] + ".meta"
        members[producer] = _DagmlNativeStackingModel([members[node]], member(producer))
    sources = [item["producer_node"] for item in artifacts[terminal]["stacking_schema"]]
    members[terminal] = _DagmlNativeStackingModel([members[node] for node in sources], member(terminal))
    return {
        node: {**artifacts[node], "estimator": model, "y_transform": None}
        for node, model in members.items() if node not in base_ids
    }


def project_named_stacking(
    outcome: dict[str, Any], *, branches: list[list[Any]], branch_names: list[str],
    base_model_ids: list[str], meta_node_id: str, meta_learner: Any,
    spectro: Any, identity: Any, metric: str, task_type: str, config_name: str,
    pipeline: list[Any], random_state: int | None, meta_per_branch: bool = False,
    branch_meta_step: dict[str, Any] | None = None,
    meta_captures: list[dict[str, Any]] | None = None, meta_width: int | None = None,
) -> NamedStackingResult:
    """Project real producer scores/arrays and bind only that producer's capture."""
    from .envelope import target_names
    from .native_results import _producer_node_from_artifact_id
    from .result import _scores_to_run_result
    from .run_backend import _attach_export_spec
    from .run_paths import _branch_step_ids
    from .steps import _model_name, _split_pipeline

    captures = outcome["refit_artifacts"]
    by_node: dict[str, dict[str, Any]] = {}
    for artifact in captures:
        node = _producer_node_from_artifact_id(artifact.get("artifact_id"))
        if not node or node in by_node:
            raise ValueError("Named stacking requires one identified REFIT per producer")
        by_node[node] = artifact
    if branch_meta_step is not None:
        if captures:
            by_node.update(_branch_stack_captures(by_node, base_model_ids, meta_node_id))
        meta_captures = [by_node[meta_node_id]] if captures else []
    steps, splitter = _split_pipeline(pipeline)
    children = []
    outer_fold_ids = {
        str(report["fold_id"]) for report in outcome["scores"].get("reports", [])
        if report.get("producer_node") == meta_node_id and report.get("fold_id") is not None
    }
    views: list[tuple[str, str, int | None, str | None, list[Any]]] = []
    for index, branch in enumerate(branches):
        # Graph order is lexical (branch:10 precedes branch:2, node:10 precedes
        # node:2), whereas names and branch bodies retain the user's insertion
        # order. `_canonical_branch` numbers the body without split/None steps,
        # so each producer id names exactly one authored step.
        authored = _branch_step_ids(branch, index)
        producers = [position for position, (node, _) in enumerate(authored) if node in base_model_ids]
        declared = {producer for producer in base_model_ids if producer.startswith(f"branch:{index}.node:")}
        if not producers or {authored[position][0] for position in producers} != declared:
            raise ValueError(f"Named stacking branch {index} must identify its authored model producers")
        if branch_meta_step is not None and len(producers) != 1:
            # Only one base per branch is executable below a branch-local MetaModel.
            raise ValueError(f"Named stacking branch {index} must identify exactly one model producer")
        for position in producers:
            node, model_step = authored[position]
            # Sibling models never transform this model's input; its own
            # export retains only the authored steps that precede it.
            prefix = [step for other, step in authored[:position] if other not in base_model_ids]
            views.append((node, _model_name([model_step]), index, branch_names[index], [splitter, *prefix, model_step]))
        if branch_meta_step is not None:
            views.append((f"branch:{index}.meta", meta_model_label(branch_meta_step, _model_name([branch_meta_step])), index, branch_names[index],
                          [splitter, *branch, branch_meta_step]))
    meta_label = f"MetaModel_{type(meta_learner).__name__}" if meta_per_branch else type(meta_learner).__name__
    if meta_captures is not None:
        meta_label = _model_name(steps[-1:])
    meta_label = meta_model_label(steps[-1], meta_label)
    if meta_per_branch:
        views.extend((meta_node_id, meta_label, index, name, pipeline) for index, name in enumerate(branch_names))
    else:
        views.append((meta_node_id, meta_label, None, None, pipeline))
    # ALL_BRANCHES exposes the terminal in every branch, but each fold and
    # partition comes from a single prediction in the shared DAG outcome.
    terminal_rows: dict[tuple[str, str], str] = {}
    for producer, label, branch_id, branch_name, training_pipeline in views:
        if producer == meta_node_id:
            own_captures = captures if meta_captures is None else meta_captures
        else:
            own_captures = [by_node[producer]] if captures else []
        child = _scores_to_run_result(
            outcome["scores"], spectro.name, label, metric, task_type,
            producer=producer, config_name=config_name, results=outcome["results"],
            identity=identity, refit_artifacts=own_captures, report_fold_ids=outer_fold_ids,
        )
        child._dagml_target_names = target_names(spectro)
        _attach_export_spec(child, training_pipeline, spectro, config_name, random_state)
        for row in child.predictions._buffer:
            stacking_role = "meta" if producer == meta_node_id or producer.endswith(".meta") else "base"
            if producer == meta_node_id and meta_width is not None:
                row["n_features"] = meta_width
            row["branch_id"] = branch_id
            row["branch_name"] = branch_name
            row["stacking_role"] = row["result_metadata"]["dagml_projection"]["stacking_role"] = stacking_role
            row["result_metadata"] = {**(row.get("result_metadata") or {}), "dagml_producer_node": producer, "stacking_role": stacking_role}
            if producer == meta_node_id and meta_per_branch:
                scope = (row["partition"], str(row["fold_id"]))
                if branch_id == 0:
                    terminal_rows[scope] = row["id"]
                else:
                    row["result_metadata"]["branch_view_of"] = terminal_rows[scope]
        for metadata in child.per_dataset.values():
            metadata["producer_node"] = producer
            metadata["stacking_oof_execution"] = "nested_oof_v1"
        children.append(child)
    combined = NamedStackingResult(children)
    if meta_captures is not None:
        # Branch models are inspectable inputs. The authored downstream model
        # is the deployable output, even when a branch has a better score.
        combined._dagml_selected_run = children[-1]
    combined._dagml_score_set = outcome["scores"]
    # A mixed join captures a single model closed over its feature and
    # prediction inputs. Each child keeps its own original export view.
    combined._dagml_refit_artifacts = meta_captures if meta_captures and "mixed_producers" in meta_captures[0] else captures
    combined._dagml_node_results = outcome["results"]
    return combined
