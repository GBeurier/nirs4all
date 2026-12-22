"""Adapt independent authored outputs to individual, fully identified DAG runs."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .detect import _detect_branch_only_model_comparison, _detect_checkpoint_before_duplication_branch, _is_augmentation_step, _is_exclude_step
from .public_normalization import normalize_model_steps
from .sequential_models import sequential_model_pipelines, share_model_folds
from .steps import FrozenDagMlSplitStep, _is_split_step

if TYPE_CHECKING:
    from nirs4all.api.result import RunResult

    from .public_batch import DagMLBatchResult


@dataclass(frozen=True)
class Output:
    """Keep authoring provenance separate from the shared, frozen execution split."""

    steps: list[Any]
    endpoint: bool
    branch_id: int | None = None
    branch_name: str | None = None

    def describe(self, result: RunResult) -> None:
        """Bind the checkpoint role before any workspace or standalone publication."""
        info, = result.per_dataset.values()
        info["output_role"] = "endpoint" if self.endpoint else "checkpoint"
        if not self.endpoint:
            result._dagml_refit_artifacts = []
        if self.branch_id is None and self.endpoint:
            terminals = {
                row["result_metadata"]["dagml_projection"]["producer_node"]
                for row in result.predictions._buffer if row["fold_id"] == "final"
            }
            if len(terminals) != 1:
                raise ValueError("An interleaved full-training sequence requires a single terminal producer")
            terminal, = terminals
            info["evaluation"].update(selection="declared_terminal", ranked=False, terminal_producer_node=terminal)
        for row in result.predictions._buffer:
            row["result_metadata"]["output_role"] = info["output_role"]
            if self.branch_id is not None:
                row.update(branch_id=self.branch_id, branch_name=self.branch_name)
            elif self.endpoint:
                row["result_metadata"]["evaluation"] = dict(info["evaluation"])


def independent_outputs(pipeline: Any) -> list[Output]:
    """Recognize unmerged comparisons and sequences requiring different fit cohorts."""
    if not isinstance(pipeline, list) or not any(isinstance(step, dict) and ("branch" in step or "sample_augmentation" in step) for step in pipeline):
        return []
    steps = normalize_model_steps(pipeline)
    comparison = _detect_branch_only_model_comparison(steps)
    shared = _detect_checkpoint_before_duplication_branch(steps)
    if comparison is None and shared is not None and shared[1] is None:
        # The model after the branches is one model per branch. Separate runs keep every fitted model.
        from .run_paths import _duplication_branch_names

        bodies, _, last = shared
        comparison = steps[:-2], [[*body, last] for body in bodies], _duplication_branch_names(steps, len(bodies))
    if comparison is not None:
        prefix, branches, names = comparison
        outputs: list[Output] = []
        for index, (body, name) in enumerate(zip(branches, names, strict=True)):
            recipe = [*prefix, *body]
            # Every model of a branch is a candidate, also one that another model follows.
            outputs.extend(Output(child, True, index, name) for child in sequential_model_pipelines(recipe) or [recipe])
        return outputs
    if any(_is_split_step(step) or isinstance(step, dict) and "branch" in step for step in steps):
        return []
    aug = [i for i, step in enumerate(steps) if _is_augmentation_step(step)]
    models = [i for i, step in enumerate(steps) if isinstance(step, dict) and "model" in step]
    if not aug or len(models) < 2 or models[0] > aug[0] or models[-1] < aug[-1]:
        return []
    before = [i for i in models if i < aug[0]]
    if (len(aug) == 1 and before == list(range(aug[0] - len(before), aug[0]))
            and aug[0] + 1 in models and not any(_is_exclude_step(step) for step in steps[aug[0] + 1:])):
        # A contiguous checkpoint block already has a single owner graph.
        return []
    return [
        Output([step for i, step in enumerate(steps[:end + 1]) if i == end or i not in models], end == models[-1])
        for end in models
    ]


def _validation_rows(result: RunResult) -> dict[str, dict[str, Any]]:
    """Keep the actual validation folds of the winning variant, independently of completion order."""
    def variant(row: dict[str, Any]) -> Any:
        return ((row.get("result_metadata") or {}).get("dagml_projection") or {}).get("variant_id")

    winner = variant(result.cv_best or {})
    rows = {}
    for row in result.predictions._buffer:
        if row["partition"] != "val" or row["fold_id"] in {"final", "avg", "w_avg", "macro"}:
            continue
        metadata = row["result_metadata"]
        if metadata.get("aggregate_evidence") or winner is not None and variant(row) != winner:
            continue
        key = str(row["fold_id"])
        ids = row["metadata"].get("physical_sample_id")
        if key in rows or ids is None or not len(ids) or row.get("y_true") is None:
            return {}
        rows[key] = row
    return rows


def _same_validation(left: dict[str, Any], right: dict[str, Any]) -> bool:
    """Confirm the two in-memory projections carry the same observed target data."""
    a = left["result_metadata"]["dagml_projection"]
    b = right["result_metadata"]["dagml_projection"]
    weights, other_weights = left.get("weights"), right.get("weights")
    if weights is None or other_weights is None:
        if weights is not other_weights:
            return False
    elif not np.array_equal(weights, other_weights):
        return False
    return (
        left["task_type"] == right["task_type"] and left["metric"] == right["metric"]
        and a["target_names"] == b["target_names"] and a.get("target_domain_context") == b.get("target_domain_context")
        and np.array_equal(left["metadata"]["physical_sample_id"], right["metadata"]["physical_sample_id"])
        and np.array_equal(left["y_true"], right["y_true"])
    )


def _select_endpoints(batch: DagMLBatchResult, endpoints: list[int], recipes: list[list[Any]]) -> int | None:
    """Hand comparable, finite validation evidence to DAG-ML SELECT."""
    import dag_ml

    from .run_backend import _metric_objective

    if len(endpoints) == 1:
        batch._dagml_selected_run = batch.runs[endpoints[0]]
        return None
    splits = [next((s for s in recipes[i] if isinstance(s, FrozenDagMlSplitStep)), None) for i in endpoints]
    batch.unranked = True
    declared = all(info.get("validation_source") == "declared" for i in endpoints for info in batch.runs[i].per_dataset.values())
    if splits[0] is None and not declared or any(split is not splits[0] for split in splits):
        return None
    scopes = [_validation_rows(batch.runs[i]) for i in endpoints]
    first = scopes[0]
    if not first or any(scope.keys() != first.keys() or not all(_same_validation(first[k], scope[k]) for k in first) for scope in scopes[1:]):
        return None
    winners = [batch.runs[i].cv_best for i in endpoints]
    bases = {winner.get("fold_id") for winner in winners}
    if len(bases) != 1 or not (bases <= {"macro", "avg"} or (len(first) == 1 and str(next(iter(bases))) in first)):
        return None
    metric = winners[0]["metric"]
    scores = [batch.runs[i].cv_best_score for i in endpoints]
    if not all(math.isfinite(score) for score in scores):
        return None
    decision = dag_ml.select_candidate(
        {"id": "select:branch_export", "metric": {"name": metric, "objective": _metric_objective(metric)},
         "evaluation_scope": "oof", "require_finite": True},
        [{"candidate_id": str(i), "metrics": {metric: score}} for i, score in zip(endpoints, scores, strict=True)],
    )
    batch._dagml_selection_decision = decision
    selected = int(decision["selected_candidate_id"])
    batch._dagml_selected_run = batch.runs[selected]
    batch.unranked = False
    return selected


def run_outputs(outputs: list[Output], dataset: Any, options: dict[str, Any]) -> DagMLBatchResult:
    """Compose the SDK's named outputs without coalescing any child ScoreSets."""
    from nirs4all.workspace import get_active_workspace

    from .dataset import _materialize_dataset
    from .public_batch import DagMLBatchResult
    from .run_backend import run_via_dagml

    spectro = _materialize_dataset(dataset)
    named = outputs[0].branch_id is not None
    if named and options.get("random_state") is not None:
        # The seed of the run also fixes the folds of an unseeded splitter.
        from nirs4all.pipeline.random_state import init_global_random_state

        init_global_random_state(options["random_state"])
    recipes = share_model_folds([output.steps for output in outputs], spectro)
    children: list[RunResult] = []
    try:
        for i, (output, recipe) in enumerate(zip(outputs, recipes, strict=True)):
            child = dict(options)
            if child.get("workdir") is not None:
                child["workdir"] = Path(child["workdir"]) / f"output-{i}"
            if not output.endpoint:
                if child.get("save_artifacts"):
                    runner = dict(child.get("runner_kwargs") or {})
                    if "workspace_path" not in runner and child.get("session") is None:
                        runner["workspace_path"] = get_active_workspace()
                    child["runner_kwargs"] = runner
                child["save_artifacts"] = False
                if any(_is_split_step(step) for step in recipe):
                    child["refit"] = False
            # Augmentation and filtering may mutate the dataset in place.
            isolated = any(_is_augmentation_step(step) or _is_exclude_step(step) for step in recipe)
            # As in 1.10.0, an unseeded model of a named branch draws after the branch before it. Each model of a list starts again.
            children.append(run_via_dagml(recipe, copy.deepcopy(spectro) if isolated else spectro, output=output,
                                          _random_numbers_continue=named, **child))
        batch = DagMLBatchResult(children)
        for info in batch.per_dataset.values():
            info.pop("output_role", None)
            info.pop("evaluation", None)
        if outputs[0].branch_id is None:
            batch._dagml_selected_run = children[-1]
            batch._dagml_checkpoint_score_sets = [child._dagml_score_set for child in children]
            for name, info in children[-1].per_dataset.items():
                batch.per_dataset[name]["evaluation"] = info["evaluation"]
        else:
            selected = _select_endpoints(batch, [i for i, output in enumerate(outputs) if output.endpoint], recipes)
            if selected is not None:
                selected_output = outputs[selected]
                for name in batch._dagml_selected_run.per_dataset:
                    batch.per_dataset[name].update(
                        selected_branch_id=selected_output.branch_id,
                        selected_branch=selected_output.branch_name,
                    )
        if options.get("session") is not None:
            options["session"]._last_result = batch
        return batch
    except BaseException:
        for result in children:
            result.close()
        raise
