"""Compose independent public DAG requests while retaining their fitted results."""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import numpy as np

from nirs4all.api.result import RunResult
from nirs4all.data.predictions import Predictions
from nirs4all.pipeline.random_state import seed_run

from .cancellation import DagRunCancelled
from .errors import DagMlExportRefusal, DagMlUnavailable
from .native_workspace_projection import RUN_ATTEMPT, NativeWorkspacePublicationError
from .operator_failure import failed_variant, is_operator_failure, warn_failed


def _projection_group(row: dict[str, Any], dataset_name: str) -> tuple[str, str, str, str]:
    """Resolve native source identity without interpreting user-facing names."""
    metadata = row.get("result_metadata") or {}
    source = metadata.get("dagml_projection") if isinstance(metadata, dict) else None
    if isinstance(source, dict) and source.get("schema") == "nirs4all.dagml-result-projection.v1":
        return (str(row.get("dataset_name", dataset_name)), str(source["config_name"]),
                str(source.get("variant_id") or ""), str(source.get("producer_node") or ""))
    return str(row.get("dataset_name", dataset_name)), str(row.get("config_name", "")), "", ""


def _projection_identity(row: dict[str, Any]) -> tuple[str, str, str, str, str, str, str] | None:
    """Return the artifact-owning DAG identity of one projected prediction."""
    dataset_name = str(row.get("dataset_name") or "")
    model_name = str(row.get("model_name") or "")
    branch_id = str(row.get("branch_id") or "")
    branch_name = str(row.get("branch_name") or "")
    identity = (
        *_projection_group(row, dataset_name),
        model_name,
        branch_id,
        branch_name,
    )
    return identity if any(identity) else None


def _find_row(result: RunResult, identifier: str) -> dict[str, Any] | None:
    """Return a row of ``predictions``, or the row that scores all groups of a branch together."""
    row = result.predictions.get_prediction_by_id(identifier, load_arrays=False)
    if row is None and result._ranked_predictions is not None:
        row = result._ranked_predictions.get_prediction_by_id(identifier, load_arrays=False)
    return row


def _artifact_identity(result: RunResult, row: dict[str, Any]) -> tuple[str, str, str, str, str, str, str] | None:
    """Return the identity of the file that holds the model of a row.

    A branch without a merge exports the models of all its groups in one file, so its rows differ by group only.
    """
    identity = _projection_identity(row)
    if identity is None or result._ranked_predictions is None:
        return identity
    dataset, config, variant, _, model, _, _ = identity
    return dataset, config, variant, "", model, "", ""


def _validate_leaf_export_selection(
    result: RunResult,
    source: dict[str, Any] | None,
    chain_id: str | None,
) -> None:
    """Refuse a selector that does not identify the leaf's captured refit artifact."""
    if source is None and chain_id is None:
        return

    canonical = result.best
    canonical_identity = _artifact_identity(result, canonical)
    if canonical_identity is None:
        raise DagMlExportRefusal(
            "batch export",
            "the selected leaf has no unambiguous native artifact identity",
            mitigation="Select an exportable refit row with its prediction id",
        )

    requested_identities: list[tuple[str, str, str, str, str, str, str]] = []
    if source is not None:
        identifier = source.get("id") or source.get("prediction_id")
        resolved = _find_row(result, identifier) if identifier else None
        identity = _artifact_identity(result, resolved) if resolved is not None else None
        if identity is None:
            raise DagMlExportRefusal(
                "batch export",
                "source does not resolve to one native prediction in the selected leaf",
                mitigation="Pass a prediction row returned by this batch result",
            )
        requested_identities.append(identity)
    if chain_id is not None:
        chain_rows = result.predictions.filter_predictions(chain_id=chain_id, load_arrays=False)
        identities = {_artifact_identity(result, row) for row in chain_rows}
        if not chain_rows or None in identities or len(identities) != 1:
            raise DagMlExportRefusal(
                "batch export",
                "chain_id does not resolve to one native artifact identity in the selected leaf",
                mitigation="Pass the prediction id of the exportable refit row",
            )
        requested_identities.extend(identity for identity in identities if identity is not None)

    if any(identity != canonical_identity for identity in requested_identities):
        raise DagMlExportRefusal(
            "batch export",
            "the requested prediction does not own the leaf's captured refit artifact",
            mitigation="Export the selected refit winner or retrain the requested variant explicitly",
        )

    artifact_variants = {
        str(artifact.get("artifact_id")).split(":nirs4all:refit:", 1)[1]
        for artifact in result._dagml_refit_artifacts
        if ":nirs4all:refit:" in str(artifact.get("artifact_id"))
    }
    if canonical_identity[2] and artifact_variants and artifact_variants != {canonical_identity[2]}:
        raise DagMlExportRefusal(
            "batch export",
            "the canonical prediction identity does not match the captured refit artifact",
            mitigation="Rerun training to produce a consistent native result",
        )


def _is_unsplit(result: RunResult) -> bool:
    """Tell whether a run trained its models without any validation score."""
    return any(info.get("execution_profile") == "full_train" for info in result.per_dataset.values())


def _warn_about_unsplit(results: list[RunResult]) -> None:
    """Name the pipelines that cannot be compared with the cross-validated ones."""
    names = sorted({row["config_name"] for result in results if _is_unsplit(result) for row in result.predictions.filter_predictions(load_arrays=False)})
    if names and not all(map(_is_unsplit, results)):
        warnings.warn(
            f"Not ranked, because they have no splitter: {', '.join(names)}. The best model is chosen among the pipelines with a validation score.",
            UserWarning, stacklevel=2,
        )


def _ranked_on_the_same_rows(results: list[RunResult]) -> list[RunResult]:
    """Leave out of the ranking a pipeline that could not predict every row that another one predicts in cross-validation."""
    unscored = [{name: frozenset(info.get("unscored_rows", ())) for name, info in result.per_dataset.items()} for result in results]
    fewest: dict[str, frozenset[int]] = {}
    for rows in unscored:
        for name, missing in rows.items():
            fewest[name] = min(fewest.get(name, missing), missing, key=len)
    ranked, left_out = [], []
    for result, rows in zip(results, unscored, strict=True):
        if all(missing == fewest[name] for name, missing in rows.items()):
            ranked.append(result)
        else:
            left_out.append((result, rows))
    if left_out:
        names = "; ".join(sorted(
            f"{result.predictions.filter_predictions(load_arrays=False)[0]['config_name']} (no prediction for {max(map(len, rows.values()))} training rows)" for result, rows in left_out
        ))
        warnings.warn(
            f"Not ranked, because their scores leave out rows that the other pipelines predict: {names}. "
            "The best model is chosen among the pipelines with a score on the same rows. Run a pipeline alone to use its model.",
            UserWarning, stacklevel=2,
        )
    return ranked


class DagMLBatchResult(RunResult):
    """A normal result view whose child runs retain their own artifact identities."""

    _dagml_selection_decision: dict[str, Any]
    _dagml_selected_run: RunResult
    _dagml_checkpoint_score_sets: list[dict[str, Any] | None]
    unranked: bool = False

    def __init__(self, results: list[RunResult], failed_recipes: list[dict[str, Any]] | None = None) -> None:
        self._batch_results = tuple(results)
        self._failed_recipes = failed_recipes or []
        predictions = Predictions()
        per_dataset: dict[str, Any] = {}
        for result in results:
            predictions.merge_predictions(result.predictions)
            for name, info in result.per_dataset.items():
                if name not in per_dataset:
                    per_dataset[name] = {**info, "runs": [info]}
                    if isinstance(info.get("run_predictions"), Predictions):
                        per_dataset[name]["run_predictions"] = Predictions()
                        per_dataset[name]["run_predictions"].merge_predictions(info["run_predictions"])
                else:
                    aggregate = per_dataset[name]
                    aggregate["runs"].append(info)
                    if aggregate.get("engine") != info.get("engine"):
                        aggregate["engine"] = "mixed"
                    if isinstance(info.get("run_predictions"), Predictions) and isinstance(aggregate.get("run_predictions"), Predictions):
                        aggregate["run_predictions"].merge_predictions(info["run_predictions"])
        super().__init__(predictions=predictions, per_dataset=per_dataset)
        ranked = _ranked_on_the_same_rows([result for result in results if not _is_unsplit(result)])
        ranked += [result for result in results if _is_unsplit(result)]
        if len(ranked) < len(results) or any(result._ranked_predictions is not None for result in results):
            self._ranked_predictions = Predictions()
            for result in ranked:
                self._ranked_predictions.merge_predictions(result._ranked_predictions or result.predictions)

    @property
    def failed_variants(self) -> list[dict[str, Any]]:
        """The recipes of the list that failed in cross-validation, then the failed variants of the others."""
        return self._failed_recipes + [row for result in self._batch_results for row in result.failed_variants]

    @property
    def runs(self) -> tuple[RunResult, ...]:
        """Individual results in pipeline-major, dataset-minor execution order."""
        return self._batch_results

    @property
    def cv_best(self) -> dict[str, Any]:
        """Use the core's CV winner when this batch is a generated campaign."""
        if self.unranked:
            return {}
        selected = getattr(self, "_dagml_selected_run", None)
        return selected.cv_best if selected is not None else super().cv_best

    @property
    def best_final(self) -> dict[str, Any]:
        """Never rerank generated refits on their held-out test scores."""
        if self.unranked:
            return {}
        selected: RunResult | None = getattr(self, "_dagml_selected_run", None)
        if selected is not None:
            return selected.best_final
        # A terminal is defined within a sequence, never across independent
        # runs. Without CV, picking between them would rank on test aliases.
        if len(self.runs) > 1 and any(map(_is_unsplit, self.runs)):
            self._validate_cv_target_contexts()
            ranked = cast(list[dict[str, Any]], self._refit_predictions().top(n=1, score_scope="refit"))
            return ranked[0] if ranked and ranked[0].get("refit_context") != "full_train" else {}
        winner = self.cv_best
        run = next((run for run in self.runs if winner and _find_row(run, winner["id"]) is not None), None)
        if run is not None and not run.predictions.filter_predictions(fold_id="final", load_arrays=False):
            return {}  # The best pipeline has no final row. ``best`` is then its validation row, not a model of another pipeline.
        return super().best_final

    def _source_run(self, source: dict[str, Any] | None, chain_id: str | None = None) -> RunResult:
        if self.unranked and source is None and chain_id is None:
            raise ValueError("Independent outputs require an explicit source or retained chain_id")
        selected = self.best if source is None else source
        identifier = selected.get("id") or selected.get("prediction_id")
        if chain_id is not None:
            matches = [result for result in self.runs if result.predictions.filter_predictions(chain_id=chain_id)]
        elif identifier:
            matches = [result for result in self.runs if _find_row(result, identifier) is not None]
        else:
            partition = "test" if self.predictions.filter_predictions(fold_id="final", partition="test", load_arrays=False) else "train"
            choice = f"result.top(dataset_name={next(iter(self.per_dataset))!r}, rank_partition={partition!r})"
            raise ValueError(
                "Cannot identify the source run for this batch export: without a splitter, no model is chosen between several models or datasets. "
                f"Read the scores of one dataset with {choice}, and export a row with result.export(path, source=row)"
            )
        if len(matches) != 1:
            raise ValueError("Batch export must identify exactly one source run")
        if any(info.get("output_role") == "checkpoint" for info in matches[0].per_dataset.values()):
            raise ValueError("An intermediate checkpoint has no exportable REFIT")
        return matches[0]

    def export(
        self, output_path: str | Path, format: str = "n4a", source: dict[str, Any] | None = None,
        chain_id: str | None = None, *, compatibility: str | None = None,
    ) -> Path:
        """Export from the selected child's actual artifacts, never refit a batch."""
        selected = self._source_run(source, chain_id)
        if isinstance(selected, DagMLBatchResult):
            return selected.export(
                output_path,
                format,
                source,
                chain_id,
                compatibility=compatibility,
            )
        if chain_id is not None and selected._workspace_path is not None:
            return selected.export(output_path, format, source=source, chain_id=chain_id, compatibility=compatibility)
        _validate_leaf_export_selection(selected, source, chain_id)
        return selected.export(output_path, format, compatibility=compatibility)

    def export_model(
        self, output_path: str | Path, source: dict[str, Any] | None = None,
        format: str | None = None, fold: int | None = None, *, compatibility: str | None = None,
    ) -> Path:
        """Delegate lightweight export to the uniquely selected child result."""
        selected = self._source_run(source)
        if isinstance(selected, DagMLBatchResult):
            return selected.export_model(
                output_path,
                source,
                format,
                fold,
                compatibility=compatibility,
            )
        _validate_leaf_export_selection(selected, source, None)
        return selected.export_model(output_path, format=format, fold=fold, compatibility=compatibility)

    def close(self) -> None:
        """Release every child resource; session-owned resources remain shared."""
        for result in self._batch_results:
            result.close()


def _failure_text(failure: BaseException) -> str:
    """Return the type and the last line of an error. The error of a native run starts with its traceback."""
    if isinstance(failure, Exception) and is_operator_failure(failure):
        return str(cast(Any, failure).context["error"])
    return f"{type(failure).__name__}: {(str(failure).strip().splitlines() or [''])[-1][:500]}"


def _store_failed_run(attempt: dict[str, Any], pipeline: Any, options: dict[str, Any], failure: Exception, *, left_out: bool = False) -> None:
    """List a run that stored nothing as failed, with its recipe and its error. ``left_out`` marks one recipe of a list that went on."""
    from nirs4all.api.run import _is_single_pipeline, _normalize_to_list
    from nirs4all.pipeline.config.component_serialization import serialize_component
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs
    from nirs4all.pipeline.random_state import run_seed
    from nirs4all.workspace.store import WorkspaceStore

    try:
        recipes = [
            serialize_component(steps.original_template if isinstance(steps, PipelineConfigs)
                                else PipelineConfigs._load_steps(str(steps) if isinstance(steps, Path) else steps))
            for steps in _normalize_to_list(pipeline, _is_single_pipeline)
        ]
        config = {"engine": "dag-ml", "pipeline": recipes[0] if len(recipes) == 1 else recipes, "random_state": run_seed(options.get("random_state")),
                  **({"left_out": True} if left_out else {}), **({"project_id": options["project"]} if options.get("project") is not None else {})}
        with WorkspaceStore(attempt["path"]) as store:
            run_id = store.begin_run(options.get("name", ""), config, [{"name": attempt["dataset"]}], created_at=attempt["started_at"])
            store.fail_run(run_id, _failure_text(failure))
    except Exception as exc:  # The error of the training is the one to report.
        failure.add_note(f"The workspace does not list this failed run: {exc}")


def _record_failure(function: Callable[..., RunResult]) -> Callable[..., RunResult]:
    """Store a failed run when no part of it reached the workspace, then raise its error unchanged."""

    @functools.wraps(function)
    def wrapper(pipeline: Any, dataset: Any, **options: Any) -> RunResult:
        if RUN_ATTEMPT.get() is not None:  # One of several models: the whole run decides.
            return function(pipeline, dataset, **options)
        attempt: dict[str, Any] = {"started_at": datetime.now(UTC)}
        token = RUN_ATTEMPT.set(attempt)
        try:
            return function(pipeline, dataset, **options)
        except Exception as exc:
            # A cancelled run and a recipe that is refused before the training are no failed training.
            other = (DagRunCancelled, NativeWorkspacePublicationError, DagMlUnavailable, NotImplementedError)
            if "path" in attempt and "stored" not in attempt and not isinstance(exc, other):
                _store_failed_run(attempt, pipeline, options, exc)
            raise
        finally:
            RUN_ATTEMPT.reset(token)

    return wrapper


def _mark_incomplete(results: list[RunResult], failure: BaseException) -> None:
    """Tell the workspace that the stored models of a pipeline do not include its failed model."""
    from nirs4all.workspace.store import WorkspaceStore

    leaves = [leaf for result in results for leaf in (result._batch_results if isinstance(result, DagMLBatchResult) else [result])]
    stored = [metadata for leaf in leaves for metadata in leaf.per_dataset.values() if "workspace_id" in metadata]
    if not stored:
        return
    try:
        with WorkspaceStore(stored[0]["workspace_path"]) as store:
            store.mark_incomplete([metadata.get("native_run_id", metadata["run_id"]) for metadata in stored],
                                  f"Another model of the same pipeline failed: {_failure_text(failure)}")
    except (RuntimeError, ValueError, OSError) as exc:
        failure.add_note(f"The workspace still lists the earlier models of this pipeline as completed: {exc}")


@_record_failure
def run_dagml_public(pipeline: Any, dataset: Any, *, _model_steps: tuple[int, ...] | None = None, **options: Any) -> RunResult:
    """Apply the public cartesian-product semantics using only DAG child runs.

    Reuse the public distinction between a nested step and a pipeline batch.
    No exception is retried, no estimator is fitted here, and no
    synthetic ScoreSet combines independently identified DAG runs.
    A recipe that fails in cross-validation is left out, if another one works for the same dataset.
    """
    from nirs4all.api.run import _is_single_dataset, _is_single_pipeline, _normalize_to_list
    from nirs4all.data.config import DatasetConfigs

    from .run_backend import run_via_dagml

    if isinstance(pipeline, (tuple, np.ndarray)):
        pipeline = list(pipeline)

    def run_child(single_pipeline: Any, single_dataset: Any, child_options: dict[str, Any]) -> RunResult:
        from nirs4all.pipeline.config.component_serialization import deserialize_component

        from .dataset import _materialize_dataset
        from .independent_outputs import independent_outputs, run_outputs
        from .run_backend import _normalize_public_pipeline_input
        from .sequential_models import sequential_model_checkpoints, share_model_folds

        runtime = deserialize_component(_normalize_public_pipeline_input(single_pipeline))
        outputs = independent_outputs(runtime)
        if outputs:
            if outputs[0].branch_id is not None:
                child_options = {**child_options, "_several_candidates": True}
            return run_outputs(outputs, runtime, single_dataset, child_options)
        successive = sequential_model_checkpoints(runtime)
        if successive is None:
            return run_via_dagml(single_pipeline, single_dataset, **child_options)
        spectro = _materialize_dataset(single_dataset)
        # The seed of the run also fixes the folds of an unseeded splitter.
        seed_run(child_options.get("random_state"))
        # A request-local FoldSet is resolved once before any child executes.
        # Recursion only expands the now single-model requests, never retries.
        children = share_model_folds([steps for _, steps in successive], spectro)
        return run_dagml_public(children, spectro, _model_steps=tuple(index for index, _ in successive), **child_options)

    pipelines = _normalize_to_list(pipeline, _is_single_pipeline)
    datasets = list(_normalize_to_list(dataset, _is_single_dataset))
    if isinstance(dataset, DatasetConfigs) and len(dataset.configs) > 1:
        datasets = dataset.get_datasets()
    from nirs4all.pipeline.config.component_serialization import deserialize_component
    from nirs4all.pipeline.config.pipeline_config import PipelineConfigs

    from .full_train_variants import expand_full_train_variants
    from .steps import _is_split_step

    def residual_has_choices(steps: list[Any]) -> bool:
        """Recognize generators inside the two residual operators before lowering."""
        from nirs4all.operators.models.residual import ResidualModel

        for step in steps:
            if not isinstance(step, dict):
                continue
            residual = step.get("residual", step.get("model"))
            if isinstance(residual, ResidualModel):
                operands = (residual.base, residual.learner)
            elif "residual" in step and isinstance(residual, dict):
                operands = (residual.get("base"), residual.get("learner"))
            else:
                continue
            if any(PipelineConfigs._has_gen_keys(operand) for operand in operands):
                return True
        return False

    dataset_indices = list(range(len(datasets)))
    pipeline_entries: list[tuple[Any, str, str | None, int | None, list[int]]] = []
    residual_choice_campaign = False
    # The error of declared validation rows cannot be compared with the error of folds: the folds then choose.
    folds_choose = len(pipelines) > 1 and any(
        isinstance(steps, list) and any(_is_split_step(step) for step in steps) for steps in map(deserialize_component, pipelines)
    )
    for index, single_pipeline in enumerate(pipelines):
        model_step = _model_steps[index] if _model_steps is not None else None
        base_name = options.get("name", "")
        pipeline_name = f"{base_name}_p{index}" if base_name else f"pipeline_{index}" if len(pipelines) > 1 else base_name
        runtime_steps = deserialize_component(single_pipeline)
        variants = []
        has_residual_choices = isinstance(runtime_steps, list) and residual_has_choices(runtime_steps)
        if has_residual_choices:
            residual_choice_campaign = True
        indices = dataset_indices
        unsplit_sweep = isinstance(runtime_steps, list) and PipelineConfigs._has_gen_keys(runtime_steps) and not any(_is_split_step(step) for step in runtime_steps)
        if unsplit_sweep and not has_residual_choices:
            # A declared validation set, or folds attached to the dataset, turn an otherwise unsplit sweep into
            # one owner selection. Decide per dataset before drawing variants.
            from nirs4all.data.dataset import SpectroDataset

            from .dataset import _materialize_dataset
            from .folds import validation_holdout_conflict
            from .target_capture import with_measured_targets

            declared_holdouts = []
            for position, supplied in enumerate(datasets):
                materialized = supplied if isinstance(supplied, SpectroDataset) else _materialize_dataset(supplied)
                datasets[position] = materialized
                if any(val for _, val in materialized.folds) or (
                    materialized.index_column("sample", {"partition": "val"}) and not folds_choose
                    and validation_holdout_conflict(runtime_steps, with_measured_targets(materialized, runtime_steps)) is None
                ):
                    declared_holdouts.append(position)
            if declared_holdouts:
                pipeline_entries.append((single_pipeline, pipeline_name, None, model_step, declared_holdouts))
                indices = [position for position in indices if position not in declared_holdouts]
                if not indices:
                    continue
        if has_residual_choices or unsplit_sweep:
            variants = expand_full_train_variants(
                runtime_steps, name=pipeline_name, random_state=options.get("random_state"), expand_native_grids=not has_residual_choices,
            )
        if variants:
            pipeline_entries.extend((steps, pipeline_name, variant_name, model_step, indices) for steps, variant_name in variants)
        else:
            pipeline_entries.append((single_pipeline, pipeline_name, None, model_step, indices))
    from .progress import execution_progress

    observer = execution_progress()
    if observer is not None:
        # Each model checkpoint of a sequence is its own native dispatch; announce them so the percentage spans all.
        from .sequential_models import sequential_model_pipelines

        try:
            dispatches = sum(len(sequential_model_pipelines(deserialize_component(entry)) or [[]]) * len(group) for entry, _, _, _, group in pipeline_entries)
        except Exception:
            # Counting is telemetry; the child run reports any genuine pipeline error itself.
            dispatches = 0
        if dispatches:
            observer.plan_dispatches(dispatches)
    if len(pipeline_entries) == len(datasets) == 1 and not residual_choice_campaign:
        entry, _, resolved_name, model_step, _ = pipeline_entries[0]
        if model_step is not None:
            options["_model_step"] = model_step
        if resolved_name is not None:
            options = {**options, "resolved_config_name": resolved_name}
        return run_child(entry, datasets[0], options)
    if not pipelines or not datasets:
        raise ValueError("A batch requires at least one pipeline and one dataset")
    results: list[RunResult] = []
    failures: list[tuple[int, Exception, dict[str, Any], tuple[Any, ...]]] = []
    recipe = uuid4().hex
    scratch_root = Path(options["workdir"]) / f"batch-{uuid4().hex}" if options.get("workdir") is not None else None
    try:
        for index, (single_pipeline, pipeline_name, resolved_config_name, model_step, indices) in enumerate(pipeline_entries):
            for dataset_index in indices:
                single_dataset = datasets[dataset_index]
                child_options = {**options, "name": pipeline_name}
                if folds_choose:
                    child_options["_folds_choose"] = True
                if model_step is not None:
                    child_options["_model_step"] = model_step
                if _model_steps is not None:
                    child_options["_recipe_part"] = {"recipe": recipe, "last": index == len(pipeline_entries) - 1}
                if resolved_config_name is not None:
                    child_options["resolved_config_name"] = resolved_config_name
                candidates_of_dataset = sum(dataset_index in group for *_, group in pipeline_entries)
                if candidates_of_dataset > 1:
                    child_options["_several_candidates"] = True
                if scratch_root is not None:
                    child_options["workdir"] = scratch_root / f"pipeline-{index}-dataset-{dataset_index}"
                try:
                    results.append(run_child(single_pipeline, single_dataset, child_options))
                except Exception as error:
                    if _model_steps is not None:
                        raise
                    label = resolved_config_name or pipeline_name
                    row = failed_variant(error, label, {"recipe": {"label": label, "value": index}})
                    failures.append((dataset_index, error, row, ({**(RUN_ATTEMPT.get() or {})}, single_pipeline, child_options, error)))
                    of_dataset = [failure for position, failure, *_ in failures if position == dataset_index]
                    if len(of_dataset) == candidates_of_dataset:
                        raise of_dataset[0] from of_dataset[0].__cause__
        for *_, failure in failures:
            if "path" in failure[0]:
                _store_failed_run(*failure, left_out=True)
        failed_recipes = [row for _, _, row, _ in failures]
        if failed_recipes:
            warn_failed([(row["variant_id"], row["error"]) for row in failed_recipes], len(results), "recipes")
        aggregate = DagMLBatchResult(results, failed_recipes)
        _warn_about_unsplit(results)
        if residual_choice_campaign and len(pipelines) == len(datasets) == 1 and len(results) > 1:
            import dag_ml

            candidates = [
                {"candidate_id": str(index), "metrics": {"rmse": result.cv_best_score}}
                for index, result in enumerate(results)
            ]
            decision = dag_ml.select_candidate(
                {"id": "residual-operator-choice", "metric": {"name": "rmse", "objective": "minimize"},
                 "evaluation_scope": "oof", "require_finite": True},
                candidates,
            )
            aggregate._dagml_selection_decision = decision
            aggregate._dagml_selected_run = results[int(decision["selected_candidate_id"])]
        if options.get("session") is not None:
            # Keep the logical batch as the Session's result, not whichever
            # child happened to execute last. Individual histories remain exact.
            options["session"]._last_result = aggregate
        return aggregate
    except BaseException as exc:
        if _model_steps is not None:
            _mark_incomplete(results, exc)
        for result in results:
            result.close()
        raise
