"""Test-only fold planning for the historical Python executor."""

from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import numpy as np

from nirs4all.controllers.controller import OperatorController
from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.predictions import Predictions
from nirs4all.data.types import Layout
from nirs4all.pipeline.config.context import ExecutionContext, ExecutionPhase, RuntimeContext
from nirs4all.pipeline.dagml.errors import DagMlUnsupported
from nirs4all.pipeline.dagml.run_paths import (
    _branch_filter_from_spec,
    _clone_operator_instance,
    _dataset_y_rows,
    _separation_preproc_steps_for_branch,
)
from nirs4all.pipeline.execution.fitted import prepare_fitted_input
from nirs4all.pipeline.execution.preprocessing import PreprocessingReplay, feature_step
from nirs4all.pipeline.execution.result import StepResult
from nirs4all.pipeline.execution.step_artifacts import process_step_artifacts, unpack_step_artifact
from nirs4all.pipeline.steps.parser import ParsedStep, StepType
from nirs4all.pipeline.steps.step_runner import StepRunner
from tests._legacy_router import LegacyControllerRouter


@dataclass
class FoldPreprocessing:
    """Keep raw features and stage specifications until a fold is fitted."""

    dataset: SpectroDataset
    replay: PreprocessingReplay
    phase: ExecutionPhase = ExecutionPhase.CV
    branches: list[tuple[int, "FoldPreprocessing | None"]] = field(default_factory=list)

    @classmethod
    def capture(cls, dataset: SpectroDataset, context: ExecutionContext) -> "FoldPreprocessing":
        return cls(deepcopy(dataset), PreprocessingReplay.capture(dataset, context))

    def raw_features(self, ids: Any, layout: str = "2d") -> np.ndarray:
        # Rows routed by a tag or metadata have no X-only replay. Carry their
        # identity through slicing, including the later fold-average predictions.
        if self.replay.requires_routing:
            return np.asarray(ids, dtype=np.intp).reshape(-1, 1)
        # Exact child IDs must address their own rows, rather than select all
        # siblings through the base-keyed sample selector.
        return np.asarray(self.dataset._feature_accessor.x_rows(list(ids), cast(Layout, layout)))

    def training_rows(self, local: SpectroDataset, train_ids: np.ndarray, X: np.ndarray, y: np.ndarray, layout: Layout) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Retain the requested order, then append only children created inside this fold."""
        active = local._indexer.x_indices({"partition": "train"})
        keep = np.isin(train_ids, active)
        ids = train_ids[keep]
        features, targets = X[keep], y[keep]
        children = active[~np.isin(active, train_ids)]
        if len(children):
            parents = local._indexer.get_origins_for_samples(children.tolist())
            positions = {row: i for i, row in enumerate(train_ids)}
            targets = np.concatenate((targets, y[[positions[parent] for parent in parents]]))
            features = np.concatenate((features, local._feature_accessor.x_rows(children.tolist(), layout)))
            ids = np.concatenate((ids, children))
        return keep, ids, features, targets

    def prepare_fold(self, dataset: SpectroDataset, model_context: ExecutionContext, train_ids: Any) -> PreprocessingReplay:
        return self.fit_fold(dataset, model_context, train_ids)[0]

    def fit_fold(self, dataset: SpectroDataset, model_context: ExecutionContext, train_ids: Any) -> tuple[PreprocessingReplay, SpectroDataset]:
        """Return the fitted replay and the transient fold data for Methods fit inputs."""
        from nirs4all.pipeline.storage.artifacts.artifact_registry import ArtifactRegistry

        # Only the features rewind. Keep the execution index, targets, metadata
        # and splitter state together, including the original folds during refit.
        local = deepcopy(dataset, {id(dataset._features): deepcopy(self.dataset._features)})
        keep = {int(i) for i in train_ids}
        training = local._indexer.x_indices({"partition": "train"})
        local._indexer.mark_excluded([int(i) for i in training if i not in keep],
                                    reason="cv_validation", cascade_to_augmented=False)
        replay = deepcopy(self.replay)
        replay.context.selector.layout = model_context.selector.layout
        if "_current_source_idx" in model_context.custom:
            replay.context.custom["_current_source_idx"] = model_context.custom["_current_source_idx"]
        for width, branch in self.branches:
            fitted = None
            if branch is not None:
                fitted, _ = branch.fit_fold(dataset, model_context.with_layout("2d"), train_ids)
            replay.branches.append((width, fitted))
        replay.apply_branches(local)
        context = replay.context.copy()
        context.state.mode = "train"
        context.state.y_processing = model_context.state.y_processing
        runner = StepRunner(mode="train", verbose=0, show_spinner=False)
        with TemporaryDirectory(prefix="nirs4all-cv-preprocessing-") as directory:
            registry = ArtifactRegistry(Path(directory), local.name, pipeline_id="cv_preprocessing")
            runtime: Any = RuntimeContext(step_runner=runner, artifact_registry=registry, phase=self.phase,
                                     pipeline_id="cv_preprocessing", pipeline_uid="cv_preprocessing", save_charts=False)
            runtime._cv_fitting = True
            steps = replay.steps
            replay.steps = []
            for index, step in steps:
                if isinstance(step, dict) and "branch" in step:
                    from nirs4all.pipeline.config.component_serialization import deserialize_component

                    # Reassemble the full input by identity. The unmasked view supplies
                    # evaluation rows, while only the fit pool contributes learned state.
                    criterion = deserialize_component(step)["branch"]
                    source = deepcopy(self.dataset, {id(self.dataset._features): local._features})
                    rows = source.index_column("sample", {})
                    features, _ = _separation_preproc_train_test_matrices(
                        [spec for _, spec in steps], source, criterion=criterion, steps=criterion["steps"],
                        train_pool=rows, test_pool=[], fit_pool=local._indexer.x_indices({"partition": "train"}).tolist(),
                    )
                    local.add_merged_features(features, "separation")
                    continue
                if isinstance(step, dict) and "tag" in step and any(isinstance(spec, dict) and "branch" in spec for _, spec in steps):
                    continue
                runtime.step_number = index
                runtime.reset_processing_counter()
                context = context.with_step_number(index)
                result = runner.execute(step, local, context, runtime)
                context = result.updated_context
                # Training-only row operations must never run during inference.
                if isinstance(step, dict) and ("sample_augmentation" in step or "exclude" in step or "tag" in step):
                    continue
                process_step_artifacts(
                    result.artifacts, step_number=index, save_artifacts=True, runtime_context=runtime, context=context,
                )
                records = registry.get_artifacts_for_step("cv_preprocessing", index)
                values = []
                for record in records:
                    obj = registry.load_artifact(record)
                    value = unpack_step_artifact(record.custom_name or record.artifact_id, obj)
                    values.append(value)
                    key = (index, record.source_index or 0)
                    replay.source_artifacts.setdefault(key, []).append(value)
                if isinstance(step, dict) and "y_processing" in step:
                    replay.target_transforms.extend(op for _, op in values)
                else:
                    replay.steps.append((index, step))
                    replay.artifacts[index] = values
        if replay.requires_routing:
            replay.routed_features = np.asarray(local.x_rows(rows, layout=cast(Layout, replay.context.selector.layout or "2d")))
        return replay, local


def observe_feature_step(step: Any, dataset: SpectroDataset, context: ExecutionContext, runtime: Any) -> bool:
    """Capture stages even inside branches; return whether replay owns this stage."""
    if runtime is None or getattr(runtime, "_cv_fitting", False):
        return False
    is_feature, learned = feature_step(step)
    plan = context.custom.get("cv_preprocessing")
    if plan is not None and isinstance(step, dict) and "merge" in step and plan.replay.steps:
        previous = plan.replay.steps[-1][1]
        if isinstance(previous, dict) and "branch" in previous:
            if step["merge"] != "concat":
                raise ValueError("Fold-local separation preprocessing requires a concat merge")
            return True
    if isinstance(step, dict) and "merge_sources" in step and context.custom.get("_current_source_idx") is not None and plan is not None:
        raise ValueError("Fold-local by_source branch routing is unsupported with merge_sources; use a branch concat merge.")
    if not is_feature or context.custom.get("in_source_branch_mode") and isinstance(step, dict) and "merge" in step:
        return False
    if context.state.mode in ("predict", "explain"):
        bounds = context.custom.get("cv_replay_bounds")
        return bool(bounds and bounds[0] <= runtime.step_number <= bounds[1])
    if context.metadata.augment_sample or getattr(runtime, "_cv_container", False):
        return False
    if isinstance(step, dict) and "y_processing" in step and not learned and not (plan and any(
        isinstance(spec, dict) and "y_processing" in spec for _, spec in plan.replay.steps
    )):
        # A fixed target mapping can establish the task before training.
        return False
    if plan is None:
        if not learned:
            return False
        plan = FoldPreprocessing.capture(dataset, context)
        plan.phase = runtime.phase
        plan.replay.input_step = runtime.step_number
        context.custom["cv_preprocessing"] = plan
    if isinstance(step, dict) and "tag" in step:
        from nirs4all.controllers.data.tag import TagController

        # Expose the declared columns. Values belong to individual folds.
        for name, _ in TagController()._parse_taggers(step["tag"]):
            if not dataset._indexer._store.has_tag_column(name):
                dataset.add_tag(name, dtype="bool")
    if isinstance(step, dict) and "branch" in step:
        plan.replay.requires_routing = True
    plan.replay.steps.append((len(plan.replay.steps) + 1, step))
    return True


def _filter_y_arg(values: np.ndarray) -> np.ndarray:
    """SampleFilter y argument in the same flattened form used by tag/exclude helpers."""
    return values.flatten() if values.ndim > 1 else values


def _tag_branch_values(pipeline: list[Any], spectro: Any, key: str, fit_pool: list[int]) -> dict[int, str]:
    """Compute the boolean tag values produced by the matching top-level tag step."""
    from nirs4all.pipeline.dagml.steps import _taggers_from_step

    taggers = [
        (tag_name, filter_obj)
        for step in pipeline
        for tag_name, filter_obj in (_taggers_from_step(step) or [])
        if tag_name == key
    ]
    if len(taggers) != 1:
        raise DagMlUnsupported(
            f"by_tag preprocessing concat requires exactly one top-level tag step named {key!r}"
        )

    sample_ints = [int(sample_int) for sample_int in spectro.index_column("sample", {})]
    if not sample_ints:
        return {}
    _tag_name, filter_obj = taggers[0]
    filter_obj = _clone_operator_instance(filter_obj)
    x_rows = np.asarray(spectro.x_rows(sample_ints, layout="2d"))
    y_rows = _filter_y_arg(_dataset_y_rows(spectro, sample_ints))
    filter_obj.fit(np.asarray(spectro.x_rows(fit_pool, layout="2d")), _filter_y_arg(_dataset_y_rows(spectro, fit_pool)))
    mask = np.asarray(filter_obj.get_mask(x_rows, y_rows), dtype=bool)
    if mask.shape[0] != len(sample_ints):
        raise ValueError(f"tag filter {filter_obj.__class__.__name__} returned {mask.shape[0]} masks for {len(sample_ints)} samples")
    return {sample_int: str(bool(not keep)) for sample_int, keep in zip(sample_ints, mask, strict=True)}


def _filter_branch_values(criterion: dict[str, Any], spectro: Any, train_pool: list[int]) -> dict[int, str]:
    """Compute ``passing``/``failing`` values for a ``by_filter`` branch criterion."""
    names = criterion.get("names", ["passing", "failing"])
    if not isinstance(names, list | tuple) or len(names) != 2:
        raise DagMlUnsupported("by_filter preprocessing concat requires exactly two branch names")
    filter_obj = _branch_filter_from_spec(criterion["by_filter"])
    x_train = np.asarray(spectro.x_rows(train_pool, layout="2d"))
    y_train = _filter_y_arg(_dataset_y_rows(spectro, train_pool))
    filter_obj.fit(x_train, y_train)

    sample_ints = [int(sample_int) for sample_int in spectro.index_column("sample", {})]
    if not sample_ints:
        return {}
    x_rows = np.asarray(spectro.x_rows(sample_ints, layout="2d"))
    y_rows = _filter_y_arg(_dataset_y_rows(spectro, sample_ints))
    mask = np.asarray(filter_obj.get_mask(x_rows, y_rows), dtype=bool)
    if mask.shape[0] != len(sample_ints):
        raise ValueError(f"branch filter {filter_obj.__class__.__name__} returned {mask.shape[0]} masks for {len(sample_ints)} samples")
    passing, failing = str(names[0]), str(names[1])
    return {sample_int: passing if keep else failing for sample_int, keep in zip(sample_ints, mask, strict=True)}


def _separation_branch_values(
    pipeline: list[Any],
    spectro: Any,
    criterion: dict[str, Any],
    train_pool: list[int],
) -> dict[int, str]:
    """Branch-name value for every sample under a supported separation criterion."""
    sample_ints = [int(sample_int) for sample_int in spectro.index_column("sample", {})]
    if "by_metadata" in criterion:
        key = str(criterion["by_metadata"])
        values = spectro.metadata_column(key, {})
        return {sample_int: str(value) for sample_int, value in zip(sample_ints, values, strict=True)}
    if "by_tag" in criterion:
        return _tag_branch_values(pipeline, spectro, str(criterion["by_tag"]), train_pool)
    if "by_filter" in criterion:
        return _filter_branch_values(criterion, spectro, train_pool)
    raise DagMlUnsupported("separation preprocessing concat requires by_metadata, by_tag, or by_filter")


def _assign_separation_rows(
    out: np.ndarray | None,
    assigned_rows: set[int],
    sample_pool: list[int],
    row_samples: list[int],
    current_rows: np.ndarray,
) -> np.ndarray:
    """Assign branch-projected rows into a pool-shaped matrix."""
    if not sample_pool:
        if out is not None:
            return out
        return np.empty((0, current_rows.shape[1]), dtype=current_rows.dtype)
    if out is None:
        out = np.empty((len(sample_pool), current_rows.shape[1]), dtype=current_rows.dtype)
    elif out.shape[1] != current_rows.shape[1]:
        raise DagMlUnsupported("separation preprocessing branches must produce the same feature width")
    row_of = {sample_int: row for row, sample_int in enumerate(sample_pool)}
    for position, sample_int in enumerate(row_samples):
        out[row_of[int(sample_int)], :] = current_rows[position]
        assigned_rows.add(row_of[int(sample_int)])
    return out


def _assert_separation_rows_complete(out: np.ndarray | None, assigned_rows: set[int], sample_pool: list[int], width: int) -> np.ndarray:
    """Return a complete pool-shaped branch matrix, including the empty-pool case."""
    if not sample_pool:
        return np.empty((0, width), dtype=float)
    if out is None:
        raise DagMlUnsupported("separation preprocessing branch produced no feature rows")
    missing_rows = set(range(len(sample_pool))) - assigned_rows
    if missing_rows:
        raise DagMlUnsupported(
            "separation preprocessing concat cannot route every requested sample; "
            f"{len(missing_rows)} row(s) had no train-backed branch"
        )
    return out


def _separation_preproc_train_test_matrices(
    pipeline: list[Any],
    spectro: Any,
    *,
    criterion: dict[str, Any],
    steps: Any,
    train_pool: list[int],
    test_pool: list[int],
    fit_pool: list[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit on the designated fold only, then reassemble all requested rows."""
    fit_pool = train_pool if fit_pool is None else fit_pool
    value_by_sample = _separation_branch_values(pipeline, spectro, criterion, fit_pool)
    out_train: np.ndarray | None = None
    out_test: np.ndarray | None = None
    assigned_train: set[int] = set()
    assigned_test: set[int] = set()
    width = int(np.asarray(spectro.x_rows(train_pool, layout="2d")).shape[1])

    branch_names = list(dict.fromkeys(value_by_sample[int(sample_int)] for sample_int in train_pool))
    for branch_name in branch_names:
        train_samples = [sample_int for sample_int in train_pool if value_by_sample[int(sample_int)] == branch_name]
        test_samples = [sample_int for sample_int in test_pool if value_by_sample[int(sample_int)] == branch_name]
        if not train_samples and not test_samples:
            continue
        body_steps = _separation_preproc_steps_for_branch(steps, branch_name)
        # Membership selects rows at concat time, as in the public branch
        # contract, but fitted state must observe only the current fold-train.
        current_fit = np.asarray(spectro.x_rows(fit_pool, layout="2d"))
        current_train = np.asarray(spectro.x_rows(train_samples, layout="2d"))
        current_test = np.asarray(spectro.x_rows(test_samples, layout="2d")) if test_samples else np.empty((0, current_fit.shape[1]))
        y_fit = _dataset_y_rows(spectro, fit_pool)
        for step in body_steps:
            transform = _clone_operator_instance(step)
            transform.fit(current_fit, y_fit)
            current_fit = np.asarray(transform.transform(current_fit))
            current_train = np.asarray(transform.transform(current_train))
            current_test = np.asarray(transform.transform(current_test)) if test_samples else np.empty((0, current_fit.shape[1]))
        width = int(current_fit.shape[1])
        if train_samples:
            out_train = _assign_separation_rows(out_train, assigned_train, train_pool, train_samples, current_train)
        if test_samples:
            out_test = _assign_separation_rows(out_test, assigned_test, test_pool, test_samples, current_test)

    return (
        _assert_separation_rows_complete(out_train, assigned_train, train_pool, width),
        _assert_separation_rows_complete(out_test, assigned_test, test_pool, width),
    )


class LegacyStepRunner(StepRunner):
    """Observe historical fold plans before delegating regular step execution."""

    def __init__(self, **kwargs: Any) -> None:
        # Branch workers construct the runner directly, outside the builder.
        super().__init__(router=LegacyControllerRouter(), **kwargs)

    def execute(
        self,
        step: Any,
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: Any,
        loaded_binaries: list[tuple[str, Any]] | None = None,
        prediction_store: Predictions | None = None,
    ) -> StepResult:
        parsed = self.parser.parse(step)
        is_leaf = parsed.step_type != StepType.SUBPIPELINE and not parsed.metadata.get("skip", False)
        prediction_mode = self.mode in ("predict", "explain")
        if is_leaf and (prediction_mode or getattr(runtime_context, "_cv_planning", False)):
            controller = self.router.route(parsed, step)
            if not prediction_mode or controller.supports_prediction_mode():
                prepare_fitted_input(dataset, context, runtime_context)
                if observe_feature_step(step, dataset, context, runtime_context):
                    return StepResult(updated_context=context, artifacts=[])

        is_container = (
            runtime_context is not None
            and is_leaf
            and parsed.keyword in ("feature_augmentation", "concat_transform")
        )
        if is_container:
            previous_container = getattr(runtime_context, "_cv_container", False)
            runtime_context._cv_container = True
        try:
            return super().execute(step, dataset, context, runtime_context, loaded_binaries, prediction_store)
        finally:
            if is_container:
                runtime_context._cv_container = previous_container

    def _execute_controller(
        self,
        controller: OperatorController,
        parsed_step: ParsedStep,
        dataset: SpectroDataset,
        context: ExecutionContext,
        runtime_context: Any,
        loaded_binaries: list[tuple[str, Any]] | None,
        prediction_store: Predictions | None,
        replay: PreprocessingReplay | None,
    ) -> tuple[ExecutionContext, Any]:
        """Observe the complete output before StepRunner reduces it to a StepResult."""
        from nirs4all.controllers.models.base_model import BaseModelController
        from nirs4all.controllers.models.meta_model import MetaModelController
        from nirs4all.pipeline.execution.fitted import capture_fitted_step

        fitted_input = prepare_fitted_input(dataset, context, runtime_context)
        updated_context, output = super()._execute_controller(
            controller, parsed_step, dataset, context, runtime_context, loaded_binaries, prediction_store, replay,
        )
        if fitted_input is not None:
            capture_fitted_step(
                parsed_step.original_step, dataset, context, updated_context, runtime_context,
                prediction_store, output, fitted_input, replay,
                is_model=isinstance(controller, BaseModelController), is_meta=isinstance(controller, MetaModelController),
            )
        return updated_context, output
