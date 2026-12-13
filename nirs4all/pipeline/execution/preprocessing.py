"""Fold-local fitting and replay of learned legacy feature preprocessing."""
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, cast

import numpy as np

from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.types import Layout
from nirs4all.pipeline.config.context import ExecutionContext, ExecutionPhase, MapArtifactProvider, RuntimeContext
from nirs4all.pipeline.steps.step_runner import StepRunner


@dataclass
class PreprocessingReplay:
    """Replay fitted controllers using feature schemas, without training rows."""

    shapes: list[tuple[int, int]]
    processings: list[list[str]]
    headers: list[list[str]]
    units: list[str]
    context: ExecutionContext
    input_step: int = 0
    shared_branch_input: bool = False
    branches: list[tuple[int, "PreprocessingReplay | None"]] = field(default_factory=list)
    steps: list[tuple[int, Any]] = field(default_factory=list)
    artifacts: dict[int, list[tuple[str, Any]]] = field(default_factory=dict)
    source_artifacts: dict[tuple[int, int], list[tuple[str, Any]]] = field(default_factory=dict)
    requires_routing: bool = False
    routed_features: np.ndarray | None = field(default=None, repr=False)
    target_transforms: list[Any] = field(default_factory=list)

    def targets(self, y: Any, *, inverse: bool = False) -> Any:
        """Map targets and predictions through this fold's fitted target chain."""
        if not self.target_transforms or y is None or not len(y):
            return y
        values = np.asarray(y).reshape(len(y), -1)
        for op in reversed(self.target_transforms) if inverse else self.target_transforms:
            values = op.inverse_transform(values) if inverse else op.transform(values)
        return values.reshape(np.shape(y))

    @classmethod
    def capture(cls, dataset: SpectroDataset, context: ExecutionContext) -> "PreprocessingReplay":
        arrays = dataset.x(context.selector, "3d", concat_source=False, include_excluded=True)
        if not isinstance(arrays, list):
            arrays = [arrays]
        ctx = context.copy()
        ctx.custom = {key: ctx.custom[key] for key in ("_current_source_idx",) if key in ctx.custom}
        ctx.selector.partition = None
        ctx.selector._extra.pop("sample", None)
        return cls([a.shape[1:] for a in arrays],
                   [list(dataset.features_processings(i)) for i in range(len(arrays))],
                   [dataset.headers(i) or [] for i in range(len(arrays))],
                   [dataset.header_unit(i) for i in range(len(arrays))], ctx)

    @property
    def start_step(self) -> int:
        return self.input_step or self.steps[0][0]

    def apply_branches(self, dataset: SpectroDataset) -> None:
        """Replay the selected feature blocks, leaving OOF prediction columns intact."""
        if not self.branches:
            return
        values = np.asarray(dataset.x({}, layout="2d", include_excluded=True))
        blocks = []
        start = 0
        for width, replay in self.branches:
            block = values[:, start:start + width]
            blocks.append(block if replay is None else replay.transform(block))
            start += width
        dataset.add_merged_features(np.hstack(blocks), self.processings[0][0])

    def __getstate__(self) -> dict[str, Any]:
        """Keep materialized routing inputs out of persisted models."""
        return {**vars(self), "routed_features": None}

    def transform(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return X
        if self.requires_routing:
            if self.routed_features is None:
                raise ValueError("Separation preprocessing needs the original routing inputs for prediction")
            return np.asarray(self.routed_features[np.asarray(X).reshape(-1)])
        values = np.asarray(X)
        if self.shared_branch_input and values[0].size == self.branches[0][0]:
            # The bundle receives the common pre-branch input once.
            values = np.tile(values, (1, len(self.branches)))
        context = self.context.copy()
        source_index = context.custom.get("_current_source_idx")
        indices = list(range(len(self.shapes)))
        source_artifacts = self.source_artifacts
        # A paired reference is fit-only. Prediction may supply just the primary source.
        if source_index is not None and len(indices) > 1 and values[0].size == np.prod(self.shapes[source_index]):
            indices = [source_index]
            context.custom["_current_source_idx"] = 0
            context.selector.processing = [self.processings[source_index]]
            source_artifacts = {(step, 0): entries for (step, src), entries in self.source_artifacts.items() if src == source_index}
        sources = []
        offset = 0
        for idx in indices:
            n_processings, n_features = self.shapes[idx]
            width = n_processings * n_features
            if values.ndim == 3 and self.context.selector.layout == "3d_transpose":
                source = values[:, :, offset:offset + n_processings].transpose(0, 2, 1)
                offset += n_processings
            elif values.ndim == 3:
                source = values[:, :, offset:offset + n_features]
                offset += n_features
            else:
                flat_source = values.reshape(len(X), -1)[:, offset:offset + width]
                source = (flat_source.reshape(len(X), n_features, n_processings).transpose(0, 2, 1)
                          if self.context.selector.layout == "2d_interleaved"
                          else flat_source.reshape(len(X), n_processings, n_features))
                offset += width
            if source.shape[1:] != (n_processings, n_features):
                raise ValueError("Fold preprocessing input does not match its saved source/processing schema")
            sources.append(source)
        dataset = SpectroDataset("preprocessing_replay")
        dataset.add_samples(sources[0][:, 0, :] if len(sources) == 1 else [a[:, 0, :] for a in sources], {"partition": "test"},
                            headers=(self.headers[indices[0]] or None) if len(sources) == 1 else (self.headers if any(self.headers) else None),
                            header_unit=self.units[indices[0]] if len(sources) == 1 else self.units)
        dataset.add_targets(np.zeros(len(X)))
        for index, array in enumerate(sources):
            names = self.processings[indices[index]]
            if array.shape[1] > 1:
                dataset.update_features(source_processings=[""] * (array.shape[1] - 1),
                                        features=[array[:, i, :] for i in range(1, array.shape[1])],
                                        processings=names[1:], source=index)
            dataset._features.sources[index]._processing_mgr.reset_processings(names)
        self.apply_branches(dataset)
        context.state.mode = "predict"
        runner = StepRunner(mode="predict", verbose=0, show_spinner=False)
        runtime = RuntimeContext(step_runner=runner, save_artifacts=False, save_charts=False,
                                 artifact_provider=MapArtifactProvider(self.artifacts, source_artifact_map=source_artifacts))
        for index, step in self.steps:
            runtime.step_number = index
            runtime.reset_processing_counter()
            context = context.with_step_number(index)
            context = runner.execute(step, dataset, context, runtime).updated_context
        from nirs4all.controllers.models.base_model import BaseModelController

        return BaseModelController._get_model_features(dataset, context, cast(Layout, context.selector.layout or "2d"))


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
        from nirs4all.pipeline.execution.executor import PipelineExecutor, _StepArtifactValue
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
            executor = PipelineExecutor(runner, save_charts=False)
            steps = replay.steps
            replay.steps = []
            for index, step in steps:
                if isinstance(step, dict) and "branch" in step:
                    from nirs4all.pipeline.config.component_serialization import deserialize_component
                    from nirs4all.pipeline.dagml.run_paths import _separation_preproc_train_test_matrices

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
                executor._process_step_artifacts(result.artifacts, runtime_context=runtime, context=context)
                records = registry.get_artifacts_for_step("cv_preprocessing", index)
                values = []
                for record in records:
                    obj = registry.load_artifact(record)
                    value = (obj.name, obj.value) if isinstance(obj, _StepArtifactValue) else (record.custom_name or record.artifact_id, obj)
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


@dataclass
class FoldPreprocessedModel:
    """Persist a model together with its fold's fitted preprocessing."""

    model: Any
    preprocessing: PreprocessingReplay
    flatten: bool = False
    features_prepared: bool = False

    def _features(self, X: np.ndarray) -> np.ndarray:
        if self.features_prepared:
            return X
        features = self.preprocessing.transform(X)
        if self.flatten and features.ndim > 2:
            return features.reshape(len(features), -1)
        return features

    def predict(self, X: np.ndarray, **kwargs: Any) -> Any:
        return self.preprocessing.targets(self.model.predict(self._features(X), **kwargs), inverse=True)

    def predict_proba(self, X: np.ndarray, **kwargs: Any) -> Any:
        return self.model.predict_proba(self._features(X), **kwargs)

    def __getattr__(self, name: str) -> Any:
        if name == "model":
            raise AttributeError(name)
        return getattr(self.model, name)


def feature_step(step: Any) -> tuple[bool, bool]:
    """Identify feature stages and stages that learn from rows, including containers."""
    from nirs4all.controllers.transforms.transformer import TransformerMixinController
    from nirs4all.pipeline.steps.parser import StepParser

    if isinstance(step, list):
        flags = [feature_step(item) for item in step]
        return any(f for f, _ in flags), any(s for _, s in flags)
    if isinstance(step, dict):
        if "merge_sources" in step or (isinstance(step.get("merge"), dict) and "sources" in step["merge"]):
            return True, False
        for key in ("concat_transform", "feature_augmentation"):
            if key in step:
                spec = step[key]
                if isinstance(spec, dict):
                    spec = spec.get("operations", [])
                return True, feature_step(spec)[1]
        if "sample_augmentation" in step:
            from nirs4all.controllers.data.sample_augmentation import _augmentation_is_leakage_free

            return True, not _augmentation_is_leakage_free(step)
        if "tag" in step:
            from nirs4all.controllers.data.tag import TagController

            return True, any(not TransformerMixinController._is_stateless(op) for _, op in TagController()._parse_taggers(step["tag"]))
        criterion = step.get("branch")
        if isinstance(criterion, dict) and criterion.keys() & {"by_tag", "by_filter", "by_metadata"}:
            bodies = criterion.get("steps", [])
            groups = list(bodies.values()) if isinstance(bodies, dict) else [bodies]
            flags = [feature_step(op) for group in groups for op in group]
            if flags and all(feature for feature, _ in flags):
                return True, "by_filter" in criterion or "by_tag" in criterion or any(learned for _, learned in flags)
        if "exclude" in step:
            from nirs4all.controllers.data.exclude import ExcludeController

            return True, any(not TransformerMixinController._is_stateless(op) for op in ExcludeController()._parse_filters(step["exclude"]))
        if "auto_transfer_preproc" in step:
            return True, True
    parsed = StepParser().parse(step)
    from nirs4all.pipeline.steps.router import ControllerRouter

    op = parsed.operator
    controller = ControllerRouter().route(parsed, step)
    if parsed.keyword == "y_processing":
        from nirs4all.controllers.transforms.y_transformer import YTransformerMixinController

        operators = cast(YTransformerMixinController, controller)._normalize_operators(op)
        return True, any(not TransformerMixinController._is_stateless(item) for item in operators)
    is_model = controller.__class__.__module__.startswith("nirs4all.controllers.models")
    is_feature = not is_model and parsed.keyword not in ("model", "meta_model") and hasattr(op, "transform") and hasattr(op, "fit")
    if not is_feature:
        return False, False
    return True, not TransformerMixinController._is_stateless(op)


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
