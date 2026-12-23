"""Replay fitted feature and target transforms from stored controller artifacts."""
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from nirs4all.data.dataset import SpectroDataset
from nirs4all.data.types import Layout
from nirs4all.pipeline.config.context import ExecutionContext, MapArtifactProvider, RuntimeContext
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

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Read a chain saved by nirs4all 1.6, which had neither feature branches nor target transforms."""
        from nirs4all.pipeline.bundle.archived_classes import rename_steps

        self.branches, self.target_transforms = [], []
        self.__dict__.update(state)
        # A step can be the path of a class that left nirs4all. It selects a fitted object of ``artifacts``.
        self.steps = [(index, rename_steps(step, fitted=True)) for index, step in self.steps]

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
