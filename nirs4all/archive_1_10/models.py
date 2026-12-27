"""The classes of nirs4all 1.10 that its files name, as far as a prediction needs them.

A file sets the attributes of these objects, so their names are those of 1.10.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from n4m.roles import NativeRegressor
from n4m.transform.scatter import SNV
from n4m.transform.smoothing import SavitzkyGolay
from sklearn.base import BaseEstimator, TransformerMixin


@dataclass(frozen=True)
class Rows:
    """New rows: the matrix of all their columns, or their named sources with the rows that have each one, and their metadata columns."""

    x: Any
    sources: Mapping[str, np.ndarray] = field(default_factory=dict)
    metadata: Mapping[str, np.ndarray] = field(default_factory=dict)
    present: Mapping[str, np.ndarray] = field(default_factory=dict)

    @property
    def matrix(self) -> Any:
        if self.x is None:
            raise ValueError("The file does not name the sources of its model: pass their blocks in the order of the training, as {'X': [first, second]}.")
        return self.x

    def blocks(self, widths: Sequence[int], names: Sequence[str] = ()) -> list[np.ndarray]:
        """The sources in the order of the model: by name when its file has the names, and by position otherwise."""
        if self.sources:
            return [self.source(name) for name in names or self.sources]
        if self.matrix.shape[1] != sum(widths):
            raise ValueError(f"The model reads {len(widths)} sources with {list(widths)} columns, and the new rows have {self.matrix.shape[1]} columns.")
        return np.split(self.matrix, np.cumsum(widths)[:-1], axis=1)

    def source(self, name: str, partial: bool = False) -> np.ndarray:
        if name not in self.sources:
            raise ValueError(f"The model reads the source {name!r}, and the new rows do not have it.")
        if not partial and not self.present[name].all():
            raise ValueError(f"The model needs the source {name!r} for each row, and {int((~self.present[name]).sum())} of the new rows lack it.")
        return self.sources[name]

    def with_presence(self, name: str, width: int, read: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """The `width` columns that `read` makes of a source, zeros for the rows that lack it, and a column with 1 for those that have it."""
        block, present = self.source(name, partial=True), self.present[name]
        result = np.zeros((len(present), width + 1))
        result[:, -1] = present
        if present.any():
            result[present, :-1] = read(block[present])
        return result


def _columns(values: Any) -> np.ndarray:
    matrix = np.asarray(values)
    return matrix.reshape(len(matrix), -1)


class Model:
    """A fitted model of a file: numbers, probabilities, and the predictions in the words of the user."""

    def numbers(self, rows: Rows) -> np.ndarray:
        raise NotImplementedError

    def predict(self, rows: Rows) -> np.ndarray:
        return self.numbers(rows)

    def probabilities(self, rows: Rows) -> np.ndarray:
        raise ValueError(f"A {type(self).__name__} of nirs4all 1.10 has no probabilities.")

    def class_scores(self, rows: Rows) -> tuple[np.ndarray, list[Any]] | None:
        """The probabilities and their classes, or None for a regression."""
        return None

    def cut_points(self) -> list[list[float]] | None:
        """The points where the training cut a measured target into classes, or None."""
        return None


class ExportedModel(Model):
    """An estimator of scikit-learn or n4m with the transform of its target."""

    estimator: Any
    y_transform: Any

    def _input(self, rows: Rows) -> Any:
        return rows if isinstance(self.estimator, SourceEstimator) else rows.matrix

    def numbers(self, rows: Rows) -> np.ndarray:
        found = _columns(self.estimator.predict(self._input(rows)))
        return found if self.y_transform is None else np.asarray(self.y_transform.inverse_transform(found))

    def predict(self, rows: Rows) -> np.ndarray:
        if isinstance(self.estimator, Model):
            return self.estimator.predict(rows)
        found = self.numbers(rows)
        return np.asarray(self.y_transform.decoder.inverse_transform(found)) if isinstance(self.y_transform, LabelTransform) else found

    def probabilities(self, rows: Rows) -> np.ndarray:
        return _columns(self.estimator.predict_proba(self._input(rows)))

    def class_scores(self, rows: Rows) -> tuple[np.ndarray, list[Any]] | None:
        if isinstance(self.estimator, Model):
            return self.estimator.class_scores(rows)
        # The classes of several targets are a list for each: as in 1.10, there is no single table of probabilities.
        if not hasattr(self.estimator, "predict_proba") or isinstance(self.estimator.classes_, list):
            return None
        numbers = np.asarray(self.estimator.classes_).reshape(-1, 1)
        classes = self.y_transform.decoder.inverse_transform(numbers) if isinstance(self.y_transform, LabelTransform) else numbers
        return self.probabilities(rows), np.asarray(classes).ravel().tolist()

    def cut_points(self) -> list[list[float]] | None:
        if isinstance(self.estimator, Model):
            return self.estimator.cut_points()
        return self.y_transform.points() if isinstance(self.y_transform, ClassTransform) else None


class MeanModel(Model):
    """The mean of the predictions of several models."""

    members: list[ExportedModel]

    def numbers(self, rows: Rows) -> np.ndarray:
        return np.asarray(np.mean([member.numbers(part) for member, part in zip(self.members, self._inputs(rows), strict=True)], axis=0))

    def _inputs(self, rows: Rows) -> list[Rows]:
        return [rows] * len(self.members)


class MeanOfSources(MeanModel):
    """The mean of one model for each source."""

    source_widths: list[int]

    def _inputs(self, rows: Rows) -> list[Rows]:
        return [replace(rows, x=block) for block in rows.blocks(self.source_widths)]


class ModelPerValue(Model):
    """One model for each value of a metadata column."""

    metadata_key: str
    members: dict[str, ExportedModel]

    def numbers(self, rows: Rows) -> np.ndarray:
        if self.metadata_key not in rows.metadata:
            raise ValueError(f"The model needs the metadata column {self.metadata_key!r}: pass {{'X': X, 'metadata': {{{self.metadata_key!r}: values}}}}.")
        values = np.asarray([str(value) for value in rows.metadata[self.metadata_key]])
        if unknown := sorted(set(values) - set(self.members)):
            raise ValueError(f"The model knows the values {', '.join(self.members)} of {self.metadata_key!r}, and not {unknown[0]}.")
        found = {value: self.members[value].numbers(replace(rows, x=rows.matrix[values == value])) for value in np.unique(values)}
        result = np.empty((len(values), next(iter(found.values())).shape[1]))
        for value, numbers in found.items():
            result[values == value] = numbers
        return result


class StackedModel(Model):
    """A model on the predictions of other models. It can read features next to them."""

    base_members: list[Model]
    meta_member: ExportedModel
    source_names: tuple[str, ...] | None
    reduction_groups: list[dict[str, Any]] | None

    def _features(self, rows: Rows) -> Rows:
        state, count = vars(self), len(self.base_members)
        reads = state.get("probability_sources", (state.get("probability_base", False),) * count)
        selected = state.get("selected_probability_sources", (False,) * count)

        def block(at: int, forced: bool = False) -> np.ndarray:
            member = self.base_members[at]
            read = member.probabilities if reads[at] or forced else member.numbers
            if self.source_names is None:
                return _columns(read(rows))
            name, trained = self.source_names[at], vars(member)["estimator"]
            if getattr(trained, "multimodal_missing_source_policy", "error") == "error":
                return _columns(read(replace(rows, x=rows.source(name))))
            return rows.with_presence(name, trained.multimodal_prediction_width, lambda values: _columns(read(replace(rows, x=values))))

        def one_class(at: int, values: np.ndarray) -> np.ndarray:
            """A probability read as one column: the second of two classes, or the first of more."""
            single = reads[at] and (selected[at] or not isinstance(self.base_members[at], ExportedModel))
            return values[:, [1 if values.shape[1] == 2 else 0]] if single else values

        blocks = []
        for group in [{"members": [at]} for at in range(count)] if self.reduction_groups is None else self.reduction_groups:
            found = [block(at, bool(group.get("proba"))) for at in group["members"]]
            blocks.append(one_class(group["members"][0], np.average(found, axis=0, weights=group.get("weights"))))
        estimator = self.meta_member.estimator
        features = [chain.transform(rows.matrix) for chain in getattr(estimator, "_nirs4all_mixed_branches", ())]
        return replace(rows, x=np.column_stack([*features, *blocks] if getattr(estimator, "_nirs4all_features_first", False) else [*blocks, *features]))

    def numbers(self, rows: Rows) -> np.ndarray:
        return self.meta_member.numbers(self._features(rows))

    def predict(self, rows: Rows) -> np.ndarray:
        return self.meta_member.predict(self._features(rows))

    def probabilities(self, rows: Rows) -> np.ndarray:
        return self.meta_member.probabilities(self._features(rows))

    def class_scores(self, rows: Rows) -> tuple[np.ndarray, list[Any]] | None:
        return self.meta_member.class_scores(self._features(rows))

    def cut_points(self) -> list[list[float]] | None:
        return self.meta_member.cut_points()


class ResidualModel(Model):
    """A model and a second one on what the first leaves."""

    base: ExportedModel
    learner: ExportedModel
    weight: float
    feature_members: list[Model]

    def numbers(self, rows: Rows) -> np.ndarray:
        if self.feature_members:
            rows = replace(rows, x=np.column_stack([member.numbers(rows) for member in self.feature_members]))
        return np.asarray(self.base.numbers(rows) + self.weight * self.learner.numbers(rows))


class FittedStep(TransformerMixin, BaseEstimator):
    """A step of a pipeline that the file holds fitted."""

    def fit(self, X: Any, y: Any = None) -> FittedStep:  # A pipeline wants this method of its last step.
        return self

    def __sklearn_is_fitted__(self) -> bool:
        return True


class FrozenStep(FittedStep):
    """A transform that was fitted before its pipeline."""

    transformer: Any

    def transform(self, X: Any) -> Any:
        return self.transformer.transform(X)


class TransferredStep(FittedStep):
    """The preprocessing that a transfer kept."""

    fitted: Any

    def transform(self, X: Any) -> Any:
        return self.fitted.transform(X)


class FittedChain:
    """Fitted transforms, one after the other."""

    steps: list[Any]
    source_steps: list[list[Any]] | None
    source_widths: tuple[int, ...] | None

    def transform(self, X: Any) -> np.ndarray:
        if self.source_steps is None:
            return _apply(self.steps, X)
        blocks = np.split(X, np.cumsum(self.source_widths)[:-1], axis=1) if len(self.source_steps) > 1 and self.source_widths else [X]
        return np.hstack([_apply(steps, block) for steps, block in zip(self.source_steps, blocks, strict=True)])


def _joined(blocks: list[np.ndarray], chains: list[list[Any]]) -> np.ndarray:
    """The columns of the sources side by side, each after its own steps."""
    return np.hstack([_apply(steps, block) for steps, block in zip(chains, blocks, strict=True)])


def _apply(steps: list[Any], X: Any) -> np.ndarray:
    for step in steps:
        X = step.transform(X)
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X)


class SourceEstimator:
    """An estimator that reads the sources of the rows."""

    def predict(self, rows: Rows) -> np.ndarray:
        raise NotImplementedError


class JoinedSources(SourceEstimator):
    """The steps of each source, and one model on their columns side by side."""

    _model: Any
    _source_chains: list[list[Any]]
    _source_widths: tuple[int, ...]
    #: The sources by name in their order, in the file of a dataset with named sources.
    multimodal_input_schema: Mapping[str, Any] | None = None

    def predict(self, rows: Rows) -> np.ndarray:
        names = list(self.multimodal_input_schema or ())
        return np.asarray(self._model.predict(_joined(rows.blocks(self._source_widths, names), self._source_chains)))


class MergedBranches(FittedStep):
    """The features of several branches side by side, with the predictions of their models for a merge of `all`."""

    merge_mode: str
    _fitted_branches: list[dict[str, Any]]

    def transform(self, X: Any) -> np.ndarray:
        blocks = [_columns(_apply(branch["transforms"], X)) for branch in self._fitted_branches]
        if self.merge_mode == "all":
            blocks += [_columns(branch["model"].predict(block)) for branch, block in zip(self._fitted_branches, blocks, strict=True)]
        return np.concatenate(blocks, axis=1)


class FilterRouter(FittedStep):
    """Two branches: a filter chooses the one that reads each row."""

    predicate_: Any
    branches_: list[list[Any]]
    width_: int

    def transform(self, X: Any) -> np.ndarray:
        keep = np.asarray(self.predicate_.get_mask(X), dtype=bool)
        result = np.empty((len(X), self.width_))
        for steps, rows in zip(self.branches_, (keep, ~keep), strict=True):
            if rows.any():
                result[rows] = _apply(steps, X[rows])
        return result


class LabelTransform(FittedStep):
    """The transform of a target with text labels. The `decoder` gives these labels."""

    transformer: Any
    decoder: Any

    def inverse_transform(self, y: Any) -> np.ndarray:
        return np.asarray(y if self.transformer is None else self.transformer.inverse_transform(y))


class ClassTransform(FittedStep):
    """A target cut into classes. A prediction is the number of a class."""

    transformer: Any

    def inverse_transform(self, y: Any) -> np.ndarray:
        return np.asarray(y)

    def points(self) -> list[list[float]] | None:
        """The points of the cut of each target: written, or learned by scikit-learn or n4m."""
        if hasattr(self.transformer, "edges"):
            return [list(self.transformer.edges)]
        learned = getattr(self.transformer, "bin_edges_", None)
        if learned is None and "bin_edges" in (fitted := getattr(self.transformer, "fit_result_", {})):
            ends = np.asarray(fitted["bin_offsets"][1:-1], dtype=int) + np.arange(1, len(fitted["bin_offsets"]) - 1)
            learned = np.split(np.ravel(fitted["bin_edges"]), ends)
        return None if learned is None else [np.asarray(edges)[1:-1].tolist() for edges in learned]


class StandardNormalVariate(FittedStep):
    """The SNV of 1.10, which kept the type of its input."""

    def transform(self, X: Any) -> np.ndarray:
        X = np.asarray(X)
        kernel = SNV(with_mean=bool(self.with_mean), with_std=bool(self.with_std), ddof=self.ddof)
        return np.asarray(kernel.transform(X.T).T if self.axis == 0 else kernel.transform(X), dtype=X.dtype)


class Smoothing(FittedStep):
    """The Savitzky-Golay filter of 1.10."""

    def transform(self, X: Any) -> np.ndarray:
        X = np.asarray(X)
        params = {name: getattr(self, name) for name in ("window_length", "polyorder", "deriv", "delta")}
        return np.asarray(SavitzkyGolay(**params, mode="interp").transform(X), dtype=np.float32 if X.dtype == np.float32 else np.float64)


class TensorPCA(FittedStep):
    """A PCA of images or series, as one row of numbers for each sample."""

    pca_: Any

    def transform(self, X: Any) -> np.ndarray:
        return np.asarray(self.pca_.transform(np.asarray(X, dtype=float).reshape(len(X), -1)))


class MultimodalEstimator(SourceEstimator):
    """The sources in their order, for a multimodal regressor, or for a model of n4m on blocks of columns."""

    source_names: tuple[str, ...] | None
    _model: Any
    _block_chains: list[list[Any]]
    _source_widths: tuple[int, ...]

    def predict(self, rows: Rows) -> np.ndarray:
        if self.source_names is None:
            return np.asarray(self._model.predict(_joined(rows.blocks(self._source_widths), self._block_chains)))
        return np.asarray(self._model.fused(rows))


class MultimodalModel(BaseEstimator):
    """A transform for each source and one model on their blocks, or such a model for each target."""

    source_names_: tuple[str, ...]
    source_weights_: dict[str, float]
    output_widths_: dict[str, int]
    transformers_: dict[str, Any]
    fusion_: str
    missing_source_policy_: str
    model_: Any
    target_models_: list[MultimodalModel] | None = None

    def fused(self, rows: Rows) -> np.ndarray:
        if self.target_models_:
            return np.column_stack([model.fused(rows) for model in self.target_models_])
        blocks = []
        for name in self.source_names_:
            steps = [] if self.transformers_[name] is None else [self.transformers_[name]]
            if self.missing_source_policy_ == "error":
                block = _columns(_apply(steps, rows.source(name)))
            else:
                block = rows.with_presence(name, self.output_widths_[name] - 1, lambda values, steps=steps: _columns(_apply(steps, values)))  # type: ignore[misc]
            blocks.append(self.source_weights_[name] * block.astype(float))
        return np.asarray(self.model_.predict(np.hstack(blocks) if self.fusion_ == "early" or isinstance(self.model_, NativeRegressor) else blocks))


class TargetModels(BaseEstimator):
    """The model of one source in a stack, which learned each target from the rows that have it."""

    source_name: str
    model_: MultimodalModel

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.fused(Rows(None, {self.source_name: X}, present={self.source_name: np.ones(len(X), dtype=bool)})))


class TorchEstimator(BaseEstimator):
    """A PyTorch network on one matrix."""

    model_: Any

    def predict(self, X: Any) -> np.ndarray:
        import torch

        with torch.no_grad():
            return np.asarray(self.model_.eval()(torch.as_tensor(np.asarray(X, dtype=np.float32))).numpy())


class TorchStack(SourceEstimator):
    """A network for each source, or for some of them together, and sometimes a model on their predictions."""

    package: dict[str, Any]
    artifacts: dict[str, dict[str, Any]]

    def predict(self, rows: Rows) -> np.ndarray:
        nodes = {node["id"]: node["metadata"] for node in self.package["effective_plan"]["graph_plan"]["graph"]["nodes"]}
        fitted = {record["node_id"]: self.artifacts[record["artifact"]["id"]]["estimator"] for record in self.package["execution_bundle"]["refit_artifacts"]}
        found = {name: _columns(model.predict(np.hstack([rows.source(source) for source in nodes[name]["source_selection"]])))
                 for name, model in fitted.items() if isinstance(model, TorchEstimator)}
        last = self.package["output_bindings"][0]["node_id"]
        return found[last] if last in found else _columns(fitted[last].predict(np.hstack([found[name] for name in nodes[last]["prediction_source_order"]])))


class LabelEncoder:
    """The labels of a target. The model has their numbers."""

    classes_: np.ndarray

    def inverse_transform(self, y: Any) -> np.ndarray:
        return np.asarray(self.classes_)[np.asarray(y).astype(int)]


class TargetColumns:
    """The encoder of each target, or None for a target of numbers."""

    column_transformers: Mapping[int, LabelEncoder | None]

    def inverse_transform(self, y: Any) -> np.ndarray:
        numbers = _columns(y)
        result = np.empty(numbers.shape, dtype=object)
        for column, encoder in self.column_transformers.items():
            result[:, column] = numbers[:, column] if encoder is None else encoder.inverse_transform(numbers[:, column])
        return result


#: The classes of 1.10 by name. A pipeline finds some of its steps by the name of their class.
CLASSES: dict[str, type] = {
    "_DagmlExportedModel": ExportedModel,
    "_DagmlNativeFusionModel": MeanModel,
    "_DagmlNativeBySourceFusionModel": MeanOfSources,
    "_DagmlNativeMetadataConcatModel": ModelPerValue,
    "_DagmlNativeStackingModel": StackedModel,
    "_DagmlNativeResidualModel": ResidualModel,
    "_FrozenTransform": FrozenStep,
    "FrozenTransferTransform": TransferredStep,
    "_FittedXChain": FittedChain,
    "_SourceConcatEstimator": JoinedSources,
    "DuplicationBranchMergeTransformer": MergedBranches,
    "FilterRouter": FilterRouter,
    "CapturedTargetTransform": LabelTransform,
    "CategoricalTargetTransform": ClassTransform,
    "FlexibleLabelEncoder": LabelEncoder,
    "ColumnWiseTransformer": TargetColumns,
    "StandardNormalVariate": StandardNormalVariate,
    "SavitzkyGolay": Smoothing,
    "TensorPCA": TensorPCA,
    "_MultiBlockEstimator": MultimodalEstimator,
    "MultimodalRegressor": MultimodalModel,
    "MultimodalClassifier": MultimodalModel,
    "_PerTargetLateEstimator": TargetModels,
    "DagMLTorchEstimator": TorchEstimator,
    "CapturedTorchTopology": TorchStack,
}
