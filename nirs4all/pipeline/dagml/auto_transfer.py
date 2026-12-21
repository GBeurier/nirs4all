"""Host operator for transfer-guided preprocessing in a DAG-ML transform task."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def transfer_selection_metadata(estimator: Any) -> list[dict[str, Any]]:
    """Snapshot selections retained in fitted host chains without evaluating data."""
    selections: list[dict[str, Any]] = []
    seen: set[int] = set()

    def visit(value: Any, path: str) -> None:
        if value is None or id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, DagMLAutoTransferPreprocessor):
            selections.append({"path": path, "recommendation": deepcopy(value.recommendation_)})
        elif isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(child, f"{path}/{index}")
        elif hasattr(value, "__dict__"):
            state = vars(value)
            # Only the SDK/sklearn fitted-chain links; never scan data buffers or
            # arbitrary estimator state during result serialization.
            for name in ("steps", "source_steps", "_source_chains", "transformer", "chain", "estimator", "model", "_model", "branches"):
                if name in state:
                    visit(state[name], f"{path}/{name}")

    visit(estimator, "estimator")
    return selections


class DagMLAutoTransferPreprocessor(TransformerMixin, BaseEstimator):
    """Select a preprocessing from explicit source and target partition views.

    DAG-ML owns the all-observations fit scope and invokes the host transform in
    each native fold/refit task. Methods computes diagnostics through Core. The
    host selector keeps the recommendation in the fitted chain.
    """

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        self.config = config

    def fit(self, X: Any, y: Any = None) -> DagMLAutoTransferPreprocessor:
        """Reject an unpartitioned fit, which cannot preserve transfer semantics."""
        raise ValueError("auto_transfer_preproc requires partitioned source and target fit views")

    def set_input_channels(self, widths: tuple[int, ...]) -> None:
        """Preserve existing feature-augmentation processing lanes during replay."""
        if not widths or any(width < 1 for width in widths):
            raise ValueError("auto_transfer_preproc received invalid processing widths")
        self.input_channel_widths_ = widths

    def fit_with_views(self, views: dict[str, tuple[np.ndarray, np.ndarray | None]]) -> DagMLAutoTransferPreprocessor:
        """Run the transfer selector on DAG-owned source and target cohorts."""
        self.select_with_views(views)
        return self.fit_selected(self.recommendation_, views["train"][0])

    def select_with_views(self, views: dict[str, tuple[np.ndarray, np.ndarray | None]]) -> DagMLAutoTransferPreprocessor:
        """Choose once from the joint feature view before source-local fitting."""
        self.__dict__.pop("recommendation_", None)
        from nirs4all.analysis import TransferPreprocessingSelector
        from nirs4all.controllers.data.auto_transfer_preproc import AutoTransferPreprocessingController

        controller = AutoTransferPreprocessingController()
        config = controller._parse_config(self.config)  # noqa: SLF001 -- one shared config contract with legacy
        source_partition = config["source_partition"]
        target_partition = config["target_partition"]
        source = views.get(source_partition)
        target = views.get(target_partition)
        if source is None or target is None or len(source[0]) == 0 or len(target[0]) == 0:
            raise ValueError("auto_transfer_preproc requires nonempty source and target partitions")
        selector = TransferPreprocessingSelector(**controller._build_selector_kwargs(config))  # noqa: SLF001
        results = selector.fit(
            source[0], target[0],
            source[1] if source_partition == "train" else None,
            target[1] if target_partition == "train" else None,
        )
        self.recommendation_: dict[str, Any] = {
            "pipeline_spec": results.to_pipeline_spec(
                top_k=config["top_k"], use_augmentation=config["use_augmentation"], resolve_transforms=config["apply_recommendation"],
            ),
            "best_name": results.best.name,
            "transfer_score": results.best.transfer_score,
            "improvement_pct": results.best.improvement_pct,
            "complete": results.complete,
            "candidate_records": [record.to_dict() for record in results.candidate_records],
        }
        return self

    def fit_selected(self, recommendation: dict[str, Any], train_x: np.ndarray) -> DagMLAutoTransferPreprocessor:
        """Fit the selected preprocessing on one source's training features."""
        self.__dict__.pop("recommendation_", None)
        from nirs4all.analysis import TransferCandidateRecord, TransferSelectionError
        from nirs4all.controllers.data.auto_transfer_preproc import AutoTransferPreprocessingController

        records = [TransferCandidateRecord(**record) for record in recommendation.get("candidate_records", [])]
        if recommendation.get("complete") is not True or any(record.status in ("failed", "non_finite") for record in records):
            raise TransferSelectionError("Cannot fit an incomplete transfer preprocessing recommendation", records)
        try:
            config = AutoTransferPreprocessingController()._parse_config(self.config)  # noqa: SLF001
            self.recommendation_ = recommendation
            self._chains: list[list[Any]] = []
            self._channel_chains: list[list[list[Any]]] = []
            self._augment = False
            if config["apply_recommendation"]:
                from nirs4all.analysis.transfer_utils import resolve_transfer_preprocessing
                spec = self.recommendation_["pipeline_spec"]
                if isinstance(spec, str) or (isinstance(spec, dict) and "class" in spec):
                    names = [spec]
                elif isinstance(spec, list):
                    names = spec
                elif isinstance(spec, dict) and isinstance(spec.get("feature_augmentation"), list):
                    names = spec["feature_augmentation"]
                    self._augment = True
                else:
                    raise ValueError(f"unsupported transfer preprocessing recommendation {spec!r}")

                def fit_chain(spec: Any, X: np.ndarray) -> tuple[list[Any], np.ndarray]:
                    chain: list[Any] = []
                    branch = X
                    _, components = resolve_transfer_preprocessing(spec)
                    for _, transform in components:
                        transform.fit(branch)
                        branch = np.asarray(transform.transform(branch))
                        chain.append(transform)
                    return chain, branch

                raw = np.asarray(train_x)
                widths = getattr(self, "input_channel_widths_", None)
                if widths is not None:
                    if sum(widths) != raw.shape[1]:
                        raise ValueError("auto_transfer_preproc processing widths do not match fitted features")
                    channels = np.split(raw, np.cumsum(widths)[:-1], axis=1)
                    if self._augment:
                        for name in names:
                            chain, _ = fit_chain(name, channels[0])
                            self._chains.append(chain)
                    else:
                        for channel in channels:
                            current = channel
                            channel_chains = []
                            for name in names:
                                chain, current = fit_chain(name, current)
                                channel_chains.append(chain)
                            self._channel_chains.append(channel_chains)
                else:
                    current = raw
                    for name in names:
                        chain, branch = fit_chain(name, raw if self._augment else current)
                        self._chains.append(chain)
                        if not self._augment:
                            current = branch
            return self
        except Exception as error:
            self.__dict__.pop("recommendation_", None)
            record = TransferCandidateRecord(
                str(recommendation.get("best_name", "recommendation")), "selection", "failed", stage="recommendation",
                exception_type=type(error).__name__, message=str(error),
            )
            raise TransferSelectionError("Cannot apply transfer preprocessing recommendation", [*records, record]) from error


    def transform(self, X: Any) -> np.ndarray:
        """Replay the selected transforms, or preserve X in analysis-only mode."""
        check_is_fitted(self, "recommendation_")
        raw = np.asarray(X)
        widths = getattr(self, "input_channel_widths_", None)
        if widths is not None and (self._channel_chains or self._augment):
            if sum(widths) != raw.shape[1]:
                raise ValueError("auto_transfer_preproc processing widths changed at prediction")
            channels = np.split(raw, np.cumsum(widths)[:-1], axis=1)
            if self._augment:
                outputs = list(channels)
                for chain in self._chains:
                    current = channels[0]
                    for transform in chain:
                        current = np.asarray(transform.transform(current))
                    outputs.append(current)
                return np.hstack(outputs)
            outputs = []
            for channel, chains in zip(channels, self._channel_chains, strict=True):
                current = channel
                for chain in chains:
                    for transform in chain:
                        current = np.asarray(transform.transform(current))
                outputs.append(current)
            return np.hstack(outputs)
        if self._augment:
            outputs = [raw]
            for chain in self._chains:
                current = raw
                for transform in chain:
                    current = np.asarray(transform.transform(current))
                outputs.append(current)
            return np.hstack(outputs)
        current = raw
        for chain in self._chains:
            for transform in chain:
                current = np.asarray(transform.transform(current))
        return current
