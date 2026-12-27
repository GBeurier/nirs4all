"""One row of summaries for each series of variable length, as a transformer of scikit-learn."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.utils.validation import check_consistent_length, check_is_fitted

_STATISTICS = ("mean", "std", "min", "max")


class RaggedSeriesEncoder(TransformerMixin, BaseEstimator):
    """Summarize each series alone with ``roles.RaggedSummary`` of n4m, without padding or resampling.

    The input is a :class:`nirs4all_io.ragged.RaggedSeriesBatch`: each series has its own number of observations, and all
    have the same channels. The columns follow the channels, then the statistics; the length comes last. The observations
    have equal weights, whatever their times. The fit keeps the channels only, so new series can have other lengths.
    In a recipe, it is the first step on its source: Core runs the procedure, and the source names the channels.

    Args:
        procedure: ``roles.RaggedSummary(include_duration=False, include_presence=False)`` with its other settings. The
            batch gives the place of each series.
        channel_names: The names of the channels in the names of the columns.
    """

    def __init__(self, procedure: Any, *, channel_names: Sequence[str] | None = None) -> None:
        self.procedure = procedure
        self.channel_names = channel_names

    def recipe_steps(self, before: list[Any], step: Any) -> list[Any]:
        """The step of a recipe: the procedure itself."""
        return [*before, self.procedure]

    def fit(self, X: Any, y: Any = None) -> Self:
        """Keep the channels of the training series, which must have a summary."""
        role = clone(self.procedure)
        if role.offsets is not None or len(role.presence) or len(role.time_coordinates) or role.include_duration or role.include_presence or role.missing_policy != "reject":
            raise ValueError("RaggedSeriesEncoder gives the offsets and the presence of the series itself, and writes no duration or presence column: "
                             "use roles.RaggedSummary(include_duration=False, include_presence=False)")
        summary = self._summary(role, X)
        if not len(summary):
            raise ValueError("RaggedSeriesEncoder requires at least one training series.")
        if y is not None:
            check_consistent_length(X, y)
        channels = X.shape[2]
        names = [f"channel_{index}" for index in range(channels)] if self.channel_names is None else self.channel_names
        self.channel_names_ = self._names(names, channels)
        self.procedure_ = role
        self.n_features_in_, self.n_features_out_ = channels, summary.shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        """The summaries of new series, one row for each."""
        check_is_fitted(self, "procedure_")
        summary = self._summary(self.procedure_, X)
        if X.shape[2] != self.n_features_in_:
            raise ValueError(f"RaggedSeriesEncoder expected {self.n_features_in_} channels, got {X.shape[2]}.")
        return summary if len(summary) else np.empty((0, self.n_features_out_))

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """The names of the columns, with other names for the channels on request."""
        check_is_fitted(self, "procedure_")
        channels = self.channel_names_ if input_features is None else self._names(input_features, self.n_features_in_)
        if self.channel_names is not None and channels != self.channel_names_:
            raise ValueError(f"input_features must be the channel_names of the fit, in this order: {', '.join(self.channel_names_)}")
        statistics = [_STATISTICS[index] for index in self.procedure_.statistics or range(4)]
        names = [f"{channel}_{statistic}" for channel in channels for statistic in statistics]
        return np.asarray([*names, "length"] if self.procedure_.include_length else names, dtype=object)

    @staticmethod
    def _summary(role: Any, X: Any) -> np.ndarray:
        from nirs4all_io.ragged import RaggedSeriesBatch

        from nirs4all.core.procedures import procedure_outputs

        if not isinstance(X, RaggedSeriesBatch):
            raise TypeError("RaggedSeriesEncoder requires a RaggedSeriesBatch; implicit padding or array conversion is not supported.")
        if not len(X):
            return np.empty((0, 0))
        placed = clone(role).set_params(offsets=X.offsets, presence=[1] * len(X))
        return np.asarray(procedure_outputs(placed, X.values)["features"], dtype=float)

    @staticmethod
    def _names(names: Any, channels: int) -> tuple[str, ...]:
        found = () if isinstance(names, str) else tuple(names)
        if len(set(found)) != channels or len(found) != channels or not all(isinstance(name, str) and name for name in found):
            raise ValueError(f"RaggedSeriesEncoder needs {channels} distinct names, one for each channel.")
        return found

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.three_d_array = True
        return tags
