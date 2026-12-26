"""Fixed-width host encodings of variable-length multichannel series."""

from collections.abc import Sequence
from numbers import Integral
from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_consistent_length, check_is_fitted


class RaggedSeriesEncoder(TransformerMixin, BaseEstimator):
    """Summarize each ragged series independently, without padding or resampling.

    Input is a :class:`nirs4all_io.ragged.RaggedSeriesBatch`. Each row contains
    a variable number of observations and the same number of channels. Output
    columns are ordered by channel, then by ``statistics``; the optional
    ``length`` column comes last. Standard deviation uses ``ddof=0``.

    Observations have equal weight: time coordinates are deliberately ignored.
    Empty series and nonfinite observed values are refused. Missing sources
    must be excluded by the source-presence policy before reaching this encoder.
    Fitting records the channel contract, not training values or lengths. New
    series lengths are therefore accepted by the fitted encoder.

    The procedure supplies an ordered list of statistic IDs (empty means
    all four). The IO batch supplies offsets and source presence on each
    call. This host contract excludes absent series and time weighting.
    Optional channel_names override positional channel labels.
    """

    n_features_in_: int
    n_features_out_: int
    channel_names_: tuple[str, ...]
    statistics_: tuple[str, ...]
    include_length_: bool
    min_observations_: int
    channel_bounds_: tuple[tuple[float, float], ...] | None
    feature_names_in_: np.ndarray

    def __init__(self, procedure: Any, *, channel_names: Sequence[str] | None = None) -> None:
        self.procedure = procedure
        self.channel_names = channel_names

    @staticmethod
    def _names(value: Any, n_channels: int, label: str) -> tuple[str, ...]:
        if isinstance(value, str) or not isinstance(value, (list, tuple, np.ndarray)):
            raise ValueError(f"{label} must contain one nonempty string per channel.")
        names = tuple(value)
        if len(names) != n_channels or any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
            raise ValueError(f"{label} must contain {n_channels} distinct nonempty strings.")
        return names

    @staticmethod
    def _validate_batch(X: Any, *, fitting: bool) -> Any:
        # Keep the public transform importable with older IO installations;
        # using ragged inputs requires the IO release that owns this type.
        from nirs4all_io.ragged import RaggedSeriesBatch

        if not isinstance(X, RaggedSeriesBatch):
            raise TypeError("RaggedSeriesEncoder requires a RaggedSeriesBatch; implicit padding or array conversion is not supported.")
        if fitting and not len(X):
            raise ValueError("RaggedSeriesEncoder requires at least one training series.")
        if X.values.dtype.kind not in "iuf" or not np.isfinite(X.values).all():
            raise ValueError("RaggedSeriesEncoder requires finite real numeric observations.")
        if np.any(X.lengths == 0):
            raise ValueError("RaggedSeriesEncoder does not accept empty series; filter absent sources before encoding.")
        return X

    @staticmethod
    def _validate_domain(batch: Any, minimum: int, bounds: tuple[tuple[float, float], ...] | None) -> None:
        if np.any(batch.lengths < minimum):
            raise ValueError(f"RaggedSeriesEncoder requires at least {minimum} observations per series.")
        if bounds is not None:
            limits = np.asarray(bounds, dtype=np.float64)
            if np.any(batch.values < limits[:, 0]) or np.any(batch.values > limits[:, 1]):
                raise ValueError("RaggedSeriesEncoder observations are outside the declared channel_bounds.")

    def fit(self, X: Any, y: Any = None) -> Self:
        """Record a channel contract from the supplied training rows only."""
        from sklearn.base import clone

        role = clone(self.procedure)
        if (role.offsets is not None or len(role.presence) or len(role.time_coordinates)
                or role.include_duration or role.include_presence or role.missing_policy != "reject"):
            raise ValueError("The host binds series offsets and presence and requires observed series without duration or presence columns")
        names_by_id = ("mean", "std", "min", "max")
        if not isinstance(role.statistics, (list, tuple)) or any(type(i) is not int or i not in range(4) for i in role.statistics):
            raise ValueError("statistics must be an ordered sequence of statistic IDs")
        if len(set(role.statistics)) != len(role.statistics):
            raise ValueError("statistics must not contain duplicates.")
        if type(role.include_length) is not bool:
            raise ValueError("include_length must be a boolean.")
        if isinstance(role.min_observations, (bool, np.bool_)) or not isinstance(role.min_observations, Integral) or role.min_observations < 1:
            raise ValueError("min_observations must be a positive integer.")
        batch = self._validate_batch(X, fitting=True)
        if y is not None:
            check_consistent_length(batch, y)
        n_channels = batch.shape[2]
        bounds = None
        if len(role.channel_bounds):
            raw = np.asarray(role.channel_bounds)
            if raw.shape == (2 * n_channels,):
                raw = raw.reshape(-1, 2)
            else:
                raise ValueError(f"channel_bounds must contain {n_channels} finite, ordered numeric pairs as a flat vector.")
            if (raw.dtype.kind not in "iuf" or not np.isfinite(raw).all()
                    or np.any(raw[:, 0] > raw[:, 1])):
                raise ValueError(f"channel_bounds must contain {n_channels} finite, ordered numeric (lower, upper) pairs.")
            with np.errstate(over="ignore", invalid="ignore"):
                limits = raw.astype(np.float64)
            if not np.isfinite(limits).all():
                raise ValueError("channel_bounds must remain finite when converted to float64.")
            bounds = tuple((float(lower), float(upper)) for lower, upper in limits)
        self._validate_domain(batch, int(role.min_observations), bounds)
        names = (tuple(f"channel_{index}" for index in range(n_channels)) if self.channel_names is None
                 else self._names(self.channel_names, n_channels, "channel_names"))
        self.n_features_in_ = n_channels
        self.channel_names_ = names
        self.statistics_ = tuple(names_by_id[i] for i in role.statistics) or names_by_id
        self.procedure_ = role
        self.include_length_ = role.include_length
        self.min_observations_ = int(role.min_observations)
        self.channel_bounds_ = bounds
        self.n_features_out_ = n_channels * len(self.statistics_) + int(self.include_length_)
        if self.channel_names is not None:
            self.feature_names_in_ = np.asarray(names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def transform(self, X: Any) -> np.ndarray:
        """Return independent per-channel summaries for new series lengths."""
        check_is_fitted(self, ["n_features_in_", "statistics_", "n_features_out_"])
        batch = self._validate_batch(X, fitting=False)
        if batch.shape[2] != self.n_features_in_:
            raise ValueError(f"RaggedSeriesEncoder expected {self.n_features_in_} channels, got {batch.shape[2]}.")
        from nirs4all.core.procedures import procedure_outputs

        if not len(batch):
            return np.empty((0, self.n_features_out_))
        self._validate_domain(batch, self.min_observations_, self.channel_bounds_)
        from sklearn.base import clone

        role = clone(self.procedure_).set_params(offsets=batch.offsets, presence=[1] * len(batch))
        output = np.asarray(procedure_outputs(role, batch.values)["features"], dtype=float)
        if not np.isfinite(output).all():
            raise ValueError("RaggedSeriesEncoder statistics overflowed; rescale observations before encoding.")
        return output

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        """Name output columns in their stable channel/statistic order."""
        check_is_fitted(self, ["channel_names_", "statistics_", "include_length_"])
        names = self.channel_names_
        if input_features is not None:
            names = self._names(input_features, self.n_features_in_, "input_features")
            if hasattr(self, "feature_names_in_") and names != self.channel_names_:
                raise ValueError("input_features must match the fitted channel_names.")
        features = [f"{name}_{statistic}" for name in names for statistic in self.statistics_]
        return np.asarray([*features, "length"] if self.include_length_ else features, dtype=object)

    def _more_tags(self) -> dict[str, Any]:
        return {"X_types": ["3darray"]}

    def __sklearn_tags__(self) -> Any:
        tags = super().__sklearn_tags__()
        tags.input_tags.two_d_array = False
        tags.input_tags.three_d_array = True
        return tags
