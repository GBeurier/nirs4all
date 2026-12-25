from collections.abc import Sequence

# Import DataSelector for type annotations
from typing import TYPE_CHECKING, Any, Literal, Union, overload

import numpy as np

if TYPE_CHECKING:
    from nirs4all.pipeline.config.context import DataSelector, ExecutionContext

IndexDict = dict[str, Any]
# Selector can be either dict (legacy) or DataSelector (new typed) or ExecutionContext
Selector = Union[IndexDict, 'DataSelector', 'ExecutionContext', None]  # noqa: UP007
SourceSelector = int | list[int] | None
OutputData = np.ndarray | list[np.ndarray]
InputData = np.ndarray | list[np.ndarray]
InputFeatures = list[np.ndarray] | list[list[np.ndarray]]
Layout = Literal["2d", "3d", "2d_t", "3d_i"]
InputTarget = np.ndarray | Sequence

# Indexer-specific types
SampleIndices = list[int] | np.ndarray
PartitionType = Literal["train", "test", "val", "validation"]
ProcessingList = list[str]
SampleConfig = dict[str, Any]


def as_block(values: Any) -> Any:
    """Return the values of a source as an array, with a table of real numbers in float64.

    Images, series and words keep their type. Series of uneven lengths stay as they are for their encoder.
    """
    if hasattr(values, "take_rows"):
        return values
    array = np.asarray(values)
    return array.astype(np.float64, copy=False) if array.ndim == 2 and array.dtype.kind == "f" else array


def get_num_samples(data: InputData | OutputData) -> int:
    if isinstance(data, np.ndarray):
        return int(data.shape[0])
    if isinstance(data, list) and data and isinstance(data[0], np.ndarray):
        return int(data[0].shape[0])
    raise TypeError("Expected ndarray or list of ndarray")
