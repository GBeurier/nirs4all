from collections.abc import Sequence
from typing import Any, Literal

import numpy as np

IndexDict = dict[str, Any]
#: The rows of a dataset by the columns of its index, such as `{"partition": "train"}`. None is every row.
Selector = IndexDict | None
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


def get_num_samples(data: InputData | OutputData) -> int:
    if isinstance(data, np.ndarray):
        return int(data.shape[0])
    if isinstance(data, list) and data and isinstance(data[0], np.ndarray):
        return int(data[0].shape[0])
    raise TypeError("Expected ndarray or list of ndarray")
