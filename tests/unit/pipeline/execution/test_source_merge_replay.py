"""Archives of nirs4all 1.6.1 merge their sources again at prediction; the package alone must do it."""

import numpy as np
import pytest

from nirs4all.data.dataset import SpectroDataset
from nirs4all.pipeline.config.context import DataSelector, ExecutionContext, PipelineState, StepMetadata
from nirs4all.pipeline.execution.preprocessing import PreprocessingReplay


@pytest.mark.parametrize("step", [{"merge_sources": "concat"}, {"merge": {"sources": "concat"}}, {"merge": {"sources": "stack"}}])
def test_a_saved_source_merge_replays_without_the_former_engine(step):
    blocks = [np.arange(12.0).reshape(3, 4), 50 + np.arange(12.0).reshape(3, 4)]
    dataset = SpectroDataset("saved")
    dataset.add_samples(blocks, {"partition": "train"})
    context = ExecutionContext(selector=DataSelector(partition=None, processing=[["raw"], ["raw"]]), state=PipelineState(), metadata=StepMetadata())
    replay = PreprocessingReplay.capture(dataset, context)
    replay.steps = [(1, step)]
    values = np.hstack(blocks)
    np.testing.assert_array_equal(np.asarray(replay.transform(values)).reshape(3, -1), values)
