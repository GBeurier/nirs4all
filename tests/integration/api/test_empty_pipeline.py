"""An empty recipe is refused with a message that says what to add."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge

import nirs4all


@pytest.mark.parametrize("pipeline", [[], {"pipeline": []}, [[], [Ridge()]]], ids=["list", "mapping", "batch"])
def test_an_empty_pipeline_says_that_a_model_is_needed(pipeline):
    x = np.random.default_rng(0).normal(size=(12, 3))

    with pytest.raises(ValueError, match="the pipeline is empty: write at least a model step"):
        nirs4all.run(pipeline, (x, x[:, 0]), verbose=0, save_charts=False)
