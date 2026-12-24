"""The sample augmenter asks for the wavelengths that ``roles.Temperature`` needs."""

import numpy as np
import pytest
from n4m import roles

from nirs4all.operators.augmentation.native import as_augmenter


class TestTemperatureAugmenterTransform:
    def test_transform_without_wavelengths_raises_error(self):
        with pytest.raises(ValueError, match="requires wavelengths"):
            as_augmenter(roles.Temperature()).fit_transform(np.random.default_rng(42).random((10, 100)) + 0.5)
