"""Target grids that the resampler controller reads from the n4m operator."""

import numpy as np
from n4m import roles

from nirs4all.controllers.data.resampler import ResamplerController


def test_controller_preserves_none_and_accepts_flat_json_wavelength_lists():
    controller = ResamplerController()
    assert controller._get_target_wavelengths_for_source(roles.Resampler(tgt_min=1000, tgt_step=50, tgt_n=17), 0, 1) is None
    np.testing.assert_array_equal(
        controller._get_target_wavelengths_for_source(roles.Resampler(target_wavelengths=[1000, 1200, 1400]), 0, 1),
        [1000, 1200, 1400],
    )
