"""The axis of a dataset is the one that its files declare."""

import numpy as np

from nirs4all.data._features.axis import feature_index_axis, recorded_axis


def test_recorded_axis_never_invents_units():
    from nirs4all.data.dataset import SpectroDataset

    X = np.ones((2, 3), dtype=np.float32)
    nm = SpectroDataset("nm")
    nm.add_samples(X, headers=["1100", "1102", "1104"], header_unit="nm", indexes={"partition": "test"})
    assert recorded_axis(nm, 3) == {"values": [1100.0, 1102.0, 1104.0], "unit": "nm", "kind": "wavelength"}
    text = SpectroDataset("text")
    text.add_samples(X, headers=["a", "b", "c"], header_unit="text", indexes={"partition": "test"})
    assert recorded_axis(text, 3) == feature_index_axis(3)
    assert feature_index_axis(2) == {"values": [0.0, 1.0], "unit": None, "kind": "feature_index"}


def test_recorded_axis_ignores_the_implicit_cm1_default():
    """Numeric headers without a declared unit are indices, not wavenumbers."""
    from nirs4all.data.dataset import SpectroDataset

    X = np.ones((2, 3), dtype=np.float32)
    implicit = SpectroDataset("implicit")
    implicit.add_samples(X, headers=["0", "1", "2"], indexes={"partition": "test"})
    assert implicit.header_unit(0) == "cm-1"  # unchanged default for other callers
    assert not implicit.header_unit_recorded(0)
    assert recorded_axis(implicit, 3) == feature_index_axis(3)
    declared = SpectroDataset("declared")
    declared.add_samples(X, headers=["4000", "4002", "4004"], header_unit="cm-1", indexes={"partition": "test"})
    declared.add_samples(X, headers=["4000", "4002", "4004"], indexes={"partition": "test"})  # appending keeps the declaration
    assert declared.header_unit_recorded(0)
    assert recorded_axis(declared, 3)["kind"] == "wavenumber"
