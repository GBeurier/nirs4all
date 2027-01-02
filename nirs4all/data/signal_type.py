"""What spectra measure: absorbance, reflectance, transmittance..."""

from __future__ import annotations

import json
import os
from enum import StrEnum

import nirs4all_io as nio
import numpy as np
from nirs4all_io.frame import write_message


class SignalType(StrEnum):
    """What the values of a spectrum are."""

    ABSORBANCE = "absorbance"
    REFLECTANCE = "reflectance"  # From 0 to 1.
    REFLECTANCE_PERCENT = "reflectance%"
    TRANSMITTANCE = "transmittance"  # From 0 to 1.
    TRANSMITTANCE_PERCENT = "transmittance%"
    KUBELKA_MUNK = "kubelka_munk"
    LOG_1_R = "log_1_r"
    LOG_1_T = "log_1_t"
    AUTO = "auto"  # Found from the values at the first reading.
    UNKNOWN = "unknown"
    PREPROCESSED = "preprocessed"


SignalTypeInput = str | SignalType


def normalize_signal_type(signal_type: SignalTypeInput) -> SignalType:
    """The signal type with this name, such as "A", "%R" or "reflectance". IO has the list of the names."""
    name = nio.normalize_signal_type(str(signal_type))
    return next(signal for signal in SignalType if nio.normalize_signal_type(signal.value) == name)


def detect_signal_type(
    spectra: np.ndarray, wavelengths: np.ndarray | None = None, wavelength_unit: str = "nm", confidence_threshold: float | None = None,
) -> tuple[SignalType, float, str]:
    """Find what spectra measure from their values, with the detector of `n4m`.

    Args:
        spectra: One row for each sample. The missing cells are left out.
        wavelengths: The bands of the columns. They show the water bands, which tell reflectance from transmittance.
        wavelength_unit: "nm" or "cm-1".
        confidence_threshold: The least confidence for a known type. IO defaults to 0.7.

    Returns:
        The signal type, its confidence from 0 to 1, and the reason.
    """
    x = np.atleast_2d(spectra)
    columns = {"position": np.arange(len(x))} | ({} if wavelengths is None else {"bands": np.asarray(wavelengths, dtype=float)})
    return _signal(x, write_message({"rows": len(x), "cols": x.shape[1], "unit": wavelength_unit, "confidence_threshold": confidence_threshold}, columns))


def _signal(x: np.ndarray, info: bytes) -> tuple[SignalType, float, str]:
    """The signal of these rows. `info` is a frame that says what IO knows of them."""
    import n4m
    from nirs4all_core._native import dataset_signal_json

    if x.ndim != 2:
        raise ValueError("The spectra are a matrix with one row for each sample")
    library = os.environ.get("N4M_LIBRARY_PATH") or str(n4m.library_path())
    answer = json.loads(dataset_signal_json(info, np.asarray(x, dtype="<f8").tobytes(), library))
    return SignalType(answer["signal"]), answer["confidence"], answer["reason"]
