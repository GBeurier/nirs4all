"""What spectra measure: absorbance, reflectance, transmittance..."""

from __future__ import annotations

from enum import StrEnum

import nirs4all_io as nio
import numpy as np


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
    spectra: np.ndarray, wavelengths: np.ndarray | None = None, wavelength_unit: str = "nm", confidence_threshold: float = 0.7,
) -> tuple[SignalType, float, str]:
    """Find what spectra measure from their values, with the detector of `n4m`.

    Args:
        spectra: One row for each sample.
        wavelengths: The bands of the columns. They show the water bands, which tell reflectance from transmittance.
        wavelength_unit: "nm" or "cm-1".
        confidence_threshold: The least confidence for a known type.

    Returns:
        The signal type, its confidence from 0 to 1, and the reason.
    """
    from n4m import roles

    from nirs4all.core.procedures import procedure_outputs

    if not spectra.size:
        return SignalType.UNKNOWN, 0.0, "Empty data"
    role = roles.SignalTypeDetector(wavelength_unit=wavelength_unit, include_reason=True, confidence_threshold=confidence_threshold)
    result = procedure_outputs(role, np.atleast_2d(spectra), axis=wavelengths)
    types = (SignalType.UNKNOWN, SignalType.ABSORBANCE, SignalType.REFLECTANCE, SignalType.REFLECTANCE_PERCENT, SignalType.TRANSMITTANCE, SignalType.TRANSMITTANCE_PERCENT)
    return types[int(result["signal_type"])], float(result["confidence"]), result["reason"][0]
