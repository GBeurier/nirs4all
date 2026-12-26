"""What spectra measure: absorbance, reflectance, transmittance..."""

from __future__ import annotations

from enum import StrEnum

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
_OTHER_NAMES = {
    SignalType.ABSORBANCE: ("a", "abs", "absorption"),
    SignalType.REFLECTANCE: ("r", "ref", "refl"),
    SignalType.REFLECTANCE_PERCENT: ("%r", "r%", "percent_reflectance", "reflectance_percent"),
    SignalType.TRANSMITTANCE: ("t", "trans", "transmission"),
    SignalType.TRANSMITTANCE_PERCENT: ("%t", "t%", "percent_transmittance", "transmittance_percent"),
    SignalType.KUBELKA_MUNK: ("km", "kubelka-munk", "f(r)"),
    SignalType.LOG_1_R: ("log(1/r)", "-log(r)", "-log10(r)"),
    SignalType.LOG_1_T: ("log(1/t)", "-log(t)", "-log10(t)"),
}


def normalize_signal_type(signal_type: SignalTypeInput) -> SignalType:
    """The signal type with this name, such as "A", "%R" or "reflectance"."""
    name = str(signal_type).lower().strip()
    for signal in SignalType:
        if name == signal.value or name in _OTHER_NAMES.get(signal, ()):
            return signal
    raise ValueError(f"Unknown signal type '{signal_type}'. Valid options: {[signal.value for signal in SignalType]}")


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
