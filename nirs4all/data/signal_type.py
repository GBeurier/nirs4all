"""
Signal type management for spectroscopy data.

This module provides:
- SignalType enum for absorbance, reflectance, transmittance
- Autodetection heuristics based on value ranges and band directions
- Conversion utilities between signal types
"""

from enum import StrEnum

import numpy as np


class SignalType(StrEnum):
    """
    Spectral signal types for NIRS/spectroscopy data.

    Defines the measurement type of spectral data. String values ensure
    backward compatibility with config files.
    """
    # Core types
    ABSORBANCE = "absorbance"              # A, typically [0, 3+], log(1/R) or log(1/T)
    REFLECTANCE = "reflectance"            # R, fractional [0, 1]
    REFLECTANCE_PERCENT = "reflectance%"   # %R, percentage [0, 100]
    TRANSMITTANCE = "transmittance"        # T, fractional [0, 1]
    TRANSMITTANCE_PERCENT = "transmittance%"  # %T, percentage [0, 100]

    # Special types
    KUBELKA_MUNK = "kubelka_munk"          # F(R) = (1-R)²/(2R)
    LOG_1_R = "log_1_r"                    # log(1/R) - pseudo-absorbance from reflectance
    LOG_1_T = "log_1_t"                    # log(1/T) - absorbance from transmittance

    # Detection states
    AUTO = "auto"                          # Auto-detect on first use
    UNKNOWN = "unknown"                    # Cannot be determined (preprocessed data)
    PREPROCESSED = "preprocessed"          # Data has been preprocessed (derivative, SNV, etc.)

    @property
    def is_percent(self) -> bool:
        """Check if this is a percentage-based signal type."""
        return self in (SignalType.REFLECTANCE_PERCENT, SignalType.TRANSMITTANCE_PERCENT)

    @property
    def is_fraction(self) -> bool:
        """Check if this is a fractional [0, 1] signal type."""
        return self in (SignalType.REFLECTANCE, SignalType.TRANSMITTANCE)

    @property
    def is_absorbance_like(self) -> bool:
        """Check if this is absorbance or pseudo-absorbance."""
        return self in (
            SignalType.ABSORBANCE,
            SignalType.LOG_1_R,
            SignalType.LOG_1_T,
            SignalType.KUBELKA_MUNK
        )

    @property
    def is_reflectance_based(self) -> bool:
        """Check if this is any reflectance-based signal."""
        return self in (SignalType.REFLECTANCE, SignalType.REFLECTANCE_PERCENT)

    @property
    def is_transmittance_based(self) -> bool:
        """Check if this is any transmittance-based signal."""
        return self in (SignalType.TRANSMITTANCE, SignalType.TRANSMITTANCE_PERCENT)

    @property
    def is_determinable(self) -> bool:
        """Check if this is a known, determinable signal type."""
        return self not in (SignalType.AUTO, SignalType.UNKNOWN, SignalType.PREPROCESSED)

    @classmethod
    def from_string(cls, value: str) -> "SignalType":
        """
        Parse signal type from various string representations.

        Args:
            value: String representation (e.g., "A", "R", "%R", "absorbance", etc.)

        Returns:
            SignalType enum value
        """
        if isinstance(value, SignalType):
            return value

        value_lower = value.lower().strip()

        # Common abbreviations and variations
        mappings = {
            # Absorbance
            "a": cls.ABSORBANCE,
            "abs": cls.ABSORBANCE,
            "absorbance": cls.ABSORBANCE,
            "absorption": cls.ABSORBANCE,

            # Reflectance
            "r": cls.REFLECTANCE,
            "ref": cls.REFLECTANCE,
            "refl": cls.REFLECTANCE,
            "reflectance": cls.REFLECTANCE,

            # Reflectance percent
            "%r": cls.REFLECTANCE_PERCENT,
            "r%": cls.REFLECTANCE_PERCENT,
            "reflectance%": cls.REFLECTANCE_PERCENT,
            "percent_reflectance": cls.REFLECTANCE_PERCENT,
            "reflectance_percent": cls.REFLECTANCE_PERCENT,

            # Transmittance
            "t": cls.TRANSMITTANCE,
            "trans": cls.TRANSMITTANCE,
            "transmittance": cls.TRANSMITTANCE,
            "transmission": cls.TRANSMITTANCE,

            # Transmittance percent
            "%t": cls.TRANSMITTANCE_PERCENT,
            "t%": cls.TRANSMITTANCE_PERCENT,
            "transmittance%": cls.TRANSMITTANCE_PERCENT,
            "percent_transmittance": cls.TRANSMITTANCE_PERCENT,
            "transmittance_percent": cls.TRANSMITTANCE_PERCENT,

            # Kubelka-Munk
            "km": cls.KUBELKA_MUNK,
            "kubelka_munk": cls.KUBELKA_MUNK,
            "kubelka-munk": cls.KUBELKA_MUNK,
            "f(r)": cls.KUBELKA_MUNK,

            # Log transforms
            "log(1/r)": cls.LOG_1_R,
            "log_1_r": cls.LOG_1_R,
            "-log(r)": cls.LOG_1_R,
            "-log10(r)": cls.LOG_1_R,
            "log(1/t)": cls.LOG_1_T,
            "log_1_t": cls.LOG_1_T,
            "-log(t)": cls.LOG_1_T,
            "-log10(t)": cls.LOG_1_T,

            # Special
            "auto": cls.AUTO,
            "unknown": cls.UNKNOWN,
            "preprocessed": cls.PREPROCESSED,
        }

        if value_lower in mappings:
            return mappings[value_lower]

        # Try direct enum value match
        try:
            return cls(value_lower)
        except ValueError:
            raise ValueError(
                f"Unknown signal type '{value}'. Valid options: "
                f"{[e.value for e in cls]}"
            ) from None

# Type alias for input flexibility
SignalTypeInput = str | SignalType

def normalize_signal_type(signal_type: SignalTypeInput) -> SignalType:
    """
    Normalize a signal type input to SignalType enum.

    Args:
        signal_type: String or SignalType enum

    Returns:
        SignalType enum value
    """
    if isinstance(signal_type, SignalType):
        return signal_type
    return SignalType.from_string(signal_type)


def detect_signal_type(
    spectra: np.ndarray,
    wavelengths: np.ndarray | None = None,
    wavelength_unit: str = "nm",
    confidence_threshold: float = 0.7,
) -> tuple[SignalType, float, str]:
    """
    Convenience function to detect signal type.

    Args:
        spectra: Spectral data array (n_samples, n_features)
        wavelengths: Optional wavelength values for band analysis
        wavelength_unit: Declared coordinate unit, nm, um or cm-1.
        confidence_threshold: Minimum confidence for a definite signal type.

    Returns:
        Tuple of (SignalType, confidence, reason)

    Example:
        >>> spectra = np.random.rand(100, 500) * 0.8  # Values in [0, 0.8]
        >>> signal_type, confidence, reason = detect_signal_type(spectra)
        >>> print(f"Detected: {signal_type.value} ({confidence:.0%})")
    """
    from n4m import roles

    from nirs4all.api.catalog import procedure_outputs

    if not spectra.size:
        return SignalType.UNKNOWN, 0.0, "Empty data"
    role = roles.SignalTypeDetector(wavelength_unit=wavelength_unit, include_reason=True, confidence_threshold=confidence_threshold)
    result = procedure_outputs(role, np.atleast_2d(spectra), axis=wavelengths)
    # Methods reports centered data as unknown with an explanatory reason.
    types = (SignalType.UNKNOWN, SignalType.ABSORBANCE, SignalType.REFLECTANCE, SignalType.REFLECTANCE_PERCENT,
             SignalType.TRANSMITTANCE, SignalType.TRANSMITTANCE_PERCENT)
    return types[int(result["signal_type"])], float(result["confidence"]), result["reason"][0]
