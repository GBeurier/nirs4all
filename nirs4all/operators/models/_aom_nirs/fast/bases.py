"""Nonlinear base transforms for FastAOM.

A *base* is a (possibly non-linear) preprocessing of the spectra
``B(X) ∈ R^{n x p}`` that is applied **before** any linear chain. Because
most useful spectral pre-treatments are non-linear (SNV, MSC, EMSC,
absorbance, ASLS baseline removal), and because the screening / low-rank
machinery only works on the linear part, we keep the number of bases
very small (≤ ~6) and explore the linear chain space inside each base.

Each base implements a minimal fold-aware interface::

    base.fit(X_train, y_train=None) -> self
    base.transform(X) -> ndarray (n, p)
    base.fit_transform(X_train, y_train=None) -> ndarray
    base.signature -> str

The first four (raw / absorbance / SNV / MSC) are stateless or
row-statistic-based; EMSC and ASLS / Whittaker fit a reference (or
baseline parameters) on the *training fold* only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from nirs4all.operators.models._aom_nirs.pls.preprocessing import PreprocessingPipeline


# ---------------------------------------------------------------------------
# Base protocol
# ---------------------------------------------------------------------------


class BaseTransform:
    """Protocol for fold-aware nonlinear base transforms."""

    name: str

    @property
    def signature(self) -> str:  # pragma: no cover - thin alias
        return self.name

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "BaseTransform":
        raise NotImplementedError

    def transform(self, X: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> np.ndarray:
        return self.fit(X, y=y).transform(X)


# ---------------------------------------------------------------------------
# Raw / absorbance
# ---------------------------------------------------------------------------


class RawBase(BaseTransform):
    """Identity base: ``B(X) = X``."""

    name = "raw"

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "RawBase":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=float)


class AbsorbanceBase(BaseTransform):
    """Absorbance from reflectance: ``B(X) = -log10(clip(X, eps, 1))``.

    Reflectance is expected to lie in (0, 1]. If the data is already in
    absorbance space (e.g. negative values, magnitudes far outside
    [0, 1]) the transform falls back to identity to avoid producing NaN
    values that would break downstream models — the fallback is recorded
    in :attr:`fallback_to_identity_`.
    """

    name = "absorbance"

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.fallback_to_identity_: bool = False

    @property
    def signature(self) -> str:
        return f"absorbance(eps={self.eps:g})"

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "AbsorbanceBase":
        X = np.asarray(X, dtype=float)
        # Heuristic: reflectance should be in (0, 1] with most mass in [0.05, 1].
        # Reject if there are negative values or extreme values that indicate
        # we are already in absorbance / log-reflectance / derivative space.
        if X.size and (np.min(X) < 0.0 or np.max(X) > 5.0):
            self.fallback_to_identity_ = True
        else:
            self.fallback_to_identity_ = False
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.fallback_to_identity_:
            return X.copy()
        clipped = np.clip(X, self.eps, None)
        return -np.log10(clipped)


# ---------------------------------------------------------------------------
# SNV / MSC / EMSC
# ---------------------------------------------------------------------------


class EMSCBase(BaseTransform):
    """Extended MSC with polynomial wavelength terms.

    For each row ``x`` and a reference mean ``m`` (fit on the training
    fold), fit ``a + b * m + c1 * t + c2 * t^2 + ... + cD * t^D ≈ x``
    and return ``(x - a - c1 t - ... - cD t^D) / b``. Reduces to MSC
    when ``degree == 0``.
    """

    name = "emsc"

    def __init__(self, degree: int = 2) -> None:
        if degree < 0:
            raise ValueError("degree must be >= 0")
        self.degree = int(degree)
        self.reference_: Optional[np.ndarray] = None
        self._t: Optional[np.ndarray] = None
        self._basis: Optional[np.ndarray] = None
        self._pinv: Optional[np.ndarray] = None

    @property
    def signature(self) -> str:
        return f"emsc(d={self.degree})"

    def _build_basis(self, p: int) -> None:
        t = np.linspace(-1.0, 1.0, p)
        ref = self.reference_
        assert ref is not None
        cols = [np.ones(p), ref]
        for k in range(1, self.degree + 1):
            cols.append(t**k)
        basis = np.column_stack(cols)  # shape (p, 2 + degree)
        self._basis = basis
        # Least-squares pseudo-inverse for the design matrix.
        self._pinv = np.linalg.pinv(basis)
        self._t = t

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "EMSCBase":
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("EMSCBase expects a 2D array")
        self.reference_ = X.mean(axis=0)
        self._build_basis(X.shape[1])
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.reference_ is None or self._basis is None or self._pinv is None:
            raise RuntimeError("EMSCBase.transform called before fit")
        X = np.asarray(X, dtype=float)
        # coeffs shape: (n, 2 + degree); columns are [a, b, c1, ..., cD]
        coeffs = X @ self._pinv.T
        a = coeffs[:, 0]
        b = coeffs[:, 1]
        # Reconstruct the polynomial baseline (without the reference term).
        if self.degree > 0:
            poly = coeffs[:, 2:] @ self._basis[:, 2:].T
        else:
            poly = np.zeros_like(X)
        denom = np.where(np.abs(b) < 1e-8, 1.0, b)
        return (X - a[:, None] - poly) / denom[:, None]


# ---------------------------------------------------------------------------
# Whittaker baseline corrections (fold-aware via deterministic params)
# ---------------------------------------------------------------------------


class WhittakerBaseLine(BaseTransform):
    """Whittaker smoother used as a baseline estimator: ``B(X) = X - smooth(X)``.

    The smoother is *linear* given lambda but is plugged in here as a base
    because the **subtraction** of the smoothed signal is what we want to
    feed the linear chains downstream. The smoother itself shares the
    parent ``aompls.WhittakerOperator``.
    """

    def __init__(self, lam: float = 1e5) -> None:
        if lam <= 0:
            raise ValueError("lam must be > 0")
        self.lam = float(lam)
        self._op = None

    @property
    def name(self) -> str:
        return f"whittaker_baseline_l{self.lam:g}"

    @property
    def signature(self) -> str:
        return self.name

    def fit(self, X: np.ndarray, y: Optional[np.ndarray] = None) -> "WhittakerBaseLine":
        # Lazy import to avoid circular dependencies during package init.
        from nirs4all.operators.models._aom_nirs.pls.operators import WhittakerOperator

        self._op = WhittakerOperator(lam=self.lam)
        self._op.fit(np.asarray(X))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self._op is None:
            raise RuntimeError("WhittakerBaseLine.transform called before fit")
        X = np.asarray(X, dtype=float)
        return X - self._op.transform(X)


# ---------------------------------------------------------------------------
# Default bank
# ---------------------------------------------------------------------------


def build_base_bank(
    use_raw: bool = True,
    use_absorbance: bool = True,
    use_snv: bool = True,
    use_msc: bool = True,
    use_emsc: bool = False,
    asls_grid: Optional[Sequence[Tuple[float, float]]] = None,
    osc_components: Optional[Sequence[int]] = None,
    use_snv_osc: bool = False,
    use_whittaker_baseline: Optional[Sequence[float]] = None,
) -> List[BaseTransform | PreprocessingPipeline]:
    """Construct a default bank of nonlinear / supervised bases.

    Args:
        use_raw / use_absorbance / use_snv / use_msc / use_emsc: toggle
            simple normalisation bases.
        asls_grid: optional sequence of ``(lam, p)`` pairs to add as
            AsLS baseline-corrected variants.
        osc_components: optional sequence of OSC component counts (each
            added as an OSC branch). Supervised — uses ``y`` at fit
            time and replays at predict.
        use_snv_osc: include an SNV+OSC compound base (typical NIRS
            production pipeline).
        use_whittaker_baseline: optional sequence of ``lam`` for
            :class:`WhittakerBaseLine` bases.
    """
    bank: List[BaseTransform | PreprocessingPipeline] = []
    if use_raw:
        bank.append(RawBase())
    if use_absorbance:
        bank.append(AbsorbanceBase())
    if use_snv:
        bank.append(PreprocessingPipeline("snv", "n4m:preprocessing.scatter.snv"))
    if use_msc:
        bank.append(PreprocessingPipeline("msc", "n4m:preprocessing.scatter.msc"))
    if use_emsc:
        bank.append(EMSCBase(degree=2))
    if asls_grid:
        for lam, p in asls_grid:
            bank.append(PreprocessingPipeline(f"asls_l{lam:g}_p{p:g}", {
                "class": "n4m:preprocessing.baselines.asls", "params": {"lam": lam, "p": p, "max_iter": 20},
            }))
    if osc_components:
        for n in osc_components:
            bank.append(PreprocessingPipeline(f"osc_n{n}", {
                "class": "n4m:preprocessing.orthogonalization.osc", "params": {"n_components": int(n)},
            }))
    if use_snv_osc:
        bank.append(PreprocessingPipeline("snv_osc_n2", "n4m:preprocessing.scatter.snv", {
            "class": "n4m:preprocessing.orthogonalization.osc", "params": {"n_components": 2},
        }))
    if use_whittaker_baseline:
        for lam in use_whittaker_baseline:
            bank.append(WhittakerBaseLine(lam=float(lam)))
    if not bank:
        raise ValueError("build_base_bank produced an empty bank")
    return bank
