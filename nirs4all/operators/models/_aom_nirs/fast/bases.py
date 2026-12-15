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

from typing import List, Optional, Sequence, Tuple

import numpy as np

from nirs4all.pipeline.dagml.methods_operands import PreprocessingPipeline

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
            normalisation bases. Enable absorbance for reflectance fractions only.
        asls_grid: optional sequence of ``(lam, p)`` pairs to add as
            AsLS baseline-corrected variants.
        osc_components: optional sequence of OSC component counts (each
            added as an OSC branch). Supervised — uses ``y`` at fit
            time and replays at predict.
        use_snv_osc: include an SNV+OSC compound base (typical NIRS
            production pipeline).
        use_whittaker_baseline: optional sequence of ``lam`` for
            symmetric Whittaker residuals.
    """
    bank: List[BaseTransform | PreprocessingPipeline] = []
    if use_raw:
        bank.append(RawBase())
    if use_absorbance:
        bank.append(PreprocessingPipeline("absorbance(eps=1e-06)", [{
            "class": "n4m:preprocessing.signal_conversion.to_absorbance", "params": {"epsilon": 1e-6},
        }]))
    if use_snv:
        bank.append(PreprocessingPipeline("snv", ["n4m:preprocessing.scatter.snv"]))
    if use_msc:
        bank.append(PreprocessingPipeline("msc", ["n4m:preprocessing.scatter.msc"]))
    if use_emsc:
        bank.append(PreprocessingPipeline("emsc(d=2)", [{
            "class": "n4m:preprocessing.scatter.emsc", "params": {"degree": 2},
        }]))
    if asls_grid:
        for lam, p in asls_grid:
            bank.append(PreprocessingPipeline(f"asls_l{lam:g}_p{p:g}", [{
                "class": "n4m:preprocessing.baselines.asls", "params": {"lam": lam, "p": p, "max_iter": 20},
            }]))
    if osc_components:
        for n in osc_components:
            bank.append(PreprocessingPipeline(f"osc_n{n}", [{
                "class": "n4m:preprocessing.orthogonalization.osc", "params": {"n_components": int(n)},
            }]))
    if use_snv_osc:
        bank.append(PreprocessingPipeline("snv_osc_n2", ["n4m:preprocessing.scatter.snv", {
            "class": "n4m:preprocessing.orthogonalization.osc", "params": {"n_components": 2},
        }]))
    if use_whittaker_baseline:
        for lam in use_whittaker_baseline:
            bank.append(PreprocessingPipeline(f"whittaker_baseline_l{lam:g}", [{
                "class": "n4m:preprocessing.baselines.asls", "params": {"lam": float(lam), "max_iter": 0},
            }]))
    if not bank:
        raise ValueError("build_base_bank produced an empty bank")
    return bank
