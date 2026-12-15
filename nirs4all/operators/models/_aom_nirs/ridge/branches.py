"""Branch preprocessing factory for AOM-Ridge.

Branches are sklearn-style transformers applied *before* feature centering
and the AOM dual Ridge. Most are non-linear (per-sample normalisation), so
their parameters (e.g. the MSC reference spectrum, the EMSC mean spectrum,
or the OSC orthogonal projection) must be fitted on the training fold only
- never on the union of train + validation rows.

Two flavours of branches are supported:

- *Stateless* branches (e.g. ``"snv"``, ``"asls"``): every spectrum is
  normalised in isolation. ``fit_transform`` and ``transform`` produce the
  same result, no training-side state leaks.
- *Fitted* branches (``"msc"``, ``"emsc1"``, ``"emsc2"``, all OSC variants
  and any pipeline containing them): training-fold means or supervised
  projections are stored at fit time and replayed at transform time. The
  fold-local CV path must therefore call ``fit_transform`` on the training
  rows and ``transform`` on the validation rows.

The strict-linear AOM operator bank stays the same; what changes is that
the fold-local CV path can now wrap the bank inside a per-branch
``fit_transform`` step that the validation rows go through unchanged.
"""

from __future__ import annotations

import numpy as np

from nirs4all.operators.transforms import ExtendedMultiplicativeScatterCorrection
from nirs4all.pipeline.dagml.methods_operands import PreprocessingPipeline

BRANCH_NONE = "none"
BRANCH_SNV = "snv"
BRANCH_MSC = "msc"
BRANCH_OSC = "osc"
BRANCH_OSC1 = "osc1"
BRANCH_OSC2 = "osc2"
BRANCH_OSC3 = "osc3"
BRANCH_EMSC1 = "emsc1"
BRANCH_EMSC2 = "emsc2"
BRANCH_ASLS = "asls"
BRANCH_ASLS_SOFT = "asls_soft"
BRANCH_ASLS_MEDIUM = "asls_medium"
BRANCH_ASLS_HARD = "asls_hard"
BRANCH_SNV_OSC = "snv_osc"
BRANCH_MSC_OSC = "msc_osc"
BRANCH_SNV_ASLS = "snv_asls"
BRANCH_MSC_ASLS = "msc_asls"

VALID_BRANCHES = (
    BRANCH_NONE,
    BRANCH_SNV,
    BRANCH_MSC,
    BRANCH_OSC,
    BRANCH_OSC1,
    BRANCH_OSC2,
    BRANCH_OSC3,
    BRANCH_EMSC1,
    BRANCH_EMSC2,
    BRANCH_ASLS,
    BRANCH_ASLS_SOFT,
    BRANCH_ASLS_MEDIUM,
    BRANCH_ASLS_HARD,
    BRANCH_SNV_OSC,
    BRANCH_MSC_OSC,
    BRANCH_SNV_ASLS,
    BRANCH_MSC_ASLS,
)

# Stateless branches do not store any training-time parameters; ``fit_transform``
# and ``transform`` behave identically. Only SNV qualifies — even ASLS, which
# computes a fresh per-sample baseline and has no training-time state, is
# implemented via a class with a non-trivial ``fit`` we still want to call
# explicitly on the training rows for clarity.
_STATELESS = frozenset({BRANCH_SNV})


def make_branch_preproc(branch: str):
    """Return a fresh sklearn-style transformer for ``branch``.

    ``"none"`` returns ``None`` (the caller must skip the transform step).

    For all other branches this returns a fresh transformer instance with
    the standard ``fit(X[, y]) / transform(X) / fit_transform(X[, y])``
    interface so the fold-local CV path can fit on training rows only.
    """
    if branch == BRANCH_NONE:
        return None
    if branch in (BRANCH_EMSC1, BRANCH_EMSC2):
        return ExtendedMultiplicativeScatterCorrection(degree=1 if branch == BRANCH_EMSC1 else 2)
    if branch not in VALID_BRANCHES:
        raise ValueError(f"unknown branch {branch!r}, expected one of {VALID_BRANCHES}")

    snv = "n4m:preprocessing.scatter.snv"
    msc = "n4m:preprocessing.scatter.msc"
    osc = {"class": "n4m:preprocessing.orthogonalization.osc", "params": {"n_components": {BRANCH_OSC1: 1, BRANCH_OSC3: 3}.get(branch, 2)}}
    asls = {"class": "n4m:preprocessing.baselines.asls", "params": {"lam": {BRANCH_ASLS_SOFT: 1e4, BRANCH_ASLS_HARD: 1e8}.get(branch, 1e6)}}
    if branch in (BRANCH_OSC, BRANCH_OSC1, BRANCH_OSC2, BRANCH_OSC3):
        return PreprocessingPipeline(branch, [osc])
    if branch in (BRANCH_ASLS, BRANCH_ASLS_SOFT, BRANCH_ASLS_MEDIUM, BRANCH_ASLS_HARD):
        return PreprocessingPipeline(branch, [asls])
    steps = {
        BRANCH_SNV: [snv], BRANCH_MSC: [msc],
        BRANCH_SNV_OSC: [snv, osc], BRANCH_MSC_OSC: [msc, osc],
        BRANCH_SNV_ASLS: [snv, asls], BRANCH_MSC_ASLS: [msc, asls],
    }
    return PreprocessingPipeline(branch, steps[branch])


def is_stateless(branch: str) -> bool:
    """Return ``True`` only for branches whose ``transform`` ignores training data.

    Stateless branches normalise each sample independently and do not need
    fold-local refitting for correctness. They are still wrapped in
    ``fit_transform`` so the CV path treats them uniformly.
    """
    return branch in _STATELESS


def fit_transform_branch(preproc, X: np.ndarray, y: np.ndarray | None = None) -> np.ndarray:
    """Fit on branch training rows, forwarding the supervised target."""
    Xa = np.asarray(X, dtype=float)
    return Xa if preproc is None else np.asarray(preproc.fit_transform(Xa, y), dtype=float)


def apply_branch_train(
    branch: str, X_tr: np.ndarray, y_tr: np.ndarray | None = None,
):
    """Fit a fresh branch transformer on ``X_tr`` and return ``(preproc, X_tr_proc)``.

    For ``"none"`` returns ``(None, X_tr)`` unchanged. ``y_tr`` is forwarded
    to the underlying estimator when provided so supervised branches
    (e.g. OSC) can fit their projection on the training fold.
    """
    preproc = make_branch_preproc(branch)
    if preproc is None:
        return None, np.asarray(X_tr, dtype=float)
    X_proc = fit_transform_branch(preproc, X_tr, y_tr)
    return preproc, X_proc


def apply_branch_transform(preproc, X: np.ndarray) -> np.ndarray:
    """Apply an already-fitted branch transformer to ``X``.

    Passes ``X`` through unchanged when ``preproc is None`` (branch="none").
    """
    if preproc is None:
        return np.asarray(X, dtype=float)
    return np.asarray(preproc.transform(np.asarray(X, dtype=float)), dtype=float)
