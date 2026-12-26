"""The baseline corrections of the package ``pybaselines``."""

from __future__ import annotations

from typing import Any, Self

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted

_METHODS = {
    "whittaker": "asls iasls airpls arpls drpls iarpls aspls psalsa derpsalsa",
    "polynomial": "poly modpoly imodpoly penalized_poly loess quant_reg",
    "morphological": "mor imor mormol amormol rolling_ball mwmv tophat mpspline jbcd",
    "spline": "mixture_model irsqr corner_cutting pspline_asls pspline_iasls pspline_airpls pspline_arpls pspline_drpls "
              "pspline_iarpls pspline_aspls pspline_psalsa pspline_derpsalsa",
    "smooth": "noise_median snip swima ipsa",
    "classification": "dietrich golotvin std_distribution fastchrom cwt_br",
    "optimizers": "collab_pls optimize_extended_range adaptive_minmax",
    "misc": "interp_pts beads",
}
#: The module and the function of ``pybaselines`` for each method.
PYBASELINES_METHODS = {name: (module, name) for module, names in _METHODS.items() for name in names.split()}


def _checked(method: str) -> str:
    if method.lower() not in PYBASELINES_METHODS:
        raise ValueError(f"Unknown baseline method '{method}'. Available methods: {', '.join(sorted(PYBASELINES_METHODS))}")
    return method.lower()


def pybaseline_correction(spectra: np.ndarray, method: str = "asls", **kwargs: Any) -> np.ndarray:
    """Subtract from each spectrum the baseline that a method of ``pybaselines`` finds.

    Args:
        spectra: One row for each sample.
        method: A name of :data:`PYBASELINES_METHODS`.
        **kwargs: The options of this method, such as ``lam=1e5``.

    Example:
        >>> corrected = pybaseline_correction(spectra, method="airpls", lam=1e5)
    """
    module, name = PYBASELINES_METHODS[_checked(method)]
    try:
        import pybaselines
    except ImportError as error:
        raise ImportError("pybaselines is required for baseline correction. Install it with: pip install pybaselines") from error
    baseline = getattr(getattr(pybaselines, module), name)
    return np.stack([row - baseline(row, **kwargs)[0] for row in np.asarray(spectra, dtype=float)])


class PyBaselineCorrection(TransformerMixin, BaseEstimator):
    """A baseline correction of ``pybaselines`` as a transformer. Several of them are also in ``n4m.roles``.

    Args:
        method: A name of :data:`PYBASELINES_METHODS`. :meth:`list_methods` sorts them by family.
        **method_params: The options of this method, such as ``lam``, ``p``, ``poly_order`` or ``max_half_window``.

    Example:
        >>> PyBaselineCorrection(method="airpls", lam=1e5).fit_transform(spectra)

    The page https://pybaselines.readthedocs.io describes the methods and their options.
    """

    def __init__(self, method: str = "asls", **method_params: Any) -> None:
        self.method = method
        self.method_params = method_params

    def fit(self, X: Any, y: Any = None) -> Self:
        """Check the method and the shape of the spectra: a baseline learns nothing from other rows."""
        _checked(self.method)
        self.n_features_in_ = check_array(X).shape[1]
        return self

    def transform(self, X: Any) -> np.ndarray:
        """The spectra without their baselines."""
        check_is_fitted(self, "n_features_in_")
        return pybaseline_correction(check_array(X), self.method, **self.method_params)

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """The method and its options."""
        return {"method": self.method, **self.method_params}

    def set_params(self, **params: Any) -> Self:
        """Change the method or its options."""
        self.method = params.pop("method", self.method)
        self.method_params = {**self.method_params, **params}
        return self

    @staticmethod
    def list_methods() -> dict[str, list[str]]:
        """The methods of each family."""
        return {module: names.split() for module, names in _METHODS.items()}
