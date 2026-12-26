"""The two checks of `nirs4all --test-install` and `nirs4all --test-integration`."""

import importlib
import sys
from importlib import metadata
from typing import Any

import numpy as np
from packaging.requirements import Requirement

from nirs4all.core.logging import get_logger

logger = get_logger(__name__)

# The names to import, for the packages that have another one.
_IMPORTS = {
    "scikit-learn": "sklearn", "pyyaml": "yaml", "nirs4all-methods": "n4m", "nirs4all-core": "nirs4all_core",
    "nirs4all-formats": "nirs4all_formats", "nirs4all-io": "nirs4all_io",
}


def test_installation() -> bool:
    """Import each required package and compare its version with the one that nirs4all needs.

    Returns:
        Whether all of them are there.
    """
    logger.info(f"Python {sys.version.split()[0]}")
    try:
        requirements = metadata.requires("nirs4all") or []
    except metadata.PackageNotFoundError:
        logger.error("nirs4all is not installed: run `pip install nirs4all`")
        return False
    complete = True
    for requirement in map(Requirement, requirements):
        if requirement.marker and not requirement.marker.evaluate():
            continue
        name = requirement.name
        try:
            installed = metadata.version(name)
            importlib.import_module(_IMPORTS.get(name.lower(), name))
        except (ImportError, OSError) as error:
            logger.error(f"{name}: cannot load it ({error})")
            complete = False
            continue
        if installed in requirement.specifier:
            logger.success(f"{name} {installed}")
        else:
            logger.error(f"{name} {installed} does not satisfy {requirement.specifier}")
            complete = False
    for name in ("tensorflow", "torch", "keras", "jax"):
        try:
            logger.success(f"{name} {metadata.version(name)}")
        except metadata.PackageNotFoundError:
            logger.info(f"{name}: not installed. Only its networks need it.")
    if complete:
        logger.success("Basic installation test PASSED!")
    else:
        logger.error("Basic installation test FAILED! Run `pip install nirs4all` to install what is missing.")
    return complete


def test_integration() -> bool:
    """Run a small pipeline with a method of nirs4all-methods and a model of scikit-learn.

    Returns:
        Whether the run gives predictions.
    """
    from n4m import roles
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.model_selection import KFold

    from nirs4all import run

    generator = np.random.default_rng(42)
    amounts = generator.uniform(1.0, 2.0, 60)
    peak = np.exp(-(np.linspace(-3, 3, 100) ** 2))
    spectra = 0.2 + np.outer(amounts, peak) + generator.normal(0, 0.001, (60, 100))
    try:
        result: Any = run([roles.SNV(), KFold(3), {"model": PLSRegression(2)}], (spectra, amounts, {"train": 45}), save_artifacts=False, save_charts=False, verbose=0)
        count = result.predictions.num_predictions
    except Exception as exc:  # Any failure means that the installation does not work.
        print(f"Integration test FAILED: {exc}")
        return False
    if not count:
        print("Integration test FAILED: the run gave no predictions")
        return False
    print(f"Integration test PASSED: {count} rows of predictions")  # A quiet run also quiets the logger.
    return True
