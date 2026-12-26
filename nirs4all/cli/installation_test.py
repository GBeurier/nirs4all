"""
Installation testing utilities for nirs4all CLI.
"""

import importlib
import sys
from importlib import metadata
from typing import Any

import numpy as np
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from nirs4all.core.logging import get_logger

logger = get_logger(__name__)

def check_dependency(name: str, min_version: str | None = None) -> tuple[bool, str]:
    """
    Check if a dependency is installed and optionally verify minimum version.

    Args:
        name: Name of the dependency/module to check
        min_version: Minimum required version (optional)

    Returns:
        Tuple of (is_available, version_string)
    """
    try:
        module = importlib.import_module(name)
        version = getattr(module, '__version__', 'unknown')

        if min_version and version != 'unknown':
            # Simple version comparison (works for most cases)
            try:
                from packaging import version as pkg_version
                if pkg_version.parse(version) < pkg_version.parse(min_version):
                    return False, f"{version} (< {min_version} required)"
            except ImportError:
                # Fallback if packaging is not available
                pass

        return True, version
    except ImportError:
        return False, "Not installed"

def test_installation() -> bool:
    """
    Test basic installation and show dependency versions.

    Returns:
        True if all required dependencies are available, False otherwise.
    """
    logger.info("Testing NIRS4ALL Installation...")
    logger.info("=" * 50)

    # The installed SDK declares the version bounds, including upper bounds.
    # Preserve the scientific import probes and load the native bindings too.
    imports = {
        "scikit-learn": "sklearn",
        "pywavelets": "pywt",
        "pyyaml": "yaml",
        "nirs4all-methods": "n4m",
        "dag-ml": "dag_ml",
        "dag-ml-data": "dag_ml_data",
        "nirs4all-core": "nirs4all_core",
        "nirs4all-formats": "nirs4all_formats",
        "nirs4all-io": "nirs4all_io",
    }
    try:
        requirements = metadata.requires("nirs4all")
    except metadata.PackageNotFoundError:
        requirements = None
    if not requirements:
        logger.error("Missing dependency metadata for the installed nirs4all distribution")
        return False

    # Optional ML framework dependencies
    optional_deps: dict[str, str | None] = {
        'tensorflow': '2.0.0',
        'torch': '1.4.0',
        'keras': None,
        'jax': None,
    }

    # Test Python version
    python_version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    logger.success(f"Python: {python_version}")

    logger.info("")

    # Test required dependencies
    logger.info("\nRequired Dependencies:")
    all_required_ok = True

    for requirement in map(Requirement, requirements):
        if requirement.marker and not requirement.marker.evaluate():
            continue
        name = canonicalize_name(requirement.name)
        try:
            installed = metadata.version(name)
            if installed not in requirement.specifier:
                logger.error(f"  {name} {installed} does not satisfy {requirement.specifier}")
                all_required_ok = False
                continue
            if name in imports or name in {"numpy", "pandas", "scipy", "joblib", "optuna", "polars", "h5py", "packaging", "pls4all"}:
                importlib.import_module(imports.get(name, name))
        except (ImportError, OSError) as exc:
            logger.error(f"  Cannot load {name} ({exc})")
            all_required_ok = False
        else:
            logger.success(f"  {name} {installed}")

    logger.info("")

    # Test optional dependencies
    logger.info("\nOptional ML Frameworks:")
    optional_available = {}

    for dep_name, min_version in optional_deps.items():
        is_available, version = check_dependency(dep_name, min_version)
        if is_available:
            logger.success(f"  {dep_name}: {version}")
        else:
            logger.warning(f"  {dep_name}: {version}")
        optional_available[dep_name] = is_available

    logger.info("")

    # Test nirs4all itself
    logger.info("\nNIRS4ALL Components:")
    try:
        from nirs4all import predict, run
        if not callable(run) or not callable(predict):
            raise ImportError("Expected callable nirs4all.run and nirs4all.predict")
        logger.success("  nirs4all.run and nirs4all.predict: OK")

        from nirs4all.data.dataset import SpectroDataset
        logger.success("  nirs4all.dataset.dataset: OK")

        # Test controller system
        from nirs4all.controllers import CONTROLLER_REGISTRY, register_controller
        logger.success(f"  nirs4all.controllers: OK ({len(CONTROLLER_REGISTRY)} controllers registered)")

        # Test operators
        from n4m import roles
        logger.success("  nirs4all.operators.transforms: OK")

        # Test backend utils
        from nirs4all.utils.backend import is_gpu_available, is_tensorflow_available, is_torch_available
        logger.success("  nirs4all.utils.backend_utils: OK")

    except ImportError as e:
        logger.error(f"  nirs4all import error: {e}")
        all_required_ok = False

    logger.info("")

    # Summary
    if all_required_ok:
        logger.success("Basic installation test PASSED!")
        logger.info("All required dependencies are available")

        available_frameworks = [name for name, available in optional_available.items() if available]
        if available_frameworks:
            logger.info(f"Available ML frameworks: {', '.join(available_frameworks)}")
        else:
            logger.info("No optional ML frameworks detected")

        return True
    else:
        logger.error("Basic installation test FAILED!")
        logger.info("Please install missing dependencies using:")
        logger.info("  pip install nirs4all")
        return False

def test_integration() -> bool:
    """
    Fit a small pipeline with a method of nirs4all-methods and a model of scikit-learn.

    Returns:
        True if the run gives the predictions of the test samples, False otherwise.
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
