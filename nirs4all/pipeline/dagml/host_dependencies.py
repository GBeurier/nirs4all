"""Measure the optional providers and SDK adapters used by a Python host REFIT."""

from __future__ import annotations

import sys
from ctypes import CDLL
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES
from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterable
    from importlib.metadata import Distribution

_PROFILES = {
    "lightgbm": ("lightgbm.sklearn", ("LGBMClassifier", "LGBMRegressor"), ("lightgbm",)),
    "xgboost": (
        "xgboost.sklearn",
        ("XGBClassifier", "XGBRegressor", "XGBRFClassifier", "XGBRFRegressor"),
        ("xgboost", "xgboost-cpu"),
    ),
    "catboost": ("catboost.core", ("CatBoostClassifier", "CatBoostRegressor"), ("catboost",)),
}
_LIBRARIES = {
    "lightgbm": ("lightgbm.basic", {"lib_lightgbm.so", "lib_lightgbm.dylib", "lib_lightgbm.dll"}),
    "xgboost": ("xgboost.core", {"libxgboost.so", "libxgboost.dylib", "xgboost.dll"}),
}
_TRANSFORMS = "nirs4all.operators.transforms."


def _transform_source(name: str) -> Path:
    """Resolve a local SDK module without importing anything named by an archive."""
    parts = name.removeprefix(_TRANSFORMS).split(".")
    if not all(part.isidentifier() for part in parts):
        raise ValueError(f"Invalid SDK transform module: {name!r}")
    root = Path(__file__).resolve().parents[2] / "operators" / "transforms"
    source = _installed_path(root.joinpath(*parts).with_suffix(".py"), name)
    if not source.is_relative_to(root):
        raise ValueError("Invalid SDK transform source")
    return source


def transform_provider(component: Any) -> str | None:
    """Only accept transform classes actually defined by the installed SDK."""
    cls = type(component)
    name = cls.__module__
    if not name.startswith(_TRANSFORMS):
        return None
    module = sys.modules.get(name)
    if (module is None or vars(module).get(cls.__name__) is not cls
            or _installed_path(module.__file__, name) != _transform_source(name)):
        raise ValueError(f"Unmeasured SDK transform: {name}")
    return name


def component_provider(component: Any) -> str | None:
    """Identify a concrete supported estimator without importing optional providers."""
    estimator_type = type(component)
    for name, (namespace, classes, _) in _PROFILES.items():
        if estimator_type.__module__ == namespace:
            controller = sys.modules.get(namespace)
            if controller is not None and any(estimator_type is getattr(controller, cls, None) for cls in classes):
                return name
    return None


def _installed_path(value: Any, label: str) -> Path:
    try:
        path = Path(value)
        if path.is_absolute():
            path = path.resolve(strict=True)
            if path.is_file():
                return path
    except (OSError, RuntimeError, TypeError, ValueError):
        pass
    raise ValueError(f"Unmeasured installed file for {label}")


def _provider_distribution(name: str, candidates: tuple[str, ...]) -> Distribution:
    matches = []
    for candidate in candidates:
        try:
            matches.append(distribution(candidate))
        except PackageNotFoundError:
            continue
    if len(matches) != 1 or not matches[0].files:
        raise ValueError(f"Expected one installed wheel inventory for booster provider {name}")
    return matches[0]


def _provider_files(name: str) -> dict[str, str]:
    namespace, _, candidates = _PROFILES[name]
    dist = _provider_distribution(name, candidates)
    inventory = {file.as_posix(): dist.locate_file(file) for file in dist.files or ()}
    metadata = [
        path for relative, path in inventory.items()
        if relative.endswith(".dist-info/METADATA") and relative.count("/") == 1
    ]
    if len(metadata) != 1:
        raise ValueError(f"Expected one distribution metadata file for booster provider {name}")

    package_record = inventory.get(f"{name}/__init__.py")
    controller_record = inventory.get(namespace.replace(".", "/") + ".py")
    try:
        package = find_spec(name)
        if package is None or _installed_path(package.origin, name) != _installed_path(package_record, name):
            raise ValueError(f"Installed booster package {name} differs from its wheel inventory")
        controller = import_module(namespace)
        controller_path = _installed_path(controller.__file__, namespace)
        if controller_path != _installed_path(controller_record, namespace):
            raise ValueError(f"Loaded booster controller {namespace} differs from its wheel inventory")
        if name == "catboost":
            extension = getattr(controller, "_catboost", None)
            loaded_path = (
                getattr(extension, "__file__", None)
                if isinstance(extension, ModuleType) and sys.modules.get(extension.__name__) is extension
                else None
            )
            native_names = {f"_catboost{suffix}" for suffix in EXTENSION_SUFFIXES}
        else:
            runtime, native_names = _LIBRARIES[name]
            library = getattr(import_module(runtime), "_LIB", None)
            loaded_path = library._name if isinstance(library, CDLL) else None
    except (ImportError, OSError) as exc:
        raise ValueError(f"Cannot load installed booster provider {name}") from exc
    native_path = _installed_path(loaded_path, f"{name} native library")
    native_records = [
        path for relative, path in inventory.items()
        if relative.startswith(f"{name}/") and Path(relative).name in native_names
    ]
    if not any(native_path == _installed_path(record, f"{name} native library") for record in native_records):
        raise ValueError(f"Loaded booster native library {name} differs from its wheel inventory")
    return {
        f"{name}-metadata": str(_installed_path(metadata[0], f"{name} metadata")),
        f"{name}-controller": str(controller_path),
        f"{name}-native": str(native_path),
    }


def provider_files(names: Iterable[str]) -> dict[str, str]:
    """Return exact installed runtime files for this REFIT."""
    files = {}
    for name in sorted(set(names)):
        if name.startswith(_TRANSFORMS):
            files[name] = str(_transform_source(name))
        elif name in _PROFILES:
            files.update(_provider_files(name))
        else:
            raise ValueError(f"Unsupported booster provider: {name!r}")
    return files
