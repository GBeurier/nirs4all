"""Measure the optional providers and SDK adapters used by a Python host REFIT."""

from __future__ import annotations

import json
import os
import platform
import sys
import warnings
from ctypes import CDLL
from functools import lru_cache
from importlib import import_module
from importlib.machinery import EXTENSION_SUFFIXES, ModuleSpec, PathFinder
from importlib.metadata import Distribution, PackageNotFoundError, distribution, packages_distributions
from importlib.util import find_spec
from pathlib import Path
from types import FunctionType, ModuleType
from typing import TYPE_CHECKING, Any

import cloudpickle

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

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
_TORCH_FACTORY = "torch-factory:"
_PYTHON_MODULE = "python-module:"
_PYTHON_PACKAGE = "python-package:"
# Every host REFIT already measures these packages.
_BASELINE_PACKAGES = frozenset({"builtins", "copyreg", "dag_ml", "joblib", "n4m", "numpy", "scipy", "sklearn"})
_FRAMEWORK_FACTORIES = {
    f"nirs4all.operators.models.{framework}.nicon.{factory}": framework
    for framework in ("jax", "tensorflow")
    for factory in ("customizable_decon", "customizable_decon_classification")
}
_FRAMEWORK_WHEELS = {
    "tensorflow": {
        "tensorflow-cpu": ("tensorflow", "tensorflow.python._pywrap_tensorflow_internal"),
        "keras": ("keras", "keras.src.saving.keras_saveable", "keras.src.saving.saving_lib", "keras.src.saving.serialization_lib"),
        "h5py": ("h5py", "h5py.h5f"),
        "optree": ("optree", "optree._C"),
        "ml-dtypes": ("ml_dtypes", "ml_dtypes._ml_dtypes_ext"),
    },
    "jax": {
        "jax": ("jax", "jax._src.nn.initializers"),
        "jaxlib": ("jaxlib", "jaxlib._jax"),
        "flax": ("flax", "flax.linen.module", "flax.linen.linear", "flax.linen.dtypes", "flax.training.train_state"),
        "optax": ("optax",),
        "cloudpickle": ("cloudpickle", "cloudpickle.cloudpickle"),
        "ml-dtypes": ("ml_dtypes", "ml_dtypes._ml_dtypes_ext"),
    },
}
_FRAMEWORK_LIBRARIES = {
    "tensorflow": ("tensorflow-cpu", ("tensorflow/libtensorflow_cc.so.2", "tensorflow/libtensorflow_framework.so.2")),
    "jax": ("jaxlib", ("jaxlib/libjax_common.so",)),
}
_FRAMEWORK_TEMPLATES = {"tensorflow-template": "tensorflow", "jax-template": "jax"}
_JAX_NICON = "nirs4all.operators.models.jax.nicon"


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


_measured: dict[str, tuple[list[Any], dict[str, Any]]] = {}


def runtime_inventory(path: Path, installation: dict[str, Any]) -> dict[str, Any]:
    """Let Core hash the interpreter and the given files, and hash the same files again only when one of them changed."""
    from nirs4all_core import native_workspace

    key = json.dumps(installation, sort_keys=True)
    # Read before the hash: a file replaced during the hash has another state at the next call.
    files = map(os.stat, (installation["executable"], *(item["path"] for item in installation["components"])))
    state = [(file.st_size, file.st_mtime_ns, file.st_ctime_ns, file.st_dev, file.st_ino) for file in files]
    known = _measured.get(key)
    if known is None or known[0] != state:
        inventory: dict[str, Any] = native_workspace(path, "runtime_inventory", installation=installation, read_only=True)["result"]
        _measured[key] = known = state, inventory
    return known[1]


def warn_of_changed_files(path: Path, measured: dict[str, Any]) -> None:
    """Name the files that changed during the training. The stored run keeps the first measurement: it describes the code that was loaded."""
    from .native_workspace_projection import RUN_ATTEMPT

    installation, lock = measured["installation"], measured["result"]["lock"]
    files = {"executable": installation["executable"], **{item["id"]: item["path"] for item in installation["components"]}}
    changed = [file for file in files.values() if not os.path.isfile(file)]
    if not changed:
        trained, now = ({"executable": item["executable"], **item["components"]} for item in (lock, runtime_inventory(path, installation)["lock"]))
        changed = [file for name, file in files.items() if now[name] != trained[name]]
    # The recipes of one run share their files: name each file once.
    named = (RUN_ATTEMPT.get() or {}).setdefault("changed_files", set())
    if changed := [file for file in changed if file not in named]:
        named.update(changed)
        warnings.warn(f"These files changed during the training: {', '.join(changed)}. The training used the code loaded before the change, "
                      "and the stored run describes the files as they were at the start.", UserWarning, stacklevel=3)


def _package_folders() -> tuple[tuple[str, int], ...]:
    """Name each import folder and its last change: installing or removing a package changes its folder."""
    folders = [os.path.abspath(entry) for entry in sys.path]
    return tuple((folder, os.stat(folder).st_mtime_ns) for folder in folders if os.path.exists(folder))


@lru_cache(maxsize=64)
def _read_files(name: str, folders: tuple[tuple[str, int], ...]) -> dict[str, Any]:
    dist = distribution(name)
    return {file.as_posix(): dist.locate_file(file) for file in dist.files or ()}


def _wheel_files(name: str) -> dict[str, Any]:
    """Locate the files of an installed package. Its list is read again only when an import folder changed."""
    return _read_files(name, _package_folders())


@lru_cache(maxsize=1)
def _read_owners(folders: tuple[tuple[str, int], ...]) -> Mapping[str, list[str]]:
    return packages_distributions()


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


def _provider_inventory(name: str, candidates: tuple[str, ...]) -> dict[str, Any]:
    matches = []
    for candidate in candidates:
        try:
            matches.append(_wheel_files(candidate))
        except PackageNotFoundError:
            continue
    if len(matches) != 1 or not matches[0]:
        raise ValueError(f"Expected one installed wheel inventory for booster provider {name}")
    return matches[0]


def _provider_files(name: str) -> dict[str, str]:
    namespace, _, candidates = _PROFILES[name]
    inventory = _provider_inventory(name, candidates)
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


def _module_spec(name: str) -> ModuleSpec:
    """Resolve each package on its parent's search path without executing it."""
    parts = name.split(".")
    if not all(part.isidentifier() for part in parts):
        raise ValueError(f"Invalid measured module name: {name!r}")
    search_path = None
    for stop in range(1, len(parts) + 1):
        qualified = ".".join(parts[:stop])
        spec = PathFinder.find_spec(qualified, search_path)
        if spec is None or (stop < len(parts) and spec.submodule_search_locations is None):
            raise ValueError(f"Unmeasured installed module: {name!r}")
        search_path = spec.submodule_search_locations
    assert spec is not None
    return spec


def _matched_module_origin(name: str) -> Path:
    source = _installed_path(_module_spec(name).origin, name)
    loaded = sys.modules.get(name)
    if loaded is not None and _installed_path(vars(loaded).get("__file__"), name) != source:
        raise ValueError(f"Loaded module differs from its measured source: {name!r}")
    return source


def _autogluon_provider_files() -> dict[str, str]:
    modules = {
        "common": ("common.utils.resource_utils",),
        "core": (
            "core.models.abstract.abstract_model", "core.models.ensemble.weighted_ensemble_model",
            "core.models.greedy_ensemble.greedy_weighted_ensemble_model",
            "core.models.greedy_ensemble.ensemble_selection",
        ),
        "features": ("features.generators.pipeline",),
        "tabular": (
            "tabular.predictor.predictor", "tabular.learner.default_learner", "tabular.trainer.auto_trainer",
            "tabular.configs.presets_configs", "tabular.models.lgb.lgb_model",
        ),
    }
    files = _provider_files("lightgbm")
    for package, names in modules.items():
        name = f"autogluon-{package}"
        inventory = _provider_inventory(name, (name,))
        metadata = [p for f, p in inventory.items() if f.endswith(".dist-info/METADATA") and f.count("/") == 1]
        if len(metadata) != 1:
            raise ValueError(f"Expected exactly one installed {name} wheel metadata file")
        files[f"{name}-metadata"] = str(_installed_path(metadata[0], name))
        for module in names:
            qualified = f"autogluon.{module}"
            source = _matched_module_origin(qualified)
            relative = qualified.replace(".", "/") + ".py"
            if source != _installed_path(inventory.get(relative), qualified):
                raise ValueError(f"Loaded module differs from its wheel inventory: {qualified}")
            files[qualified] = str(source)
    sdk = Path(__file__).parent
    for module in ("autogluon_estimator", "host_artifacts"):
        files[f"sdk-{module}"] = str(_installed_path(sdk / f"{module}.py", module))
    return files


def torch_factory_provider(factory_path: str) -> str:
    """Identify the source module of a public Torch factory declaration."""
    module, _, attribute = factory_path.rpartition(".")
    if not module or not attribute.isidentifier() or not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("Measured Torch requires a dotted Python factory path")
    return _TORCH_FACTORY + module


class _ComponentModules(cloudpickle.Pickler):
    """Collect the modules that define the classes and functions of a value."""

    def __init__(self) -> None:
        self.modules: set[str] = set()
        super().__init__(self)

    def write(self, data: Any) -> int:
        return memoryview(data).nbytes

    def reducer_override(self, value: Any) -> Any:
        if isinstance(value, (type, FunctionType)) and isinstance(value.__module__, str):
            self.modules.add(value.__module__)
            # An SDK model factory declares the framework that it builds with.
            framework = vars(value).get("framework")
            if isinstance(framework, str):
                self.modules.add({"pytorch": "torch"}.get(framework, framework))
        return super().reducer_override(value)


def _declared_modules(value: Any) -> set[str]:
    """Return the modules of components declared by dotted name."""
    if isinstance(value, dict):
        names = {value[key].rpartition(".")[0] for key in ("class", "function") if isinstance(value.get(key), str)}
        return (names - {""}).union(*map(_declared_modules, value.values()))
    if isinstance(value, (list, tuple)):
        return set().union(*map(_declared_modules, value))
    return set()


def caller_providers(steps: Any, packages: Iterable[str] = ()) -> tuple[set[str], set[str]]:
    """Name the measurable files behind a caller's own components.

    ``packages`` adds packages that the components need but do not name.
    Returns the providers and the modules without a file, such as a notebook.
    """
    collector = _ComponentModules()
    collector.modules.update(packages)
    providers: set[str] = set()
    unmeasured: set[str] = set()
    try:
        collector.dump(steps)
    except Exception as exc:  # noqa: BLE001 -- a component may raise anything from its own reducer
        unmeasured.add(f"component without a serialized form ({type(exc).__name__})")
    owners = _read_owners(_package_folders())
    for module in collector.modules | _declared_modules(steps):
        package = module.partition(".")[0]
        if package in _BASELINE_PACKAGES or package in sys.stdlib_module_names and module != "__main__":
            continue
        try:
            source = _caller_module_origin(module)
        except ValueError:
            unmeasured.add(module)
            continue
        # A wheel version covers its whole package. Local and editable code is
        # measured by source file because its version does not follow edits.
        name = next((name for name in owners.get(package, ()) if _wheel_owns(name, package, source)), None)
        providers.add(_PYTHON_MODULE + module if name is None else _PYTHON_PACKAGE + name)
    return providers, unmeasured


def _wheel_owns(name: str, package: str, source: Path) -> bool:
    return _wheel_metadata(name) is not None and source.is_relative_to(Path(str(distribution(name).locate_file(package))).resolve())


def _wheel_metadata(name: str) -> Any:
    return next((path for relative, path in _wheel_files(name).items() if relative.endswith(".dist-info/METADATA")), None)


def _caller_module_origin(module: str) -> Path:
    if module == "__main__":
        return _installed_path(Path(getattr(sys.modules[module], "__file__", None) or "").absolute(), module)
    return _matched_module_origin(module)


def _package_metadata(name: str) -> str:
    try:
        metadata = _wheel_metadata(name)
    except PackageNotFoundError as exc:
        raise ValueError(f"Missing installed package: {name}") from exc
    if metadata is None:
        raise ValueError(f"Missing installed package metadata for {name}")
    return str(_installed_path(metadata, name))


def framework_factory_provider(model: Any) -> tuple[str, str] | None:
    """Admit only the installed SDK Decon factory functions."""
    if not isinstance(model, FunctionType):
        return None
    module = model.__module__
    path = f"{module}.{model.__qualname__}"
    framework = _FRAMEWORK_FACTORIES.get(path)
    if framework is None:
        return None
    source = _matched_module_origin(module)
    installed = Path(__file__).resolve().parents[2] / "operators" / "models" / framework / "nicon.py"
    loaded = sys.modules.get(module)
    if (source != _installed_path(installed, module)
            or _installed_path(model.__code__.co_filename, module) != source
            or loaded is None or vars(loaded).get(model.__name__) is not model
            or getattr(model, "framework", None) != framework):
        raise ValueError(f"Unmeasured SDK neural factory: {path}")
    return framework, path


def framework_template_provider(model: Any) -> tuple[str, dict[str, Any]] | None:
    """Admit only the closed declarative Keras Sequential and SDK Flax DynamicModel templates."""
    from .framework_templates import describe_template, template_framework

    framework = template_framework(model)
    if framework is None:
        return None
    template = describe_template(framework, model)
    if template is None:
        raise ValueError("Measured neural templates require an uncompiled Keras Sequential or an SDK Flax DynamicModel "
                         "of built-in Flatten and default Dense layers")
    if framework == "jax":
        installed = Path(__file__).resolve().parents[2] / "operators" / "models" / "jax" / "nicon.py"
        if _matched_module_origin(_JAX_NICON) != _installed_path(installed, _JAX_NICON):
            raise ValueError(f"Unmeasured SDK neural template module: {_JAX_NICON}")
    return framework, template


def _wheel_module(inventory: dict[str, Any], module: str) -> Path:
    origin = _matched_module_origin(module)
    stem = Path(*module.split("."))
    relative = stem / origin.name if origin.name == "__init__.py" else stem.with_name(origin.name)
    if origin != _installed_path(inventory.get(relative.as_posix()), module):
        raise ValueError(f"Measured framework module {module} differs from its wheel inventory")
    return origin


def _framework_template_files(framework: str) -> dict[str, str]:
    """Pin the declarative template builder and the Keras classes it instantiates."""
    from .framework_templates import keras_template_modules

    files = {f"{framework}-template-sdk-builder": _installed_path(Path(__file__).resolve().with_name("framework_templates.py"), "framework templates")}
    if framework == "tensorflow":
        try:
            inventory = _wheel_files("keras")
        except PackageNotFoundError as exc:
            raise ValueError("Measured TensorFlow templates require the installed keras wheel") from exc
        for module in keras_template_modules():
            files[f"tensorflow-template-{module}"] = _wheel_module(inventory, module)
    # Flax Dense and the SDK DynamicModel/Flatten sources belong to the
    # measured JAX framework profile.
    return {key: str(path) for key, path in files.items()}


def _framework_provider_files(framework: str) -> dict[str, str]:
    """Pin the wheel modules and native CPU runtime of the closed factory profile."""
    files: dict[str, Path] = {}
    library_dist, libraries = _FRAMEWORK_LIBRARIES[framework]
    for name, modules in _FRAMEWORK_WHEELS[framework].items():
        try:
            inventory = _wheel_files(name)
        except PackageNotFoundError as exc:
            raise ValueError(f"Measured {framework} requires the installed {name} wheel") from exc
        metadata = [path for relative, path in inventory.items() if relative.endswith(".dist-info/METADATA") and relative.count("/") == 1]
        if len(metadata) != 1:
            raise ValueError(f"Measured {framework} requires one metadata file for {name}")
        files[f"{framework}-{name}-metadata"] = _installed_path(metadata[0], name)
        for module in modules:
            files[f"{framework}-{module}"] = _wheel_module(inventory, module)
        if name == library_dist:
            for library in libraries:
                files[f"{framework}-{Path(library).name}"] = _installed_path(inventory.get(library), library)

    if framework == "tensorflow":
        import keras
        import tensorflow

        if keras.backend.backend() != "tensorflow" or tensorflow.test.is_built_with_cuda() or tensorflow.test.is_built_with_rocm():
            raise ValueError("Measured TensorFlow requires the CPU TensorFlow wheel and the Keras TensorFlow backend")
    else:
        import jax

        if getattr(jax.config, "jax_platforms", None) != "cpu":
            raise ValueError("Measured JAX requires JAX_PLATFORMS=cpu")
    sdk = Path(__file__).resolve().parents[2]
    for rel in (
        "pipeline/dagml/framework_estimator.py", "controllers/models/factory.py",
        "pipeline/dagml_bridge.py", "pipeline/dagml/training_controls.py",
        f"operators/models/{framework}/nicon.py", f"controllers/models/{framework}_model.py",
        f"controllers/models/{framework}/data_prep.py", "utils/backend.py",
        "controllers/models/tensorflow/config.py" if framework == "tensorflow" else "controllers/models/jax_wrapper.py",
    ):
        files[f"{framework}-sdk-{rel.replace('/', '-')}"] = _installed_path(sdk / rel, rel)
    return {key: str(path) for key, path in files.items()}


def _torch_provider_files() -> dict[str, str]:
    try:
        inventory = _wheel_files("torch")
    except PackageNotFoundError as exc:
        raise ValueError("Measured Torch requires an installed Torch wheel") from exc
    metadata = [
        path for relative, path in inventory.items()
        if relative.endswith(".dist-info/METADATA") and relative.count("/") == 1
    ]
    if len(metadata) != 1:
        raise ValueError("Measured Torch requires exactly one distribution metadata file")
    package = _matched_module_origin("torch")
    extension = _matched_module_origin("torch._C")
    native_name = extension.name
    if (package != _installed_path(inventory.get("torch/__init__.py"), "Torch package")
            or native_name not in {f"_C{suffix}" for suffix in EXTENSION_SUFFIXES}
            or extension != _installed_path(inventory.get(f"torch/{native_name}"), "Torch extension")):
        raise ValueError("Torch package or extension differs from its wheel inventory")
    if any("/lib/" in name and any(accelerator in name for accelerator in ("torch_cuda", "torch_hip", "torch_xpu")) for name in inventory):
        raise ValueError("Measured Torch requires a CPU runtime")

    files = {"torch-metadata": metadata[0], "torch-package": package, "torch-extension": extension}
    for library in ("torch_cpu", "torch_python", "c10"):
        candidates = [
            inventory[f"torch/lib/{filename}"]
            for filename in (f"lib{library}.so", f"lib{library}.dylib", f"{library}.dll")
            if f"torch/lib/{filename}" in inventory
        ]
        if len(candidates) != 1:
            raise ValueError(f"Measured Torch requires exactly one installed {library} library")
        files[f"torch-{library}"] = candidates[0]
    sdk = Path(__file__).resolve().parents[2]
    files.update({
        "sdk-named-torch": sdk / "pipeline/dagml/named_torch.py",
        "sdk-named-torch-estimator": sdk / "pipeline/dagml/named_torch_estimator.py",
        "sdk-torch-estimator": sdk / "pipeline/dagml/torch_estimator.py",
        "sdk-torch-controller": sdk / "controllers/models/torch_model.py",
    })
    return {name: str(_installed_path(path, name)) for name, path in files.items()}


def with_releases(installation: dict[str, Any]) -> dict[str, Any]:
    """Add the readable release that supplies each file, so that a later reader can name what changed."""
    import dag_ml
    import n4m

    from nirs4all import __version__

    sdk = Path(__file__).resolve().parents[2]
    known = {"dag-ml": f"dag-ml {dag_ml.__version__}", "n4m": f"nirs4all-methods {n4m.__version__}"}
    owners: Any = None

    def release(identifier: str, path: Path) -> str | None:
        nonlocal owners
        if identifier in known:
            return known[identifier]
        if path.is_relative_to(sdk):
            return f"nirs4all {__version__}"
        if path.name == "METADATA" and path.parent.name.endswith(".dist-info"):
            dist = Distribution.at(path.parent)
            return f"{dist.metadata['Name']} {dist.version}"
        # Any other file belongs to a wheel, or it is the caller's own code.
        owners = _read_owners(_package_folders()) if owners is None else owners
        roots = {Path(entry).resolve() for entry in sys.path if entry}
        package = next((item.name.partition(".")[0] for item in (path, *path.parents) if item.parent in roots), "")
        name = next((name for name in owners.get(package, ()) if _wheel_owns(name, package, path)), None)
        return None if name is None else f"{name} {distribution(name).version}"

    components = []
    for component in installation["components"]:
        version = release(component["id"], Path(component["path"]))
        components.append(component if version is None else {**component, "version": version})
    return {**installation, "version": f"Python {platform.python_version()}", "components": components}


def is_caller_source(identifier: str) -> bool:
    """Whether a component is measured by the source file of one module."""
    return identifier.startswith((_PYTHON_MODULE, _TORCH_FACTORY))


def provider_files(names: Iterable[str]) -> dict[str, str]:
    """Return exact installed runtime files for this REFIT."""
    files = {}
    for name in sorted(set(names)):
        if name.startswith(_TRANSFORMS):
            files[name] = str(_transform_source(name))
        elif name in _PROFILES:
            files.update(_provider_files(name))
        elif name == "torch":
            files.update(_torch_provider_files())
        elif name == "autogluon":
            files.update(_autogluon_provider_files())
        elif name in _FRAMEWORK_WHEELS:
            files.update(_framework_provider_files(name))
        elif name in _FRAMEWORK_TEMPLATES:
            files.update(_framework_template_files(_FRAMEWORK_TEMPLATES[name]))
        elif name.startswith(_TORCH_FACTORY):
            source = _matched_module_origin(name.removeprefix(_TORCH_FACTORY))
            if source.suffix != ".py":
                raise ValueError("Measured Torch factory requires an installed Python source file")
            files[name] = str(source)
        elif name.startswith(_PYTHON_MODULE):
            files[name] = str(_caller_module_origin(name.removeprefix(_PYTHON_MODULE)))
        elif name.startswith(_PYTHON_PACKAGE):
            files[name] = _package_metadata(name.removeprefix(_PYTHON_PACKAGE))
        else:
            raise ValueError(f"Unsupported booster provider: {name!r}")
    return files
