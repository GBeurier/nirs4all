"""
Configuration validation with JSON Schema for nirs4all.

Provides validation functions for pipeline and dataset configuration files,
with detailed error messages including line numbers and suggestions.
"""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional, Union
from warnings import catch_warnings, simplefilter

import nirs4all_io as nio
import yaml

from nirs4all.data.reading import describe, referenced_files


class ConfigValidationError(Exception):
    """Exception raised when configuration validation fails.

    Attributes:
        errors: List of validation error messages.
        config_path: Path to the configuration file (if any).
    """

    def __init__(self, errors: list[str], config_path: str | None = None):
        self.errors = errors
        self.config_path = config_path
        message = "Configuration validation failed"
        if config_path:
            message += f" for {config_path}"
        message += f": {'; '.join(errors)}"
        super().__init__(message)

# =============================================================================
# JSON Schemas for configuration validation
# =============================================================================

# Schema for component specification (sklearn, TF, PyTorch, JAX objects)
COMPONENT_SCHEMA = {
    "type": "object",
    "properties": {
        "class": {"type": "string", "description": "Full module path to the class"},
        "params": {"type": "object", "description": "Constructor parameters"},
        "function": {"type": "string", "description": "Full module path to a function"},
    },
    "anyOf": [
        {"required": ["class"]},
        {"required": ["function"]},
    ]
}

# Schema for a pipeline step
STEP_SCHEMA = {
    "oneOf": [
        # Simple component: {"class": "...", "params": {...}}
        COMPONENT_SCHEMA,
        # Model step: {"model": {...}}
        {
            "type": "object",
            "properties": {
                "model": {"$ref": "#/$defs/component"},
                "name": {"type": "string"},
                "finetune_params": {"type": "object"},
            },
            "required": ["model"]
        },
        # Preprocessing step: {"preprocessing": {...}}
        {
            "type": "object",
            "properties": {
                "preprocessing": {"$ref": "#/$defs/component"},
            },
            "required": ["preprocessing"]
        },
        # Y processing step: {"y_processing": {...}}
        {
            "type": "object",
            "properties": {
                "y_processing": {"$ref": "#/$defs/component"},
            },
            "required": ["y_processing"]
        },
        # Feature augmentation: {"feature_augmentation": {...}}
        {
            "type": "object",
            "properties": {
                "feature_augmentation": {"type": "object"},
            },
            "required": ["feature_augmentation"]
        },
        # Generator syntax: {"_or_": [...], ...}
        {
            "type": "object",
            "properties": {
                "_or_": {"type": "array"},
                "count": {"type": "integer", "minimum": 1},
            },
            "required": ["_or_"]
        },
        # Range generator: {"_range_": [...], ...}
        {
            "type": "object",
            "properties": {
                "_range_": {"type": "array", "minItems": 2, "maxItems": 3},
                "param": {"type": "string"},
            },
            "required": ["_range_"]
        },
        # Branch step: {"branch": {...}}
        {
            "type": "object",
            "properties": {
                "branch": {"type": "object"},
            },
            "required": ["branch"]
        },
    ]
}

# Schema for pipeline configuration file
PIPELINE_SCHEMA = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "nirs4all Pipeline Configuration",
    "description": "Schema for nirs4all pipeline configuration files",
    "type": "object",
    "properties": {
        "pipeline": {
            "type": "array",
            "description": "List of pipeline steps",
            "items": {
                "type": ["object", "array", "string", "null"],
                "description": "A pipeline step (preprocessing, model, splitter, etc.), a list of steps, a class path, or null for no step"
            },
            "minItems": 1
        },
        "name": {
            "type": "string",
            "description": "Pipeline name"
        },
        "description": {
            "type": "string",
            "description": "Pipeline description"
        }
    },
    "required": ["pipeline"]
}

# =============================================================================
# Validation Functions
# =============================================================================

def _load_config_content(config_path: str) -> tuple[dict[str, Any], str]:
    """Load and parse a configuration file.

    Args:
        config_path: Path to JSON or YAML configuration file.

    Returns:
        Tuple of (parsed_config, file_format).

    Raises:
        FileNotFoundError: If file doesn't exist.
        ValueError: If file is invalid JSON/YAML.
    """
    path = Path(config_path)

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {config_path}")

    suffix = path.suffix.lower()
    if suffix not in ('.json', '.yaml', '.yml'):
        raise ValueError(
            f"Unsupported file format: {suffix}\n"
            f"Expected .json, .yaml, or .yml"
        )

    try:
        with open(path, encoding='utf-8') as f:
            content = f.read()

        if not content.strip():
            raise ValueError(f"Configuration file is empty: {config_path}")

        if suffix == '.json':
            try:
                config = json.loads(content)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {config_path}\n"
                    f"Error at line {exc.lineno}, column {exc.colno}:\n"
                    f"  {exc.msg}"
                ) from exc
        else:
            try:
                config = yaml.safe_load(content)
            except yaml.YAMLError as exc:
                if hasattr(exc, 'problem_mark') and exc.problem_mark:
                    mark = exc.problem_mark
                    raise ValueError(
                        f"Invalid YAML in {config_path}\n"
                        f"Error at line {mark.line + 1}, column {mark.column + 1}:\n"
                        f"  {getattr(exc, 'problem', 'Unknown error')}"
                    ) from exc
                else:
                    raise ValueError(f"Invalid YAML in {config_path}: {exc}") from exc

        if config is None:
            raise ValueError(f"Configuration file is empty or null: {config_path}")

        if isinstance(config, list):
            config = {"pipeline": config}
        if not isinstance(config, dict):
            raise ValueError(
                f"Configuration must be a dictionary/object.\n"
                f"Got: {type(config).__name__}"
            )

        return config, suffix

    except OSError as exc:
        raise ValueError(f"Error reading file {config_path}: {exc}") from exc

def _validate_against_schema(config: dict[str, Any], schema: dict[str, Any]) -> list[str]:
    """Return the messages of a JSON schema for a configuration."""
    from jsonschema import Draft7Validator

    errors = sorted(Draft7Validator(schema).iter_errors(config), key=lambda error: str(error.path))
    return [f"At '{'.'.join(map(str, error.path)) or '(root)'}': {error.message}" for error in errors]

def _component_errors(node: Any, is_step: bool = True) -> Iterator[str]:
    """Build every component of a step as a run does before its first fit, and describe those that fail.

    A text names a class where a step or its operator is expected (``is_step``), and is a plain value elsewhere.
    """
    from nirs4all.controllers.splitters.fold_file_loader import is_fold_file
    from nirs4all.pipeline.config import component_serialization as components
    from nirs4all.pipeline.config.generator import GENERATION_KEYWORDS, GENERATOR_OPTIONS, expand_spec_iter
    from nirs4all.pipeline.dagml.run_backend import _is_chart_step
    from nirs4all.pipeline.dagml.steps import _RESERVED_STEP_KEYS, _apply_model_params
    from nirs4all.pipeline.dagml_bridge import _require_imported

    children: list[tuple[Any, bool]] = []
    if isinstance(node, list):
        children = [(item, is_step) for item in node]
    elif isinstance(node, dict):
        # The choices beside a model are values of its parameters.
        steps_of_choices = GENERATION_KEYWORDS if node.keys().isdisjoint({"model", "class"}) else frozenset()
        for key, value in node.items():
            if key in ("branch", "steps") and isinstance(value, dict) and components._SEPARATION_KEYS.isdisjoint(value):
                value = list(value.values())  # The keys are the names of the branches.
            if key not in components._DESCRIPTIVE_KEYS:
                holds_steps = key in ("model", "preprocessing", "y_processing", "branch", "steps") or key in steps_of_choices
                if key == "split":
                    holds_steps = not is_fold_file(value)
                children.append((value, is_step and holds_steps))
    errors = [error for child, holds_steps in children for error in _component_errors(child, holds_steps)]
    yield from errors
    is_model = is_step and isinstance(node, dict) and "model" in node
    is_component = components._declares_component(node) if isinstance(node, dict) else is_step and isinstance(node, str) and not _is_chart_step(node)
    if errors or not (is_model or is_component):
        return
    if is_model:
        parameters = {key: value for key, value in node.items() if key not in _RESERVED_STEP_KEYS}
        for generator in ("_grid_", "_zip_"):
            grid = parameters.pop(generator, {})
            parameters.update({name: values if isinstance(values, dict) else {"_or_": values} for name, values in grid.items()})
        sweep = {key: parameters.pop(key) for key in (GENERATION_KEYWORDS | GENERATOR_OPTIONS) & parameters.keys()}
        if "param" in parameters:  # {"model": ..., "_range_": [1, 5], "param": "n_components"}
            parameters[parameters.pop("param")] = sweep
        node = {"model": node["model"], **(node.get("model_params") or {}), **parameters}
    try:
        # The alternatives of a generator are checked one by one above. Its first variant is enough for the names.
        built = components.deserialize_component(next(iter(expand_spec_iter(node))), strict_imports=True)
        if is_model:
            _apply_model_params([built])
        _require_imported(built["model"] if is_model else built)
    except Exception as exc:  # A constructor can raise anything.
        yield str(exc)


def validate_pipeline_config(
    config_source: str | dict[str, Any] | list[Any],
    check_class_paths: bool = False
) -> tuple[bool, list[str], list[str]]:
    """Validate a pipeline configuration.

    The step keywords are checked with the rules of :func:`nirs4all.run`. The
    warnings name the keys that a run would ignore. Nothing is trained and no
    data is read, so a value that a model refuses in its fit is not found.

    Args:
        config_source: Path to config file, or config dictionary.
        check_class_paths: If True, import each class and create it with its
            parameters. This finds missing classes and unknown parameters.

    Returns:
        Tuple of (is_valid, errors, warnings).
    """
    from nirs4all.pipeline.config.step_options import warn_unused_step_keys

    errors: list[str] = []
    warnings: list[str] = []

    # Load config if path
    config: dict[str, Any] | list[Any]
    if isinstance(config_source, str):
        try:
            config, _ = _load_config_content(config_source)
        except (FileNotFoundError, ValueError) as exc:
            return False, [str(exc)], []
    else:
        config = config_source

    # Match the three forms supported by PipelineConfigs._load_steps.
    if isinstance(config, list):
        config = {"pipeline": config}
    elif isinstance(config, dict) and "pipeline" not in config and "steps" in config:
        config = {**config, "pipeline": config["steps"]}

    # Validate against schema
    schema_errors = _validate_against_schema(config, PIPELINE_SCHEMA)
    errors.extend(schema_errors)

    # Additional validations
    if 'pipeline' in config and isinstance(config['pipeline'], list):
        for i, step in enumerate(config['pipeline']):
            if step is None:
                warnings.append(f"Step {i+1} is null (will be skipped)")

            with catch_warnings(record=True) as ignored_keys:
                simplefilter("always")
                try:
                    warn_unused_step_keys(step)
                except NotImplementedError as exc:
                    errors.append(f"Step {i+1}: {exc}")
            warnings.extend(f"Step {i+1}: {item.message}" for item in ignored_keys)
            if check_class_paths:
                errors.extend(f"Step {i+1}: {error}" for error in _component_errors(step))

    return len(errors) == 0, errors, warnings

def validate_dataset_config(
    config_source: str | dict[str, Any],
    check_files: bool = True
) -> tuple[bool, list[str], list[str]]:
    """Validate a dataset configuration with nirs4all-io, without reading its data.

    Args:
        config_source: Path to a configuration file or a folder, or a configuration.
        check_files: If True, check that referenced data files exist.

    Returns:
        Tuple of (is_valid, errors, warnings).
    """
    with catch_warnings(record=True) as notes:
        simplefilter("always")
        try:
            spec = describe(config_source).spec
        except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
            return False, [str(exc)], []
    warnings = [str(note.message) for note in notes]
    if check_files:
        warnings.extend(f"File not found: {path}" for path in referenced_files(spec) if not path.exists())
    return True, [], warnings

def validate_config_file(
    config_path: str,
    config_type: str | None = None,
    check_files: bool = True,
    check_class_paths: bool = False
) -> tuple[bool, list[str], list[str]]:
    """Validate a configuration file, auto-detecting type if not specified.

    Args:
        config_path: Path to the configuration file.
        config_type: 'pipeline', 'dataset', or None for auto-detection.
        check_files: For dataset configs, check if data files exist.
        check_class_paths: For pipeline configs, import each class and create it with its parameters.

    Returns:
        Tuple of (is_valid, errors, warnings).
    """
    # Load config first
    try:
        config, _ = _load_config_content(config_path)
    except (FileNotFoundError, ValueError) as exc:
        return False, [str(exc)], []

    # Auto-detect type if not specified
    if config_type is None:
        if 'pipeline' in config or 'steps' in config:
            config_type = 'pipeline'
        elif any(nio.canonical_keys(config).values()):
            config_type = 'dataset'
        else:
            return False, [
                "Cannot determine configuration type.\n"
                "Pipeline configs should have a 'pipeline' key.\n"
                "Dataset configs should have 'train_x', 'test_x', 'sources' or 'folder'."
            ], []

    # Validate based on type
    if config_type == 'pipeline':
        return validate_pipeline_config(config, check_class_paths=check_class_paths)
    else:
        return validate_dataset_config(config_path, check_files=check_files)

def get_validation_summary(
    is_valid: bool,
    errors: list[str],
    warnings: list[str],
    config_path: str | None = None
) -> str:
    """Generate a human-readable validation summary.

    Args:
        is_valid: Whether validation passed.
        errors: List of error messages.
        warnings: List of warning messages.
        config_path: Optional path for context.

    Returns:
        Formatted summary string.
    """
    lines = []

    if config_path:
        lines.append(f"Validation results for: {config_path}")
        lines.append("=" * 60)

    if is_valid:
        lines.append("✓ Configuration is valid")
    else:
        lines.append("✗ Configuration has errors")

    if errors:
        lines.append("\nErrors:")
        for error in errors:
            lines.append(f"  - {error}")

    if warnings:
        lines.append("\nWarnings:")
        for warning in warnings:
            lines.append(f"  - {warning}")

    return "\n".join(lines)
