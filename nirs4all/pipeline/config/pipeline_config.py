"""
PipelineConfigs.py
"""

import json
import logging
from pathlib import Path
from typing import Any, Optional, TypeGuard, Union

import yaml
from sklearn.pipeline import Pipeline

from nirs4all.data.relations import check_repetition_exclusivity
from nirs4all.pipeline.random_state import run_seed

from ._generator.keywords import GENERATION_KEYWORDS, PURE_GRID_KEYS, PURE_ZIP_KEYS
from .component_serialization import _changed_kwargs, refuse_lost_values, serialize_component
from .generator import count_combinations, expand_spec, expand_spec_with_choices
from .step_options import join_splitter_params

logger = logging.getLogger(__name__)

# Separation branch keywords — generators inside these must be expanded at
# PipelineConfigs level (top-level expansion), not at BranchController runtime.
_SEPARATION_BRANCH_KEYS = frozenset({"by_tag", "by_metadata", "by_filter", "by_source"})


def _sweep_over_fixed_params(node: Any, expand_native_grids: bool) -> Any:
    """Move a ``_grid_`` or ``_zip_`` beside an operator with fixed ``params`` into these ``params``.

    The operator is the value of ``model`` or ``y_processing``, or the step itself in its ``class`` form.

    The owner of the expansion returns the sibling form unchanged. A single-option ``_or_`` adds the
    swept values to the fixed ones, in the order of the same sweep without ``params``. A swept value
    replaces a fixed one, as with ``_range_``. DAG-ML runs a native grid itself, under the name of the
    unexpanded step, so such a grid moves only with ``expand_native_grids``.
    """
    from nirs4all.pipeline.dagml_bridge import step_has_native_grid

    if isinstance(node, list):
        return [_sweep_over_fixed_params(item, expand_native_grids) for item in node]
    if not isinstance(node, dict):
        return node
    # Each branch is a run of its own, with its own native grid.
    node = {key: _sweep_over_fixed_params(value, expand_native_grids and key != "branch") for key, value in node.items()}
    place = next((key for key in ("model", "y_processing") if key in node), None)
    operator, keywords = node.get(place) if place or "class" not in node else node, GENERATION_KEYWORDS & node.keys()
    fixed = operator.get("params") if isinstance(operator, dict) else None
    if (not fixed or not isinstance(fixed, dict) or GENERATION_KEYWORDS & fixed.keys() or "param" in node
            or len(keywords) != 1 or not keywords <= {"_grid_", "_zip_"} or (step_has_native_grid(node) and not expand_native_grids)):
        return node
    swept = node[next(iter(keywords))]
    if not isinstance(swept, dict):
        return node
    sweep = {key: node.pop(key) for key in list(node) if key in PURE_GRID_KEYS | PURE_ZIP_KEYS}
    params = {**{key: value for key, value in fixed.items() if key not in swept}, "_or_": [sweep]}
    return {**node, place: {**operator, "params": params}} if place else {**node, "params": params}


def _keep_chain_order(node: Any) -> Any:
    """Let `_chain_` with `count` keep its first choices: only its own `_seed_` makes it a random draw, not the seed of the run."""
    if isinstance(node, dict):
        ordered = {key: _keep_chain_order(value) for key, value in node.items()}
        return {"_seed_": None, **ordered} if "_chain_" in node and "count" in node else ordered
    return [_keep_chain_order(item) for item in node] if isinstance(node, list) else node


class PipelineConfigs:
    """
    Class to hold the configuration for a pipeline.
    """
    IDENTITY_HASH_LENGTH = 16
    DISPLAY_HASH_LENGTH = 8

    def __init__(
        self,
        definition: dict | list[Any] | str,
        name: str = "",
        description: str = "No description provided",
        max_generation_count: int = 10000,
        random_state: int | None = None,
        *,
        expand_native_grids: bool | None = None,
    ):
        """
        Initialize the pipeline configuration.

        Args:
            definition: Pipeline definition (can be dict, list, or path to YAML file)
            name: Optional name for the pipeline
            description: Optional description
            max_generation_count: Maximum number of configurations to generate
            random_state: Seed of the generator expansion, and of a run that receives no other seed.
                Without it, the ``random_state`` at the root of the definition applies, then the default seed.
            expand_native_grids: Expand a ``_grid_`` that DAG-ML can run itself beside a model with fixed
                ``params``. By default this occurs only if the pipeline has another kind of generator.

        Attributes:
            original_template: The original definition before expansion (deep copy)
            steps: List of expanded pipeline configurations
            generator_choices: Choices made for each expanded pipeline
            has_configurations: Whether multiple configurations were generated
        """
        import copy

        ## Parse / Format / Validate the configuration
        self.description = description
        self.random_state = (
            random_state
            if random_state is not None
            else self._extract_random_state(definition)
        )
        self.steps = self._load_steps(definition)
        self.steps = self._preprocess_steps(self.steps)
        for item in (item for step in self.steps for item in (step.values() if isinstance(step, dict) else (step,))):
            if not isinstance(item, type) and (hasattr(item, "get_params") or hasattr(item, "get_n_splits")):
                refuse_lost_values(item, _changed_kwargs(item))
        self.steps = serialize_component(self.steps)

        # Store original template BEFORE expansion (for reproducibility)
        self.original_template = copy.deepcopy(self.steps)

        ## Generation
        self.has_configurations = False
        self.generator_choices: list[list[dict[str, Any]]] = []  # Choices for each pipeline
        was_expanded = False

        if self._has_gen_keys(self.steps):
            if expand_native_grids is None:
                from nirs4all.pipeline.dagml.detect import _generation_kind

                # Training options do not change who expands the sweep of a framework model.
                expand_native_grids = _generation_kind([
                    {key: value for key, value in step.items() if key != "train_params"} if isinstance(step, dict) else step for step in self.steps
                ]) == "operator"
            self.steps = _sweep_over_fixed_params(self.steps, expand_native_grids)
            count = count_combinations(self.steps)
            if count > max_generation_count:
                raise ValueError(f"Configuration expansion would generate {count} configurations, exceeding the limit of {max_generation_count}. Please simplify your configuration.")
            # Always expand generator syntax, even if count=1
            # The _or_, _range_ etc. must be replaced with actual values
            if count >= 1:
                self.has_configurations = count > 1
                # Use expand_spec_with_choices to track generator choices
                expanded_with_choices = expand_spec_with_choices(
                    _keep_chain_order(self.steps),
                    seed=run_seed(self.random_state),
                )
                self.steps = [config for config, choices in expanded_with_choices]
                self.generator_choices = [choices for config, choices in expanded_with_choices]
                was_expanded = True
            if not was_expanded or not self.steps:
                raise ValueError("Generator expansion produced no pipeline configurations")

        if not was_expanded:
            self.steps = [self.steps]  # Wrap single configuration in a list
            self.generator_choices = [[]]  # No choices for single config

        self._validate_repetition_mechanisms(self.steps)

        ## Name and hash
        if name == "":
            name = "config"
        self.names = [
            name + "_" + self.get_display_hash(steps)
            for steps in self.steps
        ]

        # print(f"✅ {len(self.steps)} pipeline configuration(s).")

    @staticmethod
    def _validate_repetition_mechanisms(configurations: list[list[Any]]) -> None:
        """Reject mutually exclusive repetition mechanisms in each variant."""
        for steps in configurations:
            check_repetition_exclusivity(steps)

    @staticmethod
    def _has_gen_keys(obj: Any, skip_branch: bool = True) -> bool:
        """Recursively check if the configuration contains generator keys.

        Args:
            obj: Configuration object to check
            skip_branch: If True, skip generator detection inside duplication
                         branch content (handled by BranchController at runtime).
                         Separation branches (by_source, by_tag, etc.) are always
                         checked so their generators get expanded at this level.

        Returns:
            True if generator keys are found at the pipeline level
        """
        if isinstance(obj, dict):
            if skip_branch and "branch" in obj:
                branch_val = obj["branch"]
                # Separation branches: recurse into content to detect generators
                # (they must be expanded here, not by BranchController).
                # Duplication branches: skip content (BranchController handles them).
                is_separation = (
                    isinstance(branch_val, dict)
                    and bool(_SEPARATION_BRANCH_KEYS & set(branch_val.keys()))
                )
                if not is_separation:
                    # Duplication branch — skip branch content (original behavior)
                    return any(
                        PipelineConfigs._has_gen_keys(v, skip_branch)
                        for k, v in obj.items()
                        if k != "branch"
                    )
                # Separation branch — fall through to check ALL keys

            if any(k in obj for k in GENERATION_KEYWORDS):
                return True
            return any(PipelineConfigs._has_gen_keys(v, skip_branch) for v in obj.values())
        elif isinstance(obj, list):
            return any(PipelineConfigs._has_gen_keys(item, skip_branch) for item in obj)
        return False

    @staticmethod
    def _preprocess_steps(steps: Any) -> Any:
        """
        Preprocess steps to merge *_params into the corresponding component key.
        Recursively handles lists and dicts.
        """

        if isinstance(steps, list):
            return [PipelineConfigs._preprocess_steps(step) for step in steps]
        elif isinstance(steps, dict):
            # Find all XX/XX_params pairs and merge them
            result = join_splitter_params(steps.copy())

            # Find all keys ending with '_params'. Keys may be non-strings
            # (e.g. bool partition values in a separation-branch per-branch
            # steps dict: {"by_tag": ..., "steps": {True: [...], False: [...]}}),
            # so only string keys participate in the *_params merge.
            params_keys = [k for k in result if isinstance(k, str) and k.endswith('_params')]

            for params_key in params_keys:
                # Get the base key (remove '_params' suffix)
                base_key = params_key[:-7]  # Remove '_params'

                # A scalar switch plus its *_params mapping is a control
                # policy (for example reduce_lr_on_plateau + its options),
                # not a component constructor with a class to instantiate.
                if base_key in result and not isinstance(result[base_key], (bool, int, float)):
                    # Merge base_key and params_key into standard format
                    base_value = result[base_key]
                    params_value = result[params_key]

                    # Decorated framework factories are functions, not classes.
                    # Keep their serialized function form so deserialization can
                    # defer construction until the dataset supplies input_shape.
                    import inspect

                    if inspect.isfunction(base_value) and hasattr(base_value, "framework"):
                        function_spec = serialize_component(base_value)
                        result[base_key] = {**function_spec, "params": params_value}
                    else:
                        # Convert ordinary components to the standard class form.
                        result[base_key] = {
                            "class": base_value,
                            "params": params_value
                        }

                    # Remove the params key
                    del result[params_key]

            # Also normalize bare classes in component-like keys to {"class": ...} format
            # This ensures consistent serialization for cases like {"y_processing": MinMaxScaler}
            import inspect
            for key, value in list(result.items()):
                # If the value is a class and the key looks like a component key
                # (not "class" or "params" which have special meaning).
                # Non-string keys (bool partition values) are never component keys.
                if (inspect.isclass(value) and
                    isinstance(key, str) and
                    key not in ["class", "params"] and
                    not key.endswith("_params")):
                    result[key] = {"class": value}

            # Also handle direct {"class": ClassObject, "params": {...}} format
            # to ensure consistent serialization
            if "class" in result and "params" in result:
                # This is already in the right structure, just ensure class gets serialized properly
                pass

            # Recurse on values
            for k, v in result.items():
                # Selector method_params is native algorithm data. The generic
                # `method` + `method_params` component rewrite would otherwise
                # turn its method name into a spurious class specification.
                if k == "params" and result.get("class") == "n4m.Selector":
                    continue
                result[k] = PipelineConfigs._preprocess_steps(v)
            return result
        else:
            return steps

    @staticmethod
    def _load_steps(definition: dict | list[Any] | str, *, strict_wrapper: bool = False) -> list[Any]:
        """
        Load steps from a definition which can be a dict, list, or string.

        With ``strict_wrapper`` a mapping must hold exactly one ``pipeline`` or ``steps`` key and nothing else.
        """
        from nirs4all.operators._removed_names import use_n4m

        definition = use_n4m(definition)
        if isinstance(definition, str):
            return PipelineConfigs._load_str_steps(definition, strict_wrapper=strict_wrapper)
        elif isinstance(definition, list):
            return definition
        elif isinstance(definition, (tuple, Pipeline)):
            return list(definition)
        elif isinstance(definition, dict):
            if strict_wrapper and (len(set(definition) & {"pipeline", "steps"}) != 1 or set(definition) - {"pipeline", "steps"}):
                raise ValueError("native pipeline wrapper supports exactly one pipeline/steps key; root parameters must be explicit run options")
            steps_key = None
            if "pipeline" in definition:
                steps_key = "pipeline"
            elif "steps" in definition:
                steps_key = "steps"

            if steps_key is None:
                raise ValueError(
                    "Invalid pipeline definition format. "
                    "Expected a list, dict with 'pipeline' or 'steps' key, or string."
                )

            steps = definition[steps_key]
            if not isinstance(steps, list):
                raise ValueError(
                    f"Pipeline definition key '{steps_key}' must contain a list of steps."
                )
            return list(steps)
        else:
            raise TypeError("Pipeline definition must be a list, dict, or string.")

    @staticmethod
    def _load_str_steps(definition: str, *, strict_wrapper: bool = False) -> list[Any]:
        """Load steps from a string definition which can be a JSON or YAML file path, or a JSON/YAML string.

        Args:
            definition: Path to a JSON/YAML file, or a JSON/YAML string.
            strict_wrapper: Refuse root keys other than exactly one ``pipeline``/``steps`` key.

        Returns:
            List of pipeline steps.

        Raises:
            FileNotFoundError: If the config file doesn't exist.
            ValueError: If the config file has invalid JSON/YAML syntax.
        """
        if definition.lower().endswith(('.json', '.yaml', '.yml')):
            if not Path(definition).is_file():
                raise FileNotFoundError(
                    f"Configuration file does not exist: {definition}\n"
                    f"Please check the file path and try again."
                )

            pipeline_definition = None

            if definition.lower().endswith('.json'):
                try:
                    with open(definition, encoding='utf-8') as f:
                        pipeline_definition = json.load(f)
                except json.JSONDecodeError as exc:
                    # Provide detailed error message with line number
                    raise ValueError(
                        f"Invalid JSON in {definition}\n"
                        f"Error at line {exc.lineno}, column {exc.colno}:\n"
                        f"  {exc.msg}\n\n"
                        f"Common JSON issues:\n"
                        f"  - Missing or extra commas\n"
                        f"  - Unquoted strings\n"
                        f"  - Trailing commas (not allowed in JSON)\n"
                        f"  - Single quotes instead of double quotes"
                    ) from exc
            elif definition.lower().endswith(('.yaml', '.yml')):
                try:
                    with open(definition, encoding='utf-8') as f:
                        pipeline_definition = yaml.safe_load(f)
                except yaml.YAMLError as exc:
                    # Extract line number from YAML error if available
                    if hasattr(exc, 'problem_mark') and exc.problem_mark:
                        mark = exc.problem_mark
                        line_num = mark.line + 1
                        col_num = mark.column + 1
                        problem = getattr(exc, 'problem', 'Unknown error')
                        context = getattr(exc, 'context', '')
                        error_details = f"  {problem}"
                        if context:
                            error_details += f" ({context})"
                        raise ValueError(
                            f"Invalid YAML in {definition}\n"
                            f"Error at line {line_num}, column {col_num}:\n"
                            f"{error_details}\n\n"
                            f"Common YAML issues:\n"
                            f"  - Incorrect indentation (use spaces, not tabs)\n"
                            f"  - Missing colon after key names\n"
                            f"  - Unescaped special characters\n"
                            f"  - Mixing tabs and spaces"
                        ) from exc
                    else:
                        raise ValueError(
                            f"Invalid YAML in {definition}:\n"
                            f"  {exc}\n\n"
                            f"Please check your YAML syntax."
                        ) from exc
        else:
            try:
                pipeline_definition = json.loads(definition)
            except json.JSONDecodeError as exc:
                try:
                    parsed = yaml.safe_load(definition)
                    if not isinstance(parsed, (dict, list)):
                        raise ValueError("Pipeline YAML must contain a list or a mapping with pipeline/steps")
                    return PipelineConfigs._load_steps(parsed, strict_wrapper=strict_wrapper)
                except yaml.YAMLError as exc2:
                    raise ValueError(
                        "Invalid pipeline definition string.\n"
                        "Must be a valid JSON or YAML format.\n\n"
                        f"JSON error: {exc.msg} at line {exc.lineno}\n"
                        f"YAML error: {exc2}"
                    ) from exc2

        if not pipeline_definition:
            raise ValueError(
                "Pipeline definition is empty or invalid.\n"
                "The configuration file must contain a 'pipeline' or 'steps' key with a list of steps."
            )

        return PipelineConfigs._load_steps(pipeline_definition, strict_wrapper=strict_wrapper)

    @staticmethod
    def is_serialized_steps(value: Any) -> TypeGuard[list[Any]]:
        """Return whether ``value`` is a JSON-native step list without live operators.

        A list containing live objects keeps the existing native input behavior;
        native sessions in particular keep their exact pipeline list.
        """
        if not isinstance(value, list):
            return False
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError):
            return False
        return True

    @staticmethod
    def load_native_steps(definition: dict | list[Any] | str | Path) -> list[Any]:
        """Load one serialized ``engine="native"`` recipe into live steps.

        Accepts a JSON-native step list, a mapping with exactly one ``pipeline`` or
        ``steps`` key, a JSON/YAML string or a JSON/YAML file path. Root parameters
        (for example ``random_state``) and generator keywords are refused rather than
        silently discarded; pass run options to :func:`nirs4all.run` explicitly.
        This is an SDK pipeline config, not a DAG GraphSpec or a Core native Methods
        recipe. Nothing is fitted, split or expanded here.

        Args:
            definition: Serialized step list, wrapper mapping, string or path.

        Returns:
            The deserialized list of steps.

        Raises:
            ValueError: Root parameters, a missing or duplicated steps key, or an unimportable step.
            NotImplementedError: The recipe contains generator keywords.
        """
        from .component_serialization import deserialize_component

        steps = PipelineConfigs._load_steps(str(definition) if isinstance(definition, Path) else definition, strict_wrapper=True)
        if PipelineConfigs._has_gen_keys(steps, skip_branch=False):
            raise NotImplementedError("native pipeline file profile does not expand generated recipes")
        # Deserialize step by step: strict imports apply to each executable step reference.
        return [deserialize_component(step, strict_imports=True) for step in steps]

    @staticmethod
    def _extract_random_state(definition: Any) -> int | None:
        """Extract the optional ``random_state`` at the root of a definition: a mapping, a file or its text."""
        if isinstance(definition, (str, Path)):
            try:
                text = Path(definition).read_text(encoding="utf-8") if str(definition).endswith((".json", ".yaml", ".yml")) else str(definition)
                definition = json.loads(text) if text.lstrip().startswith("{") else yaml.safe_load(text)
            except (OSError, ValueError, yaml.YAMLError):
                return None  # The loader of the steps reports the fault.
        if isinstance(definition, dict):
            value = definition.get("random_state")
            if isinstance(value, bool):
                return None
            if isinstance(value, int):
                return value
        return None

    @classmethod
    def get_hash(cls, steps) -> str:
        """
        Generate a hash for the pipeline configuration.

        All objects are fully JSON-serializable (no _runtime_instance).
        This returns the long identity hash used for matching and cache identity.
        """
        import hashlib
        serializable = json.dumps(steps, sort_keys=True, separators=(",", ":")).encode('utf-8')
        return hashlib.sha256(serializable).hexdigest()[:cls.IDENTITY_HASH_LENGTH]

    @classmethod
    def get_display_hash(cls, steps) -> str:
        """Return a short display-only hash derived from the identity hash."""
        return cls.get_hash(steps)[:cls.DISPLAY_HASH_LENGTH]

    @staticmethod
    def _get_step_description(step: Any) -> str:
        """Get a human-readable description of a step"""
        if step is None:
            return "No operation"
        if isinstance(step, dict):
            if len(step) == 1:
                key = next(iter(step.keys()))
                return f"{key}"
            elif "class" in step:
                key = f"{step['class'].split('.')[-1]}"
                if "params" in step:
                    params_str = ", ".join(f"{k}={v}" for k, v in step["params"].items())
                    return f"{key}({params_str})"
                return f"{step['class'].split('.')[-1]}"
            elif "model" in step:
                # Check for custom model name first
                if "name" in step:
                    custom_name = step["name"]
                    actions = "train"
                    if "finetune_params" in step:
                        actions = "(finetune)"
                    return f"{actions} {custom_name}"

                # Use model class name if no custom name
                if "class" in step['model']:
                    key = f"{step['model']['class'].split('.')[-1]}"
                elif "function" in step['model']:
                    key = f"{step['model']['function'].split('.')[-1]}"
                else:
                    key = "unknown_model"
                params_str = ""
                if "params" in step['model']:
                    params_str = ", ".join(f"{k}={v}" for k, v in step['model']["params"].items())
                actions = "train"
                if "finetune_params" in step:
                    actions = "(finetune)"
                return f"{actions} {key}({params_str})"
            else:
                return f"Dict with {len(step)} keys"
        elif isinstance(step, list):
            return f"Sub-pipeline ({len(step)} steps)"
        elif isinstance(step, str):
            return step
        else:
            return str(type(step).__name__)

    @classmethod
    def value_of(cls, obj, key):
        """
        Recursively collect all values of a key in a (possibly nested) serialized object.
        Returns a single string with values joined by commas.
        """

        values = []

        if isinstance(obj, dict):
            for k, v in obj.items():
                if k == key:
                    values.append(str(v))
                values.extend(cls.value_of(v, key))
        elif isinstance(obj, list):
            for item in obj:
                values.extend(cls.value_of(item, key))

        return values

    @classmethod
    def value_of_str(cls, obj, key):
        """
        Returns a single string of all values for the given key, joined by commas.
        """
        return ", ".join(cls.value_of(obj, key))

    @property
    def expansion_count(self) -> int:
        """
        Return the number of pipeline configurations generated from the template.

        Returns:
            Number of expanded configurations (1 if no generators were used)
        """
        return len(self.steps)

    def get_template_yaml(self) -> str:
        """
        Serialize the original template to YAML format for storage.

        Returns:
            YAML string of the original template
        """
        return str(yaml.dump(self.original_template, default_flow_style=False, sort_keys=False))

    def get_template_dict(self) -> list[Any]:
        """
        Get the original template as a list.

        Returns:
            Original template list (deep copy to prevent mutation)
        """
        import copy
        return copy.deepcopy(self.original_template)
