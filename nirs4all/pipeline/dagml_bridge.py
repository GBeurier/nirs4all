"""nirs4all pipeline → dag-ml DSL frontend (migration spike, compile-only).

First slice of the #1 migration gap (``dag-ml/docs/migration-nirs4all/``): dag-ml's
compiler ingests serialized nirs4all-style *compat* DSL JSON, but nirs4all has no
serializer from a *live* pipeline (operator instances) to that DSL. This module
provides it for the linear ``transform → y_processing → splitter → model`` shape —
the parity gate-zero slice (``baseline_vertical_slice``).

Scope (deliberately narrow for the spike):

- **Supported:** bare transformer/splitter instances → ``{"class", "params"}``
  (dag-ml infers transform-vs-splitter from the class; splitters become campaign
  controller calls, not graph nodes); ``{"y_processing": op}`` → ``y_transform``;
  ``{"model": op}`` → ``model``.
- **Not yet:** branch / merge / tag / exclude / generators / augmentation /
  multi-source — these raise ``NotImplementedError`` naming the offending step, to
  be filled in against ``dag-ml/docs/design/DSL_NIRS4ALL_PARITY.md``.

dag-ml is a CORE dependency since the ADR-17 cutover (the default engine); the import is
still guarded so this module imports cleanly even if a broken wheel lacks the native backend.
This is **compile-only** (DSL lowering); execution via host controllers is a
later migration phase.
"""

from __future__ import annotations

import copy
import json
from typing import Any, cast

from nirs4all import __version__ as _NIRS4ALL_VERSION
from nirs4all.pipeline.dagml.errors import DagMlUnsupported

# Stacking meta-model wiring (backlog #10). The meta-node is a `model`-kind node bound to a dedicated
# controller (via `metadata.controller_id`) that declares `consumes_oof_predictions`. The ref is the
# operator-selector token that keeps the meta-model manifest out of the generic model-kind catch-all.
_META_MODEL_CONTROLLER_ID = "controller:nirs4all.meta_model"
_META_MODEL_REF = "nirs4all.meta_model"
_RESIDUAL_LEARNER_CONTROLLER_ID = "controller:nirs4all.residual_learner"
_RESIDUAL_LEARNER_REF = "nirs4all.residual_learner"
_PREDICTION_FEATURE_CONTROLLER_ID = "controller:nirs4all.prediction_feature_join"
_SOURCE_RECIPE_CONTROLLER_ID = "controller:nirs4all.source_recipe"

# Every nirs4all generation keyword (mirrors config._generator.keywords.GENERATION_KEYWORDS). Used
# to detect a generator-shaped model sibling that this bridge does NOT lower natively, so it can fail
# loud instead of silently demoting it to a plain param.
_GENERATION_KEYWORDS = frozenset({"_or_", "_range_", "_log_range_", "_grid_", "_zip_", "_chain_", "_sample_", "_cartesian_"})
_ONE_RECIPE_PER_VALUE = "Give one recipe for each value: nirs4all.run([recipe_1, recipe_2], dataset)."

# Inert generator-annotation keys (`_tags_` / `_metadata_`) that do NOT change the variant set — they
# annotate a generator node only (see config._generator). A flat-single operator `_or_` carrying just
# these still lowers natively (the variant set is the bare `_or_`); any OTHER sibling key forces the
# Python expand path (see `_lower_operator_generator`).
_INERT_GENERATOR_ANNOTATION_KEYS = frozenset({"_tags_", "_metadata_", "name"})

# Step keywords recognised by nirs4all but not yet lowered by this spike.
_UNSUPPORTED_STEP_KEYS = frozenset({
    "branch",
    "merge",
    "tag",
    "exclude",
    "sample_augmentation",
    "rep_to_sources",
    "rep_to_pp",
    "finetune_params",
    "train_params",
})

# feature_augmentation action modes (mirrors FeatureAugmentationController.VALID_ACTIONS). The default
# is "add" (FeatureAugmentationController.execute), which for a single base "raw" processing keeps the
# raw layer beside the new ones. The legacy 2D materialization for "replace" also exposes raw first.
_FEATURE_AUGMENTATION_ACTIONS = frozenset({"extend", "add", "replace"})

# `FeatureConcat` is the single-source replace-mode lowering of `concat_transform` (backlog #27):
# nirs4all hstacks several sub-transformers' outputs into one wider 2D feature matrix, which is exactly
# what this transformer does, so the model node runs it as an ordinary X-chain transform node.
_FEATURE_CONCAT_CLASS = "nirs4all.operators.transforms.concat.FeatureConcat"

_MODEL_DATA_REQUIREMENTS: dict[str, Any] = {
    "schema_version": 1,
    "ports": [
        {
            "name": "x",
            "accepted_representations": ["tabular_numeric", "feature_block_set"],
            "accepted_types": ["table", "multi_block"],
            "rank": 2,
            "multi_source": True,
            "optional": False,
        }
    ],
    "default_fusion": {
        "mode": "concatenate_features",
        "alignment": "sample_id",
        "adapter_id": None,
        "params": {"namespace_columns": True},
    },
    "metadata": {"source": "nirs4all"},
}

# Keys on a model step that are NOT a swept hyperparameter (mirrors run_backend._RESERVED_STEP_KEYS,
# itself StepParser.RESERVED_KEYWORDS). Any other sibling is a model hyperparameter — a plain value
# goes to ``params``; a natively-lowerable param-level generator dict (``_range_``/``_log_range_``)
# lowers to a native dag-ml ``generators`` entry so the compiler expands variants and dag-ml selects
# natively (``_grid_``/dict-form/modifier sweeps stay on the Python expand path).
_RESERVED_MODEL_KEYS = frozenset(
    {
        "allow_training_rows_in_artifact",
        "fit_inputs",
        "model",
        "model_params",
        "params",
        "metadata",
        "model_input",
        "steps",
        "name",
        "finetune_params",
        "train_params",
        "refit_params",
        "fit_on_all",
        "force_layout",
        "na_policy",
        "fill_value",
        "y_processing",
    }
)


def _require_imported(op: Any) -> None:
    """Refuse an operator that is still written as a class name: its import failed."""
    name = op.get("class") if isinstance(op, dict) else op
    if isinstance(name, str):
        from .dagml.errors import DagMlUnsupported

        raise DagMlUnsupported(f"'{name}' cannot be imported. Check the names of the module and of the class")


def _qualname(obj: Any) -> str:
    """Fully-qualified ``module.QualName`` of an instance or class."""
    _require_imported(obj)
    cls = obj if isinstance(obj, type) else type(obj)
    return f"{cls.__module__}.{cls.__qualname__}"


def _json_of(owner: str, values: Any) -> Any:
    """Return the parameters of a class or of a search as JSON, or refuse the first value that no text can hold."""
    from nirs4all.pipeline.config.component_serialization import lost_value
    from nirs4all.pipeline.dagml.operator_parameters import encode_constructor_value

    def refuse(value: Any) -> None:
        raise lost_value(owner, next((name for name, item in values.items() if item is value), "a value"), value)

    return json.loads(json.dumps(encode_constructor_value(values), default=refuse))


def _json_safe_params(obj: Any) -> dict[str, Any]:
    """Constructor parameters as JSON, preserving nested sklearn components."""
    from nirs4all.pipeline.config.component_serialization import _changed_kwargs, constructor_params, refuse_catboost_settings
    from nirs4all.pipeline.dagml.operator_parameters import encode_constructor_value

    if isinstance(obj, type):
        return {}
    if not hasattr(obj, "get_params"):
        try:
            # A class of the user without get_params: its arguments, when it keeps them as given under their names.
            arguments = _changed_kwargs(obj) if hasattr(obj, "fit") else {}
            given, kept = (json.dumps(encode_constructor_value(values)) for values in (arguments, _changed_kwargs(type(obj)(**arguments)) if arguments else {}))
            return cast(dict[str, Any], json.loads(given)) if given == kept else {}
        except (TypeError, ValueError):
            return {}
    # Deep sklearn params contain aliases such as final_estimator__alpha which
    # are set_params inputs, not constructor keywords. The component itself
    # carries its constructor state, including non-default nested parameters.
    given = constructor_params(obj)
    refuse_catboost_settings(obj, given)
    return cast(dict[str, Any], _json_of(type(obj).__name__, given))


def _param_generator(param: str, spec: Any) -> dict[str, Any]:
    """Lower one nirs4all param-level generator sibling to a dag-ml ``generators`` entry.

    Only the ``_range_`` and ``_log_range_`` list forms are native (see
    :func:`is_param_generator_spec`); the dict-form ranges and modifier-bearing sweeps stay on the
    Python path, so this never receives them (a step-level ``_grid_`` is lowered by
    :func:`_grid_param_generator`, not here). Field names verified against
    ``examples/pipeline_dsl_compact_generation.json`` and ``dsl.rs``:

    * ``{"_range_": [a, b, s]}`` → ``{"kind": "range", "param", "start": a, "stop": b, "step": s}``
    * ``{"_log_range_": [a, b, n]}`` → ``{"kind": "log_range", "param", "start": a, "stop": b, "count": n}``

    dag-ml's ``range`` is end-inclusive (``inclusive`` defaults to true), matching nirs4all
    ``_range_`` (``range(a, b + 1, s)``). dag-ml's ``log_range`` generates ``count`` base-10
    geometric points end-inclusive (``base.powf(start_log + (stop_log - start_log) * i / (count-1))``),
    matching nirs4all's ``_log_range_`` ``[from, to, num]`` expansion exactly.
    """
    if "_log_range_" in spec:
        start, stop, count = spec["_log_range_"]
        return {"kind": "log_range", "param": param, "start": start, "stop": stop, "count": int(count)}
    start, stop, step = spec["_range_"]
    return {"kind": "range", "param": param, "start": start, "stop": stop, "step": step}


def is_grid_param_generator_spec(grid_map: Any) -> bool:
    """True ONLY for a ``_grid_`` over MODEL params the native dag-ml ``Grid`` generator can lower at parity.

    A step-level ``{"_grid_": {param: [values], …}, "model": M}`` lowers to one native dag-ml ``Grid``
    param generator (:func:`_grid_param_generator`). dag-ml's ``Grid`` is a flat Cartesian product of
    each param's PLAIN value list — its ``PipelineDslGeneratorValue`` is an *untagged literal*, so it
    does NOT recursively expand a nested generator value. nirs4all's ``GridStrategy`` DOES expand a
    nested-generator value (``n_components: {"_range_": …}``) BEFORE the product, so only a grid whose
    every value is a list (or bare scalar) of PLAIN, finite, JSON-native scalars — with NO nested dict
    (a nested generator / object value) and NO nested-generator list element — is representable natively
    and produces the identical variant set. ALL of:

    * a non-empty dict of ``str → values`` (the bare ``_grid_`` param-map, NO ``count``/``_seed_``
      modifier — those reach here only when the caller already split the keyword off, and a modifier
      changes the variant set vs. ``expand_spec``, so it is excluded by the caller); AND
    * every value is a list of plain scalars (or a single plain scalar), each scalar finite and
      JSON-native (``bool``/``int``/``float``/``str``/``None``) — NO dict, NO list-of-dicts (a nested
      generator the native ``Grid`` cannot expand), NO numpy / non-finite / non-JSON value; AND
    * the param insertion order is already alphabetical (``list(grid_map) == sorted(grid_map)``):
      dag-ml's ``Grid`` nests params in ``BTreeMap`` (sorted) order while nirs4all nests in INSERTION
      order, so a non-alphabetical grid would produce a different variant ENUMERATION order than
      ``expand_spec`` — keep it on the Python path so the per-variant config map stays aligned.

    Any other shape (a nested-generator value, a modifier-bearing or non-alphabetical grid, a non-list
    non-scalar value, a non-JSON / non-finite scalar) → ``False`` (stays on the correct Python
    ``expand_spec`` path, still dag-ml-native via that route). When in doubt, this returns ``False``.
    """
    import math

    if not isinstance(grid_map, dict) or not grid_map:
        return False
    keys = list(grid_map)
    # Validate ALL keys are strings BEFORE any ordering comparison — `sorted()` on mixed str/non-str keys
    # would raise TypeError; the gate must fail CLOSED (demote to Python-expand) on a non-str key, never crash.
    if not all(isinstance(key, str) for key in keys):
        return False
    if keys != sorted(keys):
        return False
    for value in grid_map.values():
        values = value if isinstance(value, list) else [value]
        if not values:
            return False
        for item in values:
            if isinstance(item, bool) or item is None or isinstance(item, (str, int)):
                continue
            if isinstance(item, float) and math.isfinite(item):
                continue
            return False
    return True


# Variant-set-changing modifier siblings a `_grid_` model step can carry (a `count` subsample or a
# `_seed_`). When present beside `_grid_`, the native dag-ml `Grid` does NOT reproduce nirs4all's seeded
# subsample, so the step stays on the Python expand path. `_tags_`/`_metadata_` are inert (they do not
# change the variant set), so they do NOT block the native path.
_GRID_VARIANT_MODIFIER_KEYS = frozenset({"count", "_seed_"})


def step_has_native_grid(step: Any) -> bool:
    """True iff a model ``step`` carries a step-level ``_grid_`` the native dag-ml ``Grid`` can lower at parity.

    A clean native grid is ``{"_grid_": <native param-map>, "model": M[, plain params]}``: a step-level
    ``_grid_`` whose param-map passes :func:`is_grid_param_generator_spec` AND NO variant-set-changing
    grid modifier sibling (``count`` / ``_seed_``) — those would subsample/reseed the grid, which the
    native ``Grid`` does not reproduce, so a modifier-bearing grid stays on the Python expand path. The
    single recognition point shared by the bridge lowering (:func:`_step_to_dsl`), the generation-kind
    classifier, and the plain-param application, so the three never disagree on which grids go native.
    """
    if not isinstance(step, dict) or "model" not in step or "_grid_" not in step:
        return False
    if _GRID_VARIANT_MODIFIER_KEYS & set(step):
        return False
    return is_grid_param_generator_spec(step["_grid_"])


def _grid_param_generator(grid_map: dict[str, Any]) -> dict[str, Any]:
    """Lower a native-representable step-level ``_grid_`` param-map to a dag-ml ``Grid`` generator entry.

    ``{"n_components": [5, 8, 11, 14], "scale": [True, False, True]}`` →
    ``{"kind": "grid", "params": {"n_components": [5, 8, 11, 14], "scale": [True, False, True]}}``. The
    caller (:func:`is_grid_param_generator_spec`) has already proven every value is a list (or bare
    scalar) of plain finite JSON scalars, so each value is normalized to a list and emitted verbatim as
    the ``Grid`` param's value vector (dag-ml's ``PipelineDslGeneratorValue`` reads a bare scalar as a
    literal value). The ``Grid`` is the flat Cartesian product of these vectors in ``BTreeMap`` (sorted)
    param order — which equals nirs4all's insertion order because the predicate requires the param keys
    already be alphabetical, so the variant set AND enumeration order match ``expand_spec``.
    """
    params = {key: (value if isinstance(value, list) else [value]) for key, value in grid_map.items()}
    return {"kind": "grid", "params": params}


def is_param_generator_spec(spec: Any) -> bool:
    """True ONLY for the exact ``_range_`` / ``_log_range_`` list forms lowered natively at proven parity.

    Conservative by design: a single key (``_range_`` or ``_log_range_``) whose value is a list of
    exactly three numbers — ``{"_range_": [a, b, s]}`` or ``{"_log_range_": [a, b, n]}``. dag-ml's
    native log_range now round-trips through ``build_execution_plan`` (the float-label fingerprint
    drift is fixed by ``canonical_generator_number`` at value generation, dag-ml ``2a77a7f``), and its
    base-10 geometric expansion matches nirs4all's ``_log_range_`` exactly, so the list form is native.
    Everything else still falls back to the correct Python ``expand_spec`` path:

    * ``_grid_`` — value-level lowering is not proven equivalent to step-level grid expansion;
    * the dict ``{"from"/"to"/...}`` form, a wrong-length list, or any modifier key (``count``/``_seed_``)
      — would change the variant set versus ``expand_spec``.

    Other keys in the dict (e.g. a ``model`` sibling) are handled by the caller, not here.
    """
    if not isinstance(spec, dict) or len(spec) != 1:
        return False
    key, value = next(iter(spec.items()))
    if key not in ("_range_", "_log_range_"):
        return False
    return isinstance(value, list) and len(value) == 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in value)


def _is_bare_operator_choice(choice: Any) -> bool:
    """True when an ``_or_`` choice is a SINGLE bare operator (a transform instance/class), not a list/dict.

    A flat operator generator the native path lowers is an ``_or_`` whose every choice is one bare
    operator (``SNV`` / ``MSC()``). A multi-step LIST choice (``[SNV, FirstDerivative]``), a ``{"model":
    …}`` (multi-model) or any other dict (a nested generator / param spec) is NOT flat-bare. A multi-step
    LIST choice has its own native lowering (:func:`_is_multistep_operator_choice`); a dict / ``None``
    choice stays on the Python ``expand_spec`` path (:func:`_lower_operator_generator` raises for them).
    """
    return not isinstance(choice, (list, dict))


def _is_multistep_operator_choice(choice: Any) -> bool:
    """True when an ``_or_`` choice is a MULTI-STEP sub-pipeline of bare operators (``[SNV, Detrend]``) — ADR-17 item 5 slice D.

    A non-empty LIST whose EVERY element is a single bare operator (not a list / dict / ``None``). dag-ml
    already lowers a list-valued ``_or_`` choice to a MULTI-STEP branch (the compat importer's
    ``lower_pipeline_fragment`` lowers an array value to ``lower_steps`` → one transform per element, and
    ``expand_or_generator_sequences`` carries the whole branch ``steps`` Vec as ONE survivor), and the
    cross-language ``variant_label`` fingerprints the multi-operator sub-sequence — so a bare ``_or_`` of
    such choices reaches FULL native parity (each survivor = one choice's flat operator list, NO
    pick/arrange recombination). A NESTED list element (a sub-list — the pick-over-multistep nested-survivor
    shape) or a dict element (a nested generator / multi-model) is NOT this shape and forces the Python
    expand path.
    """
    return isinstance(choice, list) and bool(choice) and all(_is_bare_operator_choice(element) and element is not None for element in choice)


def _operator_choice_operators(choice: Any) -> list[Any]:
    """The flat operator LIST a native ``_or_`` choice expands to: ``[op]`` for a single op, the list for a multi-step choice.

    A single bare operator is a one-element sequence; a multi-step list choice (``[SNV, Detrend]``) is its
    own operator list verbatim. The SAME flat operator list dag-ml's survivor carries (one transform per
    element) and :func:`operator_sequence_variant_label` fingerprints. A ``None`` / dict choice has no
    native operator list (it is demoted upstream), so this rejects it loudly.
    """
    if _is_multistep_operator_choice(choice):
        return list(choice)
    if choice is not None and _is_bare_operator_choice(choice):
        return [choice]
    raise NotImplementedError(f"dag-ml bridge: `_or_` choice {choice!r} is not a single bare operator or a multi-step bare-operator list")


def _lower_operator_generator(step: dict[str, Any]) -> dict[str, Any]:
    """Lower a FLAT-SINGLE operator ``_or_`` of bare operators to a compat ``{"_or_": [<op>, …]}`` step.

    The dag-ml compat importer lowers ``{"_or_": [op0, op1, …]}`` to a ``PipelineDslStep::Generator``
    (one branch per choice, each branch a single transform step), which ``compile_operator_variant_models``
    expands into the operator-variant models the in-process binding scores by CV-OOF + refits the winner
    of (native operator-SELECT). This emits exactly that compat shape — each ``_or_`` value lowered to the
    bare-operator ``{"class": FQN, "params": {…}}`` dict :func:`_step_to_dsl` already produces.

    ONLY the bare-operator ``_or_`` (NO selector / constraint) is accepted. Each choice lowers to a branch:
    a SINGLE bare operator → a one-transform branch; a MULTI-STEP list choice (``[SNV, Detrend]``) → a
    MULTI-TRANSFORM branch (ADR-17 item 5 slice D — the compat importer's ``lower_pipeline_fragment``
    lowers an array choice value to one transform per element, and ``expand_or_generator_sequences``
    carries the whole branch as ONE survivor, so each survivor stays exactly one ``_or_`` choice with NO
    pick/arrange recombination). Anything richer raises :class:`NotImplementedError` so ``run_via_dagml``
    falls back to the Python ``expand_spec`` path (which stays on the dag-ml engine):

    * a non-``_or_`` keyword (``_cartesian_`` / ``_grid_`` / ``_chain_`` / ``_zip_`` / ``_sample_``);
    * a ``pick`` / ``arrange`` / ``then_pick`` / ``then_arrange`` / ``count`` modifier, a ``_weights_`` /
      ``_seed_`` sampler, or a ``_mutex_`` / ``_requires_`` / ``_exclude_`` constraint (a selector over
      multi-step choices makes nested-list survivors the native path cannot fingerprint — DEMOTE);
    * a ``{"model": …}`` (multi-model) choice, a NESTED-generator dict choice, a ``None`` no-op, or a
      multi-step list that itself nests a list/dict element.

    Inert annotation keys (``_tags_`` / ``_metadata_`` / ``name``) are no-ops that do not change the
    variant set, so they are tolerated and dropped (the lowered ``_or_`` carries the choices only).
    """
    keywords = _GENERATION_KEYWORDS & set(step)
    if keywords != {"_or_"}:
        raise NotImplementedError(
            f"dag-ml bridge lowers only a flat single `_or_` operator generator natively; "
            f"{sorted(keywords)} stays on the Python expand path. {_ONE_RECIPE_PER_VALUE}"
        )
    extra = set(step) - {"_or_"} - _INERT_GENERATOR_ANNOTATION_KEYS
    if extra:
        raise NotImplementedError(
            f"dag-ml bridge does not lower `_or_` with modifier/constraint key(s) {sorted(extra)} natively; "
            f"the Python expand path owns pick/arrange/count/_mutex_/_requires_/_exclude_/_weights_/_seed_"
        )
    choices = step["_or_"]
    if not isinstance(choices, list) or not choices or not all(_is_bare_operator_choice(choice) or _is_multistep_operator_choice(choice) for choice in choices):
        raise NotImplementedError(
            "dag-ml bridge lowers `_or_` natively only when every choice is a single bare operator or a "
            "multi-step bare-operator list (not a {'model': …} multi-model, a nested generator, or a None no-op)"
        )
    return {"_or_": [_operator_choice_dsl(choice) for choice in choices]}


def _operator_choice_dsl(choice: Any) -> dict[str, Any] | list[dict[str, Any]]:
    """One ``_or_`` operator choice lowered to a branch FRAGMENT for the compat ``{"_or_": [...]}`` importer.

    A SINGLE bare operator lowers to the one bare-operator ``{"class": FQN, "params": {…}}`` dict (the
    compat importer reads it as a one-transform branch). A MULTI-STEP list choice (``[SNV, Detrend]``)
    lowers to a LIST of those dicts — the compat importer's ``lower_pipeline_fragment`` reads an array
    value as ``lower_steps`` → one transform per element, i.e. a MULTI-TRANSFORM branch. A ``None`` choice
    (the "no preprocessing" idiom) cannot lower to a transform node, so it forces the Python expand path
    (where it is dropped).
    """
    if _is_multistep_operator_choice(choice):
        return [{"class": _qualname(operator), "params": _json_safe_params(operator)} for operator in choice]
    if choice is None:
        raise NotImplementedError("dag-ml bridge does not lower a `None` (no-op) `_or_` choice natively")
    return {"class": _qualname(choice), "params": _json_safe_params(choice)}


def constrained_operator_survivor_sequences(generator_node: dict[str, Any]) -> list[list[Any]]:
    """The PRUNED survivor SEQUENCES of a constrained operator generator (ADR-17 1a + 1b-cartesian).

    Expands the constrained ``_or_``-pick / ``_cartesian_`` node through nirs4all's own ``expand_spec`` —
    the SAME constraint source of truth both engines use (and the engine-agnostic survivor lock in
    ``test_generators_conformance_extra``) — and normalizes each variant to a LIST of operator instances
    (a single-op variant becomes a one-element list). dag-ml's native operator-SELECT later compiles ONE
    survivor branch per sequence and, applying pick + ``_mutex_``/``_requires_``/``_exclude_`` during its
    own sequence-build (``prune_sequences_by_constraints``), produces the byte-identical pruned set, so the
    per-variant ``variant_label`` fingerprints agree by content (see
    :func:`operator_choice_variant_label`). The survivor ORDER follows ``expand_spec`` (legacy
    ``OrStrategy``/``CartesianStrategy`` input order), which matches dag-ml's stable enumerate-retain order
    — so the ``{variant_label → config_name}`` map (built in expand order) and dag-ml's reports align by
    content, not position.
    """
    from nirs4all.pipeline.config.generator import expand_spec

    sequences: list[list[Any]] = []
    for variant in expand_spec(generator_node):
        sequences.append(list(variant) if isinstance(variant, list) else [variant])
    return sequences


def _operator_option_step(operator: Any, option_id: str) -> dict[str, Any]:
    """One operator option lowered to a canonical single-transform branch (``{"id", "steps":[transform]}``).

    Each ``_or_`` choice (or ``_cartesian_`` stage option) becomes ONE generator branch carrying ONE
    transform step. The branch ``id`` is the operator-content identity (``option_id``) the constraint refs
    resolve against — dag-ml's prune keys its member set + refs on ``sanitize_generation_label(branch.id)``,
    so equal-identity operators share a branch id and a ``_mutex_``/``_requires_``/``_exclude_`` ref lands on
    the SAME id. The transform itself carries the real ``{"class": FQN, "params": …}`` (a stray non-JSON
    param fails loud via :func:`_json_safe_params` → Python expand), so the per-survivor ``variant_label``
    (computed by dag-ml over operator CONTENT, NOT the branch id) is byte-identical to the host map.
    """
    return {"id": option_id, "steps": [{"kind": "transform", "id": f"t:{option_id}", "operator": {"class": _qualname(operator)}, "params": _json_safe_params(operator)}]}


def _resolve_constraint_ref(operator: Any, identity: dict[Any, str]) -> str:
    """Resolve a constraint-ref operator to its option branch id (nirs4all ``_normalize_item`` identity).

    A ref that names no option is a malformed constraint — nirs4all's own ``validate_constraints`` rejects
    it, so demote to the Python expand path rather than emit a dangling ref dag-ml would also reject.
    """
    branch_id = identity.get(_normalize_item_key(operator))
    if branch_id is None:
        raise NotImplementedError(f"dag-ml bridge: constraint references operator {operator!r} that is not one of the generator options")
    return branch_id


def _lower_generator_constraints(node: dict[str, Any], identity: dict[Any, str]) -> dict[str, Any]:
    """Lower the nirs4all ``_mutex_``/``_requires_``/``_exclude_`` refs to dag-ml ``constraints`` over branch ids.

    Keys are passed through unchanged (dag-ml's ``PipelineDslGeneratorConstraints`` reads ``_mutex_`` /
    ``_requires_`` / ``_exclude_`` via serde aliases); only the operator REFS are rewritten to the option
    branch ids assigned in :func:`_native_constrained_generator`, so the dag-ml prune matches the same
    survivor set ``expand_spec`` produces.
    """
    constraints: dict[str, Any] = {}
    # `_mutex_` is any-cardinality `issubset` natively (dag-ml `Vec<Vec<String>>`), so each group passes
    # through unchanged.
    if node.get("_mutex_"):
        constraints["_mutex_"] = [[_resolve_constraint_ref(op, identity) for op in group] for group in node["_mutex_"]]
    # A multi-`_requires_` `[A, B, C, …]` is legacy "first requires ALL subsequent" (constraints.py
    # `_satisfies_requires`), but dag-ml's native `requires` is a `[trigger, required]` PAIR only — so SPLIT it
    # into one pair per subsequent operator (`[A, B], [A, C], …`), which is the EXACT same logical constraint
    # (each pair independently demands the required operator when the trigger is present). A plain 2-`_requires_`
    # yields a single pair, byte-identical to before (MUST-FIX 3).
    if node.get("_requires_"):
        requires_pairs = []
        for group in node["_requires_"]:
            trigger = _resolve_constraint_ref(group[0], identity)
            for required in group[1:]:
                requires_pairs.append([trigger, _resolve_constraint_ref(required, identity)])
        constraints["_requires_"] = requires_pairs
    # `_exclude_` is a native `[String; 2]` PAIR with SUBSET semantics; the predicate
    # (`_constrained_exclude_diverges`) demotes upstream unless every group is a 2-operator pair AND the
    # survivor cardinality is exactly 2 (so native subset == legacy exact-combo), so every group reaching here
    # is a 2-operator pair the dag-ml prune matches byte-identically.
    if node.get("_exclude_"):
        constraints["_exclude_"] = [[_resolve_constraint_ref(op, identity) for op in pair] for pair in node["_exclude_"]]
    return constraints


# Selection modifiers a constrained `_or_` / `_cartesian_` carries verbatim onto the canonical generator (the
# SAME keys dag-ml's `PipelineDslGeneratorStep` reads). nirs4all `pick`/`arrange` use the identical `int` /
# `[lo, hi]` selection-size form dag-ml's `PipelineDslSelectionSpec` accepts, so they pass through. `count`
# is DELIBERATELY excluded: legacy SAMPLES post-prune survivors while dag-ml's `count` TRUNCATES (a different
# set), so a `count`-bearing constrained generator is demoted to Python-expand by the predicate and never
# reaches here (MUST-FIX 1).
_SELECTION_PASSTHROUGH_KEYS = ("pick", "arrange", "then_pick", "then_arrange")


def _native_constrained_generator(generator_node: dict[str, Any], tail: list[dict[str, Any]]) -> dict[str, Any]:
    """Build the ONE native canonical Generator step for a constrained ``_or_``-pick / ``_cartesian_`` (ADR-17 item 5 B).

    Emits a single ``{"kind": "generator", …}`` step that carries the operator-content options as branches
    (``_or_``) or stages (``_cartesian_``), the ``pick``/``arrange``/``then_*`` selection modifiers verbatim
    (``count``/``_seed_``/``_weights_`` are sampling modifiers DEMOTED upstream by the predicate, so they never
    reach here — MUST-FIX 1), the lowered operator-content ``constraints``, and the downstream model (+ any
    ``y_processing``) as the ``tail`` — and lets dag-ml prune. dag-ml's ``expand_*_generator_sequences`` applies pick + the constraint
    prune to the SAME survivor set ``expand_spec`` produces (proven byte-identical in ADR-17 1a), appends the
    ``tail`` to each survivor so every choice terminates in the model, and fingerprints each over
    ``[<survivor ops>, <tail>]`` — the EXACT sub-sequence :func:`operator_sequence_variant_label` recomputes
    host-side. This REPLACES the old ``expand_spec`` survivor pre-expansion: the constraints + pick now reach
    dag-ml's native prune (the CATCH-22 fix), instead of the host pre-pruning into a constraint-free ``_or_``.
    """
    generator_dsl: dict[str, Any] = {"kind": "generator", "id": "generator:preproc"}
    # One branch PER option (1:1 with the nirs4all option list, so dag-ml enumerates the same options in the
    # same order), each with a POSITIONAL branch id (unique even if two options were equal). The constraint
    # refs resolve to the FIRST option matching their `_normalize_item` identity — exactly how nirs4all's set
    # membership matches a ref against the option list — so a `_mutex_`/`_requires_`/`_exclude_` ref lands on
    # the right branch id and dag-ml prunes the byte-identical survivor set.
    identity: dict[Any, str] = {}
    if "_cartesian_" in generator_node:
        stages = []
        for stage_index, stage in enumerate(generator_node["_cartesian_"]):
            if not (isinstance(stage, dict) and set(stage) == {"_or_"}):
                raise NotImplementedError("dag-ml bridge: a constrained `_cartesian_` stage must be a bare `{'_or_': [...]}` of operator options")
            branches = []
            for option_index, operator in enumerate(stage["_or_"]):
                branch_id = f"s{stage_index}op{option_index}"
                identity.setdefault(_normalize_item_key(operator), branch_id)
                branches.append(_operator_option_step(operator, branch_id))
            stages.append({"id": f"stage{stage_index}", "branches": branches})
        generator_dsl["mode"] = "cartesian"
        generator_dsl["stages"] = stages
    else:
        branches = []
        for option_index, operator in enumerate(generator_node["_or_"]):
            branch_id = f"op{option_index}"
            identity.setdefault(_normalize_item_key(operator), branch_id)
            branches.append(_operator_option_step(operator, branch_id))
        generator_dsl["mode"] = "or"
        generator_dsl["branches"] = branches

    constraints = _lower_generator_constraints(generator_node, identity)
    if constraints:
        generator_dsl["constraints"] = constraints
    for key in _SELECTION_PASSTHROUGH_KEYS:
        if key in generator_node:
            generator_dsl[key] = generator_node[key]
    if tail:
        generator_dsl["tail"] = tail
    return generator_dsl


def _normalize_item_key(operator: Any) -> Any:
    """nirs4all ``_normalize_item`` identity of an operator (the constraint-match key)."""
    from nirs4all.pipeline.config._generator.constraints import _normalize_item

    return _normalize_item(operator)


def lower_constrained_operator_pipeline(steps: list[Any], dsl_id: str = "nirs4all-pipeline") -> dict[str, Any]:
    """Lower a CONSTRAINED operator-generator pipeline to ONE NATIVE Generator DSL step (ADR-17 item 5 slice B).

    ``steps`` is the splitter-free pipeline ``[<constrained generator>, …downstream…]`` (the predicate
    :func:`~nirs4all.pipeline.dagml.detect._is_constrained_operator_generator` admits exactly one constrained
    ``_or_``-pick / ``_cartesian_`` generator plus one concrete downstream model, optionally a
    ``y_processing``). The generator lowers to ONE canonical ``{"kind": "generator", …}`` step that carries
    its operator OPTIONS as branches/stages, its ``pick``/``arrange``/``then_*``/``count`` modifiers, its
    lowered operator-content ``constraints``, and the downstream model (+ any ``y_processing``) as the
    ``tail`` — and dag-ml PRUNES (the CATCH-22 fix). dag-ml applies pick + the
    ``_mutex_``/``_requires_``/``_exclude_`` prune to the SAME survivor set ``expand_spec`` produced (proven
    byte-identical in ADR-17 1a), appends the ``tail`` so every survivor terminates in the model, and stamps
    each per-variant report with the multi-op ``variant_label`` fingerprint of ``[<survivor ops>, <tail>]`` —
    the EXACT sub-sequence :func:`operator_sequence_variant_label` recomputes host-side.

    This REPLACES the previous survivor PRE-EXPANSION (``constrained_operator_survivor_sequences`` →
    ``expand_spec`` → one ``_or_`` branch per survivor): with the native ``tail`` field on
    ``PipelineDslGeneratorStep`` and ``compile_operator_variant_models`` reaching the prune for a
    model-terminated generator, the host no longer pre-prunes — it hands the constraints + pick to dag-ml.
    The ``{variant_label → config_name}`` map (built in :mod:`...dagml.result` from ``expand_spec``) still
    aligns because dag-ml prunes the SAME survivor set, in the SAME legacy order. A non-bare / ``None`` /
    non-routable choice is rejected upstream by the predicate; an option still lowers each transform via the
    strict bare-operator path so a stray non-JSON param fails loud (→ Python expand), and a constraint ref
    that names no option (a malformed constraint) likewise demotes.
    """
    generator_index = next((index for index, step in enumerate(steps) if isinstance(step, dict) and _GENERATION_KEYWORDS & set(step)), None)
    if generator_index is None:
        raise NotImplementedError("dag-ml bridge: no operator generator step to lower as a constrained native generator")
    generator_node = steps[generator_index]
    prefix = steps[:generator_index]
    downstream = steps[generator_index + 1 :]
    if not any(isinstance(step, dict) and "model" in step for step in downstream):
        raise NotImplementedError("dag-ml bridge: a constrained operator generator must be followed by a concrete model step")

    # Any concrete steps BEFORE the generator (a preprocessing prefix, e.g. `[FirstDerivative(), _or_pick, model]`)
    # lower to SHARED upstream nodes placed verbatim before the Generator step — applied ONCE on fold-train and
    # flowing into every survivor branch — exactly as the FLAT-SINGLE path lowers a prefix (`pipeline_to_dsl`
    # emits the prefix transform as one upstream node, NOT duplicated per branch). The prefix is OUTSIDE the
    # generator, so it is NOT part of any survivor's `variant_label` (the host map fingerprints only
    # `[<survivor transforms>, downstream]`, matching dag-ml's `choice.steps`, which likewise excludes upstream
    # nodes) — so byte-identity with the dag-ml report label holds for a prefixed pipeline too. Each prefix
    # step is lowered to its CANONICAL tagged form (every step carries `kind`).
    prefix_steps = [_canonical_branch_step(_step_to_dsl(step), f"prefix{prefix_index}") for prefix_index, step in enumerate(prefix)]

    # The downstream tail (model, any y_processing) lowered ONCE and carried in the generator `tail` — dag-ml
    # appends it to each pruned survivor so every choice terminates in the model. Reuse _step_to_dsl (the same
    # operator/param split the flat-single path uses); a generator-bearing downstream is impossible here (the
    # predicate forbids a second generator).
    downstream_dsl = [_step_to_dsl(step) for step in downstream]
    tail = [_canonical_branch_step(dsl_step, f"down{down_index}") for down_index, dsl_step in enumerate(downstream_dsl)]

    generator_dsl = _native_constrained_generator(generator_node, tail)
    return {"id": dsl_id, "pipeline": [*prefix_steps, generator_dsl]}


def _canonical_branch_step(dsl_step: dict[str, Any], step_id: str) -> dict[str, Any]:
    """Convert a compat ``_step_to_dsl`` step (``{"model"|"y_processing"|"class": …}``) to a canonical tagged step.

    A canonical prefix step / generator ``tail`` step carries canonical tagged form
    (``{"kind", "id", "operator", "params"}``), so a ``{"model": FQN, "params": …}`` becomes
    ``{"kind": "model", "operator": FQN, "params": …}``, a ``{"y_processing": {"class": …}}`` becomes a
    ``y_transform`` whose object operator carries its params, and a bare ``{"class": FQN, "params": …}``
    transform becomes a canonical ``transform`` — mirroring the operator/params split dag-ml's compat lowerer
    itself applies, so the embedded downstream is byte-shape identical to what a separate downstream step
    would lower to.
    """
    if "model" in dsl_step:
        params = dict(dsl_step.get("params", {}))
        if "generators" in dsl_step:
            raise NotImplementedError("dag-ml bridge does not lower a param-generator model inside a constrained generator tail")
        return {"kind": "model", "id": step_id, "operator": dsl_step["model"], "params": params}
    if "y_processing" in dsl_step:
        return {"kind": "y_transform", "id": step_id, "operator": dsl_step["y_processing"], "params": {}}
    transform = dsl_step.get("preprocessing", dsl_step)
    return {"kind": "transform", "id": step_id, "operator": {"class": transform["class"]},
            "params": dict(dsl_step.get("params", transform.get("params", {})))}


def lower_structural_hpo_pipeline(
    steps: list[Any], dsl_id: str = "nirs4all-structural-hpo", *, source_layout: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Lower declared preprocessing/model choices without enumerating recipes.

    The closed public profile is validated by ``structural_tuning``. Its two
    existing ``_or_`` sites become the stages of the existing native Cartesian
    generator. Each fixed preprocessing chain remains one ordered branch, with
    the constructor parameters of every operator retained independently. An
    empty preprocessing branch represents the declared ``None``; it never
    becomes a fitted identity transformer. Native generation owns the complete
    sequences, their labels, node identities and recipe catalogue. An optional
    first source-selection site projects the existing full dense input layout;
    its selector and all following nodes use the explicit concat execution path.
    """
    source_selections = len(steps) == 3
    body = steps[1:] if source_selections else steps
    if len(body) != 2 or not isinstance(body[0], dict) or set(body[0]) != {"_or_"}:
        raise ValueError("structural tuning requires preprocessing _or_ followed by model _or_")
    if not isinstance(body[1], dict) or set(body[1]) != {"model"}:
        raise ValueError("structural tuning requires one declared model choice step")
    models = body[1]["model"]
    if not isinstance(models, dict) or set(models) != {"_or_"}:
        raise ValueError("structural tuning requires model={'_or_': [...]} alternatives")
    declared_stages = [("preprocessing", body[0]["_or_"]), ("model", models["_or_"])]
    if source_selections:
        from .dagml.structural_sources import build_source_selection_step, validate_source_selection_alternatives

        if not isinstance(steps[0], dict) or set(steps[0]) != {"_or_"} or source_layout is None:
            raise ValueError("structural source selection requires a first _or_ site and the complete dense input layout")
        validate_source_selection_alternatives(steps[0]["_or_"])
        declared_stages.insert(0, ("sources", steps[0]["_or_"]))
    stages = []
    for stage_index, (stage_kind, choices) in enumerate(declared_stages):
        if not isinstance(choices, list) or not choices:
            raise ValueError("structural tuning alternatives must be nonempty lists")
        branches = []
        for option_index, operator in enumerate(choices):
            # These are the existing constrained lowerer's structural node IDs.
            # They identify declaration sites; native VariantPlan/content labels
            # identify recipes, independently of legacy names or host enumeration.
            branch_id = f"s{stage_index}op{option_index}"
            branch_steps: list[dict[str, Any]]
            if stage_kind == "sources":
                assert source_layout is not None
                branch_steps = [build_source_selection_step(operator, branch_id, source_layout)]
            elif operator is None:
                if stage_kind != "preprocessing":
                    raise ValueError("a structural model choice cannot be None")
                branch_steps = []
            elif stage_kind == "preprocessing":
                branch_steps = []
                for transform_index, transform in enumerate(_operator_choice_operators(operator)):
                    # Preserve existing single-operator IDs; additional chain
                    # positions get distinct IDs even for repeated operators.
                    transform_id = branch_id if transform_index == 0 else f"{branch_id}:{transform_index}"
                    transform_step = _operator_option_step(transform, transform_id)["steps"][0]
                    transform_step["params"] = _canonical_label_params(transform)
                    branch_steps.append(transform_step)
            else:
                branch_steps = [_canonical_branch_step(_step_to_dsl({"model": operator}), f"m:{branch_id}")]
                branch_steps[0]["params"] = _canonical_label_params(operator)
            if source_selections:
                for branch_step in branch_steps:
                    branch_step.setdefault("metadata", {})["nirs4all_structural_dense_concat"] = True
            branches.append({"id": branch_id, "steps": branch_steps})
        stages.append({"id": f"stage{stage_index}", "branches": branches})
    return {"id": dsl_id, "pipeline": [{"kind": "generator", "id": "generator:preproc", "mode": "cartesian", "stages": stages}]}


def operator_choice_variant_label(choice: Any, downstream_steps: list[Any]) -> str:
    """The AUTHORITATIVE ``variant_label`` (hex sha256) for ONE bare-operator ``_or_`` choice + its tail.

    Maps a per-variant dag-ml report back to its operator-choice config (#23 Phase 7). The label is a
    cross-language CONTENT fingerprint dag-ml stamps on every operator-SELECT report; the host MUST call
    the dag-ml PyO3 helper (``dag_ml.canonical_operator_variant_label``) — NOT a pure-Python ``json.dumps``
    + sha256 — because Python's float formatting diverges from Rust's (``1e-05`` / ``1e-7`` / 1-ULP shortest
    decimals, all common NIRS params), which would SILENTLY mis-key the map. Sharing the one Rust codepath
    makes the host label byte-identical to the report label by construction.

    The fingerprint is computed over the FULL LOWERED choice sub-sequence — dag-ml's
    ``lower_operator_variant_model`` activates the chosen ``_or_`` branch PLUS every downstream step the
    branch flows into (the concrete model, any ``y_processing``), so ``choice.steps`` is the choice's
    transform step FOLLOWED by the downstream steps. The host therefore builds ``steps_json`` =
    ``[<choice transform>] + [<lowered downstream steps>]`` in the ``PipelineDslStep`` tagged shape
    (``{"kind", "id", "operator", "params"}``) — lowering each downstream step from its RAW form via
    :func:`_label_step_from_raw` (NOT through :func:`_step_to_dsl`'s ``default=repr`` params, which would
    stringify a non-JSON downstream param BEFORE strict checking). The ``id`` is ignored by the
    canonicalization (it reads only ``kind`` / operator class / params), but the OPERATOR SHAPE matters: a
    bare-operator transform choice keeps the object operator ``{"class": FQN}``, while a model keeps the
    BARE-STRING operator FQN — exactly what dag-ml's lowering produces. ``downstream_steps`` is the lowered
    pipeline tail after the generator (no splitter, no ``None`` — already split off by the caller).

    The ENTIRE label payload is STRICTLY sanitized (chosen branch + downstream model + y_processing): every
    step's operator + params is recursively coerced (numpy ``.item()`` / ``.tolist()``) and any NaN / Inf /
    non-str-key / non-JSON value is REJECTED via :func:`_strict_json_safe` (NOT ``default=repr``, which
    would emit ``"np.int64(5)"`` strings that break byte-identity, and NOT ``allow_nan=True``, which would
    pass a non-finite the PyO3 helper then rejects mid-run). ANY failure to construct or fingerprint the
    label — a non-JSON / non-finite param OR the PyO3 helper raising — is converted to
    :class:`DagMlUnsupported` so the inner Python-expand fallback fires instead of crashing.

    A MULTI-STEP list choice (``[SNV, Detrend]``, ADR-17 item 5 slice D) is its own flat operator SEQUENCE,
    so the label is over ``[<each transform>, <downstream>]`` — :func:`_operator_choice_operators` unpacks
    the choice into its operator list, matching dag-ml's multi-transform branch survivor.
    """
    return operator_sequence_variant_label(_operator_choice_operators(choice), downstream_steps)


def operator_sequence_variant_label(operators: list[Any], downstream_steps: list[Any]) -> str:
    """The AUTHORITATIVE ``variant_label`` (hex sha256) for a MULTI-OPERATOR survivor sequence + its tail.

    The constrained-generator generalization of :func:`operator_choice_variant_label`: a constrained
    ``_or_``-pick / ``_cartesian_`` survivor is a SEQUENCE of operators (``[SNV, Detrend]``), not a single
    choice. dag-ml lowers each survivor branch to ``[<transform op0>, …, <transform opN>] + downstream`` and
    fingerprints THAT whole sub-sequence (``operator_variant_label(choice.steps)``), so the host builds the
    SAME ``steps_json`` = ``[<each transform>, <lowered downstream>]`` and fingerprints it via the SAME Rust
    canonicalization (``dag_ml.canonical_operator_variant_label``) — byte-identical to the report label by
    construction. Each operator's params are STRICTLY sanitized (:func:`_canonical_label_params`,
    NaN/Inf/non-JSON/non-str-key REJECTED → :class:`DagMlUnsupported` → the inner Python-expand fallback);
    the downstream tail is lowered from its RAW form (:func:`_label_step_from_raw`). A single-element
    ``operators`` reproduces the flat-single label exactly.
    """
    import importlib
    import json

    transform_steps = [
        {"kind": "transform", "id": f"operator_choice{index}", "operator": {"class": _qualname(operator)}, "params": _canonical_label_params(operator)}
        for index, operator in enumerate(operators)
    ]
    steps = [*transform_steps, *(_label_step_from_raw(step, index) for index, step in enumerate(downstream_steps))]
    # Label the actual controller declarations, including typed Methods
    # parameters. DAG fingerprints the same steps before pruning candidates.
    from nirs4all.pipeline.dagml.methods_lane import _role, native_params

    for raw, lowered in zip([*operators, *downstream_steps], steps, strict=True):
        role = _role(raw)
        if role is not None:
            ref = f"n4m:{role._method_id}"
            lowered["operator"] = ref if lowered["kind"] == "model" else {"ref": ref}
            lowered["params"] = {"method_id": role._method_id, **native_params(role)}
    try:
        # allow_nan=False is belt-and-braces: _strict_json_safe already rejected non-finite numbers, so a NaN
        # never reaches here; this guarantees the host never silently emits `NaN` text the helper would reject.
        steps_json = json.dumps(steps, allow_nan=False)
        # Call the helper on the compiled `dag_ml._dag_ml` C extension directly (as the in-process runner does
        # for run_cv_refit_in_process): the facade `.pyi` stub does not declare the native re-exports, so the
        # dynamic import keeps mypy from flagging the attribute (no `type: ignore` to drift) while binding the
        # SAME Rust canonicalization codepath dag-ml stamps reports with.
        dag_ml_ext = importlib.import_module("dag_ml._dag_ml")
        return str(dag_ml_ext.canonical_operator_variant_label(steps_json))
    except DagMlUnsupported:
        raise
    except Exception as exc:  # noqa: BLE001 - any helper/serialization failure → lowering-unsupported fallback
        raise DagMlUnsupported(f"dag-ml bridge could not compute the operator variant_label ({type(exc).__name__}: {exc}); the Python expand path owns it") from exc


def _label_step_from_raw(step: Any, index: int) -> dict[str, Any]:
    """Lower one RAW downstream pipeline step to its ``PipelineDslStep`` label shape with STRICT params.

    The ``variant_label`` fingerprint is over ``PipelineDslStep`` objects (``{"kind", "operator",
    "params"}``). This mirrors :func:`_step_to_dsl`'s operator/params split EXACTLY — a MODEL keeps its
    bare-string operator FQN, a ``y_processing`` becomes a ``y_transform`` whose object operator carries
    its params INSIDE (``{"class": FQN, "params": {…}}``, step params ``{}``), and a bare transform keeps
    the object operator ``{"class": FQN}`` — BUT lowers params via :func:`_canonical_label_params` (STRICT:
    numpy coerced, NaN / Inf / non-JSON / non-str-key REJECTED → :class:`DagMlUnsupported`) instead of
    :func:`_step_to_dsl` → :func:`_json_safe_params` (``default=repr``). Lowering from the RAW step is what
    keeps a non-JSON downstream param from being silently stringified to a ``repr`` BEFORE strict checking.

    Only the step kinds a flat single ``_or_`` sub-sequence can carry — a concrete ``{"model": op[, plain
    siblings]}`` (no param-generator sibling; the predicate excludes a second generator) or a
    ``{"y_processing": op}`` — are handled here. A bare transform step (rare in this tail) lowers as an
    object-operator transform with its strict params.
    """
    if isinstance(step, dict) and "model" in step:
        op = step["model"]
        params = _canonical_label_params(op)
        # Plain sibling hyperparameters extend params exactly as _step_to_dsl does — strict-sanitized too,
        # INCLUDING the sibling KEY: a non-string step-level key (e.g. `{"model": op, 1: "x"}`) breaks JSON
        # validity / byte-identity, so reject it rather than insert a non-str key into the params dict.
        for key, value in step.items():
            if key in _RESERVED_MODEL_KEYS:
                continue
            if not isinstance(key, str):
                raise DagMlUnsupported(f"dag-ml bridge cannot fingerprint a non-string model sibling key `{key!r}` (type {type(key).__name__}) at `downstream{index}` for variant_label; the Python expand path owns it")
            params[key] = _strict_json_safe(value, f"downstream{index}.{key}")
        return {"kind": "model", "id": f"downstream{index}", "operator": _qualname(op), "params": params}
    if isinstance(step, dict) and "y_processing" in step:
        op = step["y_processing"]
        # dag-ml's y_processing lowering carries the WHOLE operator object (params INSIDE it) and leaves the
        # step params empty, so the canonical `class` is the compact JSON of `{"class": FQN, "params": {…}}`.
        return {"kind": "y_transform", "id": f"downstream{index}", "operator": {"class": _qualname(op), "params": _canonical_label_params(op)}, "params": {}}
    # Explicit preprocessing and bare X operators use the same canonical transform schema.
    transform = step["preprocessing"] if isinstance(step, dict) and set(step) == {"preprocessing"} else step
    return {"kind": "transform", "id": f"downstream{index}", "operator": {"class": _qualname(transform)}, "params": _canonical_label_params(transform)}


def _canonical_label_params(operator: Any) -> dict[str, Any]:
    """``get_params()`` STRICTLY sanitized to JSON-native values for the ``variant_label`` fingerprint.

    Unlike :func:`_json_safe_params` (which uses ``default=repr`` — acceptable for the structural compile
    that never instantiates the operator), the fingerprint must be byte-identical to dag-ml's, so every
    param value must be a true, FINITE JSON scalar/container. The sanitization (:func:`_strict_json_safe`)
    recursively unwraps numpy scalars (``.item()``) / arrays (``.tolist()``), rejects NaN/Inf, and rejects
    any remaining non-JSON value — raising :class:`DagMlUnsupported` (→ the inner Python-expand fallback)
    rather than emitting a ``repr`` string or letting ``allow_nan`` pass a non-finite that dag-ml then
    rejects mid-run. A bare CLASS carries no instance params (``{}``).
    """
    if isinstance(operator, type) or not hasattr(operator, "get_params"):
        return {}
    # Run the WHOLE params dict through _strict_json_safe (not value-by-value), so the TOP-LEVEL keys are
    # validated too: a non-string top-level key (e.g. a model sibling param `{1: "x"}`) breaks JSON validity
    # / byte-identity, so it must be REJECTED → DagMlUnsupported, never silently stringified.
    coerced: dict[str, Any] = _strict_json_safe(operator.get_params(), type(operator).__name__)
    return coerced


def _strict_json_safe(value: Any, label: str) -> Any:
    """Recursively coerce ``value`` to a FINITE JSON-native value, else raise :class:`DagMlUnsupported`.

    The cross-language ``variant_label`` is a byte-identity contract, so the host's label payload must
    contain ONLY values dag-ml can fingerprint: finite numbers, bools, strings, ``None``, and JSON
    arrays/objects of the same. This walks containers recursively, unwraps numpy scalars (``.item()``) /
    arrays (``.tolist()``), and REJECTS (→ ``DagMlUnsupported``, caught as lowering-unsupported):

    * a NaN / Inf float (``json.dumps(allow_nan=True)`` would silently pass it, then dag-ml's
      ``reject_non_finite`` raises a ``DagMlValidationError`` mid-run — not caught by the inner fallback);
    * any value with no JSON-native representation (a callable, a fitted object, an arbitrary object) —
      ``default=repr`` would emit a ``"<object …>"`` / ``"np.int64(5)"`` string that diverges from the
      report label.
    """
    import math

    import numpy as np

    if isinstance(value, np.generic):
        value = value.item()
    elif isinstance(value, np.ndarray):
        value = value.tolist()

    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise DagMlUnsupported(f"dag-ml bridge cannot fingerprint a non-finite param `{label}`={value!r} for variant_label; the Python expand path owns it")
        return value
    if isinstance(value, (list, tuple)):
        return [_strict_json_safe(item, f"{label}[{index}]") for index, item in enumerate(value)]
    if isinstance(value, dict):
        coerced: dict[str, Any] = {}
        for key, item in value.items():
            # JSON objects allow ONLY string keys. Stringifying a non-str key (an int / tuple / object) would
            # silently diverge from dag-ml's canonical form (and ``json.dumps`` would itself coerce/clash), so
            # reject it as lowering-unsupported rather than fabricate a key.
            if not isinstance(key, str):
                raise DagMlUnsupported(f"dag-ml bridge cannot fingerprint a non-string dict key `{key!r}` (type {type(key).__name__}) at `{label}` for variant_label; the Python expand path owns it")
            coerced[key] = _strict_json_safe(item, f"{label}.{key}")
        return coerced
    raise DagMlUnsupported(f"dag-ml bridge cannot fingerprint a non-JSON param `{label}` of type {type(value).__name__} for variant_label; the Python expand path owns it")


def _concat_operation_spec(operation: Any) -> Any:
    """Serialize one ``concat_transform`` sub-operation to ``FeatureConcat``'s JSON ``operations`` form.

    A single transformer instance → ``{"class": FQN, "params": {...}}``; a chain (a list of
    instances) → a list of those dicts (applied sequentially). The 3D shapes that grow the
    processing axis fail loud in :func:`_lower_concat_transform`, so this only sees flat sub-ops.
    """
    if isinstance(operation, list):
        return [_concat_operation_spec(item) for item in operation]
    if isinstance(operation, dict):
        # A nested {"concat_transform": ...} (concat-of-concat) is a multi-block 3D construct, not a
        # flat single-matrix concat — defer to the data-plane rather than mis-lower it.
        raise NotImplementedError(
            "dag-ml bridge does not yet lower a nested `concat_transform` (concat-of-concat builds a "
            "multi-block feature representation); needs the multi-source/fusion data-plane (backlog #29/#31)"
        )
    if operation is None:
        # A pass-through "raw" channel keeps the un-transformed processing alongside the new ones —
        # that is a 3D processing-axis growth, not a flat single-matrix concat.
        raise NotImplementedError(
            "dag-ml bridge does not yet lower a `concat_transform` with a pass-through (None) channel "
            "(it preserves the raw processing as a parallel block); needs the data-plane (backlog #29/#31)"
        )
    return {"class": _qualname(operation), "params": _json_safe_params(operation)}


def _lower_concat_transform(step: dict[str, Any]) -> dict[str, Any]:
    """Lower a supported (single-source, replace-mode) ``concat_transform`` step to a transform node.

    Supported host-only shape: the list form ``{"concat_transform": [op, [chain...], ...]}`` (or the
    equivalent ``{"concat_transform": {"operations": [...]}}`` dict form) of transformer instances /
    chains, with NO ``name`` / ``source_processing`` (those name a per-processing 3D output) and NO
    generator (``_or_``) syntax (expanded upstream). It becomes one ``FeatureConcat`` transform node
    that hstacks the sub-transformers' fold-train-fit outputs — the model node's X-chain runs it like
    any other column-changing X-transform.

    The 3D shapes (a ``name``/``source_processing`` selector, a nested concat, a pass-through channel,
    or use inside ``feature_augmentation``'s *add* mode) raise ``NotImplementedError`` naming the
    multi-source/fusion data-plane (backlog #29/#31).
    """
    config = step["concat_transform"]
    if isinstance(config, dict):
        if "_or_" in config:
            raise NotImplementedError(
                "dag-ml bridge does not lower an unexpanded `_or_` generator inside `concat_transform`; "
                "the Python expand path handles operator-level generators"
            )
        if config.get("name") or config.get("source_processing"):
            raise NotImplementedError(
                "dag-ml bridge does not yet lower a `concat_transform` with a `name`/`source_processing` "
                "selector (it targets a named 3D processing layer); needs the data-plane (backlog #29/#31)"
            )
        operations = config.get("operations")
        if operations is None:
            raise NotImplementedError(
                "dag-ml bridge does not yet lower this `concat_transform` dict form; needs the "
                "multi-source/fusion data-plane (backlog #29/#31)"
            )
    elif isinstance(config, list):
        operations = config
    else:
        raise NotImplementedError(
            f"dag-ml bridge does not yet lower a `concat_transform` of type {type(config).__name__}; "
            f"needs the multi-source/fusion data-plane (backlog #29/#31)"
        )
    if not operations:
        raise NotImplementedError(
            "dag-ml bridge does not lower an empty `concat_transform` (no operations to concatenate)"
        )
    return {"class": _FEATURE_CONCAT_CLASS, "params": {"operations": [_concat_operation_spec(op) for op in operations]}}


def _lower_feature_augmentation(step: dict[str, Any]) -> dict[str, Any]:
    """Lower a supported (single-source, 2D-model) ``feature_augmentation`` step to a ``FeatureConcat`` node.

    ``feature_augmentation`` grows the dataset's processing axis: each operation runs on the base
    ("raw") processing, producing one new parallel preprocessing layer ``op(raw)``
    (``FeatureAugmentationController._execute_*_mode`` → ``add_features``). For a 2D model that axis is
    materialized by the ``FLAT_2D`` layout, an ``np.hstack`` of the layers in processing order
    (``layout_transformer.py``) — so the model sees the SAME matrix as a ``FeatureUnion`` over the
    layers. The action mode selects which layers survive:

    * **extend / add** — keep the raw layer beside the new ones: ``[raw, op1(raw), …, opN(raw)]`` →
      ``FeatureConcat([None, op1, …, opN])`` (the ``None`` pass-through is the raw layer).
    * **replace** — legacy's 2D materialization still exposes the raw layer before
      ordinary transform views: ``[raw, op1(raw), …, opN(raw)]`` → ``FeatureConcat([None, op1, …, opN])``.
      A sole ``Resampler`` is different: its controller replaces the source
      processing, so only the resampled lane survives in all three modes.

    The ``FeatureConcat`` node lives in the model's upstream X-chain, so each augmentation
    sub-transformer is fit on fold-train only (leakage-safe) and re-applied to fold-val/test, exactly
    like ``concat_transform``. The processing axis is a FEATURE axis, not a sample axis — no new
    SAMPLE rows are created (distinct from ``sample_augmentation``), so sample-keying is preserved.

    Out of scope here (fail loud, needs the 3D data-plane / a DL operator — backlog #29/#31): operations
    that are a nested ``concat_transform`` or a dict (a multi-block construct), and the generator dict
    form (``{"_or_": …, "pick": …}``) which the Python ``expand_spec`` path must expand upstream. The
    single-source 2D model is what the host resolver materializes; a 3D/CNN model that genuinely needs
    the parallel processing channels is a Python-only DL slice, not this host-concat lowering.
    """
    from n4m import roles

    operations = step["feature_augmentation"]
    action = step.get("action", "add")
    if action not in _FEATURE_AUGMENTATION_ACTIONS:
        raise ValueError(f"invalid feature_augmentation action {action!r}; must be one of {sorted(_FEATURE_AUGMENTATION_ACTIONS)}")
    if isinstance(operations, dict):
        # The generator dict form ({"_or_": [...], "pick": n, "count": m}) builds the operation set by
        # combinatorial selection — the Python expand_spec path owns it (it is expanded BEFORE this
        # bridge runs); a dict reaching here is an unexpanded generator, never a flat operation list.
        raise NotImplementedError(
            "dag-ml bridge does not lower a generator-form `feature_augmentation` (the `{_or_, pick, count}` "
            "spec); the Python expand path expands operator-level generators before lowering"
        )
    if not isinstance(operations, list):
        # A single transformer instance (e.g. {"feature_augmentation": SNV()}) is one augmentation layer.
        operations = [operations]
    layers = [op for op in operations if op is not None]
    if not layers:
        raise NotImplementedError(
            "dag-ml bridge does not lower an empty `feature_augmentation` (no operations to add)"
        )
    specs = [_concat_operation_spec(op) for op in layers]

    # The legacy ResamplerController replaces the source processing in the dataset,
    # even when invoked beneath feature_augmentation. There is consequently no raw
    # lane for the model in this single-operation case, for any action mode.
    if len(layers) == 1 and isinstance(layers[0], roles.Resampler):
        return {"class": _FEATURE_CONCAT_CLASS, "params": {"operations": specs}}
    if action in ("extend", "add", "replace"):
        # Prepend the raw pass-through layer (FeatureConcat lowers None → sklearn "passthrough").
        specs = [None, *specs]
    return {"class": _FEATURE_CONCAT_CLASS, "params": {"operations": specs}}


def _step_to_dsl(step: Any) -> dict[str, Any]:
    """Lower one nirs4all pipeline step to a compat-DSL step object."""
    if isinstance(step, dict):
        if "model" in step:
            op = step["model"]
            if isinstance(op, str):
                raise ValueError(f"Unresolved model {op!r}. Supply an estimator or a registered component.")
            # The model id is the fully-qualified class (like transforms), so any sklearn-style
            # estimator — regressor or classifier — resolves by import, not a hardcoded table.
            from nirs4all.pipeline.dagml.framework_estimator import DagMLFrameworkEstimator, framework_model_params
            from nirs4all.pipeline.dagml.torch_estimator import DagMLTorchEstimator, torch_model_params

            torch_params = torch_model_params(op)
            framework_params = framework_model_params(op) if torch_params is None else None
            dsl_step: dict[str, Any] = (
                {"model": _qualname(DagMLTorchEstimator), "params": torch_params}
                if torch_params is not None else
                {"model": _qualname(DagMLFrameworkEstimator), "params": framework_params}
                if framework_params is not None else
                {"model": _qualname(op), "params": _json_safe_params(op)}
            )
            from nirs4all.pipeline.dagml.operator_parameters import encode_constructor_value

            configured_model_params = step.get("model_params") or {}
            if not isinstance(configured_model_params, dict):
                raise TypeError("model_params must be a parameter mapping")
            configured_model_params = encode_constructor_value(configured_model_params)
            if torch_params is not None or framework_params is not None:
                dsl_step["params"]["factory_params"] = {
                    **(dsl_step["params"].get("factory_params") or {}),
                    **configured_model_params,
                }
                if step.get("force_layout") is not None:
                    layout = step["force_layout"]
                    if layout not in {"2d", "2d_interleaved", "3d", "3d_transpose"}:
                        raise ValueError(f"invalid model force_layout {layout!r}")
                    dsl_step["params"]["force_layout"] = layout
            else:
                if step.get("force_layout") not in (None, "2d"):
                    raise NotImplementedError("non-2D force_layout on a sklearn model requires a shaped data-plane binding")
                dsl_step["params"].update(configured_model_params)
            host_metadata: dict[str, Any] = {}
            if "finetune_params" in step:
                host_metadata["nirs4all_finetune_params"] = _json_of("finetune_params", step["finetune_params"])
                model_params = step["finetune_params"].get("model_params") if isinstance(step["finetune_params"], dict) else None
                if isinstance(model_params, dict):
                    host_metadata["nirs4all_finetune_model_param_order"] = list(model_params)
            for control_key in ("train_params", "refit_params"):
                if control_key in step:
                    if control_key == "refit_params":
                        from nirs4all.pipeline.dagml.finetune_lowering import _is_supported_native_refit_params_noop

                        # The public dispatcher admits this one exact legacy controller no-op.
                        # Do not serialize it as an estimator fit kwarg: PLSRegression never
                        # accepted ``use_all_partitions`` and the historical controller did not
                        # forward it either.
                        if _is_supported_native_refit_params_noop([step]):
                            continue
                    from nirs4all.pipeline.dagml.training_controls import encode_training_controls

                    host_metadata[f"nirs4all_{control_key}"] = encode_training_controls(step[control_key], name=control_key)
            if "allow_training_rows_in_artifact" in step:
                from nirs4all.pipeline.config.component_serialization import _methods_descriptor

                if type(step["allow_training_rows_in_artifact"]) is not bool or _methods_descriptor(op) is None:
                    raise ValueError("allow_training_rows_in_artifact is true or false on a Methods model step")
                host_metadata["allow_training_rows_in_artifact"] = step["allow_training_rows_in_artifact"]
            if host_metadata:
                dsl_step["metadata"] = host_metadata
            if step.get("model_input") is not None:
                from nirs4all.pipeline.dagml.named_torch_estimator import DagMLNamedTorchEstimator
                from nirs4all.pipeline.dagml.tuning_contracts import tcv1_sha256

                if not isinstance(op, DagMLNamedTorchEstimator):
                    raise ValueError("named model_input requires the admitted named Torch adapter")
                specification = _strict_json_safe(step["model_input"], "model_input")
                metadata = copy.deepcopy(step.get("metadata") or {})
                expected = "controller:nirs4all.named_torch." + tcv1_sha256(specification)[:16]
                if metadata.get("controller_id") != expected or metadata.get("named_torch_profile") != "cpu_named_intermediate_regression_v1":
                    raise ValueError("named Torch controller identity disagrees with its input contract")
                dsl_step["model_input"] = specification
                dsl_step["metadata"] = {**metadata, **host_metadata}
            # Non-reserved siblings are model hyperparameters: plain values extend ``params``;
            # param-level generator dicts lower to native dag-ml ``generators`` so the compiler
            # expands variants and dag-ml runs generation + SELECT + refit natively (no Python expand).
            generators: list[dict[str, Any]] = []
            # A step-level `{"_grid_": {param: [vals], …}, "model": M}` over model params lowers to ONE
            # native dag-ml `Grid` generator (flat Cartesian product) — dag-ml expands + scores + SELECTs +
            # refits natively. A nested-generator / modifier-bearing / non-alphabetical / non-JSON grid the
            # native `Grid` cannot represent fails the predicate, so its `_grid_` key hits the
            # generator-keyword guard below → the Python expand path.
            native_grid = step_has_native_grid(step)
            if native_grid:
                generators.append(_grid_param_generator(step["_grid_"]))
            for key, value in step.items():
                if key in _RESERVED_MODEL_KEYS:
                    continue
                if key == "_grid_" and native_grid:
                    continue  # already lowered to a native Grid generator above
                if is_param_generator_spec(value):
                    generators.append(_param_generator(key, value))
                elif (key in _GENERATION_KEYWORDS) or (isinstance(value, dict) and _GENERATION_KEYWORDS & set(value)):
                    # A generator-shaped sibling the bridge does NOT lower natively (a non-native `_grid_`,
                    # the dict range form, or a modifier-bearing sweep). Fail loud rather than silently
                    # treat it as a plain param — run_via_dagml routes these to the Python expand path.
                    offending = sorted(value) if isinstance(value, dict) else [key]
                    raise NotImplementedError(
                        f"dag-ml bridge does not lower model param generator {offending} on `{key}`; "
                        f"use the Python expand path (operator-level / nested-grid / modifier sweeps)"
                    )
                else:
                    dsl_step["params"][key] = encode_constructor_value(value)
            if generators:
                dsl_step["generators"] = generators
            return dsl_step
        if set(step) == {"preprocessing"}:
            op = step["preprocessing"]
            return {"preprocessing": {"class": _qualname(op)}, "params": _json_safe_params(op)}
        if set(step) == {"preprocessing", "fit_inputs"}:
            op = step["preprocessing"]
            return {"class": _qualname(op), "params": _json_safe_params(op)}
        if "preprocessing" in step and set(step) == {"preprocessing", "fit_on_all"} and step["fit_on_all"] is True:
            op = step["preprocessing"]
            return {
                "preprocessing": {"class": _qualname(op), "params": _json_safe_params(op)},
                "metadata": {"nirs4all_fit_on_all": True},
                "shape": {"fit_rows": "all_observations"},
            }
        if "auto_transfer_preproc" in step:
            if set(step) != {"auto_transfer_preproc"}:
                raise NotImplementedError("auto_transfer_preproc does not support sibling step keywords in DAG-ML")
            config = step["auto_transfer_preproc"] or {}
            if not isinstance(config, dict):
                raise TypeError("auto_transfer_preproc configuration must be a mapping")
            if config.get("source_partition", "train") not in {"train", "test"} or config.get("target_partition", "test") not in {"train", "test"}:
                raise NotImplementedError("DAG-ML auto_transfer_preproc currently supports train/test source and target partitions")
            from nirs4all.pipeline.config.component_serialization import serialize_component

            return {
                "preprocessing": {
                    "class": "nirs4all.pipeline.dagml.auto_transfer.DagMLAutoTransferPreprocessor",
                    "params": {"config": serialize_component(config)},
                },
                "metadata": {"nirs4all_fit_on_all": True, "nirs4all_auto_transfer_preproc": True},
                "shape": {"fit_rows": "all_observations"},
            }
        if "y_processing" in step:
            from nirs4all.pipeline.dagml.target_capture import has_categorical_target_output

            if sweep := sorted(_GENERATION_KEYWORDS & set(step)):
                raise NotImplementedError(f"{sweep} beside 'y_processing' does not run here, for example in a branch before a merge. {_ONE_RECIPE_PER_VALUE}")
            op = step["y_processing"]
            if not isinstance(op, str) and not hasattr(op, "inverse_transform") and not has_categorical_target_output(op):
                name = op.__name__ if isinstance(op, type) else type(op).__name__
                raise NotImplementedError(f"y_processing requires a transformer with inverse_transform to predict in the original target units; {name} has none")
            return {"y_processing": {"class": _qualname(op), "params": _json_safe_params(op)}}
        if "concat_transform" in step:
            # Single-source replace-mode `concat_transform` lowers to one `FeatureConcat` X-transform
            # node (hstack of sub-transformers); the 3D processing-axis shapes fail loud naming #29/#31.
            return _lower_concat_transform(step)
        if "feature_augmentation" in step:
            # Single-source 2D-model `feature_augmentation` (extend/add/replace) lowers to one
            # `FeatureConcat` X-transform node — the augmented processing layers hstacked onto the
            # feature axis (the FLAT_2D materialization a 2D model already sees). The 3D/multi-source
            # shapes (parallel channels to a DL model) fail loud naming the data-plane (#29/#31).
            return _lower_feature_augmentation(step)
        if _GENERATION_KEYWORDS & set(step):
            # A flat single `_or_` of bare operators lowers to a compat `{"_or_": [<op>, …]}` Generator
            # step — dag-ml compiles it to operator-variant models and the in-process binding scores +
            # SELECTs natively (#23 Phase 7). Any richer operator generator (`_cartesian_`/`_grid_`/
            # modifier/constraint/multi-step/multi-model) raises NotImplementedError → the Python expand
            # path (which stays on the dag-ml engine) owns it.
            return _lower_operator_generator(step)
        if "merge_sources" in step:
            raise NotImplementedError("merge_sources requires a supported full source concatenation: feature steps, the merge, a splitter and one model")
        _require_imported(step)
        offending = sorted(set(step) & _UNSUPPORTED_STEP_KEYS) or sorted(step)
        from .dagml.errors import BRANCH_FORMS

        raise NotImplementedError(BRANCH_FORMS if offending[0] in {"branch", "merge"} else f"{offending} does not run in this recipe. Remove it and prepare the dataset before the run")
    # Bare operator instance: transform or splitter. dag-ml infers the kind from
    # the class (splitters lower to campaign controller calls, not graph nodes).
    return {"class": _qualname(step), "params": _json_safe_params(step)}


def _is_x_node_step(step: Any) -> bool:
    """True if ``step`` becomes an X-side graph node that re-reads the (flattened) feature matrix.

    A bare transformer instance, a ``concat_transform``, or a ``feature_augmentation`` all operate on
    the X feature matrix. After a ``feature_augmentation`` has grown the processing axis, the LEGACY
    path applies such a step PER processing layer (``TransformerMixinController`` loops over the 3D
    processing axis), whereas the flat ``FeatureConcat`` lowering would apply it to the already-hstacked
    wide matrix — a different result. Splitters (campaign-level, no node), ``y_processing`` (operates on
    y), and ``model`` (consumes the flat 2D) are NOT per-processing X ops, so they compose correctly.
    """
    if isinstance(step, dict):
        return set(step) == {"preprocessing"} or "concat_transform" in step or "feature_augmentation" in step
    # A bare splitter has a ``split`` method and lowers to a campaign controller call, not an X node.
    return not hasattr(step, "split")


def pipeline_to_dsl(pipeline: list[Any], dsl_id: str = "nirs4all-pipeline") -> dict[str, Any]:
    """Serialize a live nirs4all pipeline list into dag-ml compat DSL JSON.

    After single-source ``feature_augmentation``, ordinary X transforms append
    to EACH channel's chain before flattening for a 2D model. They must never
    run on the already-concatenated matrix. Repeated augmentations retain the
    stored layers separately from the active processing selection: ``replace``
    changes that selection but legacy 2D model materialization retains all layers.
    A later ``concat_transform`` replaces each stored layer with its own
    concatenated transform output before the final 2D flattening.
    All channel estimators fit on fold-training rows through the normal DAG X-chain.

    Raises:
        NotImplementedError: if a step uses a construct the spike does not yet cover.
    """
    from n4m import roles
    from sklearn.base import BaseEstimator

    lowered: list[dict[str, Any]] = []
    channels: dict[str, Any] | None = None
    active_channels: list[int] = []
    channel_model_seen = False
    for step in pipeline:
        if channels is not None and _is_x_node_step(step):
            if channel_model_seen:
                raise NotImplementedError("Expand sequential model checkpoints before lowering later per-channel transforms")
            if isinstance(step, dict) and set(step) != {"preprocessing"}:
                if "feature_augmentation" not in step:
                    # Legacy's concat controller replaces every stored processing layer after a
                    # feature-augmentation step. Keep those layers distinct until the outer
                    # FeatureConcat flattens them for the model; fitting the nested concat on
                    # the already-flattened matrix would mix the processing axes.
                    operation = _lower_concat_transform(step)
                    layers = channels["params"]["operations"]
                    channels["params"]["operations"] = [
                        [*(layer if isinstance(layer, list) else [] if layer is None else [layer]), operation]
                        for layer in layers
                    ]
                    active_channels = list(range(len(layers)))
                    continue
                additions = _lower_feature_augmentation(step)["params"]["operations"][1:]
                layers = channels["params"]["operations"]
                action = step.get("action", "add")
                source_indices = active_channels[:1] if action == "extend" else active_channels
                new_layers = [
                    [*(layers[index] if isinstance(layers[index], list) else [] if layers[index] is None else [layers[index]]),
                     *(operation if isinstance(operation, list) else [operation])]
                    for operation in additions for index in source_indices
                ]
                layers.extend(new_layers)
                # The historical replace controller excludes its former active
                # selection, not all previously stored channels. Inactive layers
                # remain materialized and may become active again at this step.
                active_channels = [index for index in range(len(layers)) if action != "replace" or index not in active_channels]
                continue
            transform = step["preprocessing"] if isinstance(step, dict) else step
            operation = _concat_operation_spec(transform)

            if isinstance(transform, roles.NativeSelector):
                # Legacy fits one selector on the first active processing lane
                # and applies that same selected-index mask to every lane.
                # Independent FeatureUnion fits can choose different masks.
                operation["shared_fit_id"] = f"selector_{len(lowered)}_{sum(len(layer if isinstance(layer, list) else [layer]) for layer in channels['params']['operations'])}"
            channels["params"]["operations"] = [
                [*(layer if isinstance(layer, list) else [] if layer is None else [layer]), operation] if index in active_channels else layer
                for index, layer in enumerate(channels["params"]["operations"])
            ]
            continue
        node = _step_to_dsl(step)
        operator_class = step if isinstance(step, type) else type(step)
        if (issubclass(operator_class, BaseEstimator) and callable(getattr(step, "fit", None))
                and callable(getattr(step, "transform", None)) and not callable(getattr(operator_class, "predict", None))
                and not callable(getattr(step, "predict", None))):
            # Live sklearn X transformers carry a stronger role than the
            # compat importer's class-name inference. A meta-estimator may
            # expose predict on its instance only once the final model is fit.
            node = {"preprocessing": {"class": node["class"]}, "params": node["params"]}
        if channels is not None and isinstance(step, dict) and "auto_transfer_preproc" in step:
            # The selector sees the flattened feature matrix, but the chosen
            # preprocessing is fitted/applied to each existing processing lane.
            node.setdefault("metadata", {})["nirs4all_upstream_processing_channels"] = True
        lowered.append(node)
        if isinstance(step, dict) and "feature_augmentation" in step:
            channels = node
            active_channels = list(range(1 if step.get("action") == "replace" else 0, len(node["params"]["operations"])))
        elif channels is not None and isinstance(step, dict) and "model" in step:
            channel_model_seen = True
    return {"id": dsl_id, "pipeline": lowered}


def _fallback_controller_manifests() -> list[dict[str, Any]]:
    """The compatibility host-controller manifests for the vertical-slice node kinds.

    One manifest per ``operator_kind`` — a dag-ml manifest serves exactly one node
    kind, so ``transform`` / ``y_transform`` / ``model`` each need their own. These
    are **control-plane declarations only**: no process-adapter command lives here
    (that is a runtime concern of the later execution phase).

    Binding is **by node kind**, mirroring nirs4all's one-controller-per-role
    dispatch (``TransformerMixinController`` / ``YTransformerMixinController`` /
    ``SklearnModelController``). Each manifest leaves ``operator_selectors`` empty,
    which dag-ml treats as a kind-level catch-all that matches any operator of that
    node kind. Class-name selectors are deliberately avoided: a generic scaler
    (``MinMaxScaler``, ``StandardScaler``, …) is an X-transform or a y-transform
    purely by its **DSL position** (bare step vs ``{"y_processing": …}`` wrapper),
    not by its class — so a ``y_transform`` selector claiming those class names
    would wrongly re-type a bare X-scaler as a target transform.
    """
    residual_requirements = copy.deepcopy(_MODEL_DATA_REQUIREMENTS)
    residual_requirements["ports"][0]["name"] = "x_original"
    return [
        {
            "controller_id": "controller:nirs4all.transform",
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "transform",
            "priority": 20,
            "supported_phases": ["FIT_CV", "REFIT", "PREDICT"],
            "input_ports": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"}],
            "output_ports": [{"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"}],
            "data_requirements": _MODEL_DATA_REQUIREMENTS,
            "capabilities": ["deterministic", "thread_safe", "process_safe", "uses_core_rng"],
            "operator_selectors": [],  # empty => bind any transform-kind node
            "fit_scope": "fold_train",
            "rng_policy": "uses_core_seed",
            "artifact_policy": "serializable",
        },
        {
            "controller_id": "controller:nirs4all.y_transform",
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "y_transform",
            "priority": 20,
            "supported_phases": ["FIT_CV", "REFIT", "PREDICT"],
            "input_ports": [{"name": "y", "kind": "target", "representation": "tabular_numeric", "cardinality": "one"}],
            "output_ports": [{"name": "y_out", "kind": "target", "representation": "tabular_numeric", "cardinality": "one"}],
            "data_requirements": None,
            "capabilities": ["deterministic", "thread_safe", "process_safe", "uses_core_rng"],
            "operator_selectors": [],  # empty => bind any y_transform-kind node (the {"y_processing": …} wrapper, not the class)
            "fit_scope": "fold_train",
            "rng_policy": "uses_core_seed",
            "artifact_policy": "serializable",
        },
        {
            "controller_id": "controller:nirs4all.feature_join",
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "feature_join",
            "priority": 20,
            "supported_phases": ["FIT_CV", "REFIT", "PREDICT"],
            "input_ports": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "many"}],
            "output_ports": [{"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"}],
            "data_requirements": None,
            "capabilities": ["deterministic", "thread_safe", "process_safe"],
            "operator_selectors": [],
            "fit_scope": "fold_train",
            "rng_policy": "uses_core_seed",
            "artifact_policy": "serializable",
        },
        {
            "controller_id": "controller:nirs4all.model",
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "model",
            "priority": 20,
            "supported_phases": ["FIT_CV", "REFIT", "PREDICT"],
            "input_ports": [
                {"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"},
                {"name": "y", "kind": "target", "representation": "tabular_numeric", "cardinality": "one"},
            ],
            "output_ports": [
                {"name": "y_hat", "kind": "prediction", "representation": None, "cardinality": "one"},
                {"name": "model", "kind": "artifact", "representation": None, "cardinality": "one"},
            ],
            "data_requirements": _MODEL_DATA_REQUIREMENTS,
            # A prediction output port requires emits_predictions; an artifact port requires
            # emits_artifacts (dag-ml ControllerManifest::validate). No consumes_oof_predictions:
            # the vertical slice has no stacking/meta-model that would consume OOF.
            "capabilities": ["deterministic", "thread_safe", "process_safe", "uses_core_rng", "emits_predictions", "emits_artifacts", "stateful"],
            "operator_selectors": [],  # empty => bind any model-kind node
            "fit_scope": "fold_train",
            "rng_policy": "uses_core_seed",
            "artifact_policy": "serializable",
        },
        {
            # Separation-branch concat merge. The merge node is a PredictionJoin handled NATIVELY by
            # the dag-ml runtime (it reassembles the per-partition OOF blocks into one full-universe
            # OOF), but the PLAN phase still requires a controller manifest for the node kind — this
            # is that plan-time declaration. No process-adapter command runs for it: the runtime
            # intercepts the PredictionJoin(merge_mode=concat) node before the controller path.
            "controller_id": "controller:nirs4all.merge_concat",
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "prediction_join",
            "priority": 20,
            "supported_phases": ["FIT_CV", "REFIT", "PREDICT"],
            "input_ports": [{"name": "oof", "kind": "prediction", "representation": None, "cardinality": "many"}],
            "output_ports": [{"name": "oof", "kind": "prediction", "representation": None, "cardinality": "one"}],
            "data_requirements": None,
            "capabilities": ["deterministic", "thread_safe", "process_safe", "consumes_oof_predictions", "emits_predictions"],
            "operator_selectors": [],  # empty => bind any prediction_join-kind node
            "fit_scope": "fold_train",
            "rng_policy": "uses_core_seed",
            "artifact_policy": "serializable",
        },
        {
            "controller_id": _PREDICTION_FEATURE_CONTROLLER_ID,
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "prediction_join",
            "priority": 10,
            "supported_phases": ["FIT_CV", "REFIT", "PREDICT"],
            "input_ports": [
                {"name": "oof", "kind": "prediction", "representation": None, "cardinality": "many"},
                {"name": "x_original", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"},
            ],
            "output_ports": [
                {"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"},
                {"name": "prediction", "kind": "prediction", "representation": None, "cardinality": "one"},
            ],
            "data_requirements": None,
            "capabilities": ["deterministic", "thread_safe", "process_safe", "consumes_oof_predictions", "emits_predictions"],
            "operator_selectors": [],
            "fit_scope": "fold_train",
            "rng_policy": "uses_core_seed",
            "artifact_policy": "serializable",
        },
        {
            # Stacking meta-model (backlog #10). The meta-node compiles to a `model`-kind node (it fits
            # a real estimator) but is distinguished from a base model by `metadata.controller_id` set to
            # this id (dag-ml's `requested_controller` binds it directly). It declares
            # `consumes_oof_predictions` so the dag-ml planner permits the base→meta `requires_oof` edges
            # (a base model lacks it, so a stray OOF edge into a base model is still refused — fail-loud).
            # The node runner reads the meta-node's `prediction_inputs[*].values` (the base branches'
            # Validation OOF, Option A) → meta-feature matrix → fits the MetaModel → emits its own OOF.
            "controller_id": "controller:nirs4all.meta_model",
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "model",
            "priority": 20,
            "supported_phases": ["FIT_CV", "REFIT", "PREDICT"],
            "input_ports": [
                {"name": "oof", "kind": "prediction", "representation": None, "cardinality": "many"},
                {"name": "x_original", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"},
            ],
            "output_ports": [
                {"name": "y_hat", "kind": "prediction", "representation": None, "cardinality": "one"},
                {"name": "model", "kind": "artifact", "representation": None, "cardinality": "one"},
            ],
            "data_requirements": None,
            "capabilities": ["deterministic", "thread_safe", "process_safe", "uses_core_rng", "consumes_oof_predictions", "emits_predictions", "emits_artifacts", "stateful"],
            # A NON-EMPTY selector keeps this manifest OUT of the generic model-kind catch-all (else a
            # base model node would match BOTH this and `controller:nirs4all.model` → ambiguous). The
            # meta-node binds via `metadata.controller_id` (requested), which bypasses selectors anyway;
            # the selector's only job is to never be a generic candidate for ordinary model nodes.
            "operator_selectors": [{"refs": [_META_MODEL_REF]}],
            "fit_scope": "fold_train",
            "rng_policy": "uses_core_seed",
            "artifact_policy": "serializable",
        },
        {
            "controller_id": _RESIDUAL_LEARNER_CONTROLLER_ID,
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "model",
            "priority": 20,
            "supported_phases": ["FIT_CV", "REFIT", "PREDICT"],
            "input_ports": [
                {"name": "oof", "kind": "prediction", "representation": None, "cardinality": "one"},
                {"name": "x_original", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"},
            ],
            "output_ports": [
                {"name": "y_hat", "kind": "prediction", "representation": None, "cardinality": "one"},
                {"name": "model", "kind": "artifact", "representation": None, "cardinality": "one"},
            ],
            "data_requirements": residual_requirements,
            "capabilities": ["deterministic", "thread_safe", "process_safe", "uses_core_rng", "consumes_oof_predictions", "emits_predictions", "emits_artifacts", "stateful"],
            "operator_selectors": [{"refs": [_RESIDUAL_LEARNER_REF]}],
            "fit_scope": "fold_train",
            "rng_policy": "uses_core_seed",
            "artifact_policy": "serializable",
        },
    ]


def _controller_manifest_specs() -> list[dict[str, Any]]:
    """HostControllerSpec payloads that derive to the public controller-manifest shape."""
    residual_requirements = copy.deepcopy(_MODEL_DATA_REQUIREMENTS)
    residual_requirements["ports"][0]["name"] = "x_original"
    return [
        {
            "controller_id": "controller:nirs4all.transform",
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "transform",
            "priority": 20,
            "data_requirements": _MODEL_DATA_REQUIREMENTS,
        },
        {
            "controller_id": "controller:nirs4all.y_transform",
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "y_transform",
            "priority": 20,
        },
        {
            "controller_id": "controller:nirs4all.feature_join",
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "feature_join",
            "priority": 20,
            "input_ports": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "many"}],
            "output_ports": [{"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"}],
        },
        {
            "controller_id": "controller:nirs4all.model",
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "model",
            "priority": 20,
            "data_requirements": _MODEL_DATA_REQUIREMENTS,
            "input_ports": [
                {"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"},
                {"name": "y", "kind": "target", "representation": "tabular_numeric", "cardinality": "one"},
            ],
        },
        {
            "controller_id": "controller:nirs4all.merge_concat",
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "prediction_join",
            "priority": 20,
        },
        {
            "controller_id": _PREDICTION_FEATURE_CONTROLLER_ID,
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "prediction_join",
            "priority": 10,
            "added_capabilities": ["consumes_oof_predictions", "emits_predictions"],
            "input_ports": [
                {"name": "oof", "kind": "prediction", "representation": None, "cardinality": "many"},
                {"name": "x_original", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"},
            ],
            "output_ports": [
                {"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"},
                {"name": "prediction", "kind": "prediction", "representation": None, "cardinality": "one"},
            ],
        },
        {
            "controller_id": "controller:nirs4all.meta_model",
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "model",
            "priority": 20,
            "added_capabilities": ["consumes_oof_predictions"],
            "input_ports": [
                {"name": "oof", "kind": "prediction", "representation": None, "cardinality": "many"},
                {"name": "x_original", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"},
            ],
            "operator_selectors": [{"refs": [_META_MODEL_REF]}],
        },
        {
            "controller_id": _RESIDUAL_LEARNER_CONTROLLER_ID,
            "controller_version": _NIRS4ALL_VERSION,
            "operator_kind": "model",
            "priority": 20,
            "data_requirements": residual_requirements,
            "added_capabilities": ["consumes_oof_predictions"],
            "input_ports": [
                {"name": "oof", "kind": "prediction", "representation": None, "cardinality": "one"},
                {"name": "x_original", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"},
            ],
            "operator_selectors": [{"refs": [_RESIDUAL_LEARNER_REF]}],
        },
    ]


def _coerce_host_controller_spec(host_controller_spec: Any, spec: dict[str, Any]) -> Any:
    payload = copy.deepcopy(spec)
    from_dict = getattr(host_controller_spec, "from_dict", None)
    if callable(from_dict):
        try:
            return from_dict(payload)
        except TypeError:
            pass
    try:
        return host_controller_spec(**payload)
    except TypeError:
        return host_controller_spec(payload)


def _manifest_to_dict(manifest: Any) -> dict[str, Any]:
    if isinstance(manifest, dict):
        return cast(dict[str, Any], copy.deepcopy(manifest))

    to_dict = getattr(manifest, "to_dict", None)
    if callable(to_dict):
        value = to_dict()
    else:
        model_dump = getattr(manifest, "model_dump", None)
        if callable(model_dump):
            value = model_dump(mode="json")
        else:
            value = None

    if not isinstance(value, dict):
        raise TypeError(f"dag_ml.derive_controller_manifests returned a non-dict manifest item: {type(manifest).__name__}")
    return cast(dict[str, Any], copy.deepcopy(value))


def _host_controller_spec_to_dict(host_spec: Any) -> dict[str, Any]:
    if isinstance(host_spec, dict):
        return cast(dict[str, Any], copy.deepcopy(host_spec))
    to_dict = getattr(host_spec, "to_dict", None)
    if callable(to_dict):
        value = to_dict()
        if isinstance(value, dict):
            return cast(dict[str, Any], copy.deepcopy(value))
    raise TypeError(f"dag_ml.HostControllerSpec returned a non-dict spec item: {type(host_spec).__name__}")


def _manifest_collection_to_dicts(manifests: Any) -> list[dict[str, Any]]:
    value = manifests
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        value = to_dict()
    if hasattr(value, "manifests"):
        value = value.manifests
    if isinstance(value, dict):
        value = value.get("manifests")
    if value is None:
        raise TypeError("dag_ml.derive_controller_manifests returned no manifest collection")
    return [_manifest_to_dict(manifest) for manifest in value]


def _derive_controller_manifests_from_dagml(specs: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    try:
        import dag_ml
    except ImportError:
        return None

    derive_controller_manifests = getattr(dag_ml, "derive_controller_manifests", None)
    host_controller_spec = getattr(dag_ml, "HostControllerSpec", None)
    if not callable(derive_controller_manifests) or host_controller_spec is None:
        return None

    host_specs = [_coerce_host_controller_spec(host_controller_spec, spec) for spec in specs]
    host_spec_payloads = [_host_controller_spec_to_dict(host_spec) for host_spec in host_specs]
    return _manifest_collection_to_dicts(derive_controller_manifests(host_spec_payloads))


def _named_controller_specs(context: Any) -> list[dict[str, Any]]:
    """Derive contextual manifests from explicit pipeline or compiled graph contracts."""
    from nirs4all.pipeline.dagml.tuning_contracts import tcv1_sha256

    declarations: dict[str, dict[str, Any]] = {}

    def collect(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            metadata = value.get("metadata") or {}
            specification = value.get("model_input") or metadata.get("dsl_model_input")
            if specification is not None:
                controller_id = "controller:nirs4all.named_torch." + tcv1_sha256(specification)[:16]
                if metadata.get("controller_id") != controller_id:
                    raise ValueError("named input declaration lacks its exact contextual controller identity")
                declarations[controller_id] = specification
            for key in ("pipeline", "steps", "nodes"):
                if key in value:
                    collect(value[key])

    collect(context)
    return [{
        "controller_id": controller_id, "controller_version": _NIRS4ALL_VERSION,
        "operator_kind": "model", "priority": 20,
        "added_capabilities": ["needs_python_gil"],
        "data_requirements": copy.deepcopy(specification),
        "input_ports": [
            {"name": port["name"], "kind": "data", "representation": port["accepted_representations"][0], "cardinality": "one"}
            for port in specification["ports"]
        ] + [{"name": "y", "kind": "target", "representation": None, "cardinality": "one"}],
    } for controller_id, specification in declarations.items()]


def named_model_input_spec(context: Any) -> dict[str, Any] | None:
    """Read the one admitted named contract from a step, pipeline, DSL or graph."""
    specifications = _named_controller_specs(context)
    if len(specifications) > 1:
        raise ValueError("the named Torch profile requires one input contract")
    return copy.deepcopy(specifications[0]["data_requirements"]) if specifications else None


def _source_recipe_manifest(context: Any, manifests: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Declare only signed, unbound recipes whose source model owns learning."""
    if not isinstance(context, dict):
        return None
    nodes: dict[str, dict[str, Any]] = {}

    def collect(value: Any) -> None:
        if isinstance(value, list):
            for item in value:
                collect(item)
        elif isinstance(value, dict):
            if value.get("kind") in {"transform", "model"} and isinstance(value.get("id"), str):
                nodes[value["id"]] = value
            for key in ("pipeline", "steps", "nodes", "branches"):
                if key in value:
                    collect(value[key])

    collect(context)
    recipes = [node for node in nodes.values()
               if (node.get("metadata") or {}).get("controller_id") == _SOURCE_RECIPE_CONTROLLER_ID]
    if not recipes:
        return None
    availability = context.get("metadata", {}).get("prediction_availability") or {}
    for node in recipes:
        declaration = node.get("metadata", {}).get("nirs4all_source_recipe") or {}
        model_id = declaration.get("model_node_id")
        owner = nodes.get(model_id, {}) if isinstance(model_id, str) else {}
        owner_metadata = owner.get("metadata") or {}
        layout = owner_metadata.get("nirs4all_source_stacking") or {}
        source = declaration.get("source_name")
        if (node.get("kind") != "transform" or declaration.get("schema_version") != 1
                or owner.get("kind") != "model" or not isinstance(source, str)
                or source not in availability.get("source_presence", {})
                or owner_metadata.get("prediction_availability_source") != source
                or layout.get("source", {}).get("source_name") != source
                or layout.get("target_policy") not in {"complete", "per_target"}):
            raise ValueError("source preprocessing recipe lacks its signed source model owner")
        for binding in context.get("data_bindings", []):
            if binding.get("node_id") == node["id"]:
                raise ValueError("source preprocessing recipe cannot have an independent data binding")
    template = next(manifest for manifest in manifests if manifest["controller_id"] == "controller:nirs4all.transform")
    return {**copy.deepcopy(template), "controller_id": _SOURCE_RECIPE_CONTROLLER_ID,
            "operator_selectors": [{"refs": [_SOURCE_RECIPE_CONTROLLER_ID]}],
            "fit_scope": "stateless", "data_requirements": None}


def controller_manifests(context: Any = None) -> list[dict[str, Any]]:
    """The host-controller manifests as JSON-ready dicts.

    Newer dag-ml releases expose ``HostControllerSpec`` plus
    ``derive_controller_manifests``; use that public derivation path when present so
    nirs4all and dag-ml share manifest construction. Older or partial dag-ml
    installs keep the exact static manifests this bridge has historically exposed.
    """
    from nirs4all.pipeline.dagml.experimental_units import require_weighted_context

    weighted = require_weighted_context(context)
    named_specs = _named_controller_specs(context) if context is not None else []
    specs = _controller_manifest_specs() + named_specs
    derived = _derive_controller_manifests_from_dagml(specs)
    if derived is None:
        derived = _fallback_controller_manifests()
        model_manifest = next(manifest for manifest in derived if manifest["controller_id"] == "controller:nirs4all.model")
        derived += [{**copy.deepcopy(model_manifest), **{key: value for key, value in spec.items() if key != "added_capabilities"}} for spec in named_specs]
    if isinstance(context, dict) and any(step.get("merge_mode") == "mixed" for step in context.get("steps", []) if isinstance(step, dict)):
        join = next(manifest for manifest in derived if manifest["controller_id"] == _PREDICTION_FEATURE_CONTROLLER_ID)
        derived.append({**join, "controller_id": "controller:nirs4all.mixed_join", "operator_kind": "mixed_join"})
    recipe_manifest = _source_recipe_manifest(context, derived)
    if recipe_manifest is not None:
        derived.append(recipe_manifest)
    if isinstance(context, dict) and context.get("metadata", {}).get("prediction_availability"):
        # This join materializes the already computed native OOF matrix; it
        # neither fits an estimator nor consumes training influence itself.
        for manifest in derived:
            if manifest["controller_id"] == _PREDICTION_FEATURE_CONTROLLER_ID:
                manifest["fit_scope"] = "stateless"
    named_ids = {spec["controller_id"] for spec in named_specs}
    for manifest in derived:
        if weighted and manifest.get("operator_kind") in {"model", "transform"}:
            manifest["capabilities"] = list(dict.fromkeys([*manifest["capabilities"], "supports_sample_weights"]))
        if manifest["controller_id"] in named_ids:
            # Native kind templates add parallel capabilities. The admitted
            # named Torch callback owns process-local RNG and runs serially.
            capabilities = [value for value in manifest["capabilities"] if value not in {"thread_safe", "process_safe"}]
            if "needs_python_gil" not in capabilities:
                capabilities.insert(1, "needs_python_gil")
            manifest["capabilities"] = capabilities
    return derived


def build_dagml_plan(
    pipeline: list[Any],
    plan_id: str = "plan:nirs4all-pipeline",
    dsl_id: str = "nirs4all-pipeline",
) -> Any:
    """Lower → compile-with-controllers → build the dag-ml ``ExecutionPlan``.

    The canonical compile→plan bridge: dag-ml's ``build_execution_plan`` takes the
    ``campaign`` as a separate argument and does **not** auto-extract
    ``campaign_template`` from the compiled artifact, so the bridge reads
    ``artifact.graph`` + ``artifact.campaign_template`` and passes them explicitly,
    alongside the same controller-manifest array used to compile.

    Control-plane only — this builds the validated plan (PLAN phase); no host
    controller is executed and no feature matrix is touched.

    Raises:
        ImportError: if the dag-ml core dependency is somehow missing (``pip install nirs4all``).
        NotImplementedError: if the pipeline uses an unsupported construct.
    """
    try:
        import dag_ml
    except ImportError as exc:  # pragma: no cover - exercised only without dag-ml
        raise ImportError("dag-ml is not installed; it is a core dependency — reinstall with `pip install nirs4all`") from exc
    dsl = pipeline_to_dsl(pipeline, dsl_id)
    manifests = controller_manifests(dsl)
    artifact = dag_ml.compile_pipeline_dsl_artifact_with_controllers(dsl, manifests)
    return dag_ml.build_execution_plan(plan_id, artifact.graph, artifact.campaign_template, manifests)


def compile_with_dagml(pipeline: list[Any], dsl_id: str = "nirs4all-pipeline") -> Any:
    """Lower a nirs4all pipeline and compile it to a dag-ml ``CompiledPipelineArtifact``.

    Raises:
        ImportError: if the dag-ml core dependency is somehow missing (``pip install nirs4all``).
        NotImplementedError: if the pipeline uses an unsupported construct.
    """
    try:
        import dag_ml
    except ImportError as exc:  # pragma: no cover - exercised only without dag-ml
        raise ImportError("dag-ml is not installed; it is a core dependency — reinstall with `pip install nirs4all`") from exc
    dsl = pipeline_to_dsl(pipeline, dsl_id)
    if named_model_input_spec(dsl) is not None:
        return dag_ml.compile_pipeline_dsl_artifact_with_controllers(dsl, controller_manifests(dsl))
    return dag_ml.compile_pipeline_dsl_artifact(dsl)
