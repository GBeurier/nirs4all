"""Leave a variant out of a comparison when one of its operators fails in cross-validation."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, MutableMapping
from typing import TYPE_CHECKING, Any

from nirs4all.core.exceptions import FailedVariantWarning, MethodsFitInputError, RunRefusal
from nirs4all.pipeline.random_state import save_generators

from .cancellation import DagRunCancelled

if TYPE_CHECKING:
    from nirs4all.api.result import RunResult

_GENERATORS = "generators at the start of the variant"
# These errors come from the computer, the installation or the user, so the next variant would meet them too.
_STOPS = (MemoryError, ImportError, NotImplementedError, DagRunCancelled, RunRefusal, MethodsFitInputError)
_STOP_NAMES = {"OutOfMemoryError", "ResourceExhaustedError", "OUT_OF_MEMORY", "ABI_MISMATCH", "BACKEND_UNAVAILABLE", "CANCELLED", "INTERNAL"}


def start_variant(task: dict[str, Any], store: MutableMapping[Any, Any]) -> None:
    """Save the global generators before the first step of each variant in cross-validation."""
    variant = task.get("variant_id") or "base"
    if task["phase"] == "FIT_CV" and store.get(_GENERATORS, (None,))[0] != variant:
        store[_GENERATORS] = variant, save_generators()


def restore_generators(store: MutableMapping[Any, Any]) -> None:
    """Give the next variant the global generators that the failed one found."""
    store[_GENERATORS][1]()


def fail_operator(task: dict[str, Any], store: MutableMapping[Any, Any], cause: BaseException, text: str) -> None:
    """Tell DAG-ML that an operator failed in a fold.

    Outside cross-validation there is no other variant to go on with, so nothing happens and the caller raises its own error.
    """
    import dag_ml

    if task["phase"] == "FIT_CV" and task.get("fold_id") is not None:
        restore_generators(store)
        raise dag_ml.OperatorFailure(text) from cause


def call_operator(task: dict[str, Any], store: MutableMapping[Any, Any], function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Call an operator, and tell DAG-ML that an error of this call is an error of the operator."""
    try:
        return function(*args, **kwargs)
    except Exception as error:
        import dag_ml

        # An error of n4m has the name of its status.
        if not (isinstance(error, (*_STOPS, dag_ml.OperatorFailure)) or {type(error).__name__, getattr(error, "status_name", "")} & _STOP_NAMES):
            fail_operator(task, store, error, f"{type(error).__name__}: {error}")
        raise


def non_finite_predictions(task: dict[str, Any], result: dict[str, Any]) -> str | None:
    """Give the error of a model with a prediction that is not finite in a fold, in the words of DAG-ML."""
    if task["phase"] == "FIT_CV" and task.get("fold_id") is not None:
        for block in (*result["predictions"], *result.get("classification_probabilities", [])):
            if bad := sum(not all(map(math.isfinite, row)) for row in block["values"]):
                return f"non-finite predictions in {bad} of {len(block['values'])} rows"
    return None


def is_operator_failure(error: Exception) -> bool:
    """Say if a DAG-ML run ended because an operator failed in cross-validation."""
    return getattr(error, "code", None) == "operator_failure"


def failed_variant(error: Exception, variant_id: str, choices: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the record of a variant that failed in a loop of the SDK, or raise the error again if no operator caused it."""
    if not is_operator_failure(error):
        raise error
    return {"variant_id": variant_id, "choices": choices or {}, "error": error.context["error"]}  # type: ignore[attr-defined]


def _text(value: Any) -> str:
    """Write a choice in a few words, for example ``n_components=35`` or ``PLSRegression(n_components=35)``."""
    if isinstance(value, dict):
        if "class" in value:
            return f"{_text(value['class'])}({_text(value.get('params') or {})})"
        return ", ".join(_text(item) if key in ("_or_", "_grid_", "model") else f"{key}={_text(item)}" for key, item in value.items())
    if isinstance(value, list):
        return f"[{', '.join(map(_text, value))}]"
    return value.rpartition(".")[2] if isinstance(value, str) else str(value)


def warn_failed(failures: list[tuple[str, str]], worked: int, kind: str = "variants") -> None:
    """Give the one warning of a comparison: how many failed, which ones, and why."""
    listed = list(dict.fromkeys(f"{choices} ({(error.splitlines() or [''])[0]})" for choices, error in failures))
    others = f"; and {len(listed) - 5} others" if len(listed) > 5 else ""
    end = (f"The best one is chosen among the {worked} that worked. See `failed_variants` of the result." if kind != "trials"
           else "Each search chooses the best of its other trials. See `tuning_results` of the result.")
    warnings.warn(
        f"{len(failures)} of {len(failures) + worked} {kind} failed in cross-validation and are not in the comparison: {'; '.join(listed[:5])}{others}. {end}",
        FailedVariantWarning, stacklevel=2,
    )


def _with_parameter(choices: list[dict[str, Any]], recipe: list[Any]) -> list[dict[str, Any]]:
    """Name the parameter of a range: ``{"n_components": 35}`` instead of ``{"_range_": 35}``."""
    names = [step["param"] for step in recipe if isinstance(step, dict) and "param" in step]
    ranges = [choice for choice in choices if choice.keys() & {"_range_", "_log_range_"}]
    if len(names) != 1 or len(ranges) != 1:
        return choices
    return [{names[0]: next(iter(choice.values()))} if choice in ranges else choice for choice in choices]


def report_failed_variants(result: RunResult, generator_choices: dict[str, list[dict[str, Any]]], recipe: list[Any]) -> list[dict[str, Any]]:
    """Name the choices of the failed variants of one recipe, and warn once. Return their rows for the workspace."""
    stored, texts = [], []
    for row in result.failed_variants:
        name = result._dagml_failed_names.get(row["variant_id"], "")
        choices = generator_choices.get(name) or [{"_grid_": choice["value"]} for choice in row["choices"].values()]
        named = _with_parameter(choices, recipe)
        row["choices"] = row["choices"] or {f"{index}:{key}": {"label": _text({key: value}), "value": value}
                                            for index, choice in enumerate(named) for key, value in choice.items()}
        texts.append((", ".join(map(_text, named)) or name or row["variant_id"], row["error"]))
        stored.append({"config_name": name, "variant_id": row["variant_id"], "generator_choices": choices, "error": row["error"]})
    if stored:
        worked = {report.get("variant_id") for report in (result._dagml_score_set or {})["reports"]} - {None}
        warn_failed(texts, len(worked))
    warn_failed_trials(result)
    return stored


def warn_failed_trials(result: RunResult) -> None:
    """Count the trials that failed in the searches of a result, in one warning."""
    trials = [trial for search in result.tuning_results for trial in search.trials]
    if failed := [(_text(dict(trial.params)), trial.diagnostics["error"]) for trial in trials if trial.state == "FAIL"]:
        warn_failed(failed, len(trials) - len(failed), "trials")
