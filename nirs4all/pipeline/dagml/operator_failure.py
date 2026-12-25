"""Leave a variant out of a comparison when one of its operators fails in cross-validation."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, MutableMapping
from typing import TYPE_CHECKING, Any

from nirs4all.core.exceptions import FailedVariantWarning, RunRefusal
from nirs4all.pipeline.random_state import save_generators

from .cancellation import DagRunCancelled

if TYPE_CHECKING:
    from nirs4all.api.result import RunResult

_GENERATORS = "generators at the start of the variant"
# These errors come from the computer, the installation or the user, so the next variant would meet them too.
_STOPS = (MemoryError, NotImplementedError, DagRunCancelled, RunRefusal)
_STOP_NAMES = {"OutOfMemoryError", "ResourceExhaustedError", "OUT_OF_MEMORY", "ABI_MISMATCH", "BACKEND_UNAVAILABLE", "CANCELLED", "INTERNAL"}


def start_variant(task: dict[str, Any], store: MutableMapping[Any, Any]) -> None:
    """Save the global generators before the first step of each variant in cross-validation."""
    variant = task.get("variant_id") or "base"
    if task["phase"] == "FIT_CV" and store.get(_GENERATORS, (None,))[0] != variant:
        store[_GENERATORS] = variant, save_generators()


def restore_generators(store: MutableMapping[Any, Any]) -> None:
    """Give the next variant the global generators that the failed one found."""
    store[_GENERATORS][1]()


def call_operator(task: dict[str, Any], store: MutableMapping[Any, Any], function: Callable[..., Any], /, *args: Any, **kwargs: Any) -> Any:
    """Call an operator, and tell DAG-ML that an error of this call is an error of the operator.

    The next variant finds the global generators as the failed one found them. Outside cross-validation there is
    no other variant to go on with, so the error stays as it is.
    """
    try:
        return function(*args, **kwargs)
    except Exception as error:
        import dag_ml

        # An error of n4m has the name of its status.
        if (task["phase"] != "FIT_CV" or task.get("fold_id") is None or isinstance(error, (*_STOPS, dag_ml.OperatorFailure))
                or {type(error).__name__, getattr(error, "status_name", "")} & _STOP_NAMES):
            raise
        restore_generators(store)
        raise dag_ml.OperatorFailure(f"{type(error).__name__}: {error}") from error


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
    return value.rpartition(".")[2] if isinstance(value, str) else str(value)


def warn_failed(failures: list[tuple[str, str]], worked: int, kind: str = "variants") -> None:
    """Give the one warning of a comparison: how many failed, which ones, and why."""
    listed = "; ".join(f"{choices} ({(error.splitlines() or [''])[0]})" for choices, error in failures)
    warnings.warn(
        f"{len(failures)} of {len(failures) + worked} {kind} failed in cross-validation and are not in the comparison: {listed}. "
        f"The best one is chosen among the {worked} that worked. See `failed_variants` of the result.", FailedVariantWarning, stacklevel=2,
    )


def report_failed_variants(result: RunResult, generator_choices: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Name the choices of the failed variants of one recipe, and warn once. Return their rows for the workspace."""
    stored = []
    for row in result.failed_variants:
        name = result._dagml_failed_names.get(row["variant_id"], "")
        choices = generator_choices.get(name) or [{"_grid_": choice["value"]} for choice in row["choices"].values()]
        row["choices"] = row["choices"] or {f"{index}:{key}": {"label": _text({key: value}), "value": value}
                                            for index, choice in enumerate(choices) for key, value in choice.items()}
        stored.append({"config_name": name, "variant_id": row["variant_id"], "generator_choices": choices, "error": row["error"]})
    if stored:
        worked = {report["variant_id"] for report in (result._dagml_score_set or {})["reports"]} - {None}
        warn_failed([(", ".join(map(_text, row["generator_choices"])) or row["config_name"] or row["variant_id"], row["error"]) for row in stored], len(worked))
    return stored
