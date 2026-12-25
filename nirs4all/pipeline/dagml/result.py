"""Project native DAG-ML score evidence into ``RunResult``.

Each public row represents an actually scored native partition: train and
validation for individual folds, their scored cross-fold aggregates, and
train/test for the refitted model. Validation scores never stand in for
training measurements.

Refit rows retain their originating CV score for model selection, with explicit
provenance in ``result_metadata.dagml_projection.score_provenance``. That score
is selection evidence from cross-validation, not a validation measurement of
the refitted model. Native reports and predictions remain authoritative.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import numpy as np

from nirs4all.core.metrics import is_higher_better
from nirs4all.data.predictions import Predictions

if TYPE_CHECKING:
    from nirs4all.api.result import RunResult

    from .identity import IdentityMap

# Public partition names in the Predictions schema.
_CV_PARTITIONS = ("train", "val", "test")

# Sentinel distinguishing "no refit report at all" (a merge producer never refits) from a refit report
# whose variant_id is legitimately ``None`` — both would otherwise read as ``None``.
_MISSING = object()


def _audit_node_results(
    results: list[dict[str, Any]] | None,
    results_by_variant: dict[Any, list[dict[str, Any]]] | None,
) -> list[dict[str, Any]]:
    if results is not None:
        return results
    if not results_by_variant:
        return []
    frames: list[dict[str, Any]] = []
    for variant_frames in results_by_variant.values():
        frames.extend(variant_frames)
    return frames


def _with_class_probabilities(block: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Align the owner's independent probability surface to the sample and class IDs."""
    matches = [
        item for item in result.get("classification_probabilities") or ()
        if item.get("point_is_class_label") is True
        and all(item.get(field) == block.get(field) for field in ("producer_node", "producer_port", "partition", "fold_id"))
    ]
    if not matches:
        return block
    if len(matches) != 1:
        raise ValueError("Ambiguous class distributions for a prediction block")
    evidence = matches[0]
    ids, labels = evidence["sample_ids"], evidence["class_labels"]
    values = np.asarray(evidence["values"], dtype=np.float64)
    if (len(ids) != len(set(ids)) or len(ids) != len(block["sample_ids"]) or set(ids) != set(block["sample_ids"])
            or not labels or len(set(labels)) != len(labels) or values.shape != (len(ids), len(labels))):
        raise ValueError("Class distributions require exact sample and class axes")
    if ids != block["sample_ids"]:
        positions = {sample: index for index, sample in enumerate(ids)}
        values = values[[positions[sample] for sample in block["sample_ids"]]]
    ordered = sorted(labels)
    if ordered != labels:
        values = values[:, np.argsort(labels)]
    return {**block, "class_labels": ordered, "y_proba": values}


def _index_sample_blocks(
    results: list[dict[str, Any]] | None, *, unique_scopes: bool = False,
) -> dict[tuple[str, str, str | None], tuple[dict[str, Any], dict[str, Any] | None]]:
    """Index the node_results' per-sample prediction blocks for the direct-block row projection (2a-i).

    ``results`` is ``outcome["results"]`` — the per-node ``NodeResult`` frames, identical in shape for
    BOTH execution mechanisms: the in-process bridge surfaces the bare frames (``payload["node_results"]``),
    while the subprocess adapter wraps each as ``{"type": "result", "result": <NodeResult>}``. This unwraps
    a ``{"type": "result"}`` frame to its inner ``NodeResult`` and treats any other frame as a bare
    ``NodeResult``, so a single index serves both.

    Each ``NodeResult`` carries a ``predictions`` list of ``PredictionBlock``
    (``{producer_node, partition, fold_id, sample_ids, values, target_names}``) paired by block position
    with a ``regression_targets`` list. Match sample rows inside the pair by ID (see
    :func:`~nirs4all.pipeline.dagml.node_runner.run_model_node`). The returned index keys each pair by
    ``(producer_node, partition, fold_id)`` (always sample-level here — the direct blocks the node runner
    emits), mapping to ``(prediction_block, regression_target_block_or_None)``. For the SINGLE-PIPELINE
    scope (2a-i) this triple is unique (one producer, one variant); the per-variant sweep scopes
    (2a-ii/2a-iii) thread their own producer/variant context separately.

    AGGREGATED final-test surface (Gap 2). When a node natively aggregates its OOF/test predictions to the
    SAMPLE level (dag-ml scoring's observation→sample reducer, scoring.rs), the per-sample result lands on
    ``aggregated_predictions`` instead of ``predictions``. Those blocks carry the unit-tagged shape
    (``unit_ids`` = a list of ``{"level": "sample", "id": ...}`` objects, plus ``level`` / ``values`` /
    ``target_names``) rather than a flat ``sample_ids`` list. We surface the SAMPLE-level ones under the SAME
    ``(producer_node, partition, fold_id)`` key, NORMALIZED to the ``sample_ids``/``values`` shape
    :func:`_row_arrays` reads, paired with the node's matching sample-level ``regression_targets`` block for
    y_true. A real ``predictions`` block ALWAYS WINS that key (the per-fold-val / refit final-test direct
    blocks): the aggregated entry is added only when no ``predictions`` block claimed the key, so it fills
    the AGGREGATED rows (e.g. an aggregation node's collapsed final-test) without clobbering a direct block.

    The aggregated block is paired to its y_true by SAMPLE ID — the sole sample-level ``regression_targets``
    block whose unit ids are the SAME SET as the block's unit ids — and the y_true row order is realigned to
    the block's id order before normalizing. Matching by id (not by row count) is required: two sample-level
    target blocks of EQUAL length but different ids must not cross-pair. When no id-matching target exists,
    y_true stays ``None`` (the row is score-only) — there is NO count-match fallback, which would attach the
    wrong y_true.
    """
    index: dict[tuple[str, str, str | None], tuple[dict[str, Any], dict[str, Any] | None]] = {}
    host_models = set()
    for frame in results or []:
        result = frame.get("result") if frame.get("type") == "result" else frame
        if not result:
            continue
        if (result.get("lineage") or {}).get("controller_id") == "controller:nirs4all.model":
            host_models.add(result["node_id"])
        targets = result.get("regression_targets", []) or []
        # A classifier can emit both its label and a probability vector for
        # stacking. Only the label consumes a truth block and owns this row.
        direct_targets = iter(targets)
        for block in result.get("predictions", []) or []:
            if block.get("producer_port") in ("proba", "probabilities"):
                continue
            target = next(direct_targets, None)
            # Direct blocks are paired by the producer. Only aggregated
            # views allow a separate ordering of the same sample IDs.
            if target is not None and target.get("level") == "sample" and block["sample_ids"] != [unit["id"] for unit in target["unit_ids"]]:
                raise ValueError("Prediction and target sample IDs do not match in order")
            key = (block["producer_node"], block["partition"], block.get("fold_id"))
            if unique_scopes and key in index:
                raise ValueError("Ambiguous native prediction scope")
            index[key] = (_with_class_probabilities(block, result), target)
        # Sample-level aggregated blocks fill the AGGREGATED rows under the same key — but never clobber a
        # `predictions` block (the direct per-fold-val / refit final-test blocks WIN their key). Normalize
        # the unit-tagged aggregated shape to the flat `sample_ids` shape `_row_arrays` reads.
        sample_targets = [target for target in targets if target.get("level") == "sample"]
        for block in result.get("aggregated_predictions", []) or []:
            if block.get("level") != "sample" or block.get("producer_port") in ("proba", "probabilities"):
                continue
            key = (block["producer_node"], block["partition"], block.get("fold_id"))
            if key in index:
                if unique_scopes:
                    raise ValueError("Ambiguous native prediction scope")
                continue
            unit_ids = [unit["id"] for unit in block.get("unit_ids", [])]
            target = _id_matched_sample_target(unit_ids, sample_targets)
            index[key] = (_with_class_probabilities({**block, "sample_ids": unit_ids}, result), target)
    # A class that a fold model never saw keeps its column, with zero mass.
    classes: dict[str, set[float]] = {}
    for (producer, partition, _), (block, target) in index.items():
        if "y_proba" in block:
            truth = target["values"] if target is not None and partition != "test" else []
            classes.setdefault(producer, set()).update(map(float, block["class_labels"]), np.ravel(truth).tolist())
    for key, (block, target) in index.items():
        labels = sorted(classes.get(key[0], ()))
        if "y_proba" in block and labels != block["class_labels"]:
            values = np.zeros((len(block["y_proba"]), len(labels)))
            values[:, np.searchsorted(labels, block["class_labels"])] = block["y_proba"]
            index[key] = ({**block, "class_labels": labels, "y_proba": values}, target)
    # The folds of a scikit-learn classifier that repeat samples vote, so DAG-ML gets no probabilities of
    # their validation rows. The same fitted model also predicted all training rows: take them from there.
    # The folds inside a stack have no such prediction, and no row in the results.
    votes = [key for key, (block, _) in index.items()
             if key[1] == "validation" and key[2] not in ("avg", "w_avg") and ".inner." not in str(key[2]) and "y_proba" not in block]
    # A fold model without probabilities makes the averages of its output count votes.
    voted = {key[0] for key, (block, _) in index.items() if key[1] in ("train", "test") and key[2] not in (None, "avg", "w_avg") and "y_proba" not in block}
    for key in votes:
        pool, _ = index.get((key[0], "train_pool", key[2]), ({}, None))
        if "y_proba" not in pool:
            voted.add(key[0])
            continue
        block, target = index[key]
        positions = {sample_id: row for row, sample_id in enumerate(pool["sample_ids"])}
        rows = [positions[sample_id] for sample_id in block["sample_ids"]]
        index[key] = ({**block, "class_labels": pool["class_labels"], "y_proba": pool["y_proba"][rows]}, target)
    # Without them, a stored output shows no probabilities at all.
    for key, (block, target) in index.items():
        if key[0] in voted and "y_proba" in block:
            index[key] = ({field: value for field, value in block.items() if field not in ("y_proba", "class_labels")}, target)
        elif key[0] in host_models and "y_proba" in block:
            index[key] = ({**block, "host_probabilities": True}, target)
    return index


def _frames_by_variant(results: list[dict[str, Any]] | None, default_variant_id: Any) -> dict[Any, list[dict[str, Any]]]:
    """Group the node_results frames by the variant each one belongs to, for the per-variant value fill.

    A native operator-SELECT surfaces frames for BOTH the WINNER (its real per-fold FIT_CV + REFIT) and
    each LOSER (its per-fold VALIDATION OOF predictions, re-tagged with the loser's variant). Each frame
    carries its variant in one of two ways: dag-ml's in-process binding stamps a top-level ``variant_id``
    on the synthetic LOSER frames it surfaces, while every adapter-emitted frame (the winner's, and the
    subprocess path's losers') carries it on ``lineage.variant_id``. A frame with NEITHER tag (e.g. the
    in-process winner's cross-fold OOF-average frame, which has no lineage) falls back to
    ``default_variant_id`` (the winner the reports own). Returns ``{variant_id: [frames]}`` keyed by the
    SAME ``variant_id`` the reports carry, so :func:`_scores_to_run_result` reads each row's arrays from
    ITS OWN variant's blocks (no cross-variant y_pred leakage).
    """
    by_variant: dict[Any, list[dict[str, Any]]] = {}
    for frame in results or []:
        result = frame.get("result") if frame.get("type") == "result" else frame
        if not result:
            continue
        variant_id = result.get("variant_id") or (result.get("lineage") or {}).get("variant_id") or default_variant_id
        by_variant.setdefault(variant_id, []).append(frame)
    return by_variant


def _id_matched_sample_target(unit_ids: list[str], sample_targets: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The sample-level y_true block whose unit ids MATCH ``unit_ids`` (a SET), realigned to that order.

    Pairs an aggregated sample block with its ground truth BY SAMPLE ID, never by row count: returns the
    sole ``sample_targets`` entry whose unit ids are the same SET as ``unit_ids`` (so two equal-length but
    differently-id'd target blocks never cross-pair), with its ``values`` reordered to ``unit_ids`` order so
    a downstream zip of y_pred↔y_true aligns per sample. ``None`` when no such block exists (the row stays
    score-only — there is NO count-match fallback, which would attach the wrong y_true).
    """
    for target in sample_targets:
        target_ids = [unit["id"] for unit in target.get("unit_ids", [])]
        if target_ids == unit_ids:
            return target
        if len(target_ids) != len(unit_ids) or set(target_ids) != set(unit_ids):
            continue
        position_by_id = {unit_id: position for position, unit_id in enumerate(target_ids)}
        if len(position_by_id) != len(unit_ids):
            raise ValueError("Cannot reorder ambiguous duplicate target IDs")
        order = [position_by_id[unit_id] for unit_id in unit_ids]
        aligned = target.copy()
        for field in ("unit_ids", "values", "validity_masks"):
            if target.get(field) is not None:
                if len(target[field]) != len(order):
                    raise ValueError(f"Target {field} does not match the sample count")
                aligned[field] = [target[field][i] for i in order]
        return aligned
    return None


def _ordered_concat_block(
    block: dict[str, Any], target: dict[str, Any], ordered_ids: list[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Expose the ID-sorted concatenation in the caller's physical row order."""
    ids = block["sample_ids"]
    if ids == ordered_ids:
        return block, target
    positions = {sample_id: index for index, sample_id in enumerate(ids)}
    if len(positions) != len(ids) or len(ordered_ids) != len(ids) or set(ordered_ids) != positions.keys():
        raise ValueError("Metadata partitions must predict every declared sample exactly once")
    aligned = _id_matched_sample_target(ordered_ids, [target])
    if aligned is None:
        raise ValueError("Missing target identities in the concatenated predictions")
    order = [positions[sample_id] for sample_id in ordered_ids]
    points = {**block, "sample_ids": ordered_ids, "values": [block["values"][index] for index in order]}
    if "y_proba" in block:
        points["y_proba"] = block["y_proba"][order]
    return points, aligned


def _in_dataset_order(
    block: dict[str, Any], target: dict[str, Any] | None, to_int: Callable[[str], int],
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Give the rows of a block, and its paired truth, in the order of the dataset.

    DAG-ML sorts test rows by the text of their ID: row 100 comes before row 99.
    """
    samples = [to_int(sample_id) for sample_id in block["sample_ids"]]
    order = sorted(range(len(samples)), key=samples.__getitem__)
    if order == list(range(len(samples))):
        return block, target

    def take(source: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
        return {**source, **{field: [source[field][row] for row in order] for field in fields if source.get(field) is not None}}

    rows = take(block, ("sample_ids", "values"))
    if "y_proba" in block:
        rows["y_proba"] = block["y_proba"][order]
    return rows, None if target is None else take(target, ("unit_ids", "values", "validity_masks"))


def _project_truth(block: dict[str, Any], target: dict[str, Any], task_type: str) -> tuple[np.ndarray, dict[str, Any]]:
    """Project aligned native truth without exposing hidden labels to SDK consumers."""
    y_true = np.asarray(target["values"], dtype=float)
    names = target.get("target_names")
    target_metadata: dict[str, Any] = {}
    if names is not None:
        if names != block.get("target_names") or len(names) != (y_true.shape[1] if y_true.ndim == 2 else 1):
            raise ValueError("Prediction and target names or widths do not match")
        target_metadata["target_names"] = list(names)
    if target.get("validity_masks") is not None:
        mask = np.asarray(target["validity_masks"])
        if mask.dtype != np.bool_ or mask.shape != y_true.shape:
            raise ValueError("Target validity_masks must be boolean and match the truth shape")
        if not mask.all():
            if task_type != "regression":
                raise ValueError("Partial target projection requires regression")
            # The DAG wire uses finite placeholders. Exposing them as observed
            # truth would silently change metrics computed from SDK arrays.
            y_true = np.where(mask, y_true, np.nan)
        target_metadata["validity_masks"] = (mask.ravel() if mask.ndim == 2 and mask.shape[1] == 1 else mask).tolist()
    y_true = y_true.ravel() if y_true.ndim == 2 and y_true.shape[1] == 1 else y_true
    return y_true, target_metadata


def _legacy_fold_id(native_fold_id: str) -> str:
    """Map a native ``foldN`` validation-fold id to the legacy integer-string ``N``.

    dag-ml labels its OOF folds ``fold0`` / ``fold1`` / …; the legacy ``Predictions`` table (and the
    webapp / ``PredictionAggregator`` that key on it) uses the bare zero-based index ``"0"`` / ``"1"`` /
    …. Any non-``foldN`` id (defensive) is returned unchanged.
    """
    return native_fold_id[len("fold") :] if native_fold_id.startswith("fold") and native_fold_id[len("fold") :].isdigit() else native_fold_id


def _native_variant_config_map(scores: dict[str, Any] | None, ordered_config_names: list[str], winner_config_name: str | None = None) -> dict[Any, str]:
    """Pair a NATIVE-generation ScoreSet's CV variant ids with the ordered legacy expand config names.

    Native generation emits OPAQUE ``variant_id`` hashes with NO params in the reports, so a variant
    cannot be matched to its param value (hence its specific legacy ``config_name``) by report content.
    dag-ml lays the reports out WINNER-first (the SELECTED variant's reports lead, from the real
    winner-only FIT_CV), then the losers in generation/expand order. ``ordered_config_names`` is
    ``PipelineConfigs.names`` in expand order.

    ``winner_config_name`` (when given) is the WINNING variant's config_name, recovered BY CONTENT from
    the winner's refit model params (:func:`~nirs4all.pipeline.dagml.run_paths._native_param_winner_config_name`)
    — required for a NON-degenerate sweep (``_grid_``), where legacy expands each variant with its own
    params and refits the TRUE CV-best, so the winner's config_name is the WINNING variant's name, NOT
    ``names[0]``. We pair the winner-first ``cv_variant_ids[0]`` with it and the losers with the remaining
    ``ordered_config_names`` (the winner's name removed, the rest kept in expand order). When ``None``
    (the winner's parameters cannot be recovered), the winner pairs with ``names[0]`` positionally. The per-loser
    hash↔name pairing is positional either way (loser param recovery is impossible from the reports).
    Returns ``{fold_variant_id: config_name}`` keyed by the variant's own (non-``None``) fold-level id —
    the avg's native ``None`` tag is not a key.
    """
    cv_variant_ids = list(dict.fromkeys(
        report["variant_id"] for report in (scores or {}).get("reports", [])
        if report["partition"] == "validation" and report.get("fold_id") not in ("avg", "w_avg") and report.get("variant_id") is not None
    ))
    if winner_config_name is not None and cv_variant_ids and winner_config_name in ordered_config_names:
        # Winner-first: pair cv_variant_ids[0] (the SELECTED variant, whose reports lead) with the
        # content-recovered winner name; the losers take the remaining names in expand order (winner removed
        # ONCE so a name reused across degenerate variants is not dropped twice).
        remaining = list(ordered_config_names)
        remaining.remove(winner_config_name)
        ordered = [winner_config_name, *remaining]
        return dict(zip(cv_variant_ids, ordered, strict=False))
    return dict(zip(cv_variant_ids, ordered_config_names, strict=False))


def _native_operator_config_by_label(steps: list[Any], ordered_config_names: list[str]) -> dict[str, str]:
    """The ``{variant_label -> legacy config_name}`` map for an operator generator (the LOWERING half of #23 / ADR-17 1a).

    This is the LOWERING-phase half: it fingerprints each expanded operator variant (the cross-language
    ``variant_label`` content fingerprint, via the dag-ml PyO3 helper, byte-identical by construction) and
    pairs it with that variant's legacy ``config_name``. dag-ml's ``lower_operator_variant_model`` activates
    the chosen branch PLUS every downstream step, so the fingerprint is over the variant's transform(s)
    FOLLOWED by the lowered pipeline tail after the generator (the concrete model, any ``y_processing``).

    Two operator-generator shapes, distinguished by the generator node:

    * FLAT-SINGLE bare ``_or_`` — each raw choice is ONE operator variant in ``_or_`` list order; one label
      per choice over ``[<choice>, downstream]`` (:func:`operator_choice_variant_label`).
    * CONSTRAINED ``_or_``-pick / ``_cartesian_`` (ADR-17 1a + 1b-cartesian) — each PRUNED survivor is a
      multi-operator SEQUENCE (``expand_spec``, the constraint source of truth both engines use); one label
      per survivor over ``[<survivor transforms>, downstream]`` (:func:`operator_sequence_variant_label`),
      in expand-spec (survivor) order — which matches dag-ml's stable enumerate-retain order, so the
      content-keyed map aligns with dag-ml's per-variant reports.

    ``ordered_config_names`` is :class:`PipelineConfigs.names` in the SAME expand order, so variant ``i`` owns
    ``config_name`` ``i`` — a deterministic content pairing. A SINGLE-variant generator (a degenerate
    one-choice ``_or_``, or a constraint that prunes to ONE survivor) has an EMPTY ``ordered_config_names``
    (dag-ml ``config_name`` is blank for a 1-variant generator), so the returned map is empty — BUT every
    variant's label is STILL fingerprinted + strict-validated here (the labels are computed unconditionally,
    before pairing), so a bad-label single-variant generator DEMOTES during this lowering step instead of
    leaking past it into the native run. RAISES :class:`DagMlUnsupported` (a LOWERING failure) when a label
    cannot be computed (non-finite / non-str-key / non-JSON param / helper error) — the caller runs this
    inside its narrow lowering guard so it demotes to Python-expand, never crashes.
    """
    from nirs4all.pipeline.config._generator.keywords import GENERATION_KEYWORDS
    from nirs4all.pipeline.dagml_bridge import _INERT_GENERATOR_ANNOTATION_KEYS, constrained_operator_survivor_sequences, operator_choice_variant_label, operator_sequence_variant_label

    generator_index = next((index for index, step in enumerate(steps) if isinstance(step, dict) and GENERATION_KEYWORDS & set(step)), None)
    if generator_index is None:
        return {}
    generator_node = steps[generator_index]
    downstream = steps[generator_index + 1 :]

    def names_by_label(tail: list[Any]) -> dict[str, str]:
        if set(generator_node) & GENERATION_KEYWORDS == {"_or_"} and not (set(generator_node) - {"_or_"} - _INERT_GENERATOR_ANNOTATION_KEYS):
            # FLAT-SINGLE bare `_or_`: each raw choice is one operator variant, in `_or_` list order. One label
            # per choice paired with its config_name positionally (both follow `_or_` order).
            labels = [operator_choice_variant_label(choice, tail) for choice in generator_node["_or_"]]
        else:
            # CONSTRAINED `_or_`-pick / `_cartesian_`: each pruned SURVIVOR is a multi-op SEQUENCE (expand_spec,
            # the constraint source of truth). One label per survivor over `[<survivor transforms>, tail]`,
            # paired with its config_name in expand-spec (survivor) order. Fingerprints EVERY survivor
            # unconditionally (the lowering check that raises DagMlUnsupported on a non-finite / non-JSON param).
            labels = [operator_sequence_variant_label(sequence, tail) for sequence in constrained_operator_survivor_sequences(generator_node)]
        return dict(zip(labels, ordered_config_names, strict=False))

    # With a Methods operator, the target step moves into the model metadata and DAG-ML labels the recipe without it.
    without_target = [step for step in downstream if not (isinstance(step, dict) and "y_processing" in step)]
    return {**names_by_label(without_target), **names_by_label(downstream)}


def _native_operator_variant_config_map(scores: dict[str, Any] | None, config_by_label: dict[str, str]) -> dict[Any, str]:
    """Translate a NATIVE operator-SELECT ScoreSet's variant ids → legacy config names BY CONTENT (#23).

    The RUN-phase half (pure dict lookup, NO lowering): given the pre-computed ``{variant_label ->
    config_name}`` map (:func:`_native_operator_config_by_label`, built in the caller's lowering guard
    BEFORE the run), each report carries a ``variant_label`` — the cross-language content fingerprint of its
    operator choice — for BOTH the winner and every loser, so a report resolves to its config by CONTENT,
    never by report order. Returns ``{variant_id: config_name}`` (the key :func:`_scores_to_run_result`
    groups on): for each report's ``variant_id`` look up its ``variant_label`` in ``config_by_label``.
    """
    variant_config: dict[Any, str] = {}
    for report in (scores or {}).get("reports", []):
        variant_id = report.get("variant_id")
        label = report.get("variant_label")
        if variant_id is None or label is None or label not in config_by_label:
            continue
        variant_config[variant_id] = config_by_label[label]
    return variant_config


def _score_source(report: dict[str, Any], purpose: str = "measurement") -> dict[str, Any]:
    """Keep the original report key, including an untagged aggregate's null variant."""
    return {
        "partition": report["partition"], "fold_id": report.get("fold_id"), "variant_id": report.get("variant_id"),
        **{field: report[field] for field in ("producer_node", "producer_port", "level") if field in report},
        "purpose": purpose,
    }


def _unit_report_key(report: dict[str, Any]) -> tuple[Any, ...]:
    return tuple(report.get(key) for key in ("producer_node", "producer_port", "variant_id", "partition", "fold_id"))


def unit_score_reports(score_set: dict[str, Any]) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Index the owner's independent-unit validation and test reports, including untagged OOF scopes."""
    return {
        _unit_report_key(report): report for report in score_set["reports"]
        if report["partition"] in ("validation", "test") and report.get("level") == "group" and report.get("grouping_key") is not None
    }


def unit_score_projection(
    index: dict[tuple[Any, ...], dict[str, Any]], validation: dict[str, Any] | None, test: dict[str, Any] | None,
) -> dict[str, Any]:
    """Attach the exact Group measurements beside the sample-level validation and test scores."""
    projection: dict[str, Any] = {}
    if index and validation is not None:
        report = index.get(_unit_report_key(validation))
        if report is None:
            raise ValueError("Missing independent-unit validation report for this prediction scope")
        projection["unit_validation"] = {"report": _score_source(report, "model_selection"), "metrics": dict(report["metrics"])}
    # DAG-ML reports no unit score for the test predictions averaged over the folds.
    if test is not None and (report := index.get(_unit_report_key(test))) is not None:
        projection["unit_test"] = {"report": _score_source(report), "metrics": dict(report["metrics"])}
    return projection


def _scores_to_run_result(
    scores: dict[str, Any] | None,
    dataset_name: str,
    model_name: str,
    metric: str = "rmse",
    task_type: str = "regression",
    producer: str | None = None,
    config_name: str = "",
    variant_config_names: dict[Any, str] | None = None,
    variant_model_names: dict[Any, str] | None = None,
    results: list[dict[str, Any]] | None = None,
    results_by_variant: dict[Any, list[dict[str, Any]]] | None = None,
    identity: IdentityMap | None = None,
    identities_by_variant: dict[Any, IdentityMap] | None = None,
    refit_artifacts: list[dict[str, Any]] | None = None,
    report_fold_ids: set[str] | None = None,
    emit_all_refits: bool = False,
    refit_name_suffix: str = "_refit",
    classification_vocabulary: dict[str, Any] | None = None,
    selected_variant_id: str | None = None,
) -> RunResult:
    """Project each variant's actual native reports without inventing partitions.

    ``producer`` and ``report_fold_ids`` select reports for the requested model
    view. Per-fold validation, the native OOF average and winner refit reports
    retain their native identities and metrics. ``results`` or
    ``results_by_variant`` provide the matching sample arrays when available.

    For overlapping validation folds, DAG-ML reduces the held-out predictions
    for each physical sample before scoring it once. Classification can use
    a vote over class labels instead of a numeric mean.
    This differs from legacy's concatenation, which weights repeated samples
    multiple times. Held-out test fold and ensemble reports are projected when
    DAG-ML emits them; their scores remain native.

    ``selected_variant_id`` binds the winner to the owner's SELECT decision instead of
    inferring it from report order or from which variant owns the refit report. It is
    omitted (``None``) by every historical caller, which keeps its behavior. When given,
    the variant must have OOF validation evidence and must not conflict with the variant
    that owns the refit report, otherwise the projection is refused. Untagged reports
    follow the native convention that they belong to the sole producer or the winner:
    a ScoreSet with no tagged report is attributed entirely to the selected variant, and
    otherwise only the untagged refit ``final``/``test`` reports are.

    Each ``score_provenance`` entry names the report that supplied that partition's
    displayed metrics, by its own identity in ``scores``. Its ``variant_id`` stays null
    for an untagged report; the row's ``variant_id`` is the projected attribution.
    """
    from nirs4all.api.result import RunResult

    reports = [
        report for report in (scores or {}).get("reports", [])
        if (producer is None or report.get("producer_node") == producer)
        # Explicit independent units have their own points and score links.
        # Their scores cannot describe the physical arrays in this table.
        and report.get("grouping_key") is None
        and (report_fold_ids is None or report.get("fold_id") is None or report.get("fold_id") in report_fold_ids)
    ]
    unit_reports = unit_score_reports(scores) if scores else {}
    all_untagged = all(report.get("variant_id") is None for report in reports)

    def _report_owner(report: dict[str, Any]) -> Any:
        """Attribute an untagged report to the selected variant without rewriting the report."""
        owner = report.get("variant_id")
        if owner is None and (all_untagged or (report.get("partition") in {"final", "test"} and report.get("fold_id") is None)):
            return selected_variant_id
        return owner

    # Key on (variant_id, partition, fold_id): native generation surfaces every variant's reports and
    # ScoreSet.validate guarantees this triple (per producer) is unique, so distinct variants never
    # collide (the pre-#55 (partition, fold_id) key let later variants overwrite earlier ones).
    # A node may retain the raw row-grain score alongside an aggregate score for
    # the same terminal block.  The compatibility table intentionally keeps
    # row-grain validation/OOF evidence (legacy selection semantics), while a
    # held-out/refit terminal block must expose the native physical-sample
    # reducer — notably repetition-group classification vote.  Select that
    # level explicitly instead of relying on report emission order.
    def _report_priority(report: dict[str, Any]) -> int:
        level = report.get("level")
        terminal = report.get("partition") in {"test", "final"}
        if terminal:
            return 2 if level in {"group", "target"} else 1
        return 2 if level == "sample" else 1

    by_key: dict[tuple[Any, str, str | None], dict[str, float]] = {}
    # The unmodified report behind each `by_key` entry, for exact score references.
    reports_by_key: dict[tuple[Any, str, str | None], dict[str, Any]] = {}
    domains_by_key: dict[tuple[Any, str, str | None], dict[str, Any]] = {}
    priorities: dict[tuple[Any, str, str | None], int] = {}
    # Native scalar reports may include metrics from both task families. Keep
    # the raw ScoreSet unchanged, but do not publish classification accuracy
    # as a regression measurement (or regression error on class labels).
    from nirs4all.core.metrics import get_available_metrics

    regression_metrics = set(get_available_metrics("regression"))
    classification_metrics = set(get_available_metrics("binary_classification")) | set(get_available_metrics("multiclass_classification"))
    excluded_metrics = classification_metrics - regression_metrics if task_type == "regression" else regression_metrics - classification_metrics
    for report in reports:
        key = (_report_owner(report), report["partition"], report.get("fold_id"))
        priority = _report_priority(report)
        if priority < priorities.get(key, -1):
            continue
        priorities[key] = priority
        by_key[key] = {name: float(value) for name, value in report["metrics"].items() if name.split(":", 1)[0] not in excluded_metrics}
        reports_by_key[key] = report
        domain = report.get("target_domain")
        if domain is not None:
            domains_by_key[key] = domain

    def first_key(owners: tuple[Any, ...], partition: str, fold_id: str | None) -> tuple[Any, str, str | None] | None:
        """Return the first scored source among ``owners``, in lookup order."""
        return next(((owner, partition, fold_id) for owner in owners if (owner, partition, fold_id) in by_key), None)

    predictions = Predictions()
    native_target_context: str | None = None

    # Per-sample prediction VALUES for the STRICT direct-block rows, indexed PER VARIANT so a row reads
    # its OWN variant's blocks (NO cross-variant y_pred leakage — see #55). Both the single-pipeline path
    # (`results`, mapped under the `variant:base` tag its reports carry — 2a-i) and the operator-sweep
    # path (`results_by_variant`, each variant's frames under the tag `_project_operator_sweep` stamped
    # its reports with — 2a-ii) resolve to `{variant_id: {(partition, fold_id): pair}}`. The producer node
    # is dropped from the inner key: each variant ran as its own concrete dag-ml run, so it has exactly
    # one producer (all variants reuse the SAME node id — keying by producer alone WOULD collide). Every
    # other call site passes neither → an empty index → score-only (empty arrays) unchanged.
    sample_blocks_by_variant: dict[Any, dict[tuple[str, str | None], tuple[dict[str, Any], dict[str, Any] | None]]] = {}
    fit_widths: dict[tuple[Any, str], dict[str, int]] = {}
    if identity is not None or identities_by_variant:
        variant_results = results_by_variant if results_by_variant is not None else ({"variant:base": results} if results is not None else {})
        for variant_id, variant_frames in variant_results.items():
            for frame in variant_frames:
                lineage = frame.get("result", frame).get("lineage") or {}
                width = (lineage.get("metrics") or {}).get("n_features")
                if width is not None:
                    scope = (variant_id, lineage["node_id"])
                    fit_widths.setdefault(scope, {})[lineage.get("fold_id") or "final"] = int(width)
            sample_blocks_by_variant[variant_id] = {
                (partition, fold_id): pair
                for (block_producer, partition, fold_id), pair in _index_sample_blocks(variant_frames).items()
                if producer is None or block_producer == producer
            }

    # Values selected on all the training rows, by producer node.
    tuned_params: dict[Any, dict[str, Any]] = {}
    for artifact in refit_artifacts or []:
        for search in getattr(artifact.get("estimator"), "_nirs4all_host_hpo_history", []):
            if search["scope"]["phase"] == "REFIT":
                tuned_params[search["scope"]["node_id"]] = search["selected_params"]

    def add(
        fold_id: str,
        partition: str,
        sources: Mapping[str, tuple[Any, str, str | None] | None],
        *,
        row_config_name: str,
        row_model_name: str,
        refit_context: str | None = None,
        arrays: tuple[list[int], dict[str, list[str]], np.ndarray, np.ndarray, dict[str, Any], np.ndarray | None] | None = None,
        val_purpose: str = "measurement",
        aggregations: Mapping[str, str] | None = None,
    ) -> None:
        """Emit a row whose scores, provenance and domains share one source key per partition."""
        score_dict: dict[str, dict[str, float]] = {}
        score_provenance: dict[str, dict[str, Any]] = {}
        domain_metadata: dict[str, dict[str, Any]] = {}
        kwargs: dict[str, Any] = {}
        for part in _CV_PARTITIONS:
            source = sources.get(part)
            if source is None:
                continue
            block = by_key[source]
            score_dict[part] = block
            kwargs[f"{part}_score"] = block.get(metric)
            report = reports_by_key[source]
            score_provenance[part] = _score_source(report, val_purpose if part == "val" else "measurement")
            if aggregations and part in aggregations:
                score_provenance[part]["aggregation"] = aggregations[part]
            if source in domains_by_key:
                domain_metadata[part] = deepcopy(domains_by_key[source])
        target_metadata: dict[str, Any] = {}
        if arrays is not None:
            sample_indices, sample_metadata, y_true, y_pred, target_metadata, y_proba = arrays
            kwargs["sample_indices"] = sample_indices
            kwargs["n_samples"] = len(sample_indices)
            # Native wire IDs are authoritative; positional indices are not.
            # Preserve them in the legacy-shaped buffer for native archive
            # persistence and later conformal presentation attachment.
            kwargs["metadata"] = sample_metadata
            kwargs["y_true"] = y_true
            kwargs["y_pred"] = y_pred
            if y_proba is not None:
                kwargs["y_proba"] = y_proba
        primary = score_provenance.get(partition)
        # Each fold tunes on its own training rows, so these values do not describe the fold rows.
        if primary and variant_id == final_variant_id and (fold_id == "final" or refit_context == "standalone") and primary.get("producer_node") in tuned_params:
            kwargs["best_params"] = deepcopy(tuned_params[primary["producer_node"]])
        if primary and "producer_node" in primary:
            widths = fit_widths.get((variant_id, primary["producer_node"]), {})
            if fold_id in ("avg", "w_avg"):
                # Selection or preprocessing can produce different fitted
                # widths. A pooled row only has a width if all folds agree.
                shared = {widths.get(fold) for fold in fold_keys}
                if len(shared) == 1 and None not in shared:
                    kwargs["n_features"] = next(iter(shared))
            elif (width := widths.get(primary.get("fold_id") or "final")) is not None:
                kwargs["n_features"] = width
        predictions.add_prediction(
            dataset_name=dataset_name,
            config_name=row_config_name,
            model_name=row_model_name,
            fold_id=fold_id,
            partition=partition,
            metric=metric,
            task_type=task_type,
            scores=score_dict,
            refit_context=refit_context,
            result_metadata={**({"class_labels": target_metadata["class_labels"]} if "class_labels" in target_metadata else {}), "dagml_projection": {
                "schema": "nirs4all.dagml-result-projection.v1",
                "config_name": variant_config_name,
                "variant_id": variant_id,
                "producer_node": producer,
                "role": "refit" if refit_context == "standalone" else "crossval",
                "score_provenance": score_provenance,
                **unit_score_projection(unit_reports, score_provenance.get("val"), score_provenance.get("test")),
                **target_metadata,
                **({"target_domains": domain_metadata} if domain_metadata else {}),
                **({"target_domain_context": native_target_context} if native_target_context is not None else {}),
                "unavailable_partitions": [part for part in _CV_PARTITIONS if sources.get(part) is None],
            }},
            **kwargs,
        )

    def _row_arrays(
        variant_id: Any,
        partition: str,
        fold_id: str | None,
    ) -> tuple[list[int], dict[str, list[str]], np.ndarray, np.ndarray, dict[str, Any], np.ndarray | None] | None:
        """Return aligned sample indices, ID columns, truth, predictions and target metadata.

        Looks up the ``(partition, fold_id)`` prediction block + its paired y_true block from
        ``variant_id``'s OWN frames (never another variant's — no cross-variant y_pred leakage), maps each
        wire ``sample_id`` to its in-memory ``sample`` int via ``identity.to_int``, and pairs ``y_pred``
        (the ``PredictionBlock.values``) with ``y_true`` (the paired ``regression_targets.values``, same
        sample order). ``None`` when no such block was emitted for this variant (so the row stays
        score-only) — e.g. a no-test run has no ``(test, None)`` block, and a native loser (no
        threaded frames) has no blocks at all. Single-target blocks are
        flattened to 1-D arrays (legacy ``.ravel()`` shape).
        """
        pair = sample_blocks_by_variant.get(variant_id, {}).get((partition, fold_id))
        variant_identity = (identities_by_variant or {}).get(variant_id, identity)
        if pair is None or variant_identity is None:
            return None
        block, target = _in_dataset_order(*pair, variant_identity.to_int) if partition == "test" else pair
        sample_indices = [variant_identity.to_int(sample_id) for sample_id in block["sample_ids"]]
        y_pred = np.asarray(block["values"], dtype=float)
        y_pred = y_pred.ravel() if y_pred.ndim == 2 and y_pred.shape[1] == 1 else y_pred
        if target is None:
            return None
        y_true, target_metadata = _project_truth(block, target, task_type)
        if classification_vocabulary is not None:
            from .methods_classification import decode_labels

            y_true = decode_labels(y_true, classification_vocabulary)
            y_pred = decode_labels(y_pred, classification_vocabulary)
        if "y_proba" in block:
            target_metadata["class_labels"] = (classification_vocabulary["label_names"]
                                                 if classification_vocabulary is not None else block["class_labels"])
            if "host_probabilities" in block:
                target_metadata["host_probabilities"] = True
        return sample_indices, variant_identity.sample_metadata(block["sample_ids"]), y_true, y_pred, target_metadata, block.get("y_proba")

    # The refit-train / held-out test blocks are looked up PER-VARIANT below (`(variant_id, final/test,
    # None)`), NOT once globally — a LOSER must NOT borrow the winner's test/train under its own
    # config_name. The winner owns the refit `(final, None)`; only the winner refits, so it is the sole
    # variant with a `(final, None)` / `(test, None)` report in a native sweep. (In an operator sweep each
    # variant ran fully and HAS its own test report, kept and re-tagged by `_project_operator_sweep`.)
    final_variant_id = next((variant_id for (variant_id, partition, fold_id) in by_key if partition == "final" and fold_id is None), _MISSING)

    # Order the CV variants WINNER-first (the variant owning the refit `(final, None)`; its cross-fold
    # avg is normally the native `None`-tagged row), then the losers in the order dag-ml emitted them. A
    # single (non-sweep) pipeline has exactly one CV variant — `variant:base`, which is also the winner —
    # so the loop runs once and reproduces the pre-#55 winner-only shape. The generic DAG-ML route tags
    # the winner's avg with `None`; the portable Methods controller keeps the sole concrete
    # `variant:base` identity instead. Both are the same single-producer OOF evidence, so the lookup
    # below accepts the latter only when the former is absent.
    cv_variant_ids = list(dict.fromkeys(variant_id for (variant_id, partition, fold_id) in by_key if partition == "validation" and fold_id not in ("avg", "w_avg", "macro")))
    # Scheduler-owned Methods HPO deliberately persists only one terminal
    # sample-level OOF-average report per candidate.  It does not invent
    # fold-grain reports merely for the legacy compatibility table.  Preserve
    # that exact evidence by projecting its average-only candidates directly;
    # the normal fold path above remains authoritative whenever it exists.
    if not cv_variant_ids:
        cv_variant_ids = list(dict.fromkeys(variant_id for (variant_id, partition, fold_id) in by_key if partition == "validation" and fold_id == "avg" and variant_id is not None))
    if not cv_variant_ids and emit_all_refits:
        # A group that no fold could score still has a final model and test predictions.
        cv_variant_ids = list(dict.fromkeys(variant_id for (variant_id, partition, fold_id) in by_key if partition in ("final", "test") and fold_id is None))
    if selected_variant_id is not None:
        if selected_variant_id not in cv_variant_ids:
            raise ValueError("the owner-selected variant has no OOF validation evidence in the score set")
        if final_variant_id is not _MISSING and final_variant_id != selected_variant_id:
            raise ValueError("the refit report belongs to a variant other than the owner-selected variant")
        final_variant_id = selected_variant_id
    # A CV-only native sweep still SELECTS its winner, but deliberately emits no REFIT report.
    # The selected variant's fold reports lead the ScoreSet and own the untagged OOF-average
    # report; without this owner the average would be dropped and cv_best_score could point to
    # a losing variant's average instead.
    if final_variant_id is _MISSING and (None, "validation", "avg") in by_key and cv_variant_ids:
        final_variant_id = cv_variant_ids[0]
    if final_variant_id is not _MISSING and final_variant_id in cv_variant_ids:
        cv_variant_ids = [final_variant_id] + [variant_id for variant_id in cv_variant_ids if variant_id != final_variant_id]

    for variant_id in cv_variant_ids:
        native_target_context = None
        is_winner = variant_id == final_variant_id
        # Per-variant config name / model name, looked up by the variant's OWN id (NOT its loop position),
        # so a sweep labels each variant by its own identity and the winner is labeled correctly even when
        # it is not the first expanded variant. A variant absent from the map (or a single non-sweep run)
        # falls back to the scalar `config_name` / `model_name`. The winner's standalone-refit rows get the
        # `_refit` suffix (skipped when the name is empty so we never emit a bare `"_refit"`).
        variant_config_name = variant_config_names.get(variant_id, config_name) if variant_config_names is not None else config_name
        variant_model_name = variant_model_names.get(variant_id, model_name) if variant_model_names is not None else model_name

        # The native validation folds for THIS variant, in dag-ml's emitted order (foldN, excluding avg).
        fold_keys = [
            fold_id
            for (other_variant_id, partition, fold_id) in by_key
            if other_variant_id == variant_id
            and partition == "validation"
            and fold_id is not None
            and fold_id not in ("avg", "w_avg", "macro")
        ]
        # The cross-fold OOF average for THIS variant. dag-ml emits the avg with `variant_id = None` for
        # the SOLE producer (a single concrete pipeline or a merge node) and for the SWEEP WINNER; a sweep
        # LOSER's avg carries its own variant_id. The portable Methods controller retains `variant:base`
        # for its sole producer instead of rewriting it to `None`, so we accept that exact fallback only
        # when there is no `None` row. A single-fold splitter (KennardStone/SPXY, n_splits=1) emits NO
        # "avg" — just one validation fold, whose OOF is the CV selection score.
        owns_untagged = is_winner or len(cv_variant_ids) == 1
        avg_key = first_key((None, variant_id) if owns_untagged else (variant_id,), "validation", "avg")
        has_avg = avg_key is not None
        macro_key = first_key((variant_id, None) if owns_untagged else (variant_id,), "validation", "macro")
        if macro_key is not None:
            if has_avg:
                raise ValueError("native target-domain evidence cannot mix macrofold selection with pooled OOF scores")
            avg_key = macro_key
            from .training_contracts import tcv1_sha256

            fold_domains = [
                {"fold_id": fold_id, "domain": domains_by_key[(variant_id, "validation", fold_id)]}
                for fold_id in sorted(fold_keys)
                if (variant_id, "validation", fold_id) in domains_by_key
            ]
            if not fold_keys or len(fold_domains) != len(fold_keys):
                raise ValueError("native macrofold classification lacks per-fold target-domain evidence")
            native_target_context = tcv1_sha256({
                "schema_version": 1, "protocol": "fold_local_macro", "dataset": dataset_name,
                "metric": metric, "fold_domains": fold_domains,
            })
        if avg_key is None and len(fold_keys) == 1:
            avg_key = (variant_id, "validation", fold_keys[0])

        # Refit evidence belongs to its native variant. A variant without a
        # refit report has no final train/test measurements to expose.
        final_test_key = first_key((variant_id,), "test", None)
        final_train_key = first_key((variant_id,), "final", None)
        is_final_owner = is_winner or len(cv_variant_ids) == 1 or (emit_all_refits and (final_train_key is not None or final_test_key is not None))

        # Each CV estimator can also predict the independent held-out test cohort.
        # Keep that measurement tied to its fold, never to the refitted estimator.
        for fold_id in fold_keys:
            fold_train = first_key((variant_id,), "train", fold_id)
            fold_test = first_key((variant_id,), "test", fold_id)
            fold_sources = {"train": fold_train, "val": (variant_id, "validation", fold_id), "test": fold_test}
            if fold_train is not None:
                add(
                    _legacy_fold_id(fold_id), "train", fold_sources,
                    row_config_name=variant_config_name, row_model_name=variant_model_name,
                    arrays=_row_arrays(variant_id, "train", fold_id),
                )
            add(
                _legacy_fold_id(fold_id), "val", fold_sources,
                row_config_name=variant_config_name, row_model_name=variant_model_name,
                arrays=_row_arrays(variant_id, "validation", fold_id),
            )
            if fold_test is not None:
                add(
                    _legacy_fold_id(fold_id), "test", fold_sources,
                    row_config_name=variant_config_name, row_model_name=variant_model_name,
                    arrays=_row_arrays(variant_id, "test", fold_id),
                )

        if macro_key is not None:
            add("macro", "val", {"val": macro_key}, row_config_name=variant_config_name, row_model_name=variant_model_name,
                val_purpose="model_selection", aggregations={"val": "unweighted_mean_of_partition_metrics"})

        if has_avg and avg_key is not None:
            # A selected native training outcome can retain its concrete
            # variant on validation averages while core-owned train/test
            # ensembles use the untagged winner identity. Both refer to
            # this winner; never borrow an untagged row for a loser.
            average_owners: tuple[Any, ...] = (avg_key[0], variant_id, None) if is_winner else (avg_key[0],)
            avg_train = first_key(average_owners, "train", "avg")
            avg_test = first_key(average_owners, "test", "avg")
            avg_sources = {"train": avg_train, "val": avg_key, "test": avg_test}
            oof_aggregation = "mean_prediction_per_sample" if task_type == "regression" else "oof_prediction_per_sample"
            avg_aggregations = {"train": "mean_prediction_per_training_sample", "val": oof_aggregation, "test": "mean_prediction_per_sample"}
            if avg_train is not None:
                add("avg", "train", avg_sources, row_config_name=variant_config_name, row_model_name=variant_model_name,
                    arrays=_row_arrays(variant_id, "train", "avg"), aggregations=avg_aggregations)
            add(
                "avg", "val", avg_sources,
                row_config_name=variant_config_name, row_model_name=variant_model_name,
                arrays=_row_arrays(variant_id, "validation", "avg"),
                aggregations=avg_aggregations,
            )
            if avg_test is not None:
                add("avg", "test", avg_sources, row_config_name=variant_config_name, row_model_name=variant_model_name,
                    arrays=_row_arrays(variant_id, "test", "avg"), aggregations=avg_aggregations)
            weighted_test = first_key(average_owners, "test", "w_avg")
            weighted_train = first_key(average_owners, "train", "w_avg")
            weighted_val = first_key(average_owners, "validation", "w_avg")
            weighted_aggregations = {
                "train": "validation_weighted_mean_prediction_per_training_sample",
                "val": oof_aggregation,
                "test": "validation_weighted_mean_prediction_per_sample",
            }
            if weighted_train is not None:
                add("w_avg", "train", {"train": weighted_train, "val": avg_key, "test": weighted_test}, row_config_name=variant_config_name, row_model_name=variant_model_name,
                    arrays=_row_arrays(variant_id, "train", "w_avg"), aggregations=weighted_aggregations)
            if weighted_val is not None or weighted_train is not None or weighted_test is not None:
                # When only train/test ensembles are weighted, the validation
                # row retains the native OOF block and score from `avg`.
                weighted_val_source = weighted_val if weighted_val is not None and by_key[weighted_val] else avg_key
                add("w_avg", "val", {"train": weighted_train, "val": weighted_val_source, "test": weighted_test}, row_config_name=variant_config_name, row_model_name=variant_model_name,
                    arrays=_row_arrays(variant_id, "validation", "w_avg") or _row_arrays(variant_id, "validation", "avg"),
                    aggregations={**weighted_aggregations, "val": "same_oof_as_avg"})
            if weighted_test is not None:
                add("w_avg", "test", {"val": avg_key, "test": weighted_test}, row_config_name=variant_config_name, row_model_name=variant_model_name,
                    arrays=_row_arrays(variant_id, "test", "w_avg"), aggregations=weighted_aggregations)

        # Preserve CV as selection evidence for REFIT ranking, explicitly
        # distinguished from measurements of the refitted estimator.
        if is_final_owner:
            refit_config_name = variant_config_name + refit_name_suffix if variant_config_name else variant_config_name
            final_sources = {"train": final_train_key, "val": avg_key, "test": final_test_key}
            # STRICT 2a-i/ii: the standalone-refit `(final, train)` row is filled from the WINNER's own
            # refit `(final, None)` PredictionBlock (refit predicting its own full train), and the
            # `(final, test)` row from its refit `(test, None)` PredictionBlock (the held-out test) — keyed
            # by `variant_id` (= the winner here), so the refit rows carry the winning variant's own values.
            if final_train_key is not None:
                add("final", "train", final_sources, row_config_name=refit_config_name, row_model_name=variant_model_name, refit_context="standalone", arrays=_row_arrays(variant_id, "final", None), val_purpose="model_selection")
            if final_test_key is not None:
                add("final", "test", final_sources, row_config_name=refit_config_name, row_model_name=variant_model_name, refit_context="standalone", arrays=_row_arrays(variant_id, "test", None), val_purpose="model_selection")

    run_result = RunResult(predictions=predictions, per_dataset={dataset_name: {"engine": "dag-ml"}})
    # Carry the RAW native ScoreSet (the canonical object this projection consumed — verbatim
    # `outcome["scores"]` for a single/native run, or the synthesized multi-variant ScoreSet
    # `_project_operator_sweep` built for an operator sweep) onto the result so the native-results
    # writer can persist it VERBATIM at the run_via_dagml seam (P3 Slice 2b-i). Every dag-ml run path
    # funnels through here, so this is the single capture point; it is in-memory metadata only and OFF
    # by default (the writer fires solely when native results are enabled), so a plain run is untouched.
    run_result._dagml_score_set = scores  # noqa: SLF001
    run_result._dagml_identity = identity
    # Carry the captured fitted REFIT estimators (P3 Slice 2c-i) onto the result so the native-results
    # writer can joblib-persist them as loadable model artifacts. ``outcome["refit_artifacts"]`` is the
    # list captured host-side from the in-process model store (empty for the subprocess mechanism, which
    # fits in a child process this one cannot reach). Mirrors the ``_dagml_score_set`` capture above:
    # in-memory metadata only, OFF by default (the writer fires solely when native results are enabled),
    # so a plain run is untouched.
    run_result._dagml_refit_artifacts = refit_artifacts or []  # noqa: SLF001
    # Keep the native NodeResult frames as an audit trail for controller-level
    # attestations such as process-local training losses. This is the same
    # in-memory-only posture as the ScoreSet/refit artifact captures above.
    run_result._dagml_node_results = _audit_node_results(results, results_by_variant)  # noqa: SLF001
    run_result._dagml_variant_frames = results_by_variant or None
    run_result._dagml_selected_variant_id = selected_variant_id
    return run_result


def _variant_cv_score(scores: dict[str, Any], metric: str) -> float:
    """The variant's cross-fold OOF ``metric`` — for SELECT, in the metric's OWN units / direction.

    Reads the REQUESTED ``metric`` (``balanced_accuracy`` for classification — legacy's default ranking
    metric, #60 — ``rmse`` for regression) — NOT a hardcoded ``rmse`` (which is absent / meaningless for a
    classification sweep, so every variant would tie NaN and the first would win regardless). dag-ml emits
    BOTH ``accuracy`` and ``balanced_accuracy`` on every classification report, so the requested key is
    present. The score is the cross-fold ``(validation, avg)`` report
    (the single concrete path emits exactly one, ``variant_id`` ``None``); when there is NO avg (a
    single-split splitter — KennardStone / SPXY ``n_splits=1`` — emits just the one validation fold), it
    falls back to that SOLE ``(validation, fold)`` report, so a no-avg sweep still ranks on a real CV
    score. Ambiguous or missing evidence cannot select a model.
    """
    validation = [report for report in scores["reports"] if report["partition"] == "validation"]
    sample = [report for report in validation if report.get("level", "sample") == "sample"]
    eligible = sample or validation
    aggregates = [report for report in eligible if report.get("fold_id") in ("macro", "avg")]
    candidates = aggregates or [report for report in eligible if report.get("fold_id") not in (None, "w_avg")]
    if len(candidates) != 1 or len({report.get("producer_node") for report in eligible}) != 1:
        raise ValueError("operator selection requires one validation aggregate or a single validation fold per producer")
    score = candidates[0]["metrics"].get(metric)
    if score is None or not np.isfinite(score):
        raise ValueError(f"operator selection requires finite validation {metric}")
    return float(score)


def _select_operator_candidate(scores: list[dict[str, Any]], metric: str) -> dict[str, Any]:
    """Rank comparable validation measurements in DAG-ML, breaking ties in expansion order."""
    import dag_ml

    width = len(str(len(scores)))
    return dag_ml.select_candidate(
        {"id": "select:operator", "evaluation_scope": "oof", "require_finite": True,
         "metric": {"name": metric, "objective": "maximize" if is_higher_better(metric) else "minimize"}},
        [{"candidate_id": str(index).zfill(width), "metrics": {metric: _variant_cv_score(score, metric)}}
         for index, score in enumerate(scores)],
    )


def _project_operator_sweep(
    variant_scores: list[tuple[dict[str, Any], str]],
    dataset_name: str,
    metric: str,
    task_type: str,
    is_classification: bool,
    variant_config_names: list[str],
    results_by_index: list[list[dict[str, Any]]] | None = None,
    identity: IdentityMap | None = None,
    refit_artifacts_by_index: list[list[dict[str, Any]]] | None = None,
    identities_by_index: list[IdentityMap] | None = None,
    selected_index: int | None = None,
    emit_all_refits: bool = False,
    numbers: list[int] | None = None,
) -> RunResult:
    """Project native results by expansion ID, preserving every candidate's own arrays and labels.

    A single-producer sweep carries only the selected REFIT. Checkpoint
    campaigns may explicitly preserve other fitted outputs as well.
    ``numbers`` are the positions of the variants in the recipe, when some failed.
    """
    scores_by_variant = [scores for scores, _ in variant_scores]
    model_names = [name for _, name in variant_scores]
    if selected_index is None:
        selected_index = int(_select_operator_candidate(scores_by_variant, metric)["selected_candidate_id"])
    winner_index = selected_index
    if winner_index not in range(len(scores_by_variant)):
        raise ValueError(f"selected variant index {winner_index} is outside the operator sweep")
    # Winner first, then the losers in expand order — the projection iterates / labels by variant_id, so
    # the order here only sets which reports lead, not the labels.
    ordered_indices = [winner_index] + [index for index in range(len(scores_by_variant)) if index != winner_index]

    combined_reports: list[dict[str, Any]] = []
    variant_config_map: dict[Any, str] = {}
    variant_model_map: dict[Any, str] = {}
    # Per-variant-TAG frames for the direct-block value fill (2a-ii): variant `index`'s own frames keyed
    # by the SAME tag we stamp its reports with, so a row reads its OWN variant's blocks (no leakage).
    results_by_variant: dict[Any, list[dict[str, Any]]] = {}
    identities_by_variant: dict[Any, IdentityMap] = {}
    for position, index in enumerate(ordered_indices):
        is_winner = position == 0
        variant_tag = "variant:base" if is_winner else f"variant:v{numbers[index] if numbers else index}"
        # Label this variant's rows with ITS expansion config_name + model_name (by the fold-level id the
        # projection keys on). The winner's `(final, None)` carries `variant:base`, so the winner's refit
        # rows resolve to the winner's config_name (+ `_refit`) and model_name too.
        if variant_config_names:
            variant_config_map[variant_tag] = variant_config_names[index]
        variant_model_map[variant_tag] = model_names[index]
        if results_by_index is not None:
            results_by_variant[variant_tag] = results_by_index[index]
        if identities_by_index is not None:
            identities_by_variant[variant_tag] = identities_by_index[index]
        for report in scores_by_variant[index].get("reports", []):
            partition, fold_id = report.get("partition"), report.get("fold_id")
            entry = dict(report)
            # Keep each producer's aggregates and raw blocks under its own variant tag.
            if is_winner:
                entry["variant_id"] = None if (partition == "validation" and fold_id == "avg") else variant_tag
            else:
                entry["variant_id"] = variant_tag
            combined_reports.append(entry)

    combined_scores = {**scores_by_variant[winner_index], "reports": combined_reports}
    result = _scores_to_run_result(
        combined_scores,
        dataset_name,
        model_names[winner_index],
        metric,
        task_type,
        variant_config_names=variant_config_map or None,
        variant_model_names=variant_model_map,
        results_by_variant=results_by_variant or None,
        identity=identity,
        identities_by_variant=identities_by_variant or None,
        refit_artifacts=refit_artifacts_by_index[winner_index] if refit_artifacts_by_index is not None else None,
        emit_all_refits=emit_all_refits,
    )
    # This projection assigned the owner's chosen candidate the base tag above.
    result._dagml_selected_variant_id = "variant:base"
    return result
