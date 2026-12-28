"""Feed falsified observations to the verifier and require the intended check to fail.

    python negative_controls.py <run-dir> [<verifier>]

This tests the verifier, not an SDK. It uses the standard library only. It
reads the observations of a finished run, applies one fault per control, and
runs `n4t-verify check`. A control passes when the verdict is `fail` and every
named check failed. The last controls do the same for `n4t-verify compare`.
`conformal.calibration_rows` and `retrain.only_excluded_rows_differ` test the
scenario data, not the host, so no observation can falsify them.
A scenario written `<id>@<host>` starts from the observation of that host, and
the others from the Python one.
"""

from __future__ import annotations

import copy
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

PACK = Path(__file__).resolve().parents[1]


def outcome(fit):
    return fit.get("training_outcome", fit)


def first_avg(fit):
    return next(b for b in outcome(fit)["oof_averages"] if b["predictions"]["fold_id"] == "avg")["predictions"]


def entries(fit, prefix):
    return [e for e in outcome(fit)["training_influence"]["entries"] if e["scope_id"].startswith(prefix)]


def bump(values, index, delta):
    if isinstance(values[index], list):
        values[index][0] += delta
    else:
        values[index] += delta


def c_oof(o):
    bump(first_avg(o["fit"])["values"], 0, 1e-9)


def c_test_row(o):
    entries(o["fit"], "fit_cv:")[0]["physical_sample_ids"].append("s13")


def c_other_fold(o):
    fit_cv = entries(o["fit"], "fit_cv:")
    held = set(fit_cv[0]["physical_sample_ids"])
    extra = next(i for e in fit_cv[1:] for i in e["physical_sample_ids"] if i not in held)
    fit_cv[0]["physical_sample_ids"].append(extra)


def c_drop_row(o):
    entries(o["fit"], "fit_cv:")[0]["physical_sample_ids"].pop()


def c_reverse_replay(o):
    block = o["replay"]["outputs"][0]["predictions"][0]
    block["sample_ids"].reverse()
    block["values"].reverse()


def c_penalty(o):
    outcome(o["fit"])["parameter_patches"][0]["value"] = 16.0


def c_trial(index, field, value):
    def fault(o):
        outcome(o["fit"])["variant_records"][index][field] = value

    return fault


def c_trial_value(o):
    outcome(o["fit"])["variant_records"][6]["choices"][-1]["params"]["alpha"] = 8.0


def c_best_trial(o):
    outcome(o["fit"])["diagnostics"]["tuning"]["best_trial"] = 14


def c_swap_ranked(o):
    ranked = next(iter(outcome(o["fit"])["execution_bundle"]["selections"].values()))["ranked_candidates"]
    ranked[0]["score"], ranked[1]["score"] = ranked[1]["score"], ranked[0]["score"]


def c_phase(o):
    o["replay"]["phase"] = "FIT"


def c_refusal(o):
    o.update(status="refused", message="injected refusal", fit=None, replay=None)


def c_split_order(o):
    ids = o["fit"]["identities"]["training_sample_ids"]
    ids[0], ids[1] = ids[1], ids[0]


def c_winner(o):
    fit = o["fit"]
    fit["selected"] = copy.deepcopy(fit["variants"][0])
    fit["variants"][2]["predictions"][0] += 1e-6


def c_rotate_ids(o):
    ids = o["fit"]["identities"]["sample_ids"]
    ids.append(ids.pop(0))


def c_targets(o):
    o["fit"]["targets"][0] += 1e-6


def c_splitter(o):
    o["fit"]["splitter"].pop("distance_prefix_length")


def c_meta_oof(o):
    block = next(
        b["predictions"]
        for b in outcome(o["fit"])["oof_averages"]
        if b["predictions"]["fold_id"] == "avg" and b["predictions"]["producer_node"] == "model:ridge"
    )
    bump(block["values"], 0, 1e-9)


def final_block(result):
    return result["outputs"][0]["predictions"][0]


def c_final(o):
    bump(final_block(outcome(o["fit"]))["values"], 0, 1e-9)


def c_group_ids(o):
    entry = entries(o["fit"], "refit:")[0]
    entry["group_ids"] = entry["group_ids"][1:]


def c_positional_folds(o):
    # Swap one row between the two fold fits.
    fits = entries(o["fit"], "fit_cv:")
    first = fits[0]
    second = next(fit for fit in fits if fit["scope_id"] != first["scope_id"])
    a, b = first["physical_sample_ids"][0], second["physical_sample_ids"][0]
    first["physical_sample_ids"][0], second["physical_sample_ids"][0] = b, a


def c_scale_patch(o):
    params = outcome(o["fit"])["variant_records"][0]["choices"][-1]["params"]
    params["scale_x"] = not params["scale_x"]


def c_retrain_oof(o):
    bump(first_avg(o["retrain"])["values"], 0, 1e-12)


def c_retrain_influence(o):
    outcome(o["retrain"])["training_influence"]["entries"][0]["physical_sample_ids"].pop()


def c_wrong_refusal(o):
    o["message"] = "some other refusal"


def c_band(o):
    o["fit"]["prediction"]["results"][0]["cells"][0][0]["lower"] += 1e-9


def c_radius(o):
    o["fit"]["calibration"]["calibrators"][0]["[]"]["radii"][1]["value"] += 1e-9


def c_interval_score(o):
    o["fit"]["metrics"]["results"][0]["row_metrics"]["mean_interval_score"] += 1e-9


def c_reversed_accepted(o):
    o["fit"]["reversed_truth_refusal"] = "accepted"


def c_unbounded_as_finite(o):
    cells = o["fit"]["prediction"]["results"][1]["cells"]
    cells[0][0] = {"status": "finite", "lower": -1e300, "upper": 1e300}


def c_oof_emptied(o):
    first_avg(o["fit"])["values"] = []


def c_oof_truncated(o):
    block = first_avg(o["fit"])
    block["values"] = block["values"][:1]


def c_node_oof_emptied(o):
    for block in outcome(o["fit"])["oof_averages"]:
        block["predictions"]["values"] = []


def c_final_emptied(o):
    final_block(outcome(o["fit"]))["values"] = []


def c_retrain_copy(o):
    o["retrain"] = json.loads(json.dumps(o["fit"]))


def c_no_refit_record(o):
    influence = outcome(o["fit"])["training_influence"]
    influence["entries"] = [e for e in influence["entries"] if not e["scope_id"].startswith("refit:")]


# ---- registry, structural and multimodal checks


def target(o, index, key="fit"):
    return o[key]["target_models"][index]["model"]["training_outcome"]


def average(result):
    return next(b for b in result["oof_averages"] if b["predictions"]["fold_id"] == "avg")


def selection(result):
    return next(iter(result["execution_bundle"]["selections"].values()))


def lineage(result, kind):
    return next(e for e in result["lineage"] if (e.get("fit_observation") or {}).get("kind") == kind)


def model_fit(result):
    return next(e for e in result["lineage"] if "native_fit_rows" in e["metrics"])


def c_unmask_label(o):
    truth = average(target(o, 0))["y_true"]
    truth["validity_masks"][truth["validity_masks"].index([False])] = [True]


def c_foreign_label(o):
    average(outcome(o["fit"]))["y_true"]["values"][0][0] += 1e-9


def c_target_order(o):
    o["fit"]["target_models"].reverse()


def c_target_replay(o):
    o["replay"]["target_results"].reverse()


def c_target_winner(o):
    target(o, 1)["parameter_patches"][0]["value"] = 0.1


def c_masked_rows_fitted(o):
    metrics = model_fit(target(o, 0))["metrics"]
    metrics["native_observed_target_rows"] = metrics["native_fit_rows"]


def c_target_origin_split(o):
    entries = target(o, 0)["training_influence"]["entries"]
    entries[0]["group_ids"] = entries[0]["group_ids"][:-1]


def c_retrained_target(o):
    average(target(o, 1, "retrain"))["predictions"]["values"][0][0] += 1e-12


def c_report_metric(name):
    def apply(o):
        result = outcome(o["fit"])
        for report in result["score_set"]["reports"]:
            if report["partition"] == "validation" and report["fold_id"] == "avg":
                report["metrics"][name] += 1e-6
    return apply


def c_selected_score(o):
    selection(outcome(o["fit"]))["selected_score"] += 1e-6


def c_wrong_class(o):
    values = average(outcome(o["fit"]))["predictions"]["values"]
    values[0][0] = next(v[0] for v in values if v != values[0])


def c_probability_columns(o):
    # Columns renamed without moving the values: the classic class-order defect.
    average(outcome(o["fit"]))["classification_probabilities"]["class_labels"].reverse()


def c_probability_swap(o):
    for row in average(outcome(o["fit"]))["classification_probabilities"]["values"]:
        row.reverse()


def c_replay_columns(o):
    o["replay"]["classification_probabilities"][0]["class_labels"].reverse()


def c_names(order):
    """The class names of the model and of the answer in another order, the numbers kept."""
    def apply(o):
        names = outcome(o["fit"])["outputs"][0]["binding"]["class_labels"]
        names[0] = [names[0][i] for i in order]
        o["replay"]["class_labels"] = names[0]
        values = o["replay"]["outputs"][0]["predictions"][0]["values"]
        o["replay"]["labels"] = [names[0][int(v[0])] for v in values]
    return apply


def c_test_name(o):
    o["replay"]["class_labels"].insert(0, "Aaa")


def c_replay_rows(o):
    values = o["replay"]["classification_probabilities"][0]["values"]
    values[0], values[1] = values[1], values[0]


def c_replay_probabilities_missing(o):
    del o["replay"]["classification_probabilities"]


def c_probability_value(o):
    row = average(outcome(o["fit"]))["classification_probabilities"]["values"][0]
    row[0] += 1e-6


def c_fold_membership(o):
    folds = outcome(o["fit"])["effective_plan"]["fold_set"]["folds"]
    a, b = folds[0]["validation_sample_ids"], folds[1]["validation_sample_ids"]
    a[0], b[0] = b[0], a[0]


def c_unit_score_by_row(o):
    # The report of the units gives the score of the rows, where a unit of four rows counts four times.
    reports = [r for r in outcome(o["fit"])["score_set"]["reports"] if r["partition"] == "validation" and r["fold_id"] == "avg"]
    by_row = {r["variant_id"]: r["metrics"] for r in reports if r["level"] == "sample"}
    for report in reports:
        report["metrics"] = by_row[report["variant_id"]]


def c_unit_separated(o):
    # A consistent exchange of two rows: only the unit labels show the leak.
    folds = outcome(o["fit"])["effective_plan"]["fold_set"]["folds"][:2]
    pair = [fold["validation_sample_ids"][0] for fold in folds]
    for fold, own, other in zip(folds, pair, reversed(pair), strict=True):
        fold["validation_sample_ids"] = [other if s == own else s for s in fold["validation_sample_ids"]]
        fold["train_sample_ids"] = [own if s == other else s for s in fold["train_sample_ids"]]


def c_holdout_refit(o):
    # Refit on every row although a holdout refits on its training rows only.
    held = outcome(o["fit"])["effective_plan"]["fold_set"]["folds"][0]["validation_sample_ids"]
    entries(o["fit"], "refit:")[0]["physical_sample_ids"].extend(held)


def c_filter_row(o):
    lineage(outcome(o["fit"]), "sample_filter")["fit_observation"]["removed_sample_ids"].pop()


def c_filter_ignored(o):
    metrics = model_fit(outcome(o["fit"]))["metrics"]
    metrics["native_fit_rows"] += 1
    metrics["native_observed_target_rows"] += 1


def c_generated(o):
    lineage(outcome(o["fit"]), "sample_augmentation")["fit_observation"]["generated_count"] -= 1


def c_other_origin(o):
    origins = lineage(outcome(o["fit"]), "sample_augmentation")["fit_observation"]["origins"]
    origins[0] = next(i for i in origins if i != origins[0])


def c_fit_missing(o):
    result = outcome(o["fit"])
    result["lineage"] = [e for e in result["lineage"] if e["phase"] != "REFIT"]


def c_tie_repeated(o):
    # One of two tied candidates is listed twice; the scores do not show it.
    first, second = selection(outcome(o["fit"]))["ranked_candidates"][:2]
    second["candidate_id"] = first["candidate_id"]


def c_not_first(o):
    chosen = selection(outcome(o["fit"]))
    chosen["selected_candidate_id"] = chosen["ranked_candidates"][1]["candidate_id"]


def c_duplicate_dropped(o):
    ranked = selection(outcome(o["fit"]))["ranked_candidates"]
    ranked.pop(1)
    for rank, candidate in enumerate(ranked, 1):
        candidate["rank"] = rank


def c_id_as_number(o):
    # What a host that reads IDs as doubles would return.
    block = o["replay"]["outputs"][0]["predictions"][0]
    block["sample_ids"][0] = "9007199254740992"


def c_swap_targets(o):
    for row in o["replay"]["outputs"][0]["predictions"][0]["values"]:
        row.reverse()


def c_second_target(o):
    average(outcome(o["fit"]))["predictions"]["values"][0][1] += 1e-6


def c_accuracy(o):
    o["fit"]["variants"][0]["accuracy"] -= 0.05


def c_accuracy_rule(o):
    o["fit"]["owner"]["decision"]["objective"] = "minimize"


def c_empty_run(o):
    o.update(status="ok", message="", fit={}, replay=None)


def c_other_scenario(o):
    o["scenario"] = "portable.pls.range_sweep"


def c_no_entries(o):
    outcome(o["fit"])["training_influence"]["entries"] = []


def c_oof_row_missing(o):
    block = average(outcome(o["fit"]))
    for rows in (block["predictions"]["unit_ids"], block["predictions"]["values"]):
        rows.pop()


def c_final_row_missing(o):
    block = final_block(outcome(o["fit"]))
    block["sample_ids"].pop()
    block["values"].pop()


def c_selection_field(name, value):
    def apply(o):
        selection(outcome(o["fit"]))[name] = value
    return apply


def c_refit_failed(o):
    outcome(o["retrain"])["refit"]["status"] = "failed"


def c_retrain_output(o):
    outcome(o["retrain"])["outputs"][0]["binding"]["target_names"] = ["other"]


def c_conformal_rows(o):
    # Rows sorted by sample ID instead of the order of the query.
    o["fit"]["prediction"]["sample_ids"].sort()


def c_conformal_reversed(o):
    o["fit"]["prediction"]["sample_ids"].reverse()


def c_conformal_point(o):
    values = o["fit"]["prediction"]["predictions"]
    values[0] = [values[0][0] + 1e-6] if isinstance(values[0], list) else values[0] + 1e-6


def c_scan_radius(o):
    # The radius that ten independent scans give at coverage 0.5.
    for row, value in zip(o["replay"]["results"][0]["cells"], o["replay"]["predictions"], strict=True):
        row[0]["lower"], row[0]["upper"] = value[0] - 1, value[0] + 1


def c_scan_coverage(o):
    # 3 of the 6 new scans are covered, and 1 of the 3 new samples.
    o["replay"]["results"][0].update(n_covered_units=3, n_units=6, unit_coverage=0.5)


def c_shared_unit_joined(o):
    # A plot of two seasons counted once, and lost in both when one season misses it.
    o["replay"]["results"][0].update(n_covered_units=0, n_units=2, unit_coverage=0.0)


def c_group_coverage_missing(o):
    o["replay"]["results"][0]["groups"].popitem()


def c_result_missing(o):
    o["replay"]["results"].pop()


def c_overlap_forgotten(o):
    o["replay"]["guarantee"] = "active"


def c_warning_lost(o):
    o["fit"]["warnings"] = []


def c_top_class_alone(o):
    for row in o["replay"]["results"][0]["sets"]:
        row[:] = [kept and not any(row[:i]) for i, kept in enumerate(row)]


def c_workspace_winner(o):
    o["fit"]["corn1000"] = o["fit"]["corn0.1"]


def c_workspace_score(o):
    o["replay"]["python"]["results"]["score_set"]["reports"][0]["metrics"]["rmse"] += 1e-9


def c_workspace_prediction(o):
    o["replay"]["python"]["results"]["predictions"][0]["y_pred"].reverse()


def c_workspace_recipe(o):
    # The order of two steps is part of a recipe.
    o["replay"]["python"]["recipe"]["pipeline"]["dsl"].reverse()


def c_workspace_failed_run(o):
    o["replay"]["python"]["catalog"]["failed_runs"] = [{"run_id": "run:1", "error": "stopped"}]


def c_components(o):
    o["fit"]["variants"][0]["n_components"] += 1


def c_evaluation(o):
    o["fit"]["evaluation"]["independent_test"] = True


def c_fold_dropped(o):
    o["fit"]["folds"].pop()


def c_fold_row(o):
    # A row of the training side reported as validated.
    first, second = o["fit"]["folds"][:2]
    first["sample_ids"][0] = second["sample_ids"][0]


def c_fold_value(o):
    o["fit"]["folds"][3]["values"][0] += 1e-9


def c_average_of_unvalidated_row(o):
    o["fit"]["average"]["sample_ids"].append("s14")
    o["fit"]["average"]["values"].append(0.0)


def c_last_visit(o):
    # The last visit overwrites the earlier ones instead of being averaged.
    last = {i: v for f in o["fit"]["folds"] for i, v in zip(f["sample_ids"], f["values"])}
    average = o["fit"]["average"]
    average["values"] = [last[i] for i in average["sample_ids"]]


def c_other_score(name):
    def apply(o):
        o["fit"]["rmse"] = json.loads((PACK / "scenarios/anchors" / f"{o['scenario']}.json").read_text())["other_scores"][name]
    return apply


def c_base_alone(o):
    base, *_, last = [b["predictions"] for b in outcome(o["fit"])["oof_averages"] if b["predictions"]["fold_id"] == "avg"]
    values = dict(zip((unit["id"] for unit in base["unit_ids"]), base["values"], strict=True))
    last["values"] = [values[unit["id"]] for unit in last["unit_ids"]]


def c_refit_value(o):
    o["replay"]["values"][0] += 1e-9


def stored(o):
    return json.loads((PACK / "scenarios/anchors" / f"{o['scenario']}.json").read_text())


def c_other_replay(name):
    def apply(o):
        o["replay"]["values"] = list(stored(o)["other_replays"][name].values())
    return apply


def c_refit_value_single(o):
    o["replay"]["values"][0] += 1e-4


def c_removed_pair_ranked(o):
    ranked = selection(outcome(o["fit"]))["ranked_candidates"]
    ranked.append({**ranked[-1], "candidate_id": "removed", "score": 15.773, "rank": len(ranked) + 1})


def c_pipeline_not_expanded(o):
    selection(outcome(o["fit"]))["ranked_candidates"].pop()


def c_other_pipeline(o):
    fit = outcome(o["fit"])
    other = next(b for b in fit["variant_oof_averages"][0]["oof_averages"] if b["predictions"]["fold_id"] == "avg")
    mine = next(b for b in fit["oof_averages"] if b["predictions"]["fold_id"] == "avg")
    mine["predictions"]["values"] = other["predictions"]["values"]


def c_rows_without_source_dropped(o):
    block = o["replay"]["target_results"][0]["replay"]["outputs"][0]["predictions"][0]
    block["values"] = [[v] for v in stored(o)["other_replays"]["rows_without_the_source_dropped"]]


def c_average_missing(o):
    o["fit"]["average"] = None
    o["fit"]["rmse"] = None


def listed(o):
    return json.loads((PACK / "scenarios/anchors" / f"{o['scenario'].removeprefix('native.')}.json").read_text())


def c_listed_last_visit(o):
    # The last visit overwrites the earlier ones instead of being averaged.
    last = {i: v for fold in listed(o)["folds"].values() for i, v in fold.items()}
    average = first_avg(o["fit"])
    average["values"] = [[last[unit["id"]]] for unit in average["unit_ids"]]


def c_listed_score(name):
    def apply(o):
        selection(outcome(o["fit"]))["ranked_candidates"][0]["score"] = listed(o)["other_scores"][name]
    return apply


def c_listed_unvisited(o):
    # Row s14 is trained on but never validated.
    average = first_avg(o["fit"])
    average["unit_ids"].append({"level": "sample", "id": "s14"})
    average["values"].append([0.0])


def c_listed_refit_row(o):
    anchor = listed(o)
    entries(o["fit"], "refit:")[0]["physical_sample_ids"].append("s02")
    o["replay"]["outputs"][0]["predictions"][0]["values"] = [[v] for v in anchor["other_replays"]["every_row"].values()]


def c_winners_exchanged(o):
    first, second = outcome(o["fit"])["fold_searches"][:2]
    first["params"], second["params"] = second["params"], first["params"]


def c_one_common_search(o):
    # The search on the outer folds gives the parameters of every fold, and its score.
    result = outcome(o["fit"])
    *folds, final = result["fold_searches"]
    for search in folds:
        search.update({key: final[key] for key in ("params", "score", "trials")})
    selection(result)["ranked_candidates"][0]["score"] = stored(o)["other_scores"]["one_search_on_the_outer_folds"]


def c_search_missing(o):
    outcome(o["fit"])["fold_searches"].pop()


def c_inner_score(o):
    search = outcome(o["fit"])["fold_searches"][1]
    search["score"] += 1e-9
    search["trials"][0]["score"] += 1e-9


def c_word_column_lost(o):
    source = o["fit"]["dataset"]["dataset"]["sources"][0]
    source["feature_names"].pop(0)
    source["array"]["values"] = [row[1:] for row in source["array"]["values"]]
    o["fit"]["warnings"].pop()


def c_targets_exchanged(o):
    values = o["fit"]["dataset"]["dataset"]["y"]["values"]
    values[0], values[1] = values[1], values[0]


def c_columns_of_the_other_source(o):
    o["fit"]["steps"][1]["reads"]["columns"] = 20


def c_names_lost(o):
    o["fit"]["dataset"]["dataset"]["metadata"] = {}


def c_no_warning(o):
    outcome(o["fit"])["warnings"].pop(0)


def c_read_columns(o):
    # The MATLAB matrix is read by rows: the values of the two test rows are mixed.
    rows = o["dataset"]["dataset"]["sources"][0]["array"]["values"]
    a, b = rows[-2:]
    rows[-2:] = [[a[0], a[2], b[1]], [a[1], b[0], b[2]]]


def c_read_target(o):
    values = o["dataset"]["dataset"]["y"]["values"]
    values[-1] = math.nextafter(values[-1], 0)


CONTROLS = [
    ("native.ridge.candidates", "OOF value + 1e-9", c_oof, ["oof.values_by_id"]),
    ("native.ridge.candidates", "Test row s13 added to a fold fit", c_test_row, ["fit_scope.no_excluded_rows"]),
    ("native.ridge.candidates", "Row of another fold added to a fold fit", c_other_fold, ["fit_scope.fold_population"]),
    ("native.ridge.candidates", "Row dropped from a fold fit", c_drop_row, ["fit_scope.fold_population"]),
    ("native.ridge.candidates", "Replay order reversed", c_reverse_replay, ["replay.ordered_ids", "replay.values"]),
    ("native.ridge.candidates", "Wrong selected penalty", c_penalty, ["selection.selected_patch.alpha"]),
    ("native.ridge.candidates", "Ranked scores swapped", c_swap_ranked, ["selection.ranked_scores"]),
    ("native.ridge.candidates", "Replay phase FIT", c_phase, ["replay.phase_predict"]),
    ("native.ridge.candidates", "Unexpected refusal", c_refusal, ["outcome.run"]),
    ("portable.pls.range_sweep", "Portable split order changed", c_split_order, ["split.train"]),
    ("portable.pls.range_sweep", "Wrong winner, prediction + 1e-6", c_winner, ["selection.winner", "variants[2].values"]),
    ("portable.ks.snv_ks_scaler_pls3", "Declared IDs rotated", c_rotate_ids, ["identities.sample_ids", "split.train"]),
    ("portable.ks.snv_ks_scaler_pls3_validation_labels", "Validation target + 1e-6", c_targets, ["split.targets"]),
    ("portable.ks.snv_ks_pls10", "Split geometry prefix dropped", c_splitter, ["portable.splitter"]),
    ("native.stack.moment_ridge.oof", "Meta-model OOF + 1e-9", c_meta_oof, ["oof_by_node.model:ridge"]),
    ("native.stack.retained_test_labels", "Final refit output + 1e-9", c_final, ["final.values_by_id"]),
    ("native.weighted_pls.origin_fallback", "Refit origin list truncated", c_group_ids, ["fit_scope.group_ids"]),
    ("native.tune.pls_r2", "One row in the other default fold", c_positional_folds, ["fit_scope.fold_population"]),
    ("native.tune.pls_r2", "Pooled R² reported as a trial score", c_trial(0, "score", 0.9486783985607619), ["search.scores"]),
    ("native.tune.pls_r2", "Selected scale flipped", c_scale_patch, ["search.proposals"]),
    ("native.stack.retrain_excluded_rows", "Retrained OOF + 1e-12", c_retrain_oof, ["retrain.invariant.oof_averages"]),
    ("native.stack.retrain_excluded_rows", "Retrained fit record drops a row", c_retrain_influence, ["retrain.invariant.training_influence"]),
    ("native.weighted_pls.negative_weight", "Refusal for another reason", c_wrong_refusal, ["refusal.message"]),
    ("native.conformal.split_ordered", "Interval lower bound - 1e-9 shifted", c_band, ["conformal.band[0.6]"]),
    ("native.conformal.split_ordered", "Calibration radius + 1e-9", c_radius, ["conformal.quantile[0.8]"]),
    ("native.conformal.split_permuted", "Winkler score + 1e-9", c_interval_score, ["conformal.metrics[0.6]"]),
    ("native.conformal.split_permuted", "Reversed truth IDs accepted", c_reversed_accepted, ["conformal.reversed_truth_refused"]),
    ("native.conformal.small_sample_mixed", "Unbounded cell reported finite", c_unbounded_as_finite, ["conformal.band[0.999]"]),
    ("native.ridge.candidates", "OOF values emptied", c_oof_emptied, ["oof.values_by_id"]),
    ("native.ridge.candidates", "OOF values truncated to one", c_oof_truncated, ["oof.values_by_id"]),
    ("native.stack.moment_ridge.oof", "Every node's OOF values emptied", c_node_oof_emptied, ["oof_by_node.model:ridge"]),
    ("native.weighted_pls.identity", "Final refit values emptied", c_final_emptied, ["final.values_by_id"]),
    ("native.stack.retrain_excluded_rows", "Retrain returns the first fit", c_retrain_copy, ["retrain.reads_new_data"]),
    ("native.ridge.candidates", "Refit training rows not recorded", c_no_refit_record, ["fit_scope.refit_recorded"]),
    ("native.multimodal.ragged", "Masked label reported as observed", c_unmask_label, ["protein/oof.declared_labels"]),
    ("native.multimodal.ragged", "Targets returned in another order", c_target_order, ["targets.declared_order", "protein/oof.values_by_id"]),
    ("native.multimodal.ragged", "Replayed targets swapped", c_target_replay, ["protein/replay.target", "moisture/replay.values"]),
    ("native.multimodal.ragged", "Masked rows counted as observed", c_masked_rows_fitted, ["protein/fit_rows.model"]),
    ("native.multimodal.target_refit", "Second target refitted with the first target's penalty", c_target_winner, ["moisture/selection.selected_patch.alpha"]),
    ("native.multimodal.target_refit", "Specimen missing from a fit record", c_target_origin_split, ["protein/fit_scope.group_ids"]),
    ("native.multimodal.retrain_test_rows", "Retrained OOF of one target + 1e-12", c_retrained_target, ["moisture/retrain.invariant.oof_averages"]),
    ("native.registry.snv_pls", "Scored label differs from the declared one", c_foreign_label, ["oof.declared_labels"]),
    ("native.registry.snv_pls", "Reported RMSE + 1e-6", c_report_metric("rmse"), ["scores.rmse"]),
    ("native.registry.snv_pls", "Selected score + 1e-6", c_selected_score, ["scores.selected"]),
    ("native.registry.multi_target_pls", "Second response of one OOF row + 1e-6", c_second_target, ["oof.values_by_id", "scores.rmse:protein"]),
    ("native.registry.multi_target_pls", "Responses swapped in the replay", c_swap_targets, ["replay.values"]),
    ("native.classification.pls_logistic", "One OOF label changed", c_wrong_class, ["oof.values_by_id", "scores.accuracy", "probabilities.argmax_is_label"]),
    ("native.classification.pls_logistic", "Reported balanced accuracy + 1e-6", c_report_metric("balanced_accuracy"), ["scores.balanced_accuracy"]),
    ("native.classification.pls_logistic", "Reported weighted F1 + 1e-6", c_report_metric("f1"), ["scores.f1"]),
    ("native.classification.pls_logistic", "Class labels of the probability columns reversed", c_probability_columns, ["probabilities.class_labels", "probabilities.argmax_is_label"]),
    ("native.classification.pls_logistic", "Probability columns reversed under the same labels", c_probability_swap, ["probabilities.argmax_is_label", "probabilities.values_by_id"]),
    ("native.classification.pls_logistic", "Class labels of the replayed columns reversed", c_replay_columns, ["replay.probabilities.class_labels", "replay.probabilities.argmax_is_label"]),
    ("native.classification.text_classes", "Class names in order of appearance", c_names([2, 0, 1]), ["names.model", "names.replay_columns", "names.replay_labels"]),
    ("native.classification.text_classes", "Two class names exchanged", c_names([0, 2, 1]), ["names.model", "names.replay_columns"]),
    ("native.classification.text_classes", "Probability columns reversed under the same names", c_probability_swap, ["probabilities.argmax_is_label", "probabilities.values_by_id"]),
    ("native.classification.text_classes.numbers", "Class names in the order of their numbers", c_names([0, 2, 1]), ["names.model"]),
    ("native.classification.text_classes.test_only", "Name of a test row among the classes", c_test_name, ["names.replay_columns"]),
    ("native.classification.pls_logistic", "Two replayed probability rows exchanged", c_replay_rows, ["replay.probabilities.argmax_is_label", "replay.probabilities.values_by_id"]),
    ("native.classification.pls_logistic", "Replay without probabilities", c_replay_probabilities_missing, ["replay.probabilities.simplex", "replay.probabilities.values_by_id"]),
    ("native.classification.pls_logistic", "Probability + 1e-6", c_probability_value, ["probabilities.simplex", "probabilities.values_by_id"]),
    ("native.groups.hidden_units_declared_folds", "Scores by row", c_unit_score_by_row, ["scores.rmse"]),
    ("native.groups.hidden_units_declared_folds", "Two rows of different units exchanged between folds", c_unit_separated, ["fit_scope.recorded_folds", "fit_scope.groups_not_split"]),
    ("native.splitter.spxy_group_fold", "Recorded fold membership swapped between two folds", c_fold_membership, ["fit_scope.recorded_folds", "fit_scope.groups_not_split"]),
    ("native.splitter.kennard_stone", "Holdout refitted on every row", c_holdout_refit, ["fit_scope.refit_population"]),
    ("native.registry.exclude_y", "Filter removal missing one row", c_filter_row, ["fit_rows.removed"]),
    ("native.registry.exclude_y", "Excluded row fitted anyway", c_filter_ignored, ["fit_rows.model"]),
    ("native.registry.augment_append", "One generated row fewer", c_generated, ["fit_rows.generated"]),
    ("native.augmentation.all_in_turn", "Copy of another original", c_other_origin, ["fit_rows.generated"]),
    ("native.registry.augment_append", "No refit in the lineage", c_fit_missing, ["fit_rows.every_fit_recorded"]),
    ("native.structural.tied_candidates", "One tied candidate listed twice", c_tie_repeated, ["selection.ranking_rule"]),
    ("native.structural.tied_candidates", "Second-ranked candidate selected", c_not_first, ["selection.first_ranked_wins"]),
    ("native.registry.grid_duplicates", "One duplicate dropped from the ranking", c_duplicate_dropped, ["selection.ranked_scores"]),
    ("native.structural.numeric_like_ids", "2^53 + 1 returned as 2^53", c_id_as_number, ["replay.ordered_ids"]),
    ("portable.registry.sparse_pls_da", "Accuracy - 0.05", c_accuracy, ["variants[0].values"]),
    ("portable.registry.sparse_pls_da", "Accuracy minimized", c_accuracy_rule, ["selection.rule"]),
    ("native.structural.duplicate_ids_refused", "Duplicate IDs accepted", c_empty_run, ["refusal.message"]),
    ("native.structural.repeated_visits", "Average of two visits + 1e-9", c_oof, ["oof.values_by_id"]),
    ("native.repeated_cv.two_repeats", "Last visit kept instead of the average", c_listed_last_visit, ["oof.values_by_id"]),
    ("native.repeated_cv.two_repeats", "Score over the pooled visits", c_listed_score("pooled_visits"), ["selection.ranked_scores"]),
    ("native.repeated_cv.unequal_visits", "Score as the mean of the fold scores", c_listed_score("mean_of_folds"), ["selection.ranked_scores"]),
    ("native.repeated_cv.unequal_visits", "Average given for a row never validated", c_listed_unvisited, ["oof.covers_training_population", "oof.values_by_id"]),
    ("native.repeated_cv.row_outside_folds", "Refit on the row that no fold names", c_listed_refit_row, ["fit_scope.no_excluded_rows", "replay.values"]),
    ("native.repeated_cv.row_outside_folds", "No warning for the row that no fold names", c_no_warning, ["outcome.warnings"]),
    ("native.repeated_cv.overlap_refused", "Fold that trains on a validation row accepted", c_empty_run, ["refusal.message"]),
    ("native.repeated_cv.folds_twice_refused", "Fold list and fold labels accepted together", c_empty_run, ["refusal.message"]),
    ("native.ridge.candidates", "Observation of another scenario", c_other_scenario, ["observation.scenario"]),
    ("native.ridge.candidates", "No fit record", c_no_entries, ["fit_scope.entries"]),
    ("native.ridge.candidates", "One averaged OOF row missing", c_oof_row_missing, ["oof.covers_training_population"]),
    ("native.stack.moment_ridge.oof", "One final output row missing", c_final_row_missing, ["final.covers_its_partition"]),
    ("native.ridge.candidates", "Selection on another metric", c_selection_field("metric_name", "mae"), ["selection.metric"]),
    ("native.ridge.candidates", "Selection objective inverted", c_selection_field("objective", "maximize"), ["selection.objective"]),
    ("native.ridge.candidates", "Selection on another scope", c_selection_field("evaluation_scope", "refit"), ["selection.scope"]),
    ("native.stack.retrain_excluded_rows", "Retrain refit failed", c_refit_failed, ["retrain.refit_completed"]),
    ("native.stack.retrain_excluded_rows", "Retrained output names another target", c_retrain_output, ["retrain.invariant.outputs"]),
    ("native.conformal.split_ordered", "Calibrated rows sorted by sample ID", c_conformal_rows, ["conformal.prediction_ids"]),
    ("native.conformal.split_ordered", "Point prediction + 1e-6", c_conformal_point, ["conformal.points"]),
    ("native.conformal.split_ordered@node", "Declared order of the rows not kept", c_conformal_reversed, ["conformal.prediction_ids"]),
    ("native.conformal.split_ordered@node", "Point prediction of the sorted rows + 1e-6", c_conformal_point, ["conformal.points"]),
    ("portable.pls.range_sweep", "Another component count reported", c_components, ["variants[0].n_components"]),
    ("portable.ks.snv_ks_pls10", "Selection rows reported as an independent test", c_evaluation, ["portable.evaluation"]),
    ("repeated_cv.two_repeats", "Last fold of the second repeat missing", c_fold_dropped, ["folds.declared", "average.mean_of_visits"]),
    ("repeated_cv.two_repeats", "Training row reported as validated", c_fold_row, ["folds.validation_rows", "folds.values_by_id"]),
    ("repeated_cv.two_repeats", "One visit + 1e-9", c_fold_value, ["folds.values_by_id"]),
    ("repeated_cv.two_repeats", "Last visit kept instead of the average", c_last_visit, ["average.mean_of_visits", "average.values_by_id"]),
    ("repeated_cv.two_repeats", "Score over the pooled visits", c_other_score("pooled_visits"), ["score.rmse_of_averages"]),
    ("repeated_cv.unequal_visits", "Score as the mean of the fold scores", c_other_score("mean_of_folds"), ["score.rmse_of_averages"]),
    ("repeated_cv.unequal_visits", "Average given for a row never validated", c_average_of_unvalidated_row, ["average.validated_rows_only", "average.values_by_id"]),
    ("repeated_cv.unequal_visits", "Refit prediction + 1e-9", c_refit_value, ["replay.refit_on_every_row"]),
    ("repeated_cv.overlap", "Fold that trains on a validation row accepted", c_empty_run, ["refusal.message"]),
    ("repeated_cv.two_repeats@node", "No average over the visits", c_average_missing, ["average.validated_rows_only", "score.rmse_of_averages"]),
    ("repeated_cv.two_repeats@rust", "Last visit kept instead of the average", c_last_visit, ["average.mean_of_visits", "average.values_by_id"]),
    ("repeated_cv.row_outside_folds", "Refit on the row that no fold names", c_other_replay("every_row"), ["replay.refit_on_every_row"]),
    ("host.residual.oof", "Learner fitted on residuals of fitted rows", c_other_score("residuals_of_the_fitted_rows"), ["score.rmse_of_averages"]),
    ("host.residual.oof@r", "Score of the base model alone", c_other_score("base_only"), ["score.rmse_of_averages"]),
    ("native.residual.oof", "Base model given without its correction", c_base_alone, ["oof.values_by_id"]),
    ("host.transfer.frozen", "Scaler fitted again on the new data", c_other_replay("scaler_fitted_again"), ["replay.refit_on_every_row"]),
    ("host.transfer.frozen", "First model kept", c_other_replay("first_model_kept"), ["replay.refit_on_every_row"]),
    ("host.transfer.then_full", "Scaler of the first model kept", c_other_replay("transfer_alone"), ["replay.refit_on_every_row"]),
    ("host.tune.topology", "Refit prediction + 1e-4", c_refit_value_single, ["replay.refit_on_every_row"]),
    ("host.tune.topology_without_groups_refused", "Search accepted without the batch column", c_empty_run, ["refusal.message"]),
    ("native.tune.topology", "Another value tried", c_trial_value, ["search.proposals"]),
    ("native.tune.topology", "Pooled score given for a trial", c_trial(6, "score", 0.4227997006143069), ["search.scores"]),
    ("native.tune.topology", "Last of three equal trials wins", c_best_trial, ["search.best_trial"]),
    ("native.tune.topology_pruned", "Pruned trial reported as scored", c_trial(10, "status", "scored"), ["search.scores"]),
    ("native.finetune.declared_folds", "Winners of two folds exchanged", c_winners_exchanged, ["fold_searches.winner[nir-00]", "fold_searches.winner[nir-07]"]),
    ("native.finetune.declared_folds", "One common search on the outer folds", c_one_common_search, ["fold_searches.winner", "fold_searches.score", "fold_searches.trials", "selection.ranked_scores"]),
    ("native.finetune.spxy_group_fold", "Search of the final model missing", c_search_missing, ["fold_searches.count", "fold_searches.winner[refit]"]),
    ("native.finetune.spxy_group_fold", "Inner score + 1e-9", c_inner_score, ["fold_searches.score", "fold_searches.trials"]),
    ("native.workspace.rows", "The winner answers for another row", c_workspace_winner, ["workspace.rows"]),
    ("native.workspace.shared@rust", "Stored score + 1e-9", c_workspace_score, ["workspace.python.scores"]),
    ("native.workspace.shared@rust", "Stored predictions in another order", c_workspace_prediction, ["workspace.python.predictions"]),
    ("native.workspace.shared@rust", "Steps of the stored recipe in another order", c_workspace_recipe, ["workspace.python.recipe"]),
    ("native.workspace.shared@rust", "Failed run beside the finished one", c_workspace_failed_run, ["workspace.python.runs"]),
    ("native.generator.constraints", "A pair that a constraint removes is ranked", c_removed_pair_ranked, ["selection.ranked_scores"]),
    ("native.generator.grid", "One generated pipeline missing", c_pipeline_not_expanded, ["selection.ranked_scores"]),
    ("native.generator.range_dict", "OOF of a pipeline that was not selected", c_other_pipeline, ["oof.values_by_id"]),
    ("native.conformal.repeated_scans@rust", "Each scan counted as a sample", c_scan_radius, ["conformal_rows.cells[0.5]"]),
    ("native.conformal.repeated_scans@rust", "Coverage counted by scan", c_scan_coverage, ["conformal_rows.unit_coverage[0.5]"]),
    ("native.conformal.repeated_scans@rust", "Second coverage missing", c_result_missing, ["conformal_rows.results"]),
    ("native.conformal.unit_in_two_groups@rust", "Plot of two seasons counted once", c_shared_unit_joined, ["conformal_rows.unit_coverage[0.5]"]),
    ("native.conformal.unit_in_two_groups@rust", "Coverage of a season missing", c_group_coverage_missing, ["conformal_rows.group_coverage[0.5]"]),
    ("native.conformal.training_overlap@rust", "Overlap forgotten by the prediction", c_overlap_forgotten, ["conformal_rows.guarantee"]),
    ("native.conformal.training_overlap@rust", "Overlap without a warning", c_warning_lost, ["conformal_rows.warnings"]),
    ("native.conformal.class_sets@rust", "One of two tied classes dropped", c_top_class_alone, ["conformal_rows.sets[0.5]"]),
    ("dataset.arrays", "MATLAB matrix read by rows", c_read_columns, ["dataset.sources"]),
    ("dataset.arrays", "Last bit of a target read from the MATLAB file", c_read_target, ["dataset.targets"]),
    ("dataset.one_table", "Column of numbers left out without a word", c_word_column_lost, ["dataset.features", "dataset.values", "dataset.warnings"]),
    ("dataset.one_table", "Two targets exchanged", c_targets_exchanged, ["dataset.targets"]),
    ("dataset.one_table", "Names of the samples lost", c_names_lost, ["dataset.metadata"]),
    ("columns.sources", "A source with the columns of the other one", c_columns_of_the_other_source, ["columns.steps"]),
    ("native.multimodal.absent_source", "Rows without the source dropped from the fit", c_rows_without_source_dropped, ["response/replay.values"]),
]

# Declare gaps only in a temporary copy. A fixed SDK must still fail a stale declaration.
GAPS = [
    ("Pending gap silently closed", "pending.refusal", "refused: missing", "ok"),
    ("Host gap silently closed", "host.pending", "refused: missing", "ok"),
    ("Host refused for another reason", "host.pending", "refused: missing", "refused"),
    ("Host now gives the right columns", "host.pending", "failing: [columns.steps]", "ok"),
]

# Pairs of observations that `compare` must refuse to call equivalent.
COMPARISONS = [
    ("native.ridge.candidates", "R replay value + 1e-6", lambda o: bump(o["replay"]["outputs"][0]["predictions"][0]["values"], 0, 1e-6)),
    ("native.ridge.candidates", "R run refused", c_refusal),
]


def verdict(verifier, command, scenario, *observations):
    path = scenario if isinstance(scenario, Path) else PACK / "scenarios" / f"{scenario}.yaml"
    result = subprocess.run([verifier, command, path, *observations], capture_output=True, text=True)
    return json.loads(result.stdout)


def main() -> int:
    run = Path(sys.argv[1])
    target = Path(os.environ.get("CARGO_TARGET_DIR", PACK / "verifier/target"))
    verifier = sys.argv[2] if len(sys.argv) > 2 else target / "release/n4t-verify"
    failures = 0

    def report(ok, scenario, fault, failed):
        nonlocal failures
        failures += not ok
        print(f"{'rejected' if ok else 'NOT REJECTED'}  {scenario}: {fault} -> {failed}")

    with tempfile.TemporaryDirectory() as work:
        path = Path(work) / "observation.json"
        for name, fault, apply, expected in CONTROLS:
            scenario, _, host = name.partition("@")
            observation = json.loads((run / scenario / f"{host or 'python'}.observation.json").read_text())
            apply(observation)
            path.write_text(json.dumps(observation))
            result = verdict(verifier, "check", scenario, path)
            failed = {c["check"] for c in result["checks"] if not c["ok"]}
            # `fit_rows.model` stands for `fit_rows.model[<fold>]`.
            ok = result["verdict"] == "fail" and all(any(f == e or f.startswith(e + "[") for f in failed) for e in expected)
            report(ok, name, fault, sorted(failed))
        # This scenario holds all its inputs, so its copy needs no data files.
        source = (PACK / "scenarios/columns.sources.yaml").read_text()
        copy_path = Path(work) / "columns.sources.yaml"
        for fault, check, symptom, status in GAPS:
            pending = "{pending: {gap: test, " + symptom + "}}"
            if check == "pending.refusal":
                copy_path.write_text(source.replace("outcome: run", "outcome: " + pending))
            else:
                copy_path.write_text(source + "\nhosts:\n  python: " + pending + "\n")
            observation = json.loads((run / "columns.sources/python.observation.json").read_text())
            if status == "refused":
                c_refusal(observation)
            path.write_text(json.dumps(observation))
            result = verdict(verifier, "check", copy_path, path)
            failed = [c["check"] for c in result["checks"] if not c["ok"]]
            report(result["verdict"] == "fail" and check in failed, "columns.sources", fault, failed)
        for scenario, fault, apply in COMPARISONS:
            reference = run / scenario / "python.observation.json"
            other = json.loads((run / scenario / "r.observation.json").read_text())
            path.write_text(json.dumps(other))
            before = verdict(verifier, "compare", scenario, reference, path)["equivalent"]
            apply(other)
            path.write_text(json.dumps(other))
            after = verdict(verifier, "compare", scenario, reference, path)
            report(before and not after["equivalent"], scenario, fault, after["pairs"])
    total = len(CONTROLS) + len(GAPS) + len(COMPARISONS)
    print(f"{total - failures} of {total} controls rejected")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
