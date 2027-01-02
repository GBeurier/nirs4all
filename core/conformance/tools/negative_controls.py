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


# ---- the tables of an answer


def lines(table, **cells):
    """The numbers of the lines that have these cells. An absent column has no value."""
    count = max(map(len, table.values()))
    return [at for at in range(count) if all((table[name][at] if name in table else None) == value for name, value in cells.items())]


def drop(table, gone):
    for cells in table.values():
        cells[:] = [cell for at, cell in enumerate(cells) if at not in set(gone)]


def append(table, at, **cells):
    """Repeat a line with other cells."""
    for name, column in table.items():
        column.append(cells.get(name, column[at]))


def exchange(table, a, b, *names):
    for name in names or table:
        table[name][a], table[name][b] = table[name][b], table[name][a]


def chosen(fit):
    return fit["models"]["id"][fit["models"]["chosen"].index(True)]


def facts(fit, model):
    return next(one for one in fit["facts"] if one["id"] == model)


def average(fit, model=None):
    """The mean predictions of a model, and their lines."""
    return fit["average"], lines(fit["average"], model=model or chosen(fit))


def pooled(fit, model=None, partition="cv", metric="rmse"):
    """The line of a score over all the folds and all the targets."""
    table = fit["scores"]
    where = {"target": None} if "target" in table and len(set(table["target"])) > 1 else {}
    return lines(table, model=model or chosen(fit), partition=partition, basis="pooled", fold=None, metric=metric, **where)[0]


def stored(o):
    """The anchor of a scenario. The native runs of repeated folds share those of `repeated_cv`."""
    name = o["scenario"].replace("native.repeated_cv.", "repeated_cv.")
    return json.loads((PACK / "scenarios/anchors" / f"{name}.json").read_text())


# ---- one dataset, one call


def c_oof(o):
    table, own = average(o["fit"])
    table["predicted"][own[0]] += 1e-9


def c_oof_emptied(o):
    table, own = average(o["fit"])
    drop(table, own)


def c_oof_truncated(o):
    table, own = average(o["fit"])
    drop(table, own[1:])


def c_oof_row_missing(o):
    table, own = average(o["fit"])
    drop(table, own[-1:])


def c_foreign_label(o):
    table, own = average(o["fit"])
    table["measured"][own[0]] += 1e-9


def c_second_target(o):
    table, own = average(o["fit"])
    table["predicted.protein"][own[0]] += 1e-6


def c_wrong_class(o):
    table, own = average(o["fit"])
    labels = table["predicted"]
    labels[own[0]] = next(labels[at] for at in own if labels[at] != labels[own[0]])


def c_other_pipeline(o):
    table, own = average(o["fit"])
    other = next(model for model in table["model"] if model != chosen(o["fit"]))
    values = {table["sample_ids"][at]: table["predicted"][at] for at in average(o["fit"], other)[1]}
    for at in own:
        table["predicted"][at] = values[table["sample_ids"][at]]


def c_last_visit(o):
    # The last visit overwrites the earlier ones instead of being averaged.
    table, own = average(o["fit"])
    last = {sample: value for fold in stored(o)["folds"].values() for sample, value in fold.items()}
    for at in own:
        table["predicted"][at] = last[table["sample_ids"][at]]


def c_unvisited(o):
    # Row s14 is trained on but never validated.
    table, own = average(o["fit"])
    append(table, own[0], sample_ids="s14", predicted=0.0)


def c_folds_lost(o):
    o["fit"]["average"] = None


def held_out(fit, fold, role="predicted"):
    """The lines of one side of a fold."""
    table = fit["fold_samples"]
    return lines(table, fold=list(dict.fromkeys(table["fold"]))[fold], role=role)


def c_test_row(o):
    append(o["fit"]["fold_samples"], held_out(o["fit"], 0, "learned")[0], sample_ids="s13")


def c_other_fold(o):
    table = o["fit"]["fold_samples"]
    append(table, held_out(o["fit"], 0, "learned")[0], sample_ids=table["sample_ids"][held_out(o["fit"], 0)[0]])


def c_drop_row(o):
    drop(o["fit"]["fold_samples"], held_out(o["fit"], 0, "learned")[-1:])


def c_fold_membership(o):
    exchange(o["fit"]["fold_samples"], held_out(o["fit"], 0)[0], held_out(o["fit"], 1)[0], "sample_ids")


def c_rows_exchanged(a, b):
    """A consistent exchange of two rows between their folds: only the units of the rows show the leak."""
    def apply(o):
        names = o["fit"]["fold_samples"]["sample_ids"]
        names[:] = [{a: b, b: a}.get(name, name) for name in names]
    return apply


def c_unit_separated(o):
    names = o["fit"]["fold_samples"]["sample_ids"]
    c_rows_exchanged(*(names[held_out(o["fit"], fold)[0]] for fold in (0, 1)))(o)


def c_no_folds(o):
    drop(o["fit"]["fold_samples"], lines(o["fit"]["fold_samples"]))


def model_cell(name, change):
    """Another cell in the line of the chosen model."""
    def apply(o):
        models = o["fit"]["models"]
        at = models["chosen"].index(True)
        models[name][at] = change(models[name][at])
    return apply


def c_score(name, place=pooled):
    """The score of another definition, from the anchor."""
    def apply(o):
        o["fit"]["scores"]["value"][place(o["fit"])] = stored(o)["other_scores"][name]
    return apply


def c_metric(name):
    def apply(o):
        o["fit"]["scores"]["value"][pooled(o["fit"], metric=name)] += 1e-6
    return apply


def c_mean_of_folds(o):
    table = o["fit"]["scores"]
    at = lines(table, model=chosen(o["fit"]), partition="cv", basis="mean", metric="rmse", fold=None)[0]
    table["value"][at] = table["value"][pooled(o["fit"])]


def c_unit_score_by_row(o):
    # The score of the rows, where a unit of four rows counts four times.
    table = o["fit"]["predictions"]
    own = lines(table, model=chosen(o["fit"]), partition="cv")
    errors = [(table["measured"][at] - table["predicted"][at]) ** 2 for at in own]
    o["fit"]["scores"]["value"][pooled(o["fit"])] = math.sqrt(sum(errors) / len(errors))


def c_swap_ranked(o):
    first, second = (pooled(o["fit"], model) for model in o["fit"]["ranking"]["id"][:2])
    exchange(o["fit"]["scores"], first, second, "value")


def c_ranking_reversed(o):
    o["fit"]["ranking"]["id"].reverse()


def c_run_field(name, value):
    def apply(o):
        o["fit"]["runs"][name][0] = value
    return apply


def c_selected_score(o):
    o["fit"]["runs"]["value"][0] += 1e-6


def choose(fit, model):
    fit["runs"]["best"][0] = model
    fit["models"]["chosen"] = [one == model for one in fit["models"]["id"]]


def c_not_first(o):
    choose(o["fit"], o["fit"]["ranking"]["id"][1])


def c_tie_repeated(o):
    # One of two tied models is listed twice; the scores do not show it.
    ranked = o["fit"]["ranking"]["id"]
    ranked[1] = ranked[0]


def c_duplicate_dropped(o):
    ranking = o["fit"]["ranking"]
    drop(ranking, [1])
    ranking["rank"] = list(range(1, len(ranking["id"]) + 1))


def c_removed_pair_ranked(o):
    fit = o["fit"]
    last = fit["ranking"]["id"][-1]
    append(fit["scores"], pooled(fit, last), model="removed", value=15.773)
    append(fit["models"], fit["models"]["id"].index(last), id="removed")
    append(fit["ranking"], -1, id="removed", rank=len(fit["ranking"]["id"]) + 1)


def c_pipeline_not_expanded(o):
    fit = o["fit"]
    gone = fit["ranking"]["id"][-1]
    for name, column in (("ranking", "id"), ("models", "id"), ("scores", "model")):
        drop(fit[name], lines(fit[name], **{column: gone}))


def refit_lines(fit, partition):
    table = fit["predictions"]
    return table, lines(table, model=chosen(fit), partition=partition)


def c_final(o):
    table, own = refit_lines(o["fit"], "train")
    table["predicted"][own[0]] += 1e-9


def c_final_emptied(o):
    table, own = refit_lines(o["fit"], "train")
    drop(table, own)


def c_final_row_missing(o):
    table, own = refit_lines(o["fit"], "train")
    drop(table, own[-1:])


def c_no_warning(o):
    o["fit"]["warnings"].pop(0)


def c_refusal(o):
    o.update(status="refused", message="injected refusal", fit=None, replay=None)


def c_wrong_refusal(o):
    o["message"] = "some other refusal"


def c_empty_run(o):
    o.update(status="ok", message="", fit={}, replay=None)


def c_other_scenario(o):
    o["scenario"] = "portable.pls.range_sweep"


# ---- searches


def c_trial(at, name, value):
    def apply(o):
        o["fit"]["searches"][name][at] = value
    return apply


def c_trial_param(at, name, change):
    def apply(o):
        params = facts(o["fit"], o["fit"]["searches"]["model"][at])["params"]
        params[name] = change(params[name])
    return apply


def c_best_trial(o):
    best = o["fit"]["searches"]["best"]
    best[:] = [at == 14 for at in range(len(best))]


def best_of(table, fold):
    return lines(table, fold=fold, best=True)[0]


def search_folds(table):
    return [fold for fold in dict.fromkeys(table["fold"]) if fold != "refit"]


def c_winners_exchanged(o):
    table = o["fit"]["searches"]
    first, second = (best_of(table, fold) for fold in search_folds(table)[:2])
    exchange(table, first, second, *(name for name in table if name.startswith("params.")))


def c_one_common_search(o):
    # The search on the outer folds gives the parameters of every fold, and its score.
    table = o["fit"]["searches"]
    final = lines(table, fold="refit")
    for fold in search_folds(table):
        for at, source in zip(lines(table, fold=fold), final, strict=True):
            for name in table:
                if name in ("score", "best") or name.startswith("params."):
                    table[name][at] = table[name][source]
    c_score("one_search_on_the_outer_folds")(o)


def c_search_missing(o):
    drop(o["fit"]["searches"], lines(o["fit"]["searches"], fold="refit"))


def c_inner_score(o):
    table = o["fit"]["searches"]
    table["score"][best_of(table, search_folds(table)[1])] += 1e-9


# ---- new rows


def c_reverse_replay(o):
    for cells in o["replay"]["table"].values():
        cells.reverse()


def c_replay_value(delta):
    def apply(o):
        o["replay"]["table"]["predicted"][0] += delta
    return apply


def c_other_replay(name):
    def apply(o):
        o["replay"]["table"]["predicted"] = list(stored(o)["other_replays"][name].values())
    return apply


def c_id_as_number(o):
    # What a host that reads IDs as doubles would return.
    o["replay"]["table"]["sample_ids"][0] = "9007199254740992"


def c_swap_targets(o):
    table = o["replay"]["table"]
    first, second = (name for name in table if name.startswith("predicted."))
    table[first], table[second] = table[second], table[first]


def c_outside_row_fitted(o):
    c_other_replay("every_row")(o)
    model_cell("n_train", lambda count: count + 1)(o)


# ---- classes


def probabilities(table):
    return [name for name in table if name.startswith("probability.")]


def c_probability_columns(place):
    """The names of the columns in the other order, the numbers kept."""
    def apply(o):
        owner, key = place(o)
        names = probabilities(owner[key])
        other = dict(zip(names, reversed(names), strict=True))
        owner[key] = {other.get(name, name): cells for name, cells in owner[key].items()}
    return apply


def of_average(o):
    return o["fit"], "average"


def of_replay(o):
    return o["replay"], "table"


def c_probability_swap(o):
    table = o["fit"]["average"]
    names = probabilities(table)
    table.update(zip(names, [table[name] for name in reversed(names)], strict=True))


def c_probability_value(o):
    table, own = average(o["fit"])
    table[probabilities(table)[0]][own[0]] += 1e-6


def c_replay_rows(o):
    table = o["replay"]["table"]
    exchange(table, 0, 1, *probabilities(table))


def c_replay_probabilities_missing(o):
    for name in probabilities(o["replay"]["table"]):
        del o["replay"]["table"][name]


def c_names(order):
    """The class names of the model and of the answer in another order."""
    def apply(o):
        model = facts(o["fit"], chosen(o["fit"]))
        names = [model["classes"][at] for at in order]
        table = o["replay"]["table"]
        table["predicted"] = [names[model["classes"].index(name)] for name in table["predicted"]]
        model["classes"] = o["replay"]["classes"] = names
    return apply


def c_test_name(o):
    o["replay"]["classes"].insert(0, "Aaa")


# ---- training again


def c_retrain_oof(o):
    o["retrain"]["average"]["predicted"][0] += 1e-12


def c_retrain_folds(o):
    drop(o["retrain"]["fold_samples"], [0])


def c_retrain_copy(o):
    o["retrain"] = copy.deepcopy(o["fit"])


def c_refit_failed(o):
    o["retrain"]["models"]["refitted"] = [False] * len(o["retrain"]["models"]["id"])


def c_retrain_output(o):
    table = o["retrain"]["scores"]
    table["metric"] = ["other" for _ in table["metric"]]


# ---- calibration


def c_band(o):
    o["fit"]["prediction"]["lower.0.6"][0] += 1e-9


def c_radius(o):
    o["fit"]["calibration"]["calibrators"][0]["[]"]["radii"][1]["value"] += 1e-9


def c_interval_score(o):
    o["fit"]["metrics"][0]["row_metrics"]["mean_interval_score"] += 1e-9


def c_reversed_accepted(o):
    o["fit"]["reversed_truth_refusal"] = "accepted"


def c_unbounded_as_finite(o):
    table = o["fit"]["prediction"]
    table["lower.0.999"][0], table["upper.0.999"][0] = -1e300, 1e300


def c_conformal_rows(o):
    # Rows sorted by sample ID instead of the order of the query.
    table = o["fit"]["prediction"]
    order = sorted(range(len(table["sample_ids"])), key=table["sample_ids"].__getitem__)
    for cells in table.values():
        cells[:] = [cells[at] for at in order]


def c_conformal_reversed(o):
    o["fit"]["prediction"]["sample_ids"].reverse()


def c_conformal_point(o):
    o["fit"]["prediction"]["predicted"][0] += 1e-6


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


# ---- several runs, workspaces


def c_shown_row(o):
    o["fit"]["transformed"][0]["held_out"]["values"][0][0] += 1e-9


def c_one_criterion(o):
    models = o["fit"]["models"]
    models["selected_by"] = ["cv.rmse" if score else score for score in models["selected_by"]]


def c_workspace_winner(o):
    o["fit"]["corn1000"] = o["fit"]["corn0.1"]


def saved(o):
    return o["replay"]["python"]["results"]


def c_workspace_score(o):
    saved(o)["scores"]["value"][0] += 1e-9


def c_workspace_prediction(o):
    saved(o)["predictions"]["predicted"].reverse()


def c_workspace_recipe(o):
    # The order of two steps is part of a recipe.
    o["replay"]["python"]["recipe"]["pipeline"]["dsl"].reverse()


def c_workspace_failed_run(o):
    append(saved(o)["runs"], 0, run="run:1", status="failed")


# ---- a list of folds


def c_fold_dropped(o):
    fit = o["fit"]
    last = fit["fold_samples"]["fold"][-1]
    for name in ("fold_samples", "predictions"):
        drop(fit[name], lines(fit[name], fold=last))


def fold_lines(fit, fold):
    return lines(fit["predictions"], model=chosen(fit), fold=list(dict.fromkeys(fit["fold_samples"]["fold"]))[fold])


def c_fold_row(o):
    # A row of the training side reported as validated.
    names = o["fit"]["predictions"]["sample_ids"]
    names[fold_lines(o["fit"], 0)[0]] = names[fold_lines(o["fit"], 1)[0]]


def c_fold_value(o):
    o["fit"]["predictions"]["predicted"][fold_lines(o["fit"], 3)[0]] += 1e-9


# ---- steps on the results


def c_answer(change):
    """`change` falsifies the answers of the steps."""
    def apply(o):
        change(o["fit"])
    return apply


def c_mean_predictions_scored(fit):
    fit["ranked"]["cv.rmse"] = fit["ranked"]["cv_average.rmse"]


def c_joined_by_position(fit):
    # The values of the other program in its own order of rows.
    fit["lab_rows"]["table"]["predicted"].sort()


def c_outlier_kept(fit):
    fit["without_outliers"]["table"]["predicted"] = list(fit["mean"]["table"]["predicted"])


def c_rows_in_the_file(fit):
    fit["default_rows"] = "accepted"


def c_r2_of_equal_values(fit):
    fit["equal_rows_r2"] = 0.0


def c_test_rows_choose(fit):
    for cells in fit["ranked"].values():
        cells.reverse()


# ---- files of a user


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
    ("native.ridge.candidates", "Wrong selected penalty", c_not_first, ["selection.first_ranked_wins", "selection.params.alpha"]),
    ("native.ridge.candidates", "Ranked scores swapped", c_swap_ranked, ["selection.ranking_rule", "selection.ranked_scores"]),
    ("native.ridge.candidates", "Unexpected refusal", c_refusal, ["outcome.run"]),
    ("native.weighted_pls.identity", "Final refit output + 1e-9", c_final, ["final.values_by_id.train"]),
    ("native.weighted_pls.origin_fallback", "Two rows of different origins exchanged between folds", c_rows_exchanged("q6", "q1"), ["fit_scope.recorded_folds", "fit_scope.groups_not_split"]),
    ("native.tune.pls_r2", "One row in the other default fold", c_unit_separated, ["fit_scope.recorded_folds"]),
    ("native.tune.pls_r2", "Pooled R² reported as a trial score", c_trial(0, "score", 0.9486783985607619), ["search.scores"]),
    ("native.tune.pls_r2", "Scale of a trial flipped", c_trial_param(0, "scale_x", lambda scaled: not scaled), ["search.proposals"]),
    ("native.sources.named", "Retrained OOF + 1e-12", c_retrain_oof, ["retrain.invariant.average"]),
    ("native.sources.named", "Retrained fit record drops a row", c_retrain_folds, ["retrain.invariant.fold_samples"]),
    ("native.weighted_pls.negative_weight", "Refusal for another reason", c_wrong_refusal, ["refusal.message"]),
    ("native.conformal.split_ordered", "Interval lower bound - 1e-9 shifted", c_band, ["conformal.band[0.6]"]),
    ("native.conformal.split_ordered", "Calibration radius + 1e-9", c_radius, ["conformal.quantile[0.8]"]),
    ("native.conformal.split_permuted", "Winkler score + 1e-9", c_interval_score, ["conformal.metrics[0.6]"]),
    ("native.conformal.split_permuted", "Reversed truth IDs accepted", c_reversed_accepted, ["conformal.reversed_truth_refused"]),
    ("native.conformal.small_sample_mixed", "Unbounded cell reported finite", c_unbounded_as_finite, ["conformal.band[0.999]"]),
    ("native.ridge.candidates", "OOF values emptied", c_oof_emptied, ["oof.values_by_id"]),
    ("native.ridge.candidates", "OOF values truncated to one", c_oof_truncated, ["oof.values_by_id"]),
    ("native.weighted_pls.identity", "Final refit values emptied", c_final_emptied, ["final.covers.train", "final.values_by_id.train"]),
    ("native.sources.named", "Retrain returns the first fit", c_retrain_copy, ["retrain.reads_new_data"]),
    ("native.ridge.candidates", "Refit training rows not recorded", model_cell("n_train", lambda _: None), ["fit_scope.refit.n_train"]),
    ("native.registry.snv_pls", "Scored label differs from the declared one", c_foreign_label, ["oof.declared_labels"]),
    ("native.registry.snv_pls", "Reported RMSE + 1e-6", c_metric("rmse"), ["scores.recomputed"]),
    ("native.registry.snv_pls", "Selected score + 1e-6", c_selected_score, ["selection.value_of_the_run"]),
    ("native.registry.multi_target_pls", "Second response of one OOF row + 1e-6", c_second_target, ["oof.values_by_id", "oof.mean_of_visits"]),
    ("native.registry.multi_target_pls", "Responses swapped in the replay", c_swap_targets, ["replay.values"]),
    ("native.classification.pls_logistic", "One OOF label changed", c_wrong_class, ["oof.values_by_id", "probabilities.argmax_is_label"]),
    ("native.classification.pls_logistic", "Reported balanced accuracy + 1e-6", c_metric("balanced_accuracy"), ["scores.recomputed"]),
    ("native.classification.pls_logistic", "Reported weighted F1 + 1e-6", c_metric("f1"), ["scores.recomputed"]),
    ("native.classification.pls_logistic", "Class labels of the probability columns reversed", c_probability_columns(of_average), ["probabilities.classes", "probabilities.argmax_is_label"]),
    ("native.classification.pls_logistic", "Probability columns reversed under the same labels", c_probability_swap, ["probabilities.argmax_is_label", "probabilities.values_by_id"]),
    ("native.classification.pls_logistic", "Class labels of the replayed columns reversed", c_probability_columns(of_replay), ["replay.probabilities.classes", "replay.probabilities.argmax_is_label"]),
    ("native.classification.text_classes", "Class names in order of appearance", c_names([2, 0, 1]), ["names.model", "names.replay", "replay.values"]),
    ("native.classification.text_classes", "Two class names exchanged", c_names([0, 2, 1]), ["names.model", "names.replay"]),
    ("native.classification.text_classes", "Probability columns reversed under the same names", c_probability_swap, ["probabilities.argmax_is_label", "probabilities.values_by_id"]),
    ("native.classification.text_classes.numbers", "Class names in the order of their numbers", c_names([0, 2, 1]), ["names.model"]),
    ("native.classification.text_classes.test_only", "Name of a test row among the classes", c_test_name, ["names.replay"]),
    ("native.classification.pls_logistic", "Two replayed probability rows exchanged", c_replay_rows, ["replay.probabilities.argmax_is_label", "replay.probabilities.values_by_id"]),
    ("native.classification.pls_logistic", "Replay without probabilities", c_replay_probabilities_missing, ["replay.probabilities.classes", "replay.probabilities.values_by_id"]),
    ("native.classification.pls_logistic", "Probability + 1e-6", c_probability_value, ["probabilities.simplex", "probabilities.values_by_id"]),
    ("native.groups.hidden_units_declared_folds", "Scores by row", c_unit_score_by_row, ["scores.recomputed"]),
    ("native.groups.hidden_units_declared_folds", "Two rows of different units exchanged between folds", c_unit_separated, ["fit_scope.recorded_folds", "fit_scope.groups_not_split"]),
    ("native.splitter.spxy_group_fold", "Recorded fold membership swapped between two folds", c_fold_membership, ["fit_scope.recorded_folds", "fit_scope.groups_not_split"]),
    ("native.validation_rows.holdout", "Holdout refitted on every row", model_cell("n_train", lambda count: count + 2), ["fit_scope.refit.n_train"]),
    ("native.registry.exclude_y", "Filter removal missing one row", model_cell("n_excluded", lambda count: count - 1), ["fit_scope.refit.n_excluded"]),
    ("native.registry.exclude_y", "Excluded row fitted anyway", model_cell("n_train", lambda count: count + 1), ["fit_scope.refit.n_train"]),
    ("native.augmentation.one", "No final model", model_cell("refitted", lambda _: False), ["refit.present"]),
    ("native.structural.tied_candidates", "One tied candidate listed twice", c_tie_repeated, ["selection.ranking_rule"]),
    ("native.structural.tied_candidates", "Second-ranked candidate selected", c_not_first, ["selection.first_ranked_wins"]),
    ("native.registry.grid_duplicates", "One duplicate dropped from the ranking", c_duplicate_dropped, ["selection.ranking_rule", "selection.ranked_scores"]),
    ("native.structural.numeric_like_ids", "2^53 + 1 returned as 2^53", c_id_as_number, ["replay.ordered_ids"]),
    ("native.structural.duplicate_ids_refused", "Duplicate IDs accepted", c_empty_run, ["refusal.message"]),
    ("native.structural.repeated_visits", "Average of two visits + 1e-9", c_oof, ["oof.values_by_id", "oof.mean_of_visits"]),
    ("native.repeated_cv.two_repeats", "Last visit kept instead of the average", c_last_visit, ["oof.values_by_id", "oof.mean_of_visits"]),
    ("native.repeated_cv.two_repeats", "Score over the pooled visits", c_score("pooled_visits"), ["selection.ranked_scores", "scores.recomputed"]),
    ("native.repeated_cv.unequal_visits", "Score as the mean of the fold scores", c_score("mean_of_folds"), ["selection.ranked_scores", "scores.recomputed"]),
    ("native.repeated_cv.unequal_visits", "Average given for a row never validated", c_unvisited, ["oof.covers_training_population", "oof.values_by_id"]),
    ("native.repeated_cv.row_outside_folds", "Refit on the row that no fold names", c_outside_row_fitted, ["fit_scope.refit.n_train", "replay.values"]),
    ("native.repeated_cv.row_outside_folds", "No warning for the row that no fold names", c_no_warning, ["run.warnings"]),
    ("native.repeated_cv.overlap_refused", "Fold that trains on a validation row accepted", c_empty_run, ["refusal.message"]),
    ("native.repeated_cv.folds_twice_refused", "Fold list and fold labels accepted together", c_empty_run, ["refusal.message"]),
    ("native.ridge.candidates", "Observation of another scenario", c_other_scenario, ["observation.scenario"]),
    ("native.ridge.candidates", "No rows of the folds", c_no_folds, ["fit_scope.recorded_folds"]),
    ("native.ridge.candidates", "One averaged OOF row missing", c_oof_row_missing, ["oof.covers_training_population"]),
    ("native.weighted_pls.identity", "One final output row missing", c_final_row_missing, ["final.covers.train"]),
    ("native.ridge.candidates", "Selection on another metric", c_run_field("score", "cv.mae"), ["selection.score"]),
    ("native.ridge.candidates", "Selection objective inverted", c_ranking_reversed, ["selection.ranking_rule"]),
    ("native.ridge.candidates", "Selection on another scope", c_run_field("score", "test.rmse"), ["selection.score"]),
    ("native.sources.named", "Retrain refit failed", c_refit_failed, ["retrain.refitted"]),
    ("native.sources.named", "Retrained scores of another metric", c_retrain_output, ["retrain.invariant.scores"]),
    ("native.conformal.split_ordered", "Calibrated rows sorted by sample ID", c_conformal_rows, ["conformal.prediction_ids"]),
    ("native.conformal.split_ordered", "Point prediction + 1e-6", c_conformal_point, ["conformal.points"]),
    ("native.conformal.split_ordered@node", "Declared order of the rows not kept", c_conformal_reversed, ["conformal.prediction_ids"]),
    ("native.conformal.split_ordered@node", "Point prediction of the sorted rows + 1e-6", c_conformal_point, ["conformal.points"]),
    ("repeated_cv.two_repeats", "Last fold of the second repeat missing", c_fold_dropped, ["folds.declared", "average.mean_of_visits"]),
    ("repeated_cv.two_repeats", "Training row reported as validated", c_fold_row, ["folds.validation_rows", "folds.values_by_id"]),
    ("repeated_cv.two_repeats", "One visit + 1e-9", c_fold_value, ["folds.values_by_id"]),
    ("repeated_cv.two_repeats", "Last visit kept instead of the average", c_last_visit, ["average.mean_of_visits", "average.values_by_id"]),
    ("repeated_cv.two_repeats", "Score over the pooled visits", c_score("pooled_visits"), ["score.cv.rmse"]),
    ("repeated_cv.unequal_visits", "Score as the mean of the fold scores", c_score("mean_of_folds"), ["score.cv.rmse"]),
    ("repeated_cv.unequal_visits", "Average given for a row never validated", c_unvisited, ["average.validated_rows_only", "average.values_by_id"]),
    ("repeated_cv.unequal_visits", "Refit prediction + 1e-9", c_replay_value(1e-9), ["replay.refit_on_every_row"]),
    ("repeated_cv.overlap", "Fold that trains on a validation row accepted", c_empty_run, ["refusal.message"]),
    ("repeated_cv.two_repeats@node", "No average over the visits", c_folds_lost, ["average.validated_rows_only", "average.values_by_id"]),
    ("repeated_cv.two_repeats@rust", "Last visit kept instead of the average", c_last_visit, ["average.mean_of_visits", "average.values_by_id"]),
    ("repeated_cv.row_outside_folds", "Refit on the row that no fold names", c_other_replay("every_row"), ["replay.refit_on_every_row"]),
    ("host.residual.oof", "Learner fitted on residuals of fitted rows", c_score("residuals_of_the_fitted_rows"), ["score.cv.rmse"]),
    ("host.residual.oof@r", "Score of the base model alone", c_score("base_only"), ["score.cv.rmse"]),
    ("native.residual.oof", "Score of the base model alone", c_score("base_only"), ["selection.ranked_scores", "scores.recomputed"]),
    ("host.transfer.frozen", "Scaler fitted again on the new data", c_other_replay("scaler_fitted_again"), ["replay.refit_on_every_row"]),
    ("host.transfer.frozen", "First model kept", c_other_replay("first_model_kept"), ["replay.refit_on_every_row"]),
    ("host.transfer.then_full", "Scaler of the first model kept", c_other_replay("transfer_alone"), ["replay.refit_on_every_row"]),
    ("host.tune.topology", "Refit prediction + 1e-4", c_replay_value(1e-4), ["replay.refit_on_every_row"]),
    ("host.tune.topology_without_groups_refused", "Search accepted without the batch column", c_empty_run, ["refusal.message"]),
    ("native.tune.topology", "Another value tried", c_trial_param(6, "alpha", lambda _: 8.0), ["search.proposals"]),
    ("native.tune.topology", "Pooled score given for a trial", c_trial(6, "score", 0.4227997006143069), ["search.scores"]),
    ("native.tune.topology", "Last of three equal trials wins", c_best_trial, ["search.best_trial"]),
    ("native.tune.topology_pruned", "Pruned trial reported as scored", c_trial(10, "state", "completed"), ["search.scores"]),
    ("native.finetune.declared_folds", "Winners of two folds exchanged", c_winners_exchanged, ["fold_searches.winner[nir-00]", "fold_searches.winner[nir-07]"]),
    ("native.finetune.declared_folds", "One common search on the outer folds", c_one_common_search, ["fold_searches.winner", "fold_searches.score", "fold_searches.trials", "selection.ranked_scores"]),
    ("native.finetune.spxy_group_fold", "Search of the final model missing", c_search_missing, ["fold_searches.count", "fold_searches.winner[refit]"]),
    ("native.finetune.spxy_group_fold", "Inner score + 1e-9", c_inner_score, ["fold_searches.score", "fold_searches.trials"]),
    ("native.transforms.alone", "Transformed test row + 1e-9", c_shown_row, ["batch.held_out.values"]),
    ("native.refit.criteria", "The second criterion not read", c_one_criterion, ["batch.0.refits"]),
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
    ("native.registry.snv_pls", "Mean of the fold scores given as the score of all the rows", c_mean_of_folds, ["scores.recomputed"]),
    ("results.two_models", "Ranking by the test rows", c_answer(c_test_rows_choose), ["answers.ranked"]),
    ("results.two_models", "R² of equal measured values", c_answer(c_r2_of_equal_values), ["answers.equal_rows_r2"]),
    ("results.repeated_folds", "Score of the mean predictions given as the score of the folds", c_answer(c_mean_predictions_scored), ["answers.ranked"]),
    ("results.another_program", "Rows joined by position", c_answer(c_joined_by_position), ["answers.lab_rows"]),
    ("results.scans", "Outlier kept in the mean", c_answer(c_outlier_kept), ["answers.without_outliers"]),
    ("results.contents", "Rows of the laboratory in a file without options", c_answer(c_rows_in_the_file), ["answers.default_rows"]),
    ("dataset.arrays", "MATLAB matrix read by rows", c_read_columns, ["dataset.sources"]),
    ("dataset.arrays", "Last bit of a target read from the MATLAB file", c_read_target, ["dataset.targets"]),
    ("dataset.one_table", "Column of numbers left out without a word", c_word_column_lost, ["dataset.features", "dataset.values", "dataset.warnings"]),
    ("dataset.one_table", "Two targets exchanged", c_targets_exchanged, ["dataset.targets"]),
    ("dataset.one_table", "Names of the samples lost", c_names_lost, ["dataset.metadata"]),
    ("columns.sources", "A source with the columns of the other one", c_columns_of_the_other_source, ["columns.steps"]),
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
    ("native.ridge.candidates", "R replay value + 1e-6", c_replay_value(1e-6)),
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
