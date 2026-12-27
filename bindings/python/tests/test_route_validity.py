"""Recompute Core results from raw data on every execution route.

Each test generates a seeded dataset and recipe, runs Core through its public
Python facade and compares it with NumPy and scikit-learn models that only see
the raw values and the recipe. ``test_oracle_detects_deliberate_errors``
proves that the comparison fails when a result is altered.
"""

import copy
import json
import math
import os
import subprocess
import sys
from fractions import Fraction

import nirs4all_core as core
import numpy as np
import pytest
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score

pytestmark = pytest.mark.skipif(
    not (os.environ.get("NIRS4ALL_CORE_CLI") and os.environ.get("N4M_LIBRARY_PATH")),
    reason="real native runtime required",
)
ATOL = 1e-9
SCALE = {"method_id": "preprocessing.scaling.standard_scale", "role": "transformer", "params": {}}
SNV = {"method_id": "preprocessing.scatter.snv", "role": "transformer", "params": {}}


def ridge_step(**params):
    return {
        "method_id": "models.regularized.ridge",
        "role": "regressor",
        "params": {"scale_x": False, **params},
    }


def record(x, y, ids, *, folds=None, groups=None, units=None, origins=None, parts=None,
           mask=None, names=None, task="regression", source="spectra"):
    """Build a public dataset record; nothing is inferred from positions."""
    n, y = len(ids), np.asarray(y)
    data = {
        "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "validity",
        "sample_ids": list(ids),
        "sources": [{
            "name": source, "sample_ids": list(ids), "representation_id": "tabular_numeric",
            "axes": ["sample", "feature"], "feature_names": None, "axis_units": {},
            "axis_coordinates": {},
            "array": {"dtype": "float64", "shape": list(np.shape(x)), "values": np.asarray(x, float).tolist()},
        }],
        "y": {"dtype": "int64" if task == "classification" else "float64",
              "shape": list(y.shape), "values": y.tolist()},
        "groups": None if groups is None else {"dtype": "<U32", "shape": [n], "values": list(groups)},
        "partitions": {"dtype": "<U7", "shape": [n], "values": list(parts or ["train"] * n)},
        "task_type": task,
    }
    version = 1
    if mask is not None:
        version = 2
        data["target_mask"] = {"dtype": "bool", "shape": list(mask.shape), "values": mask.tolist()}
    if names is not None:
        data["target_names"] = list(names)
    if units is not None:
        data["independent_unit_ids"] = list(units)
        seen = {}
        data["repetition_ids"] = [f"r{seen.setdefault(u, []).append(0) or len(seen[u])}" for u in units]
    return {
        "schema": f"nirs4all.dataset.v{version}", "schema_version": version,
        "origin_ids": list(origins or ids), "fold_ids": list(folds or [None] * n), "dataset": data,
    }


# Independent models ---------------------------------------------------------


def standardize(train):
    mean, scale = train.mean(0), train.std(0)
    scale = np.where(scale == 0, 1.0, scale)
    return lambda a: (a - mean) / scale


def snv(a):
    scale = a.std(1, keepdims=True)
    return (a - a.mean(1, keepdims=True)) / np.where(scale == 0, 1.0, scale)


def savgol(a, deriv=0):
    """Quadratic window of five points; edges use the fitted end polynomials."""
    t = np.arange(-2.0, 3.0)
    coef = np.linalg.pinv(np.vander(t, 3, increasing=True))
    basis = np.vander(t, 3, increasing=True) if deriv == 0 else np.c_[0 * t, 1 + 0 * t, 2 * t]
    h, p = basis @ coef, a.shape[1]
    out = np.empty_like(a)
    for j in range(p):
        start = min(max(j - 2, 0), p - 5)
        out[:, j] = a[:, start:start + 5] @ h[j - start]
    return out


def ridge(x, y, alpha):
    return Ridge(alpha=alpha, solver="svd").fit(x, y).predict


def pls(x, y, components, scale=True):
    model = PLSRegression(components, scale=scale, tol=1e-14, max_iter=5000).fit(x, y)
    return lambda a: model.predict(a).reshape(len(a), *y.shape[1:])


def scores(truth, prediction):
    """Uniform mean of the per-target metrics."""
    e = prediction - truth
    mse = (e**2).mean(0)
    return {
        "rmse": np.sqrt(mse).mean(), "mse": mse.mean(), "mae": np.abs(e).mean(0).mean(),
        "r2": (1 - mse / truth.var(0)).mean(),
    }


def rmse(truth, prediction):
    return math.sqrt(np.mean((np.asarray(prediction) - np.asarray(truth)) ** 2))


# Observations ---------------------------------------------------------------


def replay(model, x, ids):
    (block,) = model.predict(x, sample_ids=ids)["outputs"][0]["predictions"]
    assert block["sample_ids"] == list(ids)
    return np.asarray(block["values"], float)


def flat_replay(model, x, ids):
    return replay(model, x, ids).ravel()


def oof_by_id(outcome, node=None):
    for entry in outcome["oof_averages"]:
        block = entry["predictions"]
        if block["fold_id"] == "avg" and node in (None, block["producer_node"]):
            return {u["id"]: v for u, v in zip(block["unit_ids"], block["values"], strict=True)}
    raise AssertionError("no assembled OOF predictions")


def oof_array(outcome, ids, node=None):
    values = oof_by_id(outcome, node)
    return np.array([values[s] for s in ids], float).ravel()


def reports(outcome):
    return {(r.get("variant_id"), r["partition"], r.get("fold_id")): r
            for r in outcome["score_set"]["reports"]}


def variant_ids(outcome):
    return [v["variant_id"] for v in outcome["effective_plan"]["variants"]]


def winner(outcome):
    return variant_ids(outcome).index(outcome["selected_variant_id"])


def outside_test(outcome):
    """Everything that may not depend on retained test rows."""
    return {
        **{key: outcome[key] for key in ("oof_averages", "selected_variant_id")},
        "scores": [r for r in outcome["score_set"]["reports"] if r["partition"] != "test"],
        "outputs": [b for b in outcome["outputs"][0]["predictions"] if b["partition"] != "test"],
    }


def cv_rmse(outcome):
    table = reports(outcome)
    return [table[v, "validation", "avg"]["metrics"]["rmse"] for v in variant_ids(outcome)]


def fold_sides(outcome):
    return [(set(f["train_sample_ids"]), set(f["validation_sample_ids"]))
            for f in outcome["effective_plan"]["fold_set"]["folds"]]


def close(a, b, tol=ATOL):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and bool(np.all(np.abs(a - b) <= tol * (1 + np.abs(b))))


# Native linear pipelines and candidate selection ----------------------------


def linear_case(seed):
    r = np.random.default_rng(seed)
    n, p, targets = int(r.integers(16, 32)), int(r.integers(4, 8)), 1 + seed % 2
    x = r.normal(size=(n, p)) * r.uniform(0.1, 20, p) + r.normal(size=p) * 5
    x[:, 1] = [x[:, 0] * 2, np.full(n, 3.0), x[:, 1]][seed % 3]  # collinear, constant or free
    x[3] = x[2]  # repeated values under distinct identities
    y = x @ r.normal(size=(p, targets)) + r.normal(size=(n, targets)) * 2
    order = r.permutation(n)
    style = [lambda i: f"s{i:03d}", str, lambda i: f"Z.{i}-x"][seed % 3]
    ids = [style(int(i)) for i in order]
    parts = ["test" if q % 6 == 1 else "predict" if q % 11 == 5 else "train" for q in range(n)]
    folds = None
    if seed % 4:
        labels = r.permutation(np.arange(n) % (2 + seed % 3))
        folds = [f"k{k}" if part == "train" else None for k, part in zip(labels, parts)]
    recipe = {"steps": [[SCALE], [SNV, SCALE], []][seed % 3] + [ridge_step()],
              "candidates": [{"alpha": float(a)} for a in r.choice([0.01, 0.3, 4.0, 50.0], 3, False)]}
    return {"x": x, "y": y, "ids": ids, "parts": parts, "folds": folds, "recipe": recipe}


def run_linear(case):
    y = case["y"]
    model = core.run_pipeline(
        record(case["x"], y[:, 0] if y.shape[1] == 1 else y, case["ids"], folds=case["folds"],
               parts=case["parts"], names=[f"t{j}" for j in range(y.shape[1])]),
        case["recipe"])
    return model.outcome, replay(model, case["x"], case["ids"])


def linear_fit(case, rows, alpha):
    x, maps = case["x"][rows], []
    for step in case["recipe"]["steps"][:-1]:
        maps.append(snv if step is SNV else standardize(x))
        x = maps[-1](x)
    model = ridge(x, case["y"][rows], alpha)

    def predict(a):
        for f in maps:
            a = f(a)
        return model(a).reshape(len(a), -1)

    return predict


def linear_errors(case, outcome, cold):
    """Names of the properties where Core and the independent computation differ."""
    ids, y, bad = case["ids"], case["y"], set()
    pos = {s: i for i, s in enumerate(ids)}
    train = [i for i, part in enumerate(case["parts"]) if part == "train"]
    if case["folds"] is None:  # two folds interleaved in dataset order
        held = [train[0::2], train[1::2]]
    else:
        held = [[i for i in train if case["folds"][i] == k] for k in sorted({k for k in case["folds"] if k})]
    fit = [[i for i in train if i not in h] for h in held]
    names = lambda rows: {ids[i] for i in rows}
    if fold_sides(outcome) != [(names(f), names(h)) for f, h in zip(fit, held)]:
        bad.add("folds")
    fold_ids = [f["fold_id"] for f in outcome["effective_plan"]["fold_set"]["folds"]]
    for entry in outcome["training_influence"]["entries"]:
        kind, _, fold = entry["scope_id"].partition(":")
        rows = fit[fold_ids.index(fold)] if kind == "fit_cv" else train
        if set(entry["physical_sample_ids"]) != names(rows):
            bad.add("fit rows")
    table, expected = reports(outcome), []

    def score(key, rows, prediction):
        report, want = table.get(key), scores(y[rows], prediction)
        if report is None or report["row_count"] != len(rows) or any(not close(report["metrics"][k], v) for k, v in want.items()):
            bad.add("scores")

    averages = {outcome["selected_variant_id"]: outcome["oof_averages"]}
    averages |= {v["variant_id"]: v["oof_averages"] for v in outcome["variant_oof_averages"]}
    for variant, candidate in zip(variant_ids(outcome), case["recipe"]["candidates"], strict=True):
        oof = np.full(y.shape, np.nan)
        for fold, f, h in zip(fold_ids, fit, held):
            oof[h] = linear_fit(case, f, candidate["alpha"])(case["x"][h])
            score((variant, "validation", fold), h, oof[h])
        score((variant, "validation", "avg"), train, oof[train])
        expected.append(scores(y[train], oof[train])["rmse"])
        if variant not in averages:
            bad.add("oof missing")
        for entry in averages.get(variant, []):
            rows = [pos[u["id"]] for u in entry["predictions"]["unit_ids"]]
            if sorted(rows) != train:
                bad.add("oof identities")
            elif not close(entry["predictions"]["values"], oof[rows]):
                bad.add("oof")
            if not np.array_equal(np.asarray(entry["y_true"]["values"], float), y[rows]):
                bad.add("oof targets")
    if winner(outcome) != int(np.argmin(expected)):
        bad.add("winner")
    refit = linear_fit(case, train, case["recipe"]["candidates"][int(np.argmin(expected))]["alpha"])
    test = [i for i, part in enumerate(case["parts"]) if part == "test"]
    if any(key[1] == "test" for key in table):  # builds that also score the retained test rows
        chosen = outcome["selected_variant_id"]
        alpha = case["recipe"]["candidates"][int(np.argmin(expected))]["alpha"]
        members = [linear_fit(case, f, alpha)(case["x"][test]) for f in fit]
        weights = [1 / table[chosen, "validation", fold]["metrics"]["rmse"] for fold in fold_ids]
        for fold, member in zip(fold_ids, members):
            score((chosen, "test", fold), test, member)
        score((None, "test", "avg"), test, np.mean(members, 0))
        score((None, "test", "w_avg"), test, np.average(members, 0, weights))
        score((chosen, "test", None), test, refit(case["x"][test]))
    (final,) = outcome["outputs"][0]["predictions"]
    rows = [pos[s] for s in final["sample_ids"]]
    if sorted(rows) != train or not close(final["values"], refit(case["x"][rows])):
        bad.add("refit")
    if not close(cold, refit(case["x"])):
        bad.add("replay")
    return bad


@pytest.mark.parametrize("seed", range(10))
def test_linear_selection_oof_refit_and_replay(seed):
    case = linear_case(seed)
    assert linear_errors(case, *run_linear(case)) == set()


def test_oracle_detects_deliberate_errors():
    case = linear_case(5)
    outcome, cold = run_linear(case)
    assert linear_errors(case, outcome, cold) == set()
    chosen = outcome["selected_variant_id"]
    block = lambda o: o["oof_averages"][0]["predictions"]
    metrics = lambda o, fold="avg": reports(o)[chosen, "validation", fold]["metrics"]
    folds = lambda o: o["effective_plan"]["fold_set"]["folds"]
    refit = lambda o: next(e for e in o["training_influence"]["entries"] if e["scope_id"].startswith("refit"))
    final = lambda o: o["outputs"][0]["predictions"][0]
    outside = case["ids"][case["parts"].index("test")]

    def swap(items, i=0, j=1):
        items[i], items[j] = items[j], items[i]

    def in_sample(o):
        values = dict(zip(final(o)["sample_ids"], final(o)["values"]))
        block(o)["values"][0] = values[block(o)["unit_ids"][0]["id"]]

    def leak_validation_row(o):
        folds(o)[0]["train_sample_ids"].append(folds(o)[0]["validation_sample_ids"][0])

    def mean_of_folds(o):
        metrics(o)["rmse"] = float(np.mean([metrics(o, f["fold_id"])["rmse"] for f in folds(o)]))

    def other_winner(o):
        o["selected_variant_id"] = next(v for v in variant_ids(o) if v != chosen)

    def float32(o):
        block(o)["values"] = np.float32(block(o)["values"]).astype(float).tolist()

    mutations = {
        "two OOF rows exchanged": lambda o: swap(block(o)["values"]),
        "OOF identities rotated": lambda o: block(o)["unit_ids"].append(block(o)["unit_ids"].pop(0)),
        "OOF row dropped": lambda o: (block(o)["values"].pop(), block(o)["unit_ids"].pop(), o["oof_averages"][0]["y_true"]["values"].pop()),
        "in-sample value used as OOF": in_sample,
        "OOF rounded to float32": float32,
        "OOF targets exchanged": lambda o: swap(o["oof_averages"][0]["y_true"]["values"]),
        "score is the mean of fold scores": mean_of_folds,
        "score off by one millionth": lambda o: metrics(o).update(rmse=metrics(o)["rmse"] * (1 + 1e-6)),
        "r2 sign": lambda o: metrics(o).update(r2=-metrics(o)["r2"]),
        "another candidate selected": other_winner,
        "validation row in fold training": leak_validation_row,
        "test row in the refit": lambda o: refit(o)["physical_sample_ids"].append(outside),
        "row missing from the refit": lambda o: refit(o)["physical_sample_ids"].pop(),
        "two refit predictions exchanged": lambda o: swap(final(o)["values"]),
    }
    if (None, "test", "avg") in reports(outcome):
        mutations["test average off by one millionth"] = lambda o: reports(o)[None, "test", "avg"]["metrics"].update(
            mae=reports(o)[None, "test", "avg"]["metrics"]["mae"] * (1 + 1e-6))
    missed = []
    for name, mutate in mutations.items():
        altered = copy.deepcopy(outcome)
        mutate(altered)
        if not linear_errors(case, altered, cold):
            missed.append(name)
    replays = {"replay rows shifted": np.roll(cold, 1, 0), "replay in float32": np.float32(cold).astype(float),
               "replay of a fold model": linear_fit(case, [i for i, k in enumerate(case["folds"]) if k and k != "k0"], 0.3)(case["x"])}
    missed += [name for name, altered in replays.items() if "replay" not in linear_errors(case, outcome, altered)]
    assert not missed


# Leakage and metamorphic properties -----------------------------------------


def test_rows_outside_training_change_nothing():
    case = linear_case(6)
    outcome, cold = run_linear(case)
    altered = copy.deepcopy(case)
    outside = [i for i, part in enumerate(case["parts"]) if part != "train"]
    altered["x"][outside] = altered["x"][outside] * -7 + 100
    altered["y"][outside] += 1e4
    other, _ = run_linear(altered)
    assert outside_test(other) == outside_test(outcome)
    assert other["variant_oof_averages"] == outcome["variant_oof_averages"]
    keep = [i for i in range(len(cold)) if i not in outside]
    without = {k: (v[keep] if isinstance(v, np.ndarray) else [v[i] for i in keep] if k in ("ids", "parts") else v)
               for k, v in case.items()}
    without["folds"] = case["folds"] and [case["folds"][i] for i in keep]
    assert oof_by_id(run_linear(without)[0]) == oof_by_id(outcome)


def test_held_out_targets_do_not_reach_their_own_predictions():
    case = linear_case(7)
    before = oof_by_id(run_linear(case)[0])
    altered = copy.deepcopy(case)
    held = [i for i, k in enumerate(case["folds"]) if k == "k0"]
    altered["y"][held] = altered["y"][held] * 3 + 50
    altered["recipe"]["candidates"] = case["recipe"]["candidates"][:1]
    case["recipe"]["candidates"] = case["recipe"]["candidates"][:1]
    before, after = oof_by_id(run_linear(case)[0]), oof_by_id(run_linear(altered)[0])
    own = {case["ids"][i] for i in held}
    assert all(before[s] == after[s] for s in own)
    assert all(before[s] != after[s] for s in set(before) - own)


def test_row_order_and_identity_names_do_not_change_declared_folds():
    case = linear_case(5)
    base, cold = run_linear(case)
    order = np.random.default_rng(0).permutation(len(case["ids"]))
    rename = {s: f"id{900 - i}" for i, s in enumerate(case["ids"])}
    moved = {**case, "x": case["x"][order], "y": case["y"][order]}
    moved |= {k: [case[k][i] for i in order] for k in ("parts", "folds")}
    moved["ids"] = [rename[case["ids"][i]] for i in order]
    other, moved_cold = run_linear(moved)
    assert winner(other) == winner(base)
    values = oof_by_id(other)
    for sample, value in oof_by_id(base).items():
        np.testing.assert_allclose(values[rename[sample]], value, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(moved_cold, cold[order], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("splitter, rmse_by_row", [(None, 0.592908388039), ("kbins_stratified", 0.527644092194)])
def test_undeclared_folds_do_not_depend_on_the_sample_names(splitter, rmse_by_row):
    """The published nirs4all-core 0.10.0 gives these scores when the names are already sorted."""
    r = np.random.default_rng(5)
    x = r.normal(size=(24, 6))
    y = x @ r.normal(size=6) + r.normal(size=24) * 0.5
    recipe = copy.deepcopy(RECIPE)
    if splitter:
        recipe["steps"].insert(0, {"method_id": f"splitters.{splitter}", "role": "splitter",
                                   "params": {"test_size": 0.25, "seed": 3}})
    names = [f"s{i:02d}" for i in range(24)]
    for ids in (names, [names[i] for i in r.permutation(24)]):
        outcome = core.run_pipeline(record(x, y, ids), recipe).outcome
        assert close(cv_rmse(outcome), [rmse_by_row], 1e-10)
        if splitter is None:
            assert [set(held) for _, held in fold_sides(outcome)] == [set(ids[0::2]), set(ids[1::2])]


def test_default_folds_and_scores_equal_scikit_learn_on_the_rows_as_given():
    """Names `s0` to `s29` sort as text in another order than the rows, which are dealt in turn."""
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import PredefinedSplit

    r = np.random.default_rng(6)
    x = r.normal(size=(30, 4))
    y = x @ r.normal(size=4) + r.normal(size=30) * 0.3
    recipe = {"steps": [ridge_step(alpha=0.5)], "candidates": [{}]}
    folds = list(PredefinedSplit(np.arange(30) % 2).split())
    oof = np.empty(30)
    for fit, held in folds:
        oof[held] = Ridge(alpha=0.5).fit(x[fit], y[fit]).predict(x[held])
    for ids in ([f"s{i}" for i in range(30)], [f"s{i}" for i in r.permutation(30)], [f"s{i:02d}" for i in range(30)]):
        outcome = core.run_pipeline(record(x, y, ids), recipe).outcome
        assert fold_sides(outcome) == [({ids[i] for i in fit}, {ids[i] for i in held}) for fit, held in folds]
        assert close(cv_rmse(outcome), [rmse(y, oof)], 1e-10)


def test_equal_candidates_keep_the_best_score():
    """The documented grid rule only fixes which of the equal candidates is reported."""
    case = linear_case(4)
    case["recipe"]["candidates"] += case["recipe"]["candidates"][:1]
    case["recipe"]["candidates"][-1] = dict(case["recipe"]["candidates"][0], center_x=True)
    outcome, _ = run_linear(case)
    values = cv_rmse(outcome)
    assert values[winner(outcome)] == min(values) and values[0] == values[-1]


def test_binary64_and_thread_count(monkeypatch):
    r = np.random.default_rng(3)
    n, offset = 18, 1e6
    x = r.normal(size=(n, 3)) * 1e-3 + offset  # variation lost by any float32 step
    y = x[:, 0] + r.normal(size=n) * 1e-4
    ids = [f"s{i:02d}" for i in range(n)]
    recipe = {"steps": [SCALE, ridge_step()], "candidates": [{"alpha": 0.1}]}
    expected = np.empty(n)
    for k in range(2):
        fit, held = np.arange(1 - k, n, 2), np.arange(k, n, 2)
        z = standardize(x[fit])
        expected[held] = ridge(z(x[fit]), y[fit], 0.1)(z(x[held]))
    seen = []
    for threads in ("1", "8"):
        for name in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            monkeypatch.setenv(name, threads)
        seen.append(core.run_pipeline(record(x, y, ids), recipe).outcome)
    assert seen[0]["score_set"] == seen[1]["score_set"] and seen[0]["outputs"] == seen[1]["outputs"]
    policy = [{"source_id": "spectra", "encoder": "identity", "missing_policy": "reject"}]
    seen.append(core.run_multimodal(record(x, y, ids), recipe, policy).outcomes[0])
    for outcome in seen:
        assert np.abs(oof_array(outcome, ids) - expected).max() < 1e-5 * y.std()


# Groups, repetitions and splitters ------------------------------------------


def related_case():
    """Exact replicates of a target that carries no signal."""
    r = np.random.default_rng(5)
    x, y = np.repeat(r.normal(size=(12, 30)), 2, 0), np.repeat(r.normal(size=12), 2)
    ids = [f"s{i:02d}" for i in range(24)]
    return x, y, ids, [f"u{i // 2}" for i in range(24)]


RECIPE = {"steps": [ridge_step()], "candidates": [{"alpha": 0.01}]}


def shared_units(outcome, ids, units):
    unit = dict(zip(ids, units))
    return sum(len({unit[s] for s in a} & {unit[s] for s in b}) for a, b in fold_sides(outcome))


@pytest.mark.parametrize("relation", ["groups", "units", "origins"])
@pytest.mark.parametrize("method", ["splitters.binned_strat_group_kfold", "splitters.spxy_g_fold"])
def test_group_splitters_keep_related_rows_together(method, relation):
    x, y, ids, units = related_case()
    splitter = {"method_id": method, "role": "splitter", "params": {"n_splits": 3},
                "fit_inputs": {"groups": {"relations": True}}}
    related = {"origins": [ids[2 * (i // 2)] for i in range(24)]}.get(relation, units)
    outcome = core.run_pipeline(
        record(x, y, ids, **{relation: related}), {**RECIPE, "steps": [splitter, *RECIPE["steps"]]}).outcome
    assert len(fold_sides(outcome)) == 3 and shared_units(outcome, ids, units) == 0


def test_related_rows_without_folds_stay_together():
    x, y, ids, units = related_case()
    for relation in ("groups", "units", "origins"):
        related = [ids[2 * (i // 2)] for i in range(24)] if relation == "origins" else units
        outcome = core.run_pipeline(record(x, y, ids, **{relation: related}), RECIPE).outcome
        assert len(fold_sides(outcome)) == 2 and shared_units(outcome, ids, units) == 0


@pytest.mark.parametrize("route", ["splitter", "group splitter"])
@pytest.mark.parametrize("relation", ["units", "origins"])
def test_groups_do_not_hide_repeated_units(route, relation):
    """Every declared group is alone, so only the unit or origin joins the replicates."""
    x, y, ids, units = related_case()
    data = record(x, y, ids, groups=ids, **{relation: units})
    recipe = copy.deepcopy(RECIPE)
    if route == "splitter":
        recipe["steps"].insert(0, {"method_id": "splitters.kbins_stratified", "role": "splitter",
                                   "params": {"test_size": 0.25, "seed": 3}})
    if route == "group splitter":
        recipe["steps"].insert(0, {"method_id": "splitters.spxy_g_fold", "role": "splitter",
                                   "params": {"n_splits": 3}, "fit_inputs": {"groups": {"relations": True}}})
    crossing = f"leaks {'independent unit' if relation == 'units' else 'origin sample'} `u"
    with pytest.raises(RuntimeError, match=crossing):
        core.run_pipeline(data, recipe)


@pytest.mark.parametrize("relation", ["units", "origins"])
def test_declared_folds_follow_every_relation(relation):
    """A group joins s0-s2 and a unit or origin joins s2-s3: the four rows are one block."""
    x, y, ids, units = related_case()
    groups = [f"g{i}" for i in range(24)]
    groups[0] = groups[2] = "shared"
    names = [f"f{(i // 2) % 3}" for i in range(24)]
    data = dict(groups=groups, **{relation: units})
    with pytest.raises(RuntimeError, match="unit cannot cross partitions or folds"):
        core.run_pipeline(record(x, y, ids, folds=names, **data), RECIPE)
    names[2] = names[3] = names[0]
    outcome = core.run_pipeline(record(x, y, ids, folds=names, **data), RECIPE).outcome
    assert shared_units(outcome, ids, units) == shared_units(outcome, ids, groups) == 0
    oof, _ = cross_validate(x, y, names, lambda rows: ridge(x[rows], y[rows], 0.01))
    assert close(oof_array(outcome, ids), oof)
    # The target carries no signal: a model that saw the other replicate has an R2 near 1.
    assert scores(y, oof)["r2"] < 0.2


def kennard_stone(distance, count):
    chosen = sorted(np.unravel_index(np.argmax(distance), distance.shape))
    while len(chosen) < count:
        rest = [i for i in range(len(distance)) if i not in chosen]
        chosen.append(rest[int(np.argmax(distance[np.ix_(rest, chosen)].min(1)))])
    return sorted(int(i) for i in chosen)


def distances(a):
    return np.sqrt(((a[:, None] - a[None]) ** 2).sum(-1))


def test_native_holdout_split_and_documented_refit_rows():
    case = linear_case(9)
    x, y, ids = case["x"], case["y"][:, 0], case["ids"]
    splitter = {"method_id": "splitters.kennard_stone", "role": "splitter", "params": {"test_size": 0.25}}
    model = core.run_pipeline(record(x, y, ids), {
        "steps": [splitter, SCALE, ridge_step()], "candidates": [{"alpha": 0.1}, {"alpha": 10.0}]})
    ((fit_ids, held_ids),) = fold_sides(model.outcome)
    held = [i for i, s in enumerate(ids) if s in held_ids]
    fit = [i for i, s in enumerate(ids) if s in fit_ids]
    assert fit == kennard_stone(distances(x), len(fit)) and len(held) == math.ceil(0.25 * len(ids))
    z = standardize(x[fit])
    models = [ridge(z(x[fit]), y[fit], a) for a in (0.1, 10.0)]
    expected = [rmse(y[held], m(z(x[held]))) for m in models]
    assert close(cv_rmse(model.outcome), expected) and winner(model.outcome) == int(np.argmin(expected))
    # With a declared holdout the winner is refitted on the training rows only.
    assert close(flat_replay(model, x, ids), models[winner(model.outcome)](z(x)))


# Filters, augmentation, weights, masks --------------------------------------


def small_case(seed, p=6, n=24):
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, p)).cumsum(1)
    y = x @ r.normal(size=p) * 0.3 + r.normal(size=n) * 0.4
    return x, y, [f"s{i:02d}" for i in r.permutation(n)], [f"f{i % 3}" for i in range(n)]


def cross_validate(x, y, folds, fit):
    """OOF and refit predictions of ``fit(x, y, rows)``."""
    folds, oof = np.array(folds), np.empty(len(y))
    for k in sorted(set(folds)):
        oof[folds == k] = fit(np.flatnonzero(folds != k))(x[folds == k])
    return oof, fit(np.arange(len(y)))(x)


def test_sample_filter_removes_fit_rows_only():
    x, y, ids, folds = small_case(1)
    y[[4, 14]] += [40, -60]  # in two different folds
    step = {"method_id": "filters.y_outlier", "role": "sample_filter", "params": {"method": "iqr", "threshold": 1.5}}
    model = core.run_pipeline(record(x, y, ids, folds=folds),
                              {"steps": [step, ridge_step()], "candidates": [{"alpha": 0.1}]})

    def fit(rows):
        low, high = np.percentile(y[rows], [25, 75])
        kept = rows[np.abs(y[rows] - (low + high) / 2) <= 2 * (high - low)]
        assert len(kept) < len(rows)
        return ridge(x[kept], y[kept], 0.1)

    oof, refit = cross_validate(x, y, folds, fit)
    # Excluded rows are still predicted and scored in validation.
    assert close(oof_array(model.outcome, ids), oof) and close(cv_rmse(model.outcome), [rmse(y, oof)])
    assert close(flat_replay(model, x, ids), refit)


def test_augmentation_adds_training_rows_only():
    x, y, ids, folds = small_case(2, p=20)
    step = {"method_id": "augmentation.spectral.unsharp_mask", "role": "augmenter",
            "params": {"amount_lo": 0.4, "amount_hi": 0.4, "sigma": 1.0, "kernel_width": 11},
            "augmentation_policy": {"sample_scope": "train_only", "feature_scope": "none"}}
    model = core.run_pipeline(record(x, y, ids, folds=folds),
                              {"steps": [step, ridge_step()], "candidates": [{"alpha": 0.1}]})
    kernel = np.exp(-0.5 * np.arange(-5, 6) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(x, ((0, 0), (5, 5)), mode="symmetric")
    blurred = np.stack([padded[:, j:j + 11] @ kernel for j in range(20)], 1)
    sharp = x + 0.4 * (x - blurred)
    fit = lambda rows: ridge(np.vstack([x[rows], sharp[rows]]), np.r_[y[rows], y[rows]], 0.1)
    oof, refit = cross_validate(x, y, folds, fit)
    assert close(oof_array(model.outcome, ids), oof) and close(flat_replay(model, x, ids), refit)


def weighted_pls(x, y, w, components, scale):
    """PLS1 on centred data with rows multiplied by the root of their weight."""
    mx, my, positive = np.average(x, 0, w), np.average(y, weights=w), np.count_nonzero(w)
    s = np.sqrt(w @ (x - mx) ** 2 / w.sum() * positive / (positive - 1)) if scale else np.ones(x.shape[1])
    e, u = np.sqrt(w)[:, None] * (x - mx) / s, np.sqrt(w) * (y - my)
    krylov = [e.T @ u]
    for _ in range(components - 1):
        krylov.append(e.T @ (e @ krylov[-1]))
    basis = np.linalg.qr(np.stack(krylov, 1))[0]  # PLS1 is least squares in this space
    beta = basis @ np.linalg.lstsq(e @ basis, u, rcond=None)[0]
    return lambda a: my + ((a - mx) / s) @ beta


@pytest.mark.parametrize("scale", [False, True])
def test_sample_weights_follow_identities(scale):
    x, y, ids, folds = small_case(3)
    w = np.random.default_rng(3).uniform(0.2, 4, len(y))
    w[[2, 9]] = 0
    step = {"method_id": "models.regularized.weighted_pls", "role": "regressor",
            "params": {"scale_x": scale, "scale_y": False}, "fit_inputs": {"sample_weight": {"metadata": "w"}}}
    model = core.run_pipeline(
        record(x, y, ids, folds=folds), {"steps": [step], "candidates": [{"n_components": 1}, {"n_components": 2}]},
        operands={"metadata": {"w": dict(reversed(list(zip(ids, w.tolist()))))}})
    results = [cross_validate(x, y, folds, lambda rows, c=c: weighted_pls(x[rows], y[rows], w[rows], c, scale))
               for c in (1, 2)]
    expected = [rmse(y, oof) for oof, _ in results]
    assert close(cv_rmse(model.outcome), expected) and winner(model.outcome) == int(np.argmin(expected))
    assert close(flat_replay(model, x, ids), results[int(np.argmin(expected))][1])


@pytest.mark.parametrize("target", [0, 1])
def test_missing_targets_are_neither_fitted_nor_scored(target):
    x, y, ids, folds = small_case(4)
    y = np.c_[y, x[:, 0] * 4 - y]
    mask = np.random.default_rng(4).random(y.shape) > 0.25
    hidden = np.where(mask, y, 777.0)
    step = ridge_step()
    step["fit_inputs"] = {"y": {"target": f"t{target}"}}
    model = core.run_pipeline(record(x, hidden, ids, folds=folds, mask=mask, names=["t0", "t1"]),
                              {"steps": [SCALE, step], "candidates": [{"alpha": 0.1}, {"alpha": 20.0}]})
    seen = mask[:, target]

    def fit(rows, alpha):  # X steps use every training row, the model only observed targets
        z, known = standardize(x[rows]), rows[seen[rows]]
        predict = ridge(z(x[known]), y[known, target], alpha)
        return lambda a: predict(z(a))

    results = [cross_validate(x, y, folds, lambda rows, a=a: fit(rows, a)) for a in (0.1, 20.0)]
    expected = [rmse(y[seen, target], oof[seen]) for oof, _ in results]
    assert close(cv_rmse(model.outcome), expected) and winner(model.outcome) == int(np.argmin(expected))
    assert close(flat_replay(model, x, ids), results[int(np.argmin(expected))][1])


# Classification -------------------------------------------------------------


@pytest.mark.parametrize("seed", range(3))
def test_classification_metrics_labels_and_selection(seed):
    r = np.random.default_rng(seed)
    n, labels = 36, np.array([[0, 1], [3, 7, 12], [2, 5, 10]][seed])
    y = labels[r.choice(len(labels), n, p=[[0.8, 0.2], [0.6, 0.3, 0.1], [0.4, 0.3, 0.3]][seed])]
    y[:9] = np.resize(labels, 9)
    x = r.normal(size=(n, 6)) + (y[:, None] == np.resize(labels, 6)) * 1.5
    ids, folds = [f"s{i}" for i in r.permutation(n)], [f"f{i % 3}" for i in range(n)]
    if seed == 2:  # one class is absent from the training rows of its own fold
        folds = ["f2" if c == 2 else f"f{i % 2}" for i, c in enumerate(y)]
    step = {"method_id": "models.classification.pls_da", "role": "classifier", "params": {}}
    components = [1, 2, 4]
    model = core.run_pipeline(record(x, y, ids, folds=folds, task="classification"),
                              {"steps": [step], "candidates": [{"n_components": c} for c in components]})

    def fit(rows, c):
        known = np.unique(y[rows])
        predict = pls(x[rows], (y[rows][:, None] == known) * 1.0, c)
        return lambda a: known[predict(a).argmax(1)]

    results = [cross_validate(x, y, folds, lambda rows, c=c: fit(rows, c)) for c in components]
    table = [reports(model.outcome)[v, "validation", "avg"]["metrics"] for v in variant_ids(model.outcome)]
    balanced = [balanced_accuracy_score(y, oof) for oof, _ in results]
    assert close([t["accuracy"] for t in table], [np.mean(oof == y) for oof, _ in results])
    assert close([t["balanced_accuracy"] for t in table], balanced)
    assert close([t["f1"] for t in table], [f1_score(y, oof, average="weighted", zero_division=0) for oof, _ in results])
    chosen = winner(model.outcome)
    assert balanced[chosen] == max(balanced)
    assert np.array_equal(oof_array(model.outcome, ids), results[chosen][0])
    assert np.array_equal(flat_replay(model, x, ids), results[chosen][1])


# Stacking -------------------------------------------------------------------


@pytest.mark.parametrize("related", [None, "groups", "units"])
def test_stack_meta_model_sees_only_nested_oof(related):
    r = np.random.default_rng(8)
    x, y, ids, _ = small_case(8)
    n = len(y)
    pair = np.arange(n) // 2
    groups = [f"g{i}" for i in pair]
    declared = {None: {}, "groups": {"groups": groups}, "units": {"groups": ids, "units": groups}}[related]
    if related == "units":  # every declared group is alone; a block has the smallest label in it
        groups = [min(ids[j] for j in range(n) if pair[j] == g) for g in pair]
        with pytest.raises(RuntimeError, match="has conflicting observed targets"):
            core.run_pipeline(record(x, y, ids, **declared), RECIPE)
        y = y[2 * pair]  # a unit is one measured thing, with one value
    parts = ["test" if g in (1, 6) else "train" for g in pair]
    folds = [f"f{g % 3}" if part == "train" else None for g, part in zip(pair, parts)]
    alphas, penalty = [0.05, 20.0], 0.75
    stack = {"method_id": "models.ensembles.moment_stack", "bases": [ridge_step(alpha=a) for a in alphas],
             "inner_folds": 2, "ridge_lambda": penalty}
    data = record(x, y, ids, folds=folds, parts=parts, **declared)
    model = core.run_pipeline(data, stack=stack)

    def bases(rows):
        fitted = [ridge(x[rows], y[rows], a) for a in alphas]
        return lambda a: np.stack([f(a) for f in fitted], 1)

    def fit(rows):
        rows = sorted(rows, key=lambda i: ids[i])
        if related:  # equal-sized groups go in name order to the smaller side
            inner = [[], []]
            for g in sorted({groups[i] for i in rows}):
                inner[len(inner[1]) < len(inner[0])] += [i for i in rows if groups[i] == g]
        else:
            inner = [rows[0::2], rows[1::2]]
        features = np.empty((n, len(alphas)))
        features[inner[0]], features[inner[1]] = bases(inner[1])(x[inner[0]]), bases(inner[0])(x[inner[1]])
        z = standardize(features[rows])
        meta, base = ridge(z(features[rows]), y[rows], penalty), bases(rows)
        return lambda a: meta(z(base(a)))

    train = [i for i in range(n) if parts[i] == "train"]
    expected = {}
    for k in ("f0", "f1", "f2"):
        held = [i for i in train if folds[i] == k]
        expected |= dict(zip(held, fit([i for i in train if folds[i] != k])(x[held])))
    outcome = model.outcome
    assert close(oof_array(outcome, [ids[i] for i in train], "model:ridge"), [expected[i] for i in train])
    assert close(flat_replay(model, x, ids), fit(train)(x))
    outside = [i for i in range(n) if parts[i] == "test"]
    x2, y2 = x.copy(), y.copy()
    x2[outside], y2[outside] = r.normal(size=(len(outside), x.shape[1])) * 50, -999
    other = core.run_pipeline(record(x2, y2, ids, folds=folds, parts=parts, **declared), stack=stack)
    assert outside_test(other.outcome) == outside_test(outcome)
    for block in outcome["outputs"][0]["predictions"]:
        if block["partition"] == "test":
            rows = [ids.index(s) for s in block["sample_ids"]]
            assert sorted(rows) == outside and close(np.ravel(block["values"]), fit(train)(x[rows]))


# PLS recipes, calibration and tuning ----------------------------


def pls_steps(preprocessing, **params):
    steps = [] if preprocessing == "raw" else [
        {"class": "n4m:preprocessing.scatter.snv", "params": {"ddof": 0}},
        {"class": "n4m:preprocessing.derivatives.savitzky_golay",
         "params": {"window_length": 5, "polyorder": 2, "deriv": 0, "mode": "interp"}},
    ]
    steps.append({"model": {"class": "n4m:models.pls.pls_regression",
                            "params": {"solver": "nipals", "scale_y": True, **params}}})
    return steps


@pytest.mark.parametrize(("seed", "preprocessing"), [(11, "raw"), (12, "snv_savgol")])
def test_pls_archive_calibration_and_retraining(tmp_path, seed, preprocessing):
    x, y, ids, _ = small_case(seed, p=9)
    components = [3, 1, 2]
    steps = pls_steps(preprocessing, scale_x=True, n_components={"_or_": components})
    prepare = (lambda a: a) if preprocessing == "raw" else (lambda a: savgol(snv(a)))

    def scores(x, y):
        features = prepare(x)
        folds = [f"f{k % 2}" for k in range(len(y))]
        return [rmse(y, cross_validate(features, y, folds, lambda rows: pls(features[rows], y[rows], n))[0])
                for n in components]

    recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps}
    model = core.run_pipeline(record(x, y, ids), recipe)
    outcome = model.outcome
    expected = scores(x, y)
    best = components[int(np.argmin(expected))]
    assert close(cv_rmse(outcome), expected, 1e-8) and components[winner(outcome)] == best
    fit = pls(prepare(x), y, best)

    def refit(rows):
        return fit(prepare(rows))

    assert close(flat_replay(model, x, ids), refit(x), 1e-8)

    archive = model.export(tmp_path / "model.n4a")
    code = ("import json,sys,nirs4all_core as c;q=json.load(sys.stdin);"
            "print(json.dumps(c.load_model(sys.argv[1]).predict(q['x'],sample_ids=q['ids'])['outputs'][0]['predictions'][0]['values']))")
    fresh = subprocess.run([sys.executable, "-c", code, str(archive)], check=True, text=True,
                           input=json.dumps({"x": x.tolist(), "ids": ids}), capture_output=True).stdout
    assert np.array_equal(np.ravel(json.loads(fresh)), flat_replay(model, x, ids))

    r = np.random.default_rng(seed)
    xc, yc = r.normal(size=(13, 9)).cumsum(1), r.normal(size=13)
    coverages, cohort = [0.5, 0.8, 0.95], [f"c{i}" for i in r.permutation(13)]
    with pytest.raises(RuntimeError):  # rank 14 of 13 has no finite radius
        core.calibrate_pipeline(model, record(xc, yc, cohort), coverages=coverages)
    with pytest.warns(UserWarning, match="intervals are infinite"):
        core.calibrate_pipeline(archive, record(xc, yc, cohort), coverages=coverages,
                                small_sample_policy="unbounded", archive=tmp_path / "c.n4a")
    residuals, xt, yt = np.sort(np.abs(yc - refit(xc))), r.normal(size=(8, 9)).cumsum(1), r.normal(size=8) * 3
    test_ids = [f"t{i}" for i in range(8)]
    prediction = core.predict_intervals(tmp_path / "c.n4a", record(xt, yt, test_ids))
    for coverage, block in zip(coverages, prediction["results"], strict=True):
        cells = [row[0] for row in block["cells"]]
        rank = math.ceil(14 * Fraction(str(coverage)))
        if rank > 13:
            assert all(cell["status"] == "unbounded" for cell in cells)
            continue
        low, high = np.array([[c["lower"], c["upper"]] for c in cells]).T
        assert close(low, refit(xt) - residuals[rank - 1], 1e-8) and close(high, refit(xt) + residuals[rank - 1], 1e-8)
        assert block["row_metrics"]["observed_coverage"] == np.mean((low <= yt) & (yt <= high))

    x2, y2 = r.normal(size=(18, 9)).cumsum(1), r.normal(size=18)
    new_ids = [f"n{i:02d}" for i in range(18)]
    again = model.retrain(record(x2, y2, new_ids))
    best = components[int(np.argmin(scores(x2, y2)))]  # selection runs again
    assert close(flat_replay(again, x, ids), pls(prepare(x2), y2, best)(prepare(x)), 1e-8)


@pytest.mark.parametrize(("metric", "sampler"), [("rmse", "random"), ("r2", "tpe")])
def test_tuning_scores_winner_and_resume(tmp_path, metric, sampler):
    x, y, ids, _ = small_case(21, p=9)
    from sklearn.metrics import r2_score, root_mean_squared_error
    from sklearn.model_selection import PredefinedSplit

    data = record(x, y, ids)
    steps = pls_steps("snv_savgol")
    options = {"seed": 91, "sampler": sampler, "metric": metric, "direction": "maximize" if metric == "r2" else "minimize",
               "space": {"model.n_components": {"type": "int", "low": 1, "high": 3}, "model.scale_x": [False, True]}}

    def run(count, checkpoint=None):
        recipe = {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps, "tuning": dict(options, n_trials=count)}
        return core.run_pipeline(data, recipe, search_checkpoint=checkpoint)

    def history(model):
        return [(trial["params"], trial["score"]) for trial in model.outcome["variant_records"]]

    study = run(5)
    score = r2_score if metric == "r2" else root_mean_squared_error
    folds = PredefinedSplit(np.arange(len(y)) % 2)
    features = savgol(snv(x))
    for params, actual in history(study):
        estimator = PLSRegression(params["model.n_components"], scale=params["model.scale_x"])
        expected = [score(y[test], estimator.fit(features[train], y[train]).predict(features[test])) for train, test in folds.split()]
        assert actual == pytest.approx(np.mean(expected), abs=1e-10)
    best = (max if metric == "r2" else min)(history(study), key=lambda trial: trial[1])[0]
    refit = pls(features, y, best["model.n_components"], best["model.scale_x"])
    assert close(flat_replay(study, x, ids), refit(features), 1e-8)
    storage = str(tmp_path / "study.json")
    part = run(2, {"storage": storage})
    resumed = run(5, {"storage": storage, "resume": True})
    assert history(part) == history(study)[:2]
    assert history(resumed) == history(study)
    assert resumed.outcome["execution_bundle"]["refit_artifacts"] == study.outcome["execution_bundle"]["refit_artifacts"]
    assert np.array_equal(flat_replay(resumed, x, ids), flat_replay(study, x, ids))


# Portable pipelines ---------------------------------------------------------

PORTABLE = {
    "snv": {"class": "nirs4all.operators.transforms.StandardNormalVariate"},
    "derivative": {"class": "nirs4all.operators.transforms.SavitzkyGolay",
                   "params": {"window_length": 5, "polyorder": 2, "deriv": 1, "mode": "interp"}},
    "scale": {"class": "n4m:preprocessing.scaling.standard_scale"},
}


def chain(names, train):
    """Fit the named steps on ``train`` and return the composed map."""
    maps = []
    for name in names:
        maps.append({"snv": lambda _: snv, "derivative": lambda _: lambda a: savgol(a, 1), "scale": standardize}[name](train))
        train = maps[-1](train)

    def apply(a):
        for f in maps:
            a = f(a)
        return a

    return apply


@pytest.mark.parametrize(("splitter", "before", "after", "branches"), [
    ("nirs4all.operators.splitters.KennardStoneSplitter", ["snv"], ["scale"], None),
    ("nirs4all.operators.splitters.KennardStoneSplitter", [], ["snv"], [["scale"], ["derivative", "scale"]]),
    ("n4m.SPXY", ["scale"], [], [["snv"], ["derivative"]]),
    ("n4m.SPXY", [], ["derivative"], None),
    (None, [], ["scale"], None),
])
def test_portable_split_branches_and_sweep(splitter, before, after, branches):
    x, y, ids, _ = small_case(31, p=10, n=30)
    steps = [PORTABLE[s] for s in before]
    if splitter:
        steps.append({"class": splitter, "params": {"test_size": 0.3}})
    steps += [PORTABLE[s] for s in after]
    if branches:
        steps += [{"branch": {f"b{i}": [PORTABLE[s] for s in b] for i, b in enumerate(branches)}}, {"merge": "features"}]
    steps.append({"model": {"class": "sklearn.cross_decomposition.PLSRegression"}, "_range_": [1, 3, 1], "param": "n_components"})
    result = core.run_portable_pipeline({"pipeline": steps}, {"X": x, "y": y, "sample_ids": ids})
    fit = held = list(range(30))
    if splitter:  # the split sees earlier steps, never later ones
        distance = distances(chain(before, x)(x))
        if splitter == "n4m.SPXY":
            gap = np.abs(y[:, None] - y[None])
            distance = distance / distance.max() + gap / gap.max()
        fit = kennard_stone(distance, 21)
        held = [i for i in range(30) if i not in fit]
    assert sorted(result["split"]["trainIndices"]) == fit and sorted(result["split"]["testIndices"]) == held
    held = result["split"]["testIndices"]
    common = chain(before + after, x[fit])
    parts = [chain(b, common(x[fit])) for b in branches or [[]]]
    features = lambda a: np.hstack([part(common(a)) for part in parts])
    expected = []
    for components, variant in zip((1, 2, 3), result["variants"], strict=True):
        prediction = pls(features(x[fit]), y[fit], components)(features(x[held]))
        assert variant["n_components"] == components and close(variant["predictions"], prediction, 1e-7)
        expected.append(rmse(y[held], prediction))
    assert close([v["rmse"] for v in result["variants"]], expected, 1e-7)
    assert result["selected"]["n_components"] == 1 + int(np.argmin(expected))


# Multimodal -----------------------------------------------------------------


@pytest.mark.parametrize("seed", range(2))
def test_multimodal_alignment_masks_and_targets(seed):
    r = np.random.default_rng(seed + 40)
    n = 24
    ids = [f"s{i:02d}" for i in r.permutation(n)]
    x = r.normal(size=(n, 3)) * 3 + 1
    lengths = [0 if i in (3, 11) else int(r.integers(1, 6)) for i in range(n)]
    series = [r.normal(size=(k, 2)) + i * 0.1 for i, k in enumerate(lengths)]
    clocks = [np.cumsum(r.uniform(0.1, 1, k)) for k in lengths]
    encoded = np.array([
        np.r_[np.stack([s.mean(0), s.std(0), s.min(0), s.max(0)], 1).ravel(), len(s), t[-1] - t[0], 1] if len(s) else np.zeros(11)
        for s, t in zip(series, clocks)])
    features = np.c_[x, encoded]
    y = np.c_[x[:, 0] + encoded[:, 0], x[:, 1] * 3] + r.normal(size=(n, 2)) * 0.2
    mask = r.random((n, 2)) > 0.2
    parts = ["test" if i % 7 == 3 else "train" for i in range(n)]
    folds = [f"f{i % 3}" if part == "train" else None for i, part in enumerate(parts)]
    data = record(x, y, ids, parts=parts, folds=folds, mask=mask, names=["a", "b"])
    order = r.permutation(n)  # the second source lists its samples in another order
    data["dataset"]["sources"].append({
        "name": "kinetics", "source_kind": "ragged_series", "sample_ids": [ids[i] for i in order],
        "representation_id": "series_mv", "axes": ["sample", "time", "variable"],
        "array": {"dtype": "float64", "shape": [sum(lengths), 2], "values": np.vstack([series[i] for i in order]).tolist()},
        "offsets": {"dtype": "int64", "shape": [n + 1], "values": np.cumsum([0] + [lengths[i] for i in order]).tolist()},
        "time_coordinates": {"dtype": "float64", "shape": [sum(lengths)], "values": np.concatenate([clocks[i] for i in order]).tolist()},
        "channel_names": ["a", "b"], "time_unit": "s",
        "presence_mask": {"dtype": "bool", "shape": [n], "values": [lengths[i] > 0 for i in order]},
    })
    policies = [{"source_id": "spectra", "encoder": "identity", "missing_policy": "reject"},
                {"source_id": "kinetics", "encoder": "ragged_summary", "missing_policy": "zero_with_indicator"}]
    alphas = [0.01, 1.0, 100.0]
    model = core.run_multimodal(data, {"steps": [SCALE, ridge_step()], "candidates": [{"alpha": a} for a in alphas]}, policies)
    query = copy.deepcopy(data)
    query["fold_ids"] = [None] * n
    query["dataset"].update(y=None, target_mask=None)
    query["dataset"]["partitions"]["values"] = ["predict"] * n
    cold = model.predict(query)["target_results"]
    train = np.array([i for i in range(n) if parts[i] == "train"])
    labels = np.array([folds[i] for i in train])
    for j, (outcome, result) in enumerate(zip(model.outcomes, cold, strict=True)):
        def fit(rows, alpha, j=j):
            z, known = standardize(features[rows]), rows[mask[rows, j]]
            predict = ridge(z(features[known]), y[known, j], alpha)
            return lambda a: predict(z(a))

        expected = []
        for alpha in alphas:
            oof = np.empty(n)
            for k in ("f0", "f1", "f2"):
                oof[train[labels == k]] = fit(train[labels != k], alpha)(features[train[labels == k]])
            known = train[mask[train, j]]
            expected.append(rmse(y[known, j], oof[known]))
        best = int(np.argmin(expected))
        assert close(cv_rmse(outcome), expected) and winner(outcome) == best
        assert result["target_name"] == "ab"[j]
        (block,) = result["replay"]["outputs"][0]["predictions"]
        assert block["sample_ids"] == ids
        assert close(np.ravel(block["values"]), fit(train, alphas[best])(features))
