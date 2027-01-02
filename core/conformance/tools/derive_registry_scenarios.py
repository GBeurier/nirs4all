"""Derive data and anchors for the registry, structural and classification scenarios.

Offline tool, never part of an SDK test run. Every expected value is computed
twice: by composing Methods (n4m) roles on the declared rows, and by an
independent reference (NumPy, SciPy, sklearn) where one exists. The anchor
stores the composition and `provenance.cross_checks` records the largest
difference from the reference; the tool stops when it exceeds the stated
bound. Families whose anchor shares the component under test (PLS-logistic,
SPXY group folds) say so in `provenance.shares_component`: they check the
wiring, not the algorithm. The seeded augmenters and SparsePLSDA name there
what their reference leaves open.
Default folds, masked regression and PLS-LDA anchors come from the sklearn reference alone.

    python derive_registry_scenarios.py [<scenarios-dir>]
"""

from __future__ import annotations

import copy
import json
import sys
from importlib.metadata import version
from pathlib import Path

import n4m.roles as roles
import numpy as np
from scipy.signal import savgol_filter
from sklearn.compose import TransformedTargetRegressor
from sklearn.cross_decomposition import PLSSVD, PLSRegression
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import StandardScaler

PACK = Path(__file__).resolve().parents[1]
BOUND = 1e-9


def provenance(method: str, origin: str, shares: str | None = None, **checks) -> dict:
    out = {
        "method": method,
        "tool": "tools/derive_registry_scenarios.py",
        "owners": {"nirs4all-methods": version("nirs4all-methods")},
        "origin": origin,
        "cross_checks": checks,
    }
    if shares:
        out["shares_component"] = shares
    return out


def write(path: Path, value, indent=None) -> None:
    path.write_text(json.dumps(value, indent=indent, allow_nan=False) + "\n")
    print(path.name)


def max_abs(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


# ------------------------------------------------------------ transforms and models


def ref_msc(fit, rows):
    mean = fit.mean(0)
    slope, offset = np.polyfit(mean, rows.T, 1)
    return (rows - offset[:, None]) / slope[:, None]


def transform(name, params, fit, rows, reference):
    if reference:
        if name == "snv":
            return (rows - rows.mean(1, keepdims=True)) / rows.std(1, keepdims=True)
        if name == "msc":
            return ref_msc(fit, rows)
        if name == "scale":
            return StandardScaler().fit(fit).transform(rows)
        if name == "savgol":
            return savgol_filter(rows, params["window_length"], params["polyorder"], deriv=0, mode="interp")
        if name == "first_derivative":
            return np.gradient(rows, axis=1, edge_order=2)
        if name == "detrend":
            t = np.arange(rows.shape[1])
            slope, offset = np.polyfit(t, rows.T, 1)
            return rows - (slope[:, None] * t + offset[:, None])
    cls = {
        "snv": roles.SNV, "msc": roles.MSC, "scale": roles.StandardScale, "savgol": roles.SavitzkyGolay,
        "first_derivative": roles.FirstDerivative, "detrend": roles.Detrend,
        "pca": roles.FlexiblePCA, "svd": roles.FlexibleSVD,
    }[name]
    return np.asarray(cls(**params).fit(fit).transform(rows), dtype=float)


def predict(name, params, x, y, rows, reference):
    p = dict(params)
    on_target = p.pop("on_target", False)  # a standard scale of the target, learned from the rows of the fit
    if reference and on_target:
        return TransformedTargetRegressor(sklearn_model(name, p), transformer=StandardScaler()).fit(x, y).predict(rows)
    if reference:
        return sklearn_model(name, p).fit(x, y).predict(rows)
    cls = {"ridge": roles.Ridge, "pls": roles.PLSRegression}[name]
    if on_target:
        columns = y.reshape(len(y), -1)
        scaler = roles.StandardScale().fit(columns)
        fitted = cls(**p).fit(x, np.asarray(scaler.transform(columns)).reshape(y.shape))
        return scaler.inverse_transform(np.asarray(fitted.predict(rows)).reshape(len(rows), -1))
    return cls(**p).fit(x, y).predict(rows)


def sklearn_model(name, p):
    p = dict(p)
    if name == "ridge":
        assert p.pop("scale_x") is False
        centered = p.pop("center_x", True)
        assert p.pop("center_y", centered) == centered
        return Ridge(alpha=p.get("alpha", 1.0), fit_intercept=centered)
    scale = p.pop("scale_x", True)
    assert p.pop("scale_y", scale) == scale
    p.pop("tol", None)
    # Fully converged NIPALS. With two responses the sklearn default `tol`
    # stops 4e-3 away from it; the n4m default is within 1e-13.
    return PLSRegression(scale=scale, tol=1e-20, max_iter=20000, **p)


def outlier_mask(name, params, x, y, reference):
    """True for the rows a filter keeps."""
    if name == "y_outlier":
        assert params["method"] == "zscore"
        if reference:
            return np.abs(y - y.mean()) / y.std() <= params["threshold"]
        return np.asarray(roles.YOutlierFilter(**params).fit(x, y).get_mask(x, y), dtype=bool)
    if reference:  # hat leverage of the centred rows against `threshold_multiplier` times its mean
        hat = leverage(x, x, params)
        return hat <= params["threshold_multiplier"] * hat.mean()
    return np.asarray(roles.HighLeverageFilter(**params).fit(x).get_mask(x), dtype=bool)


def leverage(fit, rows, params):
    """Leverage of `rows` in the space of the centred `fit` rows, or of their first components."""
    _, s, v = np.linalg.svd(fit - fit.mean(0), full_matrices=False)
    used = np.flatnonzero(s > s[0] * 1e-10)[: params.get("n_components")]
    return np.sum(((rows - fit.mean(0)) @ v[used].T / s[used]) ** 2, axis=1)


def row_branch(params, fx, qx, reference):
    """Each row takes the chain of its own mark, learned from the `fx` rows of that mark."""
    if reference:
        limit = params["filter"]["threshold_multiplier"] * leverage(fx, fx, params["filter"]).mean()
        marks = [leverage(fx, rows, params["filter"]) <= limit for rows in (fx, qx)]
    else:
        fitted = roles.HighLeverageFilter(**params["filter"]).fit(fx)
        marks = [np.asarray(fitted.get_mask(rows), dtype=bool) for rows in (fx, qx)]
    out = np.empty_like(fx), np.empty_like(qx)
    for mark, chain in ((True, params["kept"]), (False, params["flagged"])):
        fit, query = fx[marks[0] == mark], qx[marks[1] == mark]
        assert len(fit) >= 5, "a branch learns from too few rows"
        for name, options in chain:
            following = transform(name, options, fit, fit, reference)
            query, fit = transform(name, options, fit, query, reference) if len(query) else query, following
        out[0][marks[0] == mark], out[1][marks[1] == mark] = fit, query
    return *out, marks[0]


def fit_predict(steps, model, x, y, rows, fit, reference):
    """Fit the chain on `fit` rows only; return query predictions and removed or flagged rows."""
    fx, fy, qx, kept, removed = x[fit], y[fit], rows, np.asarray(fit), []
    for name, params in steps:
        if name in ("y_outlier", "high_leverage"):
            keep = outlier_mask(name, params, fx, fy, reference)
            removed.append(kept[~keep].tolist())
            fx, fy, kept = fx[keep], fy[keep], kept[keep]
        elif name in ("any", "all"):  # every filter learns from the same rows
            masks = [outlier_mask(*part, fx, fy, reference) for part in params]
            keep = np.all(masks, axis=0) if name == "any" else np.any(masks, axis=0)
            removed.append(kept[~keep].tolist())
            fx, fy, kept = fx[keep], fy[keep], kept[keep]
        elif name == "row_branch":
            fx, qx, kept_rows = row_branch(params, fx, qx, reference)
            removed.append(kept[~kept_rows].tolist())
        else:
            fx, qx = transform(name, params, fx, fx, reference), transform(name, params, fx, qx, reference)
    return np.asarray(predict(model[0], model[1], fx, fy, qx, reference)).reshape(len(rows), *y.shape[1:]), removed


def one_or_row(value):
    value = np.asarray(value, dtype=float)
    return float(value) if value.ndim == 0 else value.tolist()


def parse(record):
    ds = record["dataset"]
    ids = ds["sample_ids"]
    source = ds["sources"][0]
    at = {key: i for i, key in enumerate(source["sample_ids"])}
    x = np.asarray(source["array"]["values"], dtype=float)[[at[key] for key in ids]]
    y = np.asarray(ds["y"]["values"], dtype=float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    train = [i for i, part in enumerate(ds["partitions"]["values"]) if part == "train"]
    return ids, x, y, train


def declared(record, ids, train):
    labels = sorted({record["fold_ids"][i] for i in train})
    return [[i for i in train if record["fold_ids"][i] == label] for label in labels]


def repetitions(held, rows):
    """The places of the folds of each cross-validation. One ends when its folds held out every row
    once. Folds that do not, such as those of random splits, are all parts of one."""
    rounds, covered = [[]], set()
    for place, valid in enumerate(held):
        if covered == set(rows):
            rounds, covered = [*rounds, []], set()
        if covered & set(valid):
            return [list(range(len(held)))]
        rounds[-1].append(place)
        covered |= set(valid)
    return rounds if covered == set(rows) else [list(range(len(held)))]


def cv_rmse(held, predicted, y, train):
    """The RMSE that ranks: of all the predictions of a repetition together, then the mean of the
    repetitions. `predicted` has the predictions of each fold. With several targets, the RMSE of
    each one is divided by the standard deviation of its training rows before the mean."""
    errors = [np.asarray(values) - y[valid] for valid, values in zip(held, predicted, strict=True)]
    rounds = [np.concatenate([errors[place] for place in part]) for part in repetitions(held, train)]
    each = np.mean([np.sqrt(np.mean(error**2, axis=0)) for error in rounds], axis=0)
    return float(np.mean(each / y[train].std(0)) if y.ndim > 1 else each)


def native_anchor(record, query, steps, model, candidates, origin, *, held=None, refit=None, reference=True, alone=False, shares=None, **notes):
    """OOF, RMSE ranking, refit replay and filter removals of a linear pipeline.

    `alone` stores the values of the reference, still compared with the composition."""
    ids, x, y, train = parse(record)
    held = declared(record, ids, train) if held is None else held
    refit = train if refit is None else refit
    qx = np.asarray(query["x"], dtype=float)
    results = {}
    for mode in (False, True) if reference else (False,):
        runs = []
        for patch in candidates:
            chosen = (model[0], {**model[1], **patch})
            visits, removed, predicted = {}, {}, []
            for valid in held:
                pool = [i for i in train if i not in valid]
                values, gone = fit_predict(steps, chosen, x, y, x[valid], pool, mode)
                predicted.append(values)
                for i, value in zip(valid, values, strict=True):
                    visits.setdefault(i, []).append(value)
                removed[min(ids[i] for i in valid)] = [[ids[i] for i in part] for part in gone]
            # The mean prediction of each row over the folds that held it out.
            oof = {ids[i]: one_or_row(np.mean(values, axis=0)) for i, values in visits.items()}
            replay, gone = fit_predict(steps, chosen, x, y, qx, sorted(refit), mode)
            removed["refit"] = [[ids[i] for i in part] for part in gone]
            runs.append((cv_rmse(held, predicted, y, train), patch, oof, [one_or_row(v) for v in replay], removed))
        results[mode] = runs
    best = min(range(len(candidates)), key=lambda i: results[alone][i][0])
    checks = dict(notes)
    if reference:
        checks["reference"] = "NumPy, SciPy and sklearn"
        checks["max_abs_oof"] = max(max_abs(list(a[2].values()), list(b[2].values())) for a, b in zip(results[False], results[True], strict=True))
        checks["max_abs_replay"] = max(max_abs(a[3], b[3]) for a, b in zip(results[False], results[True], strict=True))
        assert checks["max_abs_oof"] < BOUND and checks["max_abs_replay"] < BOUND, (origin, checks)
        assert all(a[4] == b[4] for a, b in zip(results[False], results[True], strict=True)), "filters disagree"
    _, patch, oof, replay, removed = results[alone][best]
    source = provenance("independent-reference" if alone else "owner-composition", origin, shares, **checks)
    if alone:
        source["owners"] = {name: version(name) for name in ("numpy", "scikit-learn")}
        source["reason"] = "values of scikit-learn alone"
    anchor = {
        "provenance": source,
        "selection": {"ranked_scores": sorted(r[0] for r in results[alone]), "selected_patch": patch},
        "oof": oof,
        "replay": {"sample_ids": query["sample_ids"], "values": replay},
    }
    if any(removed.values()):
        anchor["flagged" if steps[0][0] == "row_branch" else "excluded"] = removed
    if held != declared_or_none(record, ids, train):
        anchor["folds"] = [sorted(ids[i] for i in valid) for valid in held]
    return anchor


def declared_or_none(record, ids, train):
    return declared(record, ids, train) if all(record["fold_ids"][i] for i in train) else None


# ------------------------------------------------------------ data


def source(name, x, ids):
    return {
        "name": name, "sample_ids": list(ids), "representation_id": "tabular_numeric",
        "axes": ["sample", "feature"], "feature_names": None, "axis_units": {}, "axis_coordinates": {},
        "array": {"dtype": "float64", "shape": list(x.shape), "values": x.tolist()},
    }


def record(x, y, ids, folds, parts, *, names=("y",), task="regression", dtype="float64", groups=None, name="spectra-40x28"):
    y = np.asarray(y)
    return {
        "schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": list(ids), "fold_ids": folds,
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": name,
            "sample_ids": list(ids), "sources": [source("spectra", x, ids)],
            "y": {"dtype": dtype, "shape": list(y.shape), "values": y.tolist()},
            "groups": None if groups is None else {"dtype": "<U8", "shape": [len(ids)], "values": groups},
            "partitions": {"dtype": "<U5", "shape": [len(ids)], "values": parts},
            "target_names": list(names), "task_type": task,
        },
    }


def spectra(dense):
    """The shared 40x28 spectra as a record: scrambled IDs, four interior Test
    rows and three irregular folds, so position, order and ID never coincide."""
    x = np.asarray(dense["X"], dtype=float).reshape(40, 28)
    y = np.asarray(dense["y"], dtype=float)
    ids = [f"nir-{(i * 23 + 7) % 40:02}" for i in range(40)]
    test = {5, 17, 28, 39}
    folds = [None if i in test else "bacabccabbca"[(i * 5 + i // 7) % 12] for i in range(40)]
    parts = ["test" if i in test else "train" for i in range(40)]
    return x, y, ids, folds, parts


def query_of(x, ids, picks, unseen):
    rows = [x[i].tolist() for i in picks] + [unseen]
    return {"sample_ids": [ids[i] for i in picks] + ["unseen"], "x": rows}


# ------------------------------------------------------------ native registry and structure


def native(out: Path) -> None:
    data, anchors = out / "data", out / "anchors"
    dense = json.loads((data / "portable_dense_40x28.json").read_text())
    x, y, ids, folds, parts = spectra(dense)
    base = record(x, y, ids, folds, parts)
    # Two training rows, one Test row and one unseen spectrum, out of order.
    query = query_of(x, ids, [30, 5, 2], (0.6 * x[3] + 0.4 * x[20] + 0.01).tolist())
    write(data / "native_spectra_40x28.json", base)
    write(data / "native_spectra_40x28.query.json", query)

    def anchor(name, *args, rec=base, q=query, **kw):
        write(anchors / f"{name}.json", native_anchor(rec, q, *args, **kw), 1)

    reg = "nirs4all/tests/integration/parity/cases_{}.py::{}".format
    pls = ("pls", {"n_components": 4})
    # Scaling y by any affine map does not change the predictions of these two models. The
    # y_processing scenarios use models for which it does.
    ridge = ("ridge", {"alpha": 1.0, "scale_x": False})
    scaler = StandardScaler().fit(y[:, None])
    z = scaler.transform(y[:, None])[:, 0]
    direct, scaled = (Ridge(1.0).fit(x, t).predict(x) for t in (y, z))
    equivariance = max_abs(direct, scaled * scaler.scale_ + scaler.mean_)
    assert equivariance < 1e-12

    anchor("native.registry.snv_pls", [("snv", {})], pls, [{}], reg("baseline", "baseline_snv_plsr_shuffle"))
    anchor("native.registry.snv_msc_pls", [("snv", {}), ("msc", {})], pls, [{}], reg("tags_exclude", "preprocessing_explicit_keyword"))
    anchor("native.registry.msc_ridge", [("msc", {})], ridge, [{}], reg("baseline", "baseline_msc_y_processing_ridge"), y_scaling_equivariance=equivariance)
    alphas = [{"alpha": float(a)} for a in np.logspace(-4, 0, 5)]
    anchor("native.registry.log_range_alpha", [("snv", {})], ("ridge", {"scale_x": False}), alphas, reg("generators", "generator_log_range_alpha"))
    grid = [{"n_components": n, "scale_x": s, "scale_y": s} for n in (2, 3, 4, 5) for s in (True, False, True)]
    anchor("native.registry.grid_duplicates", [("snv", {})], ("pls", {}), grid, reg("generators_conformance", "generator_grid_twelve_variants"))
    pairs = [{"n_components": n, "scale_x": s, "scale_y": s} for n, s in ((3, True), (5, False), (7, True))]
    anchor("native.registry.zip_pairs", [("snv", {})], ("pls", {}), pairs, reg("generators", "generator_zip_paired"))
    drop_y = ("y_outlier", {"method": "zscore", "threshold": 1.5})
    anchor("native.registry.exclude_y", [drop_y, ("snv", {})], pls, [{}], reg("tags_exclude", "exclude_single_y_zscore"))
    far = ("high_leverage", {"method": "pca", "n_components": 3, "threshold_multiplier": 1.1})
    for mode in ("any", "all"):
        anchor(f"native.exclude.{mode}", [(mode, [drop_y, far]), ("snv", {})], pls, [{}], reg("tags_exclude", f"exclude_multi_{mode}_y_and_x"))
    # Spectra that a float32 holds exactly, so a host that stores them in single precision reads the same rows.
    exact = record(x.astype(np.float32).astype(float), y, ids, folds, parts)
    exact_query = {**query, "x": np.asarray(query["x"], dtype=np.float32).astype(float).tolist()}
    write(data / "native_spectra_40x28.float32.json", exact)
    write(data / "native_spectra_40x28.float32.query.json", exact_query)
    marks = {"filter": {"method": "pca", "n_components": 3, "threshold_multiplier": 1.1}, "kept": [("snv", {})], "flagged": [("msc", {})]}
    anchor("native.branch.by_filter", [("row_branch", marks)], pls, [{}], reg("branches_merges", "branch_separation_by_filter"), rec=exact, q=exact_query, python_sdk="nirs4all.run and nirs4all.predict of the Python SDK gave these values bit for bit on 2026-12-25")

    # Two responses, from different bands, so a swapped column is visible.
    two = np.column_stack([y, 10.0 * x[:, 4] - 3.0 * x[:, 21]])
    multi = record(x, two, ids, folds, parts, names=("moisture", "protein"))
    write(data / "native_spectra_two_targets.json", multi)
    anchor("native.registry.multi_target_pls", [("snv", {})], ("pls", {"n_components": 4}), [{}], "task item 2 (multi-target)", rec=multi)
    anchor("native.registry.multi_target_ridge", [("scale", {})], ("ridge", {"scale_x": False}), [{"alpha": 0.5}, {"alpha": 20.0}], "task item 2 (multi-target)", rec=multi)

    # A step on the target. `without_step` is how far the same model without it is.
    raw = {"n_components": 2, "scale_x": False, "scale_y": False}
    no_origin = {"alpha": 1.0, "center_x": False, "scale_x": False, "center_y": False}
    for name, model, rec in (("pls_two_targets", ("pls", raw), multi), ("ridge", ("ridge", no_origin), base)):
        plain, scaled = (native_anchor(rec, query, [("snv", {})], (model[0], {**model[1], **step}), [{}], "", alone=True) for step in ({}, {"on_target": True}))
        far_apart = max_abs(list(plain["oof"].values()), list(scaled["oof"].values()))
        assert far_apart > 0.01
        anchor(f"native.y_processing.{name}", [("snv", {})], (model[0], {**model[1], "on_target": True}), [{}], reg("baseline", "baseline_vertical_slice"), rec=rec, alone=True, without_step=far_apart)

    structural(data, anchors, anchor, base, query, x, y, ids, folds, parts, pls, ridge)
    classification(data, anchors, x, y, ids, folds, parts, query)


def kennard_stone(x, n_train):
    """Classic Kennard-Stone: the two farthest rows, then the max-min row."""
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    chosen = list(np.unravel_index(d.argmax(), d.shape))
    while len(chosen) < n_train:
        rest = [i for i in range(len(x)) if i not in chosen]
        chosen.append(rest[int(np.argmax([d[i, chosen].min() for i in rest]))])
    return sorted(int(i) for i in chosen)


def weighted_pls(fit, y, rows, weight, components, reference):
    """PLS1 on rows that weigh `weight`: the ordinary one on centered rows times the root of the weight."""
    if not reference:
        model = roles.WeightedPLS(n_components=components, center_x=True, center_y=True, scale_x=False, scale_y=False)
        return np.asarray(model.fit(fit, y, sample_weight=weight).predict(rows)).ravel()
    xc, yc, root = np.average(fit, axis=0, weights=weight), np.average(y, weights=weight), np.sqrt(weight)
    z, t = (fit - xc) * root[:, None], (y - yc) * root
    directions, loadings, slopes = [], [], []
    for _ in range(components):
        w = z.T @ t / np.linalg.norm(z.T @ t)
        s = z @ w
        p, q = z.T @ s / (s @ s), t @ s / (s @ s)
        z, t = z - np.outer(s, p), t - s * q
        directions, loadings, slopes = [*directions, w], [*loadings, p], [*slopes, q]
    w, p = np.array(directions).T, np.array(loadings).T
    return yc + (rows - xc) @ (w @ np.linalg.solve(p.T @ w, np.array(slopes)))


def alternating(rows, blocks):
    """Two folds without a splitter: the blocks alternate, in the order of their first rows."""
    turn = {name: k % 2 for k, name in enumerate(dict.fromkeys(blocks[i] for i in rows))}
    return [[i for i in rows if turn[blocks[i]] == fold] for fold in (0, 1)]


def units_count_once(record, query, unit, held=None):
    """The n rows of a unit weigh 1/n in each fit, and a score takes the mean prediction of each unit."""
    ids, x, y, train = parse(record)
    given = held
    held, unit, qx = held or declared(record, ids, train), np.array(unit), np.asarray(query["x"], dtype=float)
    snv = lambda rows: (rows - rows.mean(1, keepdims=True)) / rows.std(1, ddof=1, keepdims=True)
    share = np.array([1 / np.sum(unit[train] == name) for name in unit])
    runs = {}
    for reference in (False, True):
        for equal in (False, True):
            for components in (1, 2, 3):
                fit = lambda pool, rows: weighted_pls(snv(x[pool]), y[pool], snv(rows), np.ones(len(pool)) if equal else share[pool], components, reference)
                oof = np.full(len(y), np.nan)
                for valid in held:
                    oof[valid] = fit([i for i in train if i not in valid], x[valid])
                errors = [oof[unit == name].mean() - y[unit == name][0] for name in sorted(set(unit[train]))]
                by_row = float(np.sqrt(np.mean((oof[train] - y[train]) ** 2)))
                runs[reference, equal, components] = float(np.sqrt(np.mean(np.square(errors)))), by_row, oof[train], fit(train, qx)
    own = {n: runs[False, False, n] for n in (1, 2, 3)}
    best = min(own, key=lambda n: own[n][0])
    checks = {
        "reference": "NumPy weighted PLS1",
        "max_abs_oof": max(max_abs(own[n][2], runs[True, False, n][2]) for n in own),
        "max_abs_replay": max(max_abs(own[n][3], runs[True, False, n][3]) for n in own),
        "equal_weights_shift": max_abs(own[best][2], runs[False, True, best][2]),
        "rmse_by_row": own[best][1],
    }
    assert max(checks["max_abs_oof"], checks["max_abs_replay"]) < BOUND, checks
    return {
        "provenance": provenance("owner-composition", "weights 1/n and one mean prediction for each unit", **checks),
        "selection": {"ranked_scores": sorted(score for score, *_ in own.values()), "selected_patch": {"n_components": best}},
        **({"folds": [sorted(ids[i] for i in rows) for rows in held]} if given else {}),
        "oof": {ids[i]: float(value) for i, value in zip(train, own[best][2], strict=True)},
        "replay": {"sample_ids": query["sample_ids"], "values": own[best][3].tolist()},
    }


def structural(data, anchors, anchor, base, query, x, y, ids, folds, parts, pls, ridge):
    train = [i for i in range(40) if parts[i] == "train"]
    # Retained Test rows: absurd spectra and labels must not move any result.
    poisoned = copy.deepcopy(base)
    for i in range(40):
        if parts[i] == "test":
            poisoned["dataset"]["sources"][0]["array"]["values"][i] = (x[i] * 1000 + 7).tolist()
            poisoned["dataset"]["y"]["values"][i] = 1e6 + i
    write(data / "native_spectra_poisoned_test_rows.json", poisoned)
    # Same facts with the cohort reversed and the source in a third order.
    turn = list(range(39, -1, -1))
    other = [(i * 7 + 3) % 40 for i in range(40)]
    permuted = record(x[turn], y[turn], [ids[i] for i in turn], [folds[i] for i in turn], [parts[i] for i in turn])
    permuted["dataset"]["sources"][0] = source("spectra", x[other], [ids[i] for i in other])
    write(data / "native_spectra_permuted.json", permuted)

    # Three repetitions per specimen; every fold holds four whole specimens.
    specimen = {i: f"spec{k // 3:02}" for k, i in enumerate(sorted(train, key=lambda i: (i * 11) % 40))}
    groups = [specimen.get(i, f"spec9{i % 2}") for i in range(40)]
    grouped = record(x, y, ids, [None if i not in specimen else "xyzzyxyxzxzy"[int(specimen[i][4:])] for i in range(40)], parts, groups=groups)
    write(data / "native_spectra_grouped.json", grouped)
    anchor("native.groups.declared_folds", [("msc", {})], ridge, [{}], "task item 3 (grouped folds)", rec=grouped)
    # The groups of the test rows change no fit: native.groups.shared_with_test uses the same anchor.
    shared = copy.deepcopy(grouped)
    shared["dataset"]["groups"]["values"] = [{"spec90": "spec00", "spec91": "spec03"}.get(group, group) for group in groups]
    write(data / "native_spectra_groups_in_test.json", shared)
    leaking = copy.deepcopy(grouped)
    leaking["fold_ids"] = folds
    write(data / "native_spectra_split_groups.json", leaking)
    unfolded = copy.deepcopy(grouped)
    unfolded["fold_ids"] = [None] * 40
    write(data / "native_spectra_grouped_no_folds.json", unfolded)
    msc_ridge = ([("msc", {})], ridge, [{}])
    anchor("native.groups.no_folds", *msc_ridge, "two folds that alternate over the declared specimens", rec=unfolded, held=alternating(train, groups), groups_not_split=True)
    order = train  # splitters read the training rows in dataset order
    held = [[order[k] for k in valid] for _, valid in roles.SPXYGroupFold(n_splits=3).split(x[order], y[order], groups=np.unique([groups[i] for i in order], return_inverse=True)[1])]
    assert all({groups[i] for i in valid}.isdisjoint(groups[i] for i in train if i not in valid) for valid in held)
    anchor("native.splitter.spxy_group_fold", [("snv", {})], pls, [{}], "task item 3 (grouped folds)", rec=unfolded, held=held, shares="SPXYGroupFold chooses the folds; the tool asserts that no specimen is split", groups_not_split=True)

    # Every row declares its own group, but consecutive rows are two measurements of
    # one unit (or of one origin): the declared groups hide the repetition.
    pair = {i: f"u{k // 2:02}" for rows in (train, [i for i in range(40) if i not in train]) for k, i in enumerate(rows)}
    pair = [pair[i] if i in train else pair[i].replace("u", "t") for i in range(40)]
    alone = [f"g{i:02}" for i in range(40)]
    by_origin = record(x, y, ids, [None] * 40, parts, groups=alone)
    by_unit = copy.deepcopy(by_origin)
    by_unit["dataset"].update(independent_unit_ids=pair, repetition_ids=[f"r{pair[:i].count(pair[i]) + 1}" for i in range(40)])
    by_origin["origin_ids"] = pair
    write(data / "native_spectra_hidden_units.json", by_unit)
    write(data / "native_spectra_hidden_origins.json", by_origin)
    anchor("native.groups.hidden_origins_no_folds", *msc_ridge, "two folds that alternate over the origins", rec=by_origin, held=alternating(train, pair))
    held = [valid for _, valid in roles.SPXYGroupFold(n_splits=3).split(x[train], y[train], groups=np.arange(len(train)))]
    assert any(len({pair[train[k]] for k in valid}) * 2 > len(valid) for valid in held), "the splitter keeps every pair"
    safe = copy.deepcopy(by_unit)
    # Units of one to four rows in turn, each with one label: the label of its first row.
    size = lambda rows: [name for k in range(len(rows)) for name in [k] * (k % 4 + 1)][: len(rows)]
    cohorts = {"u": train, "t": [i for i in range(40) if i not in train]}
    unit = {i: f"{prefix}{k:02}" for prefix, rows in cohorts.items() for i, k in zip(rows, size(rows), strict=True)}
    unit = [unit[i] for i in range(40)]
    label = [safe["dataset"]["y"]["values"][unit.index(name)] for name in unit]
    safe["dataset"]["y"]["values"] = label
    safe["dataset"].update(independent_unit_ids=unit, repetition_ids=[f"r{unit[:i].count(unit[i]) + 1}" for i in range(40)])
    safe["fold_ids"] = [None if i not in train else "abc"[int(unit[i][1:]) % 3] for i in range(40)]
    write(data / "native_spectra_hidden_units_folds.json", safe)
    write(anchors / "native.groups.hidden_units_declared_folds.json", units_count_once(safe, query, unit))
    unsplit = {**safe, "fold_ids": [None] * 40}
    write(data / "native_spectra_hidden_units_no_folds.json", unsplit)
    write(anchors / "native.groups.hidden_units_no_folds.json", units_count_once(unsplit, query, unit, alternating(train, unit)))
    crossed = copy.deepcopy(by_unit)
    crossed["fold_ids"] = folds
    write(data / "native_spectra_unit_across_folds.json", crossed)

    bare = record(x, y, ids, [None] * 40, parts)
    write(data / "native_spectra_no_folds.json", bare)
    (fit, valid), = roles.KennardStone(test_size=0.3).split(x[order])
    chosen = kennard_stone(x[order], len(fit))
    assert chosen == sorted(int(i) for i in fit), "Kennard-Stone disagrees with the NumPy reference"
    # A recipe of the DSL fits its final model on all the training rows.
    anchor("native.option.refit_params", [("snv", {})], pls, [{}], "nirs4all/tests/integration/parity/cases_refit_predict.py::refit_params_use_all_partitions", rec=bare, held=[[order[k] for k in valid]], split_reference="NumPy Kennard-Stone, identical membership")

    # Small cohort for identity, geometry and refusal cases.
    small = json.loads((data / "native_dense_14x3.json").read_text())
    q3 = json.loads((data / "native_dense_14x3.query.json").read_text())
    scale_ridge = ([("scale", {})], ("ridge", {"scale_x": False}))

    def variant(name, change, q=None):
        rec = copy.deepcopy(small)
        change(rec)
        write(data / f"native_dense_14x3.{name}.json", rec)
        return rec

    def rename(new):
        def change(rec):
            swap = dict(zip(small["dataset"]["sample_ids"], new, strict=True))
            rec["origin_ids"] = [str(n) if isinstance(n, int) else n for n in new]
            rec["dataset"]["sample_ids"] = list(new)
            rec["dataset"]["sources"][0]["sample_ids"] = [swap[k] for k in rec["dataset"]["sources"][0]["sample_ids"]]
        return change

    # Each neighbouring pair collides when a host reads IDs as numbers or literals.
    tricky = ["9007199254740992", "9007199254740993", "18446744073709551615", "18446744073709551616", "007", "7", "1.0", "1", "1e3", "1000", "NaN", "null", "true", "-1"]
    rec = variant("numeric_like_ids", rename(tricky))
    q = {"sample_ids": ["9007199254740993", "9007199254740992", "7", "007", "1", "1.0", "18446744073709551617"], "x": q3["x"][:1] * 0 + [small["dataset"]["sources"][0]["array"]["values"][i] for i in (1, 0, 5, 4, 7, 6)] + [[0.25, -0.5, 1.5]]}
    write(data / "native_dense_14x3.numeric_like_ids.query.json", q)
    anchor("native.structural.numeric_like_ids", *scale_ridge, [{"alpha": 0.25}, {"alpha": 4.0}], "task item 3 (int64/uint64 and string IDs)", rec=rec, q=q)
    variant("integer_ids", rename([2**53 + i for i in range(14)]))
    # Any text without a control character names a row, and it is never changed.
    texts = ["Blé dur 12", "Blé dur 12 ", " Lot 1 é/1", "Lot 1\\1", 'n° "3"', "l'été", "小麦 1", "🌾", "..", "1e+30", "{}", "a,b;c", "é" * 128, "S:1"]
    swap = dict(zip(tricky, texts, strict=True))
    rec = variant("any_text_ids", rename(texts))
    q = {"sample_ids": [swap.get(name, "Échantillon neuf") for name in q["sample_ids"]], "x": q["x"]}
    write(data / "native_dense_14x3.any_text_ids.query.json", q)
    anchor("native.structural.any_text_ids", *scale_ridge, [{"alpha": 0.25}, {"alpha": 4.0}], "names of samples as laboratories write them", rec=rec, q=q)
    variant("control_character_ids", rename(["Lot\t%02d" % i for i in range(14)]))

    def duplicate(rec):
        rec["dataset"]["sample_ids"][1] = rec["dataset"]["sample_ids"][0]
        rec["dataset"]["sources"][0]["sample_ids"][1] = rec["dataset"]["sources"][0]["sample_ids"][0]
        rec["origin_ids"][1] = rec["origin_ids"][0]
    variant("duplicate_ids", duplicate)
    variant("missing_source_id", lambda r: r["dataset"]["sources"][0]["sample_ids"].__setitem__(3, "elsewhere"))
    variant("null_feature", lambda r: r["dataset"]["sources"][0]["array"]["values"][4].__setitem__(1, None))

    def null_label(rec):
        rec["dataset"]["y"]["values"][4] = None if not isinstance(rec["dataset"]["y"]["values"][4], list) else [None]
    variant("null_label", null_label)
    variant("fold_gap", lambda r: r["fold_ids"].__setitem__(2, None))
    variant("single_fold", lambda r: r.__setitem__("fold_ids", [None if f is None else "only" for f in r["fold_ids"]]))
    variant("fold_on_test_row", lambda r: r["fold_ids"].__setitem__(12, "fold0"))

    def constant(rec):
        for row in rec["dataset"]["sources"][0]["array"]["values"]:
            row[1] = 5.0
    rec = variant("constant_column", constant)
    anchor("native.structural.constant_column", *scale_ridge, [{"alpha": 1.0}], "task item 3 (constant columns)", rec=rec, q=q3)
    single = {"sample_ids": ["lonely"], "x": [[0.25, -0.5, 1.5]]}
    write(data / "native_dense_14x3.single_row.query.json", single)
    anchor("native.structural.single_row_query", *scale_ridge, [{"alpha": 1.0}], "task item 3 (single-row query)", rec=small, q=single)
    write(data / "native_dense_14x3.duplicate_query.json", {"sample_ids": ["a", "a"], "x": [[0.0, 1.0, 2.0], [1.0, 1.0, 1.0]]})
    write(data / "native_dense_14x3.wide_query.json", {"sample_ids": ["a", "b"], "x": [[0.0, 1.0, 2.0, 3.0], [1.0, 1.0, 1.0, 1.0]]})
    write(data / "native_dense_14x3.null_query.json", {"sample_ids": ["a", "b"], "x": [[0.0, None, 2.0], [1.0, 1.0, 1.0]]})
    rec = variant("leave_one_out", lambda r: r.__setitem__("fold_ids", [None if f is None else f"leave{i:02}" for i, f in enumerate(r["fold_ids"])]))
    anchor("native.structural.leave_one_out", *scale_ridge, [{"alpha": 1.0}], "task item 3 (one row per fold)", rec=rec, q=q3)
    rec = variant("no_folds", lambda r: r.__setitem__("fold_ids", [None] * 14))
    pool = [i for i, p in enumerate(rec["dataset"]["partitions"]["values"]) if p == "train"]
    anchor("native.structural.default_folds", *scale_ridge, [{"alpha": 1.0}], "default folds: two folds dealt in turn over the training rows in dataset order", rec=rec, q=q3, held=[pool[0::2], pool[1::2]], alone=True)
    # Two visits of each row: the declared folds, then the two halves of the rows.
    twice = [*declared(small, parse(small)[0], pool), pool[:6], pool[6:]]
    names = rec["dataset"]["sample_ids"]
    write(data / "native_dense_14x3.repeated_visits.folds.json", {"id": "repeated_visits", "sample_ids": [names[i] for i in pool], "partition_mode": "resampled", "folds": [
        {"fold_id": f"visit{k}", "train_sample_ids": [names[i] for i in pool if i not in valid], "validation_sample_ids": [names[i] for i in valid],
         **({"metadata": {"repetition": 1}} if k >= 2 else {})}
        for k, valid in enumerate(twice)
    ]})
    anchor("native.structural.repeated_visits", *scale_ridge, [{"alpha": 0.25}, {"alpha": 4.0}], "task item 3 (two visits of each row)", rec=rec, q=q3, held=twice, alone=True)
    # One fold: the names of the rows are in the shuffled order of the split.
    fitted, valid = ([pool[i] for i in side] for side in next(ShuffleSplit(n_splits=1, test_size=0.25, random_state=0).split(pool)))
    write(data / "native_dense_14x3.single_split.folds.json", {"id": "single_split", "sample_ids": [names[i] for i in pool], "partition_mode": "resampled", "folds": [
        {"fold_id": "holdout", "train_sample_ids": [names[i] for i in fitted], "validation_sample_ids": [names[i] for i in valid]}
    ]})
    anchor("native.structural.single_fold", *scale_ridge, [{"alpha": 0.25}, {"alpha": 4.0}], "scikit-learn ShuffleSplit(n_splits=1, test_size=0.25, random_state=0)", rec=rec, q=q3, held=[valid], alone=True)
    # A host that sorts the names, as text or by number, deals other folds.
    case = json.loads((PACK / "scenarios/data/text_order_8x5.json").read_text())
    names, cx = case["sample_ids"], np.array(case["x"])
    rec = record(cx, case["y"], names, [None] * 8, ["train"] * 8, name="text-order-8x5")
    write(data / "native_text_order_8x5.no_folds.json", rec)
    q8 = {"sample_ids": ["new-b", "new-a"], "x": (cx[[4, 1]] + 0.05).tolist()}
    write(data / "native_text_order_8x5.query.json", q8)
    pool = range(8)
    anchor("native.structural.default_folds_text_order", [], ("pls", {}), [{"n_components": 1}, {"n_components": 2}], "default folds: two folds dealt in turn over the training rows in dataset order", rec=rec, q=q8, held=[pool[0::2], pool[1::2]], alone=True)
    # NIPALS with one response converges in one step: `tol` changes the
    # candidate, not the result, so three different candidates tie exactly.
    ties = [{"n_components": 1, "tol": 1e-6}, {"n_components": 1, "tol": 1e-8}, {"n_components": 2, "tol": 1e-6}, {"n_components": 1, "tol": 1e-10}]
    tied = native_anchor(small, q3, [("scale", {})], ("pls", {}), ties, "task item 3 (ties in selection)")
    scores = tied["selection"]["ranked_scores"]
    assert sum(s == scores[0] for s in scores) == 3, scores
    del tied["selection"]["selected_patch"]["tol"]
    tied["provenance"]["note"] = "Three candidates tie exactly. Any of them may win: they have the same predictions."
    write(anchors / "native.structural.tied_candidates.json", tied, 1)


# ------------------------------------------------------------ classification


def class_scores(truth, labels):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    return {"accuracy": accuracy_score(truth, labels), "balanced_accuracy": balanced_accuracy_score(truth, labels), "f1": f1_score(truth, labels, average="weighted")}


def classification(data, anchors, x, y, ids, folds, parts, query):
    train = [i for i in range(40) if parts[i] == "train"]
    # Unevenly spaced class codes in non-sorted severity order: 11 < 3 < 7.
    codes = np.array([11, 3, 7])[np.digitize(y, np.quantile(y[train], [0.3, 0.65]))]
    rec = record(x, codes, ids, folds, parts, names=("grade",), task="classification", dtype="int64")
    held = declared(rec, ids, train)
    assert all(set(codes[v]) == {3, 7, 11} for v in held)
    write(data / "native_spectra_classes.json", rec)
    snv = transform("snv", {}, x, x, False)
    qx = transform("snv", {}, x, np.asarray(query["x"]), False)

    def fit(rows):
        rows = sorted(rows)
        return roles.PLSLogistic(n_components=3).fit(snv[rows], codes[rows])

    oof, proba = {}, {}
    for valid in held:
        model = fit([i for i in train if i not in valid])
        assert list(model.classes_) == [3, 7, 11]
        for i, label, p in zip(valid, model.predict(snv[valid]), model.predict_proba(snv[valid]), strict=True):
            oof[ids[i]], proba[ids[i]] = float(label), [float(v) for v in p]
    scores = class_scores(codes[train], [oof[ids[i]] for i in train])
    anchor = {
        "provenance": provenance("owner-composition", "nirs4all/tests/integration/parity/cases_baseline.py::baseline_classification_rf_stratified", "n4m PLSLogistic gives the labels and probabilities", sklearn_scores=scores),
        "selection": {"ranked_scores": [scores["balanced_accuracy"]]},
        "oof": oof,
        "probabilities": proba,
        "replay": {
            "sample_ids": query["sample_ids"],
            "values": [float(v) for v in fit(train).predict(qx)],
            "probabilities": {s: [float(v) for v in p] for s, p in zip(query["sample_ids"], fit(train).predict_proba(qx), strict=True)},
        },
    }
    write(anchors / "native.classification.pls_logistic.json", anchor, 1)
    text_classes(data, anchors, x, y, ids, folds, parts, query, codes)
    selector_labels(data, anchors, x, rec, held, train, ids, query)


def named(rec, codes, names):
    """The record with a name for each class number."""
    out = copy.deepcopy(rec)
    values = np.array(names, dtype=object)[codes].tolist()
    width = max(map(len, np.ravel(np.array(values, dtype=object))))
    out["dataset"]["y"] = {"dtype": f"<U{width}", "shape": list(np.shape(codes)), "values": values}
    return out


def text_classes(data, anchors, x, y, ids, folds, parts, query, codes):
    """Classes given by name. The number of a class is the place of its name in the
    sorted names of the training rows; `names` below is written in that order by hand."""
    train = [i for i in range(40) if parts[i] == "train"]
    qx = np.asarray(query["x"], dtype=float)
    first = "nirs4all/tests/integration/parity/cases_baseline.py::baseline_classification_rf_stratified"

    def snv(fit, rows):
        return transform("snv", {}, fit, rows, True)

    def scale(fit, rows):
        return transform("scale", {}, fit, rows, True)

    def logistic(a, b, c):
        model = roles.PLSLogistic(n_components=3).fit(a, b)
        assert list(model.classes_) == [0, 1, 2]
        return np.asarray(model.predict(c), dtype=float), np.asarray(model.predict_proba(c))

    def anchor(name, codes, names, steps, model, *, masked=(), extra=None, file=None, shares=None):
        codes = np.asarray(codes)
        rec = named(record(x, codes, ids, folds, parts, names=("grade",), task="classification", dtype="int64"), codes, names)
        for row, text in (extra or {}).items():
            rec["dataset"]["y"]["values"][row] = text
        if masked:
            rec["dataset"]["target_mask"] = {"dtype": "bool", "shape": [40], "values": [i not in masked for i in range(40)]}
        seen = [i for i in train if i not in masked]
        assert names == sorted(names) and set(codes[seen]) == set(range(len(names)))
        appearance = list(dict.fromkeys(rec["dataset"]["y"]["values"][i] for i in seen))
        assert appearance != names, "the order of appearance must not be the expected order"
        if file:
            write(data / file, rec)
        runs = []
        for step in steps:
            def predict(rows, new, step=step):
                rows = [i for i in rows if i in seen]
                return model(step(x[rows], x[rows]), codes[rows], step(x[rows], new))

            oof, proba = {}, {}
            for valid in declared(rec, ids, train):
                labels, chances = predict([i for i in train if i not in valid], x[valid])
                oof.update({ids[i]: float(v) for i, v in zip(valid, labels, strict=True)})
                if chances is not None:
                    proba.update({ids[i]: v.tolist() for i, v in zip(valid, chances, strict=True)})
            scores = class_scores(codes[seen], [oof[ids[i]] for i in seen])
            labels, chances = predict(train, qx)
            replay = {"sample_ids": query["sample_ids"], "values": labels.tolist()}
            if chances is not None:
                replay["probabilities"] = dict(zip(query["sample_ids"], chances.tolist(), strict=True))
            runs.append((scores, oof, proba, replay))
        order = sorted(range(len(runs)), key=lambda i: -runs[i][0]["balanced_accuracy"])
        ranked = [runs[i][0]["balanced_accuracy"] for i in order]
        assert len(set(ranked)) == len(ranked)
        scores, oof, proba, replay = runs[order[0]]
        method = "owner-composition" if shares else "NumPy preprocessing and PLS-LDA on the scikit-learn PLSSVD and StandardScaler"
        write(anchors / f"{name}.json", {
            "provenance": provenance(method, first, shares, sklearn_scores=scores),
            "names": names, "selection": {"ranked_scores": ranked}, "selected_pipeline": order[0],
            "oof": oof, **({"probabilities": proba} if proba else {}), "replay": replay,
        }, 1)
        return rec

    # The grades 11 < 3 < 7 are low, medium and high; the names sort as high, low, medium.
    grades = {7: 0, 11: 1, 3: 2}
    name = "native.classification.text_classes"
    anchor(name, [grades[int(c)] for c in codes], ["high", "low", "medium"], [snv], logistic,
           file="native_spectra_text_classes.json", shares="n4m PLSLogistic gives the labels and probabilities")
    level = np.digitize(y, np.quantile(y[train], [0.25, 0.5, 0.75]))
    cereals = np.array([1, 0, 3, 2])[level]
    names = ["Avoine", "bl\u00e9", "orge", "\u00e9peautre"]
    rec = anchor(f"{name}.accents", cereals, names, [snv], pls_lda, file="native_spectra_text_classes.accents.json")
    anchor(f"{name}.candidates", cereals, names, [snv, scale], pls_lda)
    three = np.digitize(y, np.quantile(y[train], [0.3, 0.65]))
    anchor(f"{name}.numbers", np.array([0, 2, 1])[three], ["1", "10", "2"], [snv], pls_lda, file="native_spectra_text_classes.numbers.json")
    # Row 5 is a test row. Row 6 is a training row without a label: its text is not a class.
    anchor(f"{name}.test_only", cereals, names, [snv], pls_lda, masked=(6,), extra={5: "Aaa", 6: "Abc"}, file="native_spectra_text_classes.test_only.json")
    rec["dataset"]["y"]["values"][train[3]] = ""
    write(data / "native_spectra_text_classes.empty.json", rec)
    rec["dataset"]["y"] = {"dtype": "bool", "shape": [40], "values": [bool(c % 2) for c in cereals]}
    write(data / "native_spectra_text_classes.bool.json", rec)


def selector_labels(data, anchors, x, rec, held, train, ids, query):
    """A selector reads the rank of each class. With the labels 1, 2, 10 as numbers it takes other columns."""
    rec = copy.deepcopy(rec)
    rank = np.searchsorted([3, 7, 11], rec["dataset"]["y"]["values"])
    codes = np.array([1, 2, 10])[rank]
    rec["dataset"]["y"]["values"] = codes.tolist()
    write(data / "native_spectra_uneven_classes.json", rec)

    def columns(rows, y):
        r = np.abs([np.corrcoef(column, y[rows])[0, 1] for column in x[rows].T])
        return np.sort(np.argsort(-r)[:4])

    def predict(rows, rows_x):
        keep = columns(rows, rank)
        assert keep.tolist() != columns(rows, codes).tolist()
        return roles.PLSLogistic(n_components=2).fit(x[np.ix_(rows, keep)], codes[rows]).predict(rows_x[:, keep])

    oof = {}
    for valid in held:
        labels = predict([i for i in train if i not in valid], x[valid])
        oof.update({ids[i]: float(label) for i, label in zip(valid, labels, strict=True)})
    scores = class_scores(codes[train], [oof[ids[i]] for i in train])
    write(anchors / "native.classification.selector_labels.json", {
        "provenance": provenance("numpy", "nirs4all.run gives a selector the numbers 0 to K-1 in the order of the labels", "n4m PLSLogistic gives the labels; NumPy gives the selected columns", sklearn_scores=scores),
        "selection": {"ranked_scores": [scores["balanced_accuracy"]]},
        "oof": oof,
        "replay": {"sample_ids": query["sample_ids"], "values": predict(train, np.asarray(query["x"], dtype=float)).astype(float).tolist()},
    }, 1)


def pls_lda(x, y, query):
    """One-component PLS-LDA: SVD direction of centred X'Y, empirical priors,
    unbiased pooled within-class variance."""
    labels, counts = np.unique(y, return_counts=True)
    pls = PLSSVD(n_components=1, scale=False).fit(x, (y[:, None] == labels).astype(float))
    scores = pls.transform(x).ravel()
    groups = [scores[y == label] for label in labels]
    variance = sum(np.sum((g - g.mean()) ** 2) for g in groups) / (len(y) - len(labels))
    cost = (pls.transform(query) - np.array([g.mean() for g in groups])) ** 2 / (2 * variance) - np.log(counts / len(y))
    return labels[cost.argmin(1)].astype(float), None


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    native(out)


if __name__ == "__main__":
    main()
