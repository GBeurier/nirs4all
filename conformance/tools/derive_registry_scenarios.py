"""Derive data and anchors for the registry, structural and multimodal scenarios.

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
from sklearn.decomposition import PCA, TruncatedSVD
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


def augment(name, params, x, reference):
    """Noisy copy of the rows. Methods documents its draws as those of NumPy's `default_rng`."""
    if reference:
        rng = np.random.default_rng(params["seed"])
        if name == "gain_noise":  # one gain per row
            return x * (1 + params["sigma_gain"] * rng.normal(size=(len(x), 1)))
        return x + params["sigma"] * x.std(1, keepdims=True) * rng.normal(size=x.shape)
    cls = roles.MultiplicativeNoise if name == "gain_noise" else roles.GaussianNoise
    return np.asarray(cls(**params).augment(x), dtype=float)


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
        elif name in ("append_noise", "noise", "gain_noise"):
            noisy = augment(name, params, fx, reference)
            fx, fy = (np.vstack([fx, noisy]), np.concatenate([fy, fy])) if name == "append_noise" else (noisy, fy)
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


def native_anchor(record, query, steps, model, candidates, origin, *, held=None, refit=None, reference=True, alone=False, shares=None, **notes):
    """OOF, pooled RMSE ranking, refit replay and filter removals of a linear pipeline.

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
            visits, removed = {}, {}
            for valid in held:
                # Dataset row order. Only seeded noise depends on it, and no owner document
                # states it: it was read from a run of the published Core 0.10.0.
                pool = [i for i in train if i not in valid]
                values, gone = fit_predict(steps, chosen, x, y, x[valid], pool, mode)
                for i, value in zip(valid, values, strict=True):
                    visits.setdefault(i, []).append(value)
                removed[min(ids[i] for i in valid)] = [[ids[i] for i in part] for part in gone]
            # A row validated several times counts once, with the mean over its visits.
            oof = {ids[i]: one_or_row(np.mean(values, axis=0)) for i, values in visits.items()}
            scored = list(visits)
            error = np.array([np.asarray(oof[ids[i]]) - y[i] for i in scored])
            replay, gone = fit_predict(steps, chosen, x, y, qx, sorted(refit), mode)
            removed["refit"] = [[ids[i] for i in part] for part in gone]
            # Several responses: the uniform mean of the RMSE of each response.
            runs.append((float(np.mean(np.sqrt(np.mean(error**2, axis=0)))), patch, oof, [one_or_row(v) for v in replay], removed))
        results[mode] = runs
    best = min(range(len(candidates)), key=lambda i: results[alone][i][0])
    checks = dict(notes)
    if reference:
        checks["reference"] = "NumPy, SciPy and sklearn"
        checks["max_abs_oof"] = max(max_abs(list(a[2].values()), list(b[2].values())) for a, b in zip(results[False], results[True], strict=True))
        checks["max_abs_replay"] = max(max_abs(a[3], b[3]) for a, b in zip(results[False], results[True], strict=True))
        assert checks["max_abs_oof"] < BOUND and checks["max_abs_replay"] < BOUND, (origin, checks)
        assert all(a[4] == b[4] for a, b in zip(results[False], results[True], strict=True)), "filters disagree"
    score, patch, oof, replay, removed = results[alone][best]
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
    smooth = ("savgol", {"window_length": 5, "polyorder": 2, "mode": "interp"})
    seeded = "the order in which the augmenter receives the rows (dataset row order) is not documented by the owner: it was read from a run, and the published Core 0.10.0 gives the same, so this anchor pins it"
    anchor("native.registry.augment_append", [("snv", {}), ("append_noise", {"sigma": 0.05, "seed": 42})], pls, [{}], reg("augmentation", "sample_augmentation_gaussian"), shares=seeded)
    anchor("native.registry.augment_in_place", [smooth, ("noise", {"sigma": 0.02, "seed": 42})], ridge, [{}], reg("augmentation", "sample_augmentation_after_savgol"), shares=seeded)
    anchor("native.registry.augment_chained_in_place", [("snv", {}), ("gain_noise", {"sigma_gain": 0.05, "seed": 1}), ("noise", {"sigma": 0.02, "seed": 2})], pls, [{}], reg("augmentation", "sample_augmentation_chained"), shares=seeded)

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
    anchor("native.splitter.kennard_stone", [("snv", {})], pls, [{}], "nirs4all/tests/integration/parity/cases_baseline.py::baseline_kennard_stone_plsr", rec=bare, held=[[order[k] for k in valid]], refit=[order[k] for k in chosen], split_reference="NumPy Kennard-Stone, identical membership")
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
        {"fold_id": f"visit{k}", "train_sample_ids": [names[i] for i in pool if i not in valid], "validation_sample_ids": [names[i] for i in valid]}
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


# ------------------------------------------------------------ portable


def portable(out: Path, core: Path) -> None:
    data, anchors = out / "data", out / "anchors"
    dense = json.loads((data / "portable_dense_40x28.json").read_text())
    x, y = np.asarray(dense["X"], dtype=float).reshape(40, 28), np.asarray(dense["y"], dtype=float)
    ks = next(iter(roles.KennardStone(test_size=0.3).split(x)))
    everything = (np.arange(40), np.arange(40))

    def anchor(name, chains, n, split, origin, *, shares=None, reference=True, before=(), **notes):
        """PLS(n) on the concatenated outputs of one or more transform chains."""
        train, valid = ([int(i) for i in part] for part in split)
        out = {}
        for mode in (False, True) if reference else (False,):
            fx, fy, qx = x[train], y[train], x[valid]
            for step in before:
                if step[0] == "y_outlier":
                    keep = outlier_mask(*step, fx, fy, mode)
                    fx, fy = fx[keep], fy[keep]
                else:
                    fx = augment(*step, fx, mode)
            blocks = []
            for chain in chains:
                a, b = fx, qx
                for step, params in chain:
                    if mode and step in ("pca", "svd"):
                        cls = PCA if step == "pca" else TruncatedSVD
                        extra = {} if step == "pca" else {"algorithm": "arpack"}
                        est = cls(params["n_components"], **extra).fit(a)
                        a, b = est.transform(a), est.transform(b)
                    else:
                        a, b = transform(step, params, a, a, mode), transform(step, params, a, b, mode)
                blocks.append((a, b))
            a, b = (np.hstack(side) for side in zip(*blocks, strict=True))
            model = ("pls", {"n_components": n} if mode else {"n_components": n, "solver": "simpls"})
            out[mode] = np.asarray(predict(*model, a, fy, b, mode)).ravel()
        checks = dict(notes)
        if reference:
            checks |= {"reference": "NumPy, SciPy and sklearn", "max_abs_predictions": max_abs(out[False], out[True])}
            assert checks["max_abs_predictions"] < BOUND, (name, checks)
        rmse = float(np.sqrt(np.mean((out[False] - y[valid]) ** 2)))
        write(anchors / f"{name}.json", {
            "provenance": provenance("owner-composition", origin, shares, **checks),
            "split": {"train": train, "validation": valid},
            "variants": [{"n_components": n, "rmse": rmse, "predictions": out[False].tolist()}],
            "selected_index": 0,
        }, 1)
        return out[False]

    snv, msc = ("snv", {}), ("msc", {})
    reg = "nirs4all/tests/integration/parity/cases_{}.py::{}".format
    anchor("portable.registry.branch_snv_msc", [[snv], [msc]], 5, ks, reg("branches_merges", "branch_dup_two_way_merge_features"))
    anchor("portable.registry.three_views", [[snv], [("first_derivative", {})], [("detrend", {})]], 4, ks, reg("augmentation", "feature_augmentation_replace_three_views"))
    anchor("portable.registry.pca_svd_views", [[snv, ("pca", {"n_components": 4})], [snv, ("svd", {"n_components": 3})]], 4, ks, reg("augmentation", "concat_transform_pca_svd_plsr"))
    snv_x = transform("snv", {}, x, x, False)
    spxy = next(iter(roles.SPXY(test_size=0.3).split(snv_x, y)))
    anchor("portable.registry.snv_spxy_pls10", [[snv]], 10, spxy, reg("baseline", "baseline_spxy_plsr"))
    anchor("portable.registry.exclude_y", [[snv]], 4, ks, reg("tags_exclude", "exclude_single_y_zscore"), before=[("y_outlier", {"method": "zscore", "threshold": 1.5})])
    anchor("portable.registry.train_augmentation", [[snv]], 4, ks, reg("augmentation", "sample_augmentation_gaussian"), before=[("noise", {"sigma": 0.01, "seed": 3})], shares="the order in which the augmenter receives the training rows (Kennard-Stone selection order, not dataset order) is taken from the splitter and is not documented by the owner. Another order gives other values")
    # Frozen Python oracle of the Core fixtures (40 shared spectra).
    oracle = {c["name"]: c for c in json.loads((core / "tests/parity/expected/portable_python_oracle.json").read_text())["cases"]}
    smooth = ("savgol", {"window_length": 11, "polyorder": 2, "deriv": 0, "mode": "interp"})
    for name, chain, split in (("portable_snv_pls", [snv], everything), ("portable_savgol_pls", [smooth], everything), ("portable_kennard_stone_snv_pls", [snv], ks)):
        got = anchor(f"portable.core.{name.removeprefix('portable_')}", [chain], 4, split, f"nirs4all-core/tests/parity/fixtures/{name}.json",
                     frozen_oracle=max_abs_with(oracle[name]))
        assert max_abs(got, oracle[name]["variants"][0]["predictions"]) < BOUND
    anchor("portable.core.numeric_string", [[]], 2, ks, "nirs4all-core/tests/parity/fixtures/execution_contract_cases.json::numeric_string")

    # Integer class codes; SparsePLSDA predicts codes and is scored by accuracy.
    train, valid = ([int(i) for i in part] for part in ks)
    codes = np.digitize(y, np.quantile(y, [0.33, 0.66]))
    write(data / "portable_dense_40x28.classes.json", {**dense, "y": codes.tolist()})
    model = roles.SparsePLSDA(n_components=2, sparsity_lambda=0.05).fit(snv_x[train], codes[train])
    labels = [float(v) for v in np.asarray(model.predict(snv_x[valid]))]
    plain = transform("snv", {}, x, x, True)
    scores, active = sparse_pls_da(plain[train], codes[train], plain[valid], 2, 0.05)
    checks = {"reference": "sparse PLS of Chun and Keles (2010) and linear discriminant analysis in NumPy", "max_abs_predictions": max_abs(labels, scores.argmax(1)), "max_abs_class_scores": max_abs(model.decision_function(snv_x[valid]), scores)}
    assert checks["max_abs_predictions"] == 0 and checks["max_abs_class_scores"] < BOUND, checks
    limits = f"{active} of {x.shape[1]} variables stay active, so the anchor does not prove the sparse selection"
    write(anchors / "portable.registry.sparse_pls_da.json", {
        "provenance": provenance("owner-composition", reg("baseline", "baseline_classification_rf_stratified"), limits, **checks),
        "split": {"train": train, "validation": valid},
        "variants": [{"n_components": 2, "accuracy": float(np.mean(np.array(labels) == codes[valid])), "predictions": labels}],
        "selected_index": 0,
    }, 1)


def simpls(x, y, n_components):
    """de Jong (1993): X rotations and coefficients for centred x and y."""
    cross, rotations, y_loadings, basis = x.T @ y, [], [], []
    for _ in range(n_components):
        weight = np.linalg.svd(cross, full_matrices=False)[0][:, 0]
        weight = weight / np.linalg.norm(x @ weight)
        score = x @ weight
        loading = x.T @ score
        for v in basis:
            loading = loading - v * (v @ loading)
        basis.append(loading / np.linalg.norm(loading))
        cross = cross - np.outer(basis[-1], basis[-1] @ cross)
        rotations.append(weight)
        y_loadings.append(y.T @ score)
    rotations = np.column_stack(rotations)
    return rotations, rotations @ np.array(y_loadings)


def sparse_pls_da(x, labels, rows, n_components, eta):
    """Linear discriminants on the components of the sparse PLS of Chun and Keles (2010).

    The settings of R `spls::splsda`: class indicators, kappa 0.5, SIMPLS selection and fit,
    eps 1e-4, 100 steps, then the linear discriminant analysis of `MASS::lda` with the class
    shares as priors. Returns the discriminants and the number of active variables."""
    mean, scale = x.mean(0), x.std(0, ddof=1)
    x, y = (x - mean) / scale, np.eye(labels.max() + 1)[labels]
    y, deflated, beta = y - y.mean(0), x, np.zeros((x.shape[1], y.shape[1]))
    for k in range(1, n_components + 1):
        cross = deflated.T @ y
        cross = cross / np.median(np.abs(cross))
        direction = np.full(len(cross), 10.0)
        for _ in range(100):
            a = cross @ (cross.T @ direction)
            step = cross @ (cross.T @ (a / np.linalg.norm(a)))
            step = np.sign(step) * np.maximum(np.abs(step) - eta * np.abs(step).max(), 0)
            change, direction = np.abs(step - direction).max(), step
            if change < 1e-4:
                break
        active = np.flatnonzero((direction != 0) | beta.any(1))
        rotations, coefficients = simpls(x[:, active], y, min(k, len(active)))
        beta[:] = 0
        beta[active] = coefficients
        deflated = x.copy()
        deflated[:, active] -= x[:, active] @ rotations @ np.linalg.pinv(rotations)
    components = x[:, active] @ rotations
    groups = [components[labels == label] for label in range(labels.max() + 1)]
    means = np.array([group.mean(0) for group in groups])
    pooled = sum((group - m).T @ (group - m) for group, m in zip(groups, means)) / (len(labels) - len(groups))
    weights = np.linalg.solve(pooled, means.T)
    offsets = np.log(np.bincount(labels) / len(labels)) - 0.5 * np.sum(means.T * weights, axis=0)
    return ((rows - mean) / scale)[:, active] @ rotations @ weights + offsets, len(active)


def max_abs_with(case) -> dict:
    return {"source": "expected/portable_python_oracle.json", "rmse": case["variants"][0]["rmse"], "bound": BOUND}


# ------------------------------------------------------------ multimodal


def encode(rec):
    """Independent source encoder: identity spectra and ragged summaries (per
    channel mean, population std, min, max; length, duration, presence)."""
    x, series = rec["dataset"]["sources"]
    if "offsets" not in series:
        at = {k: i for i, k in enumerate(series["sample_ids"])}
        other = np.asarray(series["array"]["values"], dtype=float)
        return np.hstack([np.asarray(x["array"]["values"], dtype=float), other[[at[k] for k in rec["dataset"]["sample_ids"]]]])
    values = np.asarray(series["array"]["values"], dtype=float)
    times, offsets = series["time_coordinates"]["values"], series["offsets"]["values"]
    rows = []
    for start, stop in zip(offsets, offsets[1:]):
        part = values[start:stop]
        if len(part):
            stats = np.stack([part.mean(0), part.std(0), part.min(0), part.max(0)], axis=1)
            rows.append(np.r_[stats.ravel(), len(part), times[stop - 1] - times[start], 1])
        else:
            rows.append(np.zeros(11))
    return np.column_stack([x["array"]["values"], rows])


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


def multimodal_anchor(rec, query, candidates, origin, *, estimator=None, held=None, shares=None):
    """Per-target campaign: the scaler sees every training row of the fold, the
    estimator only the rows whose label is observed."""
    ds = rec["dataset"]
    ids, x, qx = ds["sample_ids"], encode(rec), encode(query)
    train = [i for i, p in enumerate(ds["partitions"]["values"]) if p == "train"]
    if held is None:
        if any(rec["fold_ids"][i] for i in train):
            held = declared(rec, ids, train)
        else:
            held = [train[0::2], train[1::2]]
    targets = {}
    for t, name in enumerate(ds["target_names"]):
        values = ds["y"]["values"]
        seen = [ds["target_mask"]["values"][i][t] if ds.get("target_mask") else True for i in range(len(ids))]
        y = np.array([(v[t] if isinstance(v, list) else v) if s else np.nan for v, s in zip(values, seen, strict=True)], dtype=float)

        def run(rows, new, patch):
            scaler = StandardScaler().fit(x[rows])
            fit = [i for i in sorted(rows) if seen[i]]
            z, q = scaler.transform(x[fit]), scaler.transform(new)
            return estimator(z, y[fit], q) if estimator else (Ridge(patch["alpha"]).fit(z, y[fit]).predict(q), None)

        runs = []
        for patch in candidates:
            oof, proba = {}, {}
            for valid in held:
                out, p = run([i for i in train if i not in valid], x[valid], patch)
                oof.update({ids[i]: float(v) for i, v in zip(valid, out, strict=True)})
                if p is not None:
                    proba.update({ids[i]: [float(v) for v in row] for i, row in zip(valid, p, strict=True)})
            rows = [i for i in train if seen[i]]
            got, want = np.array([oof[ids[i]] for i in rows]), y[rows]
            score = class_scores(want, got)["balanced_accuracy"] if estimator else float(np.sqrt(np.mean((got - want) ** 2)))
            runs.append((score, patch, oof, proba))
        best = (max if estimator else min)(runs, key=lambda r: r[0])
        labels, new_proba = run(train, qx, best[1])
        targets[name] = {
            "selection": {"ranked_scores": sorted((r[0] for r in runs), reverse=bool(estimator)), "selected_patch": best[1]},
            "oof": best[2],
            "replay": {"sample_ids": query["dataset"]["sample_ids"], "values": [float(v) for v in labels]},
        }
        if best[3]:
            targets[name]["probabilities"] = best[3]
            targets[name]["replay"]["probabilities"] = {s: [float(v) for v in p] for s, p in zip(query["dataset"]["sample_ids"], new_proba, strict=True)}
    method = "owner-composition" if shares else "independent-reference"
    return {"provenance": provenance(method, origin, shares, encoder="NumPy", scaler="sklearn StandardScaler"), "targets": targets}


def multimodal(out: Path, core: Path) -> None:
    data, anchors = out / "data", out / "anchors"
    sys.path[:0] = [str(core / "bindings/python/tests"), str(core / "tests/parity/workflows")]
    from fit_scope import (
        prepare,  # noqa: F401  (documents the origin of the interventions)
    )
    from test_native_multimodal import ragged_fixture
    from workspace import fresh_record

    base, _, _, _, _, mask = ragged_fixture()
    base["origin_ids"] = ["origin-" + key for key in base["origin_ids"]]
    whole = copy.deepcopy(base)
    query = fresh_record(whole)
    write(data / "ragged_12.query_record.json", query)
    origin = "nirs4all-core/tests/parity/workflows/{}".format
    alphas = [{"alpha": 5.0}, {"alpha": 0.1}]

    base["dataset"]["partitions"]["values"][-2:] = ["test"] * 2
    write(data / "ragged_12.json", base)
    write(anchors / "native.multimodal.ragged.json", multimodal_anchor(base, query, alphas, origin("fit_scope.py (base) and test_native_multimodal.py")), 1)
    poisoned = copy.deepcopy(base)
    for row, seen in zip(poisoned["dataset"]["y"]["values"], poisoned["dataset"]["target_mask"]["values"], strict=True):
        row[:] = [v if s else 123456 for v, s in zip(row, seen, strict=True)]
    write(data / "ragged_12.poisoned_masked_labels.json", poisoned)
    held = copy.deepcopy(base)
    held["dataset"]["y"]["values"][-2:] = [[1000.0, -50.0], [-999.0, 5000.0]]
    for row in held["dataset"]["sources"][0]["array"]["values"][-2:]:
        row[1] += 1000
    write(data / "ragged_12.test_rows.json", held)

    grouped = copy.deepcopy(whole)
    grouped["origin_ids"] = [f"specimen{i % 6}" for i in range(12)]
    grouped["fold_ids"] = ["fold" + "011001"[i % 6] for i in range(12)]
    grouped["dataset"]["y"]["values"][1][1] += 5.0
    write(data / "ragged_12.grouped.json", grouped)
    anchor = multimodal_anchor(grouped, query, alphas, origin("fit_scope.py (target_refit)"))
    assert [t["selection"]["selected_patch"]["alpha"] for t in anchor["targets"].values()] == [0.1, 5.0]
    write(anchors / "native.multimodal.target_refit.json", anchor, 1)
    crossed = copy.deepcopy(grouped)
    crossed["fold_ids"][6] = "fold1"
    write(data / "ragged_12.origin_across_folds.json", crossed)
    crossed = copy.deepcopy(grouped)
    crossed["dataset"]["partitions"]["values"][-2:] = ["test"] * 2
    crossed["fold_ids"][-2:] = [None, None]
    write(data / "ragged_12.origin_across_test.json", crossed)
    blind = copy.deepcopy(whole)
    for i in range(0, 12, 2):
        blind["dataset"]["target_mask"]["values"][i][0] = False
        blind["dataset"]["y"]["values"][i][0] = None
    write(data / "ragged_12.unobserved_fold.json", blind)

    classes = copy.deepcopy(whole)
    codes = np.column_stack([np.arange(12) // 2 % 2, np.repeat([3, 3, 7, 11, 11, 7], 2)])
    classes["dataset"].update(target_names=["binary", "grade"], task_type="classification")
    classes["dataset"]["y"].update(dtype="int64", values=np.where(mask, codes, 999).tolist())
    write(data / "ragged_12.classes.json", classes)
    write(anchors / "native.multimodal.pls_lda.json", multimodal_anchor(classes, query, [{}], origin("classification.py"), estimator=pls_lda), 1)

    # The same rows with names: 0 and 1 are absent and present, and 3, 7, 11 sort as high, low, medium.
    grades = np.column_stack([codes[:, 0], np.array([1, 2, 0])[np.searchsorted([3, 7, 11], codes[:, 1])]])
    renamed = copy.deepcopy(classes)
    renamed["dataset"]["y"]["values"] = np.where(mask, grades, 999).tolist()
    write(anchors / "native.multimodal.text_classes.json", multimodal_anchor(renamed, query, [{}], origin("classification.py (classes by name)"), estimator=pls_lda), 1)
    values = [[["absent", "present"][a], ["high", "low", "medium"][b]] for a, b in grades]
    values = [[v if s else "unknown" for v, s in zip(*pair, strict=True)] for pair in zip(values, mask, strict=True)]
    renamed["dataset"]["y"].update(dtype="<U7", values=values)
    write(data / "ragged_12.text_classes.json", renamed)

    def logistic(z, y, q):
        model = roles.PLSLogistic(n_components=1).fit(z, y)
        return np.asarray(model.predict(q), dtype=float), np.asarray(model.predict_proba(q))
    write(anchors / "native.multimodal.pls_logistic.json", multimodal_anchor(classes, query, [{}], origin("classification.py (probabilities added)"), estimator=logistic, shares="n4m PLSLogistic gives the labels and probabilities"), 1)

    # Three dense blocks of the shared spectra, each source in its own row order.
    dense = json.loads((data / "portable_dense_40x28.json").read_text())
    x, y, ids, folds, parts = spectra(dense)
    rec = record(x[:, :10], y, ids, folds, parts, name="three-blocks")
    write_three(rec, x, ids)
    write(data / "dense_three_sources.json", rec)
    q = copy.deepcopy(rec)
    keep = [30, 5, 2]
    q["origin_ids"] = [ids[i] for i in keep]
    q["fold_ids"] = [None] * 3
    q["dataset"].update(sample_ids=[ids[i] for i in keep], y=None)
    q["dataset"]["partitions"] = {"dtype": "<U7", "shape": [3], "values": ["predict"] * 3}
    for part, lo, hi in zip(q["dataset"]["sources"], (0, 10, 18), (10, 18, 28), strict=True):
        part.update(sample_ids=[ids[i] for i in keep])
        part["array"] = {"dtype": "float64", "shape": [3, hi - lo], "values": x[keep][:, lo:hi].tolist()}
    write(data / "dense_three_sources.query_record.json", q)
    # The scaler works per column, so scaling each block equals scaling their concatenation.
    flat = record(x, y, ids, folds, parts)
    own = native_anchor(flat, {"sample_ids": q["dataset"]["sample_ids"], "x": x[keep].tolist()}, [("scale", {})], ("ridge", {"scale_x": False}), [{"alpha": 0.1}, {"alpha": 10.0}], "nirs4all/tests/integration/parity/cases_multi_source.py::multi_source_sources_concat_then_rf")
    write(anchors / "native.multimodal.three_dense_sources.json", {"provenance": own.pop("provenance"), "targets": {"y": own}}, 1)


def write_three(rec, x, ids):
    for name, lo, hi, step in (("swir", 10, 18, 3), ("mir", 18, 28, 11)):
        order = [(i * step + 1) % 40 for i in range(40)]
        rec["dataset"]["sources"].append(source(name, x[order][:, lo:hi], [ids[i] for i in order]))


def main() -> None:
    core = PACK.parent
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    native(out)
    portable(out, core)
    multimodal(out, core)


if __name__ == "__main__":
    main()
