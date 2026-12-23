"""Derive data and anchors for the scenarios converted from the Core workflow examples.

Offline tool, never part of an SDK test run. For each converted example of
`nirs4all-core/tests/parity/workflows/`, it writes the owner-format dataset
the scenario declares and the anchor the verifier compares against. Expected
values come from a direct composition of Methods (n4m) roles on the declared
rows, or from an independent computation (closed form, or SciPy and
scikit-learn) where the composition would share the component under test. Each
anchor records, in its provenance, the agreement with the example's original
oracle (sklearn, SciPy, NumPy or the frozen values of the driver), so a
regression shared by n4m and the DAG cannot hide behind the composition.

    python derive_workflow_scenarios.py [<scenarios-dir>]

NIRS4ALL_SDK locates the nirs4all checkout, whose sample data it reads
(default: next to nirs4all-core).
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import math
import os
import sys
from importlib.metadata import version
from pathlib import Path

import n4m.roles as roles
import numpy as np

PACK = Path(__file__).resolve().parents[1]


def owners() -> dict:
    return {"nirs4all-methods": version("nirs4all-methods")}


def provenance(method: str, origin: str, **checks) -> dict:
    return {
        "method": method,
        "tool": "tools/derive_workflow_scenarios.py",
        "owners": owners(),
        "origin": origin,
        "cross_checks": checks,
    }


def write(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=1, allow_nan=False) + "\n")
    print(path)


def write_data(path: Path, value) -> None:
    path.write_text(json.dumps(value, allow_nan=False) + "\n")
    print(path)


def max_abs(a, b) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))))


# ---------------------------------------------------------------- portable data


def dense(x, y, ids=None) -> dict:
    out = {"X": x.ravel().tolist(), "y": y.tolist(), "rows": len(x), "cols": x.shape[1]}
    if ids is not None:
        out["sample_ids"] = list(ids)
    return out


def record(x, y, ids, *, reverse_source=False, name="portable-split") -> dict:
    """IO dataset record with declared IDs (the R public path for declared identities)."""
    ids = list(ids)
    source_ids, values = (ids[::-1], x[::-1]) if reverse_source else (ids, x)
    return {
        "schema": "nirs4all.dataset.v1",
        "schema_version": 1,
        "origin_ids": ids,
        "fold_ids": [None] * len(ids),
        "dataset": {
            "schema": "nirs4all.multimodal-dataset",
            "schema_version": 1,
            "name": name,
            "sample_ids": ids,
            "sources": [
                {
                    "name": "spectra",
                    "sample_ids": source_ids,
                    "representation_id": "tabular_numeric",
                    "axes": ["sample", "feature"],
                    "feature_names": None,
                    "axis_units": {},
                    "axis_coordinates": {},
                    "array": {"dtype": "float64", "shape": list(x.shape), "values": values.tolist()},
                }
            ],
            "y": {"dtype": "float64", "shape": [len(ids)], "values": y.tolist()},
            "groups": None,
            "partitions": {"dtype": "<U5", "shape": [len(ids)], "values": ["train"] * len(ids)},
            "target_names": ["y"],
            "task_type": "regression",
        },
    }


def split_hash(ids, train, valid) -> str:
    ids = np.asarray(ids)
    return hashlib.sha256(json.dumps([ids[train].tolist(), ids[valid].tolist()]).encode()).hexdigest()


def portable_anchor(prov, train, valid, n_components, predicted, y) -> dict:
    rmse = float(np.sqrt(np.mean((np.asarray(predicted) - y[valid]) ** 2)))
    return {
        "provenance": prov,
        "split": {"train": [int(i) for i in train], "validation": [int(i) for i in valid]},
        "variants": [{"n_components": n_components, "rmse": rmse, "predictions": list(map(float, predicted))}],
        "selected_index": 0,
    }


def snv64(x):
    return np.asarray(roles.SNV().fit(x).transform(x))


def pls(n, scale):
    return roles.PLSRegression(n_components=n, scale_x=scale, scale_y=scale)


def fit_predict(model, features, y, train, valid):
    return np.asarray(model.fit(features[train], y[train]).predict(features[valid])).ravel()


def scaled_on(features, rows):
    return np.asarray(roles.StandardScale().fit(features[rows]).transform(features))


def oracle_dataset(core: Path):
    return json.loads((core / "tests/parity/expected/portable_python_oracle.json").read_bytes())


def permuted_calibration(core: Path):
    """As `kennard_stone.permuted_calibration`: identities follow each spectrum."""
    data = oracle_dataset(core)["dataset"]
    order = (np.arange(data["rows"]) * 17 + 13) % data["rows"]
    x = np.asarray(data["X"], dtype=np.float32).reshape(data["rows"], data["cols"])[order]
    y = np.asarray(data["y"], dtype=np.float32)[order]
    ids = [f"spectrum-{i:02}" for i in order]
    return x, y, ids


def kennard_stone_130(root: Path, sdk: Path) -> None:
    """`ks_snv_pls10` and `snv_ks_pls10` on the SDK regression corpus (130 x 2151)."""
    from sklearn.cross_decomposition import PLSRegression

    folder = sdk / "examples/sample_data/regression"
    # The SDK loader reads the first CSV row as a header: 130 calibration rows.
    with gzip.open(folder / "Xcal.csv.gz", "rt") as file:
        x = np.loadtxt(file, delimiter=";")[1:].astype(np.float32)
    with gzip.open(folder / "Ycal.csv.gz", "rt") as file:
        y = np.loadtxt(file, delimiter=";")[1:].astype(np.float64)
    assert x.shape == (130, 2151) and y.shape == (130,)
    write_data(root / "data/ks_regression_130x2151.json", dense(x, y))
    x64 = x.astype(np.float64)
    ids = list(range(len(x)))  # the driver hashes the SDK's integer sample indices
    frozen = {
        True: "572fcf7f326bba9705bc170390fba479144e0889cf818ece19ed7f4aeede2a7d",
        False: "eab54f2e39f5a2d94b835ed369cc806abb7f63d73b86ab292a289654cd767d0b",
    }
    for snv_first, name in ((True, "snv_ks_pls10"), (False, "ks_snv_pls10")):
        coordinates = snv64(x64) if snv_first else x64
        ((train, valid),) = roles.KennardStone(test_size=0.3).split(coordinates)
        assert split_hash(ids, train, valid) == frozen[snv_first], name
        features = snv64(x64)
        predicted = fit_predict(pls(10, True), features, y, train, valid)
        sklearn = PLSRegression(n_components=10).fit(features[train], y[train]).predict(features[valid]).ravel()
        prov = provenance(
            "owner-composition",
            f"nirs4all-core/tests/parity/workflows/kennard_stone.py::run_order ({name})",
            frozen_split_sha256=frozen[snv_first],
            sklearn_pls_max_abs=max_abs(predicted, sklearn),
        )
        write(root / f"anchors/portable.ks.{name}.json", portable_anchor(prov, train, valid, 10, predicted, y))


def kennard_stone_40(root: Path, core: Path) -> None:
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.preprocessing import StandardScaler

    def sklearn_reference(features, y, train, valid):
        z = StandardScaler().fit(features[train]).transform(features)
        return PLSRegression(n_components=3, scale=False).fit(z[train], y[train]).predict(z[valid]).ravel()

    # scaler_ks_pls3: float32 catalogue rows, positional identities.
    data = oracle_dataset(core)["dataset"]
    x = np.asarray(data["X"], dtype=np.float32).reshape(data["rows"], data["cols"])
    y = np.asarray(data["y"], dtype=np.float32)
    write_data(root / "data/ks_catalogue_40x28_f32.json", dense(x, y))
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    ((train, valid),) = roles.KennardStone(test_size=0.3).split(scaled_on(x64, slice(None)))
    assert valid.tolist() == [1, 2, 5, 6, 9, 19, 21, 23, 33, 35, 37, 38]
    features = scaled_on(x64, train)
    predicted = fit_predict(pls(3, False), features, y64, train, valid)
    leaked = fit_predict(pls(3, False), scaled_on(x64, slice(None)), y64, train, valid)
    prov = provenance(
        "owner-composition",
        "nirs4all-core/tests/parity/workflows/kennard_stone.py::run_scaler",
        frozen_validation_indices=valid.tolist(),
        sklearn_max_abs=max_abs(predicted, sklearn_reference(x64, y64, train, valid)),
        leaked_scaler_min_shift=max_abs(predicted, leaked),
    )
    write(root / "anchors/portable.ks.scaler_ks_pls3.json", portable_anchor(prov, train, valid, 3, predicted, y64))

    # snv_ks_scaler_pls3 and its validation-label intervention: declared IDs.
    x, y, ids = permuted_calibration(core)
    x64 = x.astype(np.float64)
    coordinates = snv64(x64)
    ((train, valid),) = roles.KennardStone(test_size=0.3).split(coordinates)
    frozen = "d8eae641a7e7f8a25b0a25cdb01a7fb64facf9158b379c136e86cfdc13514615"
    assert split_hash(ids, train, valid) == frozen
    changed = y.copy()
    changed[valid] += np.linspace(-2, 3, len(valid), dtype=y.dtype)
    features = scaled_on(coordinates, train)
    for name, labels in (("snv_ks_scaler_pls3", y), ("snv_ks_scaler_pls3_validation_labels", changed)):
        y64 = labels.astype(np.float64)
        predicted = fit_predict(pls(3, False), features, y64, train, valid)
        write_data(root / f"data/{name}.record.json", record(x, labels, ids))
        prov = provenance(
            "owner-composition",
            "nirs4all-core/tests/parity/workflows/kennard_stone.py::run_split_between",
            frozen_split_sha256=frozen,
            sklearn_max_abs=max_abs(predicted, sklearn_reference(coordinates, y64, train, valid)),
            leaked_scaler_min_shift=max_abs(
                predicted, fit_predict(pls(3, False), scaled_on(coordinates, slice(None)), y64, train, valid)
            ),
        )
        write(root / f"anchors/portable.ks.{name}.json", portable_anchor(prov, train, valid, 3, predicted, y64))


def spxy_reference(x, y, test_size):
    """NumPy reference of `kennard_stone.spxy_reference` (joint maximin distance)."""
    dx = np.linalg.norm(x[:, None] - x[None, :], axis=2)
    dy = np.abs(y[:, None] - y[None, :])
    distance = dx / dx.max() + dy / dy.max()
    train = list(np.unravel_index(distance.argmax(), distance.shape))
    available = np.ones(len(x), dtype=bool)
    available[train] = False
    while len(train) < len(x) - int(np.ceil(test_size * len(x))):
        remaining = np.flatnonzero(available)
        next_row = remaining[distance[np.ix_(train, remaining)].min(axis=0).argmax()]
        train.append(next_row)
        available[next_row] = False
    return np.asarray(train), np.flatnonzero(available)


def spxy(root: Path, core: Path) -> None:
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.preprocessing import StandardScaler

    x, y, ids = permuted_calibration(core)
    write_data(root / "data/spxy_permuted.record.json", record(x, y, ids, reverse_source=True))
    x64, y64 = x.astype(np.float64), y.astype(np.float64)
    for snv_first, scaler_first, name, frozen in (
        (False, False, "spxy_scaler_pls3", "553c9526e2edd43590fd2b004af0680a5df452038a1a6c852be4def389d7e88d"),
        (False, True, "scaler_spxy_pls3", "996651df7bb8a4a7a5dbd5897347c5c57810c6b4cdc13b3c647189fa5b05e2bc"),
        (True, False, "snv_spxy_scaler_pls3", "6b778e3c90f1eab395ee0dda0fe3aab1ff7270b3ec16623e63a9e5b94a86828c"),
    ):
        features = snv64(x64) if snv_first else x64
        coordinates = scaled_on(features, slice(None)) if scaler_first else features
        ((train, valid),) = roles.SPXY(test_size=0.3).split(coordinates, y64)
        ref_train, ref_valid = spxy_reference(coordinates, y64, 0.3)
        assert sorted(train) == sorted(ref_train) and list(valid) == list(ref_valid), name
        assert split_hash(ids, train, valid) == frozen, name
        model_features = scaled_on(features, train)
        predicted = fit_predict(pls(3, False), model_features, y64, train, valid)
        z = StandardScaler().fit(features[train]).transform(features)
        sklearn = PLSRegression(n_components=3, scale=False).fit(z[train], y64[train]).predict(z[valid]).ravel()
        prov = provenance(
            "owner-composition",
            f"nirs4all-core/tests/parity/workflows/kennard_stone.py::run_spxy ({name})",
            frozen_split_sha256=frozen,
            numpy_spxy_reference="identical membership and validation order",
            sklearn_max_abs=max_abs(predicted, sklearn),
        )
        write(root / f"anchors/portable.spxy.{name}.json", portable_anchor(prov, train, valid, 3, predicted, y64))


def portable_selection(root: Path, core: Path) -> None:
    """Same composition as `derive_anchors.pls_range`, checked against the stored oracle."""
    data = json.loads((root / "data/portable_dense_40x28.json").read_bytes())
    oracle = oracle_dataset(core)
    assert data == oracle["dataset"]
    (case,) = [c for c in oracle["cases"] if c["name"] == "portable_methods_pipeline"]
    x = np.asarray(data["X"], dtype=float).reshape(data["rows"], data["cols"])
    y = np.asarray(data["y"], dtype=float)
    ((train, valid),) = roles.KennardStone(test_size=0.3).split(x)
    assert train.tolist() == case["split"]["trainIndices"] and valid.tolist() == case["split"]["testIndices"]
    snv = snv64(x)
    features = np.asarray(
        roles.SavitzkyGolay(window_length=11, polyorder=2, deriv=0, mode="interp").fit(snv).transform(snv)
    )
    variants, worst, in_sample = [], 0.0, []
    for count, frozen in zip((2, 4, 6, 8, 10), case["variants"], strict=True):
        model = pls(count, True).fit(features[train], y[train])
        predicted = np.asarray(model.predict(features[valid])).ravel()
        rmse = float(np.sqrt(np.mean((predicted - y[valid]) ** 2)))
        worst = max(worst, max_abs(predicted, frozen["predictions"]), abs(rmse - frozen["rmse"]))
        residual = np.asarray(model.predict(features[train])).ravel() - y[train]
        in_sample.append(float(np.sqrt(np.mean(residual**2))))
        variants.append({"n_components": count, "rmse": rmse, "predictions": predicted.tolist()})
    winner = min(range(len(variants)), key=lambda i: variants[i]["rmse"])
    assert variants[winner]["n_components"] == case["selected"]["n_components"] == 6
    assert (2, 4, 6, 8, 10)[int(np.argmin(in_sample))] == 10
    prov = provenance(
        "owner-composition",
        "nirs4all-core/tests/parity/workflows/kennard_stone.py::run_portable_selection",
        stored_python_oracle="nirs4all-core/tests/parity/expected/portable_python_oracle.json",
        stored_oracle_max_abs=worst,
        in_sample_winner_n_components=10,
    )
    anchor = {
        "provenance": prov,
        "split": {"train": train.tolist(), "validation": valid.tolist()},
        "variants": variants,
        "selected_index": winner,
    }
    write(root / "anchors/portable.selection.methods_pipeline.json", anchor)


# ------------------------------------------------------------------ native data


def native_case(record):
    data = record["dataset"]
    ids = data["sample_ids"]
    x = np.asarray(data["sources"][0]["array"]["values"], dtype=float)
    y = np.asarray(data["y"]["values"], dtype=float).reshape(len(ids), -1)[:, 0]
    train = [i for i, part in enumerate(data["partitions"]["values"]) if part == "train"]
    return ids, x, y, train, record["fold_ids"]


def stacking(root: Path, core: Path) -> None:
    """Nested OOF moment stack: per-node OOF, final refit outputs and cold replay."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    case = json.loads((core / "tests/parity/fixtures/native_stack.json").read_bytes())
    ids, x, y, train, folds = native_case(case["dataset"])
    row = {sample: i for i, sample in enumerate(ids)}
    alphas = [base["params"]["alpha"] for base in case["stack"]["bases"]]
    penalty = case["stack"]["ridge_lambda"]
    nodes = [f"model:base:{i:020d}" for i in range(len(alphas))]

    def fitter(kind):
        if kind == "n4m":
            return lambda f, t, a: roles.Ridge(alpha=a).fit(f, t)
        return lambda f, t, a: make_pipeline(StandardScaler(), Ridge(alpha=a)).fit(f, t)

    def derive(fit):
        def base(fit_ids, query):
            ix = [row[s] for s in fit_ids]
            return np.column_stack([np.asarray(fit(x[ix], y[ix], a).predict(query)).ravel() for a in alphas])

        def meta_fit(samples):
            # DAG's unshuffled inner KFold sorts IDs, then interleaves two folds.
            samples = sorted(samples)
            features = np.empty((len(samples), len(alphas)))
            for k in (0, 1):
                valid = samples[k::2]
                features[k::2] = base(samples[1 - k :: 2], x[[row[s] for s in valid]])
            return fit(features, y[[row[s] for s in samples]], penalty), features

        train_ids = [ids[i] for i in train]
        by_fold = {ids[i]: folds[i] for i in train}
        oof = {node: {} for node in [*nodes, "model:ridge"]}
        for fold in sorted(set(by_fold.values())):
            fit_ids = [s for s in train_ids if by_fold[s] != fold]
            val_ids = [s for s in train_ids if by_fold[s] == fold]
            meta, _ = meta_fit(fit_ids)
            features = base(fit_ids, x[[row[s] for s in val_ids]])
            for col, node in enumerate(nodes):
                oof[node].update(zip(val_ids, map(float, features[:, col]), strict=True))
            oof["model:ridge"].update(zip(val_ids, map(float, np.ravel(meta.predict(features))), strict=True))
        meta, features = meta_fit(train_ids)
        final = dict(zip(sorted(train_ids), map(float, np.ravel(meta.predict(features))), strict=True))
        held = [s for s in ids if s not in by_fold]
        final.update(zip(held, map(float, np.ravel(meta.predict(base(train_ids, x[[row[s] for s in held]])))), strict=True))
        query = np.asarray(case["query"]["x"], dtype=float)
        cold = np.ravel(meta.predict(base(train_ids, query)))
        return oof, final, cold

    oof, final, cold = derive(fitter("n4m"))
    sk_oof, sk_final, sk_cold = derive(fitter("sklearn"))
    worst = max(
        max(abs(oof[n][s] - sk_oof[n][s]) for n in oof for s in oof[n]),
        max(abs(final[s] - sk_final[s]) for s in final),
        max_abs(cold, sk_cold),
    )
    prov = provenance(
        "owner-composition",
        "nirs4all-core/tests/parity/workflows/stacking.py::oracle",
        sklearn_standard_scaler_ridge_max_abs=worst,
        stored_cold_predictions_max_abs=max_abs(cold, case["cold_predictions"]),
    )
    anchor = {
        "provenance": prov,
        "oof_by_node": oof,
        "final": final,
        "replay": {"sample_ids": case["query"]["sample_ids"], "values": cold.tolist()},
    }
    write(root / "anchors/native.stack.moment_ridge.oof.json", anchor)

    # Interventions on the retained Test rows (labels only; spectra and labels).
    labels = copy.deepcopy(case["dataset"])
    altered = copy.deepcopy(case["dataset"])
    for i, role in enumerate(labels["dataset"]["partitions"]["values"]):
        if role == "test":
            labels["dataset"]["y"]["values"][i] = -50000 - i
            altered["dataset"]["y"]["values"][i] = -50000 - i
            altered["dataset"]["sources"][0]["array"]["values"][i] = [1000 + i, -2000, 3000]
    write_data(root / "data/native_dense_14x3.test_labels.json", labels)
    write_data(root / "data/native_dense_14x3.test_rows.json", altered)


def weighted_pls(root: Path, core: Path) -> None:
    """Identity-keyed weights: closed-form weighted cross-moment PLS1 (independent)."""
    case = json.loads((core / "tests/parity/fixtures/weighted_pls.json").read_bytes())
    record, operands = case["dataset"], case["operands"]
    write_data(root / "data/weighted_pls_10x2.json", record)
    write_data(root / "data/weighted_pls_10x2.query.json", case["query"])
    ids, x, y, train, folds = native_case(record)
    origins = dict(zip(ids, record["origin_ids"], strict=True))
    folds = np.asarray(folds, dtype=object)
    is_train = np.asarray(record["dataset"]["partitions"]["values"]) == "train"

    def predict(fit, query, w):
        xf, yf, wf = x[fit], y[fit], w[fit]
        xc, yc = np.average(xf, axis=0, weights=wf), np.average(yf, weights=wf)
        z, t = xf - xc, yf - yc
        direction = z.T @ (wf * t)
        scores = z @ direction
        return yc + ((query - xc) @ direction) * (np.dot(wf * scores, t) / np.dot(wf * scores, scores))

    variants = {
        "identity": copy.deepcopy(operands),
        "zero_role": copy.deepcopy(operands),
        "origin_fallback": copy.deepcopy(operands),
        "missing": copy.deepcopy(operands),
        "negative": copy.deepcopy(operands),
    }
    variants["zero_role"]["metadata"]["reliability"]["q7"] = 0
    for sample in ("q1", "q3"):
        del variants["origin_fallback"]["metadata"]["reliability"][sample]
    del variants["missing"]["metadata"]["reliability"]["q6"]
    variants["negative"]["metadata"]["reliability"]["q6"] = -1
    query = np.asarray(case["query"]["x"], dtype=float)
    baseline = None
    for name, value in variants.items():
        write_data(root / f"data/weighted_pls_10x2.operands.{name}.json", value)
        if name in ("missing", "negative"):
            continue
        lookup = value["metadata"]["reliability"]
        # A physical row without its own weight falls back to its origin's weight.
        w = np.array([lookup.get(s, lookup.get(origins[s], math.nan)) for s in ids], dtype=float)
        oof = {}
        for fold in sorted(set(folds[is_train])):
            valid = is_train & (folds == fold)
            oof.update(zip(np.asarray(ids)[valid], map(float, predict(is_train & ~valid, x[valid], w)), strict=True))
        final = dict(zip(ids, map(float, predict(is_train, x, w)), strict=True))
        cold = predict(is_train, query, w)
        if baseline is None:
            baseline = cold
            unweighted = predict(is_train, query, np.ones_like(w))
            checks = {"unweighted_cold_shift": max_abs(cold, unweighted)}
        else:
            checks = {"baseline_cold_shift": max_abs(cold, baseline)}
        prov = provenance(
            "independent-closed-form",
            "nirs4all-core/tests/parity/workflows/weighted_pls.py::oracle",
            reason="a one-component centered unscaled PLS lies along the weighted cross moment; "
            "an n4m WeightedPLS composition would share the component under test",
            **checks,
        )
        anchor = {
            "provenance": prov,
            "oof": oof,
            "final": final,
            "replay": {"sample_ids": case["query"]["sample_ids"], "values": cold.tolist()},
        }
        write(root / f"anchors/native.weighted_pls.{name}.json", anchor)


def tuning(root: Path, core: Path) -> None:
    """Bounded native PLS HPO, pooled OOF R2, seed 91 proposals."""
    from scipy.signal import savgol_filter
    from sklearn.cross_decomposition import PLSRegression

    record = json.loads((core / "bindings/matlab/tests/fixtures/workflow_dense.json").read_bytes())
    write_data(root / "data/workflow_dense_12x7.json", record)
    heldout = copy.deepcopy(record)
    heldout["dataset"]["partitions"]["values"][-1] = "test"
    write_data(root / "data/workflow_dense_12x7.heldout.json", heldout)
    # The same rows under unsorted names. Sorting them gives the same two folds.
    renamed = copy.deepcopy(record)
    data = renamed["dataset"]
    ids = [f"s{(5 * i + 7) % 12}" for i in range(12)]
    renamed["origin_ids"] = data["sample_ids"] = data["sources"][0]["sample_ids"] = ids
    write_data(root / "data/workflow_dense_12x7.renamed.json", renamed)
    raw = np.asarray(data["sources"][0]["array"]["values"], dtype=float)
    y = np.asarray(data["y"]["values"], dtype=float).ravel()
    probe = raw[[7, 2]].copy()
    probe[:, 2] += [0.23, -0.41]
    query = {"sample_ids": ["new-z", "new-a"], "x": probe.tolist()}
    write_data(root / "data/workflow_dense_12x7.query.json", query)

    def features(m, kind):
        if kind == "n4m":
            s = snv64(m)
            return np.asarray(roles.SavitzkyGolay(window_length=5, polyorder=2, mode="interp").fit(s).transform(s))
        s = (m - m.mean(axis=1, keepdims=True)) / m.std(axis=1, keepdims=True)
        return savgol_filter(s, 5, 2, axis=1, mode="interp")

    # The proposal sequence is pinned by the native sampler at seed 91 (frozen in the driver).
    proposals = ((3, False), (3, False), (3, True), (2, True))
    frozen = (0.9486783985607619, 0.9486783985607619, 0.9494844150840375, 0.9198371463771471)
    order = np.arange(len(ids))  # two folds; the sorted IDs give the same ones
    out = {}
    for kind in ("n4m", "sklearn"):
        x = features(raw, kind)
        scores, pooled_all = [], []
        for n, scale in proposals:
            pooled = np.empty(len(y))
            for k in (0, 1):
                fit, valid = order[1 - k :: 2], order[k::2]
                model = pls(n, scale) if kind == "n4m" else PLSRegression(n_components=n, scale=scale)
                pooled[valid] = np.asarray(model.fit(x[fit], y[fit]).predict(x[valid])).ravel()
            scores.append(float(1 - np.sum((y - pooled) ** 2) / np.sum((y - y.mean()) ** 2)))
            pooled_all.append(pooled)
        winner = int(np.argmax(scores))
        n, scale = proposals[winner]
        model = pls(n, scale) if kind == "n4m" else PLSRegression(n_components=n, scale=scale)
        cold = np.asarray(model.fit(x, y).predict(features(probe, kind))).ravel()
        out[kind] = (scores, pooled_all, winner, cold)
    scores, pooled, winner, cold = out["n4m"]
    assert winner == 2
    ranked = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    prov = provenance(
        "owner-composition",
        "nirs4all-core/tests/parity/workflows/tuning_r2.py::oracle",
        proposals="stored: native sampler sequence at seed 91, frozen in the driver",
        frozen_scores_max_abs=max_abs(scores, frozen),
        sklearn_scipy_scores_max_abs=max_abs(scores, out["sklearn"][0]),
        sklearn_scipy_cold_max_abs=max_abs(cold, out["sklearn"][3]),
    )
    anchor = {
        "provenance": prov,
        "selection": {
            "ranked_scores": [scores[i] for i in ranked],
            "selected_patch": {"n_components": proposals[winner][0], "scale": proposals[winner][1]},
        },
        "oof": dict(zip(ids, map(float, pooled[winner]), strict=True)),
        "replay": {"sample_ids": query["sample_ids"], "values": cold.tolist()},
    }
    write(root / "anchors/native.tune.pls_r2.json", anchor)


def conformal(root: Path, core: Path) -> None:
    """Split conformal: calibration labels built from independent points and known residuals.

    The base workflow (SNV, Savitzky-Golay, PLS with two-fold component
    selection) is fitted on the 12-spectrum dense fixture with NumPy, SciPy and
    scikit-learn. These points are stored. The Core native workflow only checks
    them: a difference stops the tool before it writes a conformal file. The
    verifier derives quantiles, bands and metrics from the known residuals in
    the data, independently of the conformal implementation.
    """
    import tempfile

    import nirs4all_core
    import scipy
    import sklearn
    from scipy.signal import savgol_filter
    from sklearn.cross_decomposition import PLSRegression

    record = json.loads((core / "bindings/matlab/tests/fixtures/workflow_dense.json").read_bytes())
    cal_errors = np.array([4, -1, 11, -9, 8, 3, 5, -12, -6, 10, 7, -2]) / 8
    test_errors = np.array([1, 29, -7, -23, 3, -13, 19, -31, -17, 5, 15, -9]) / 16

    def cohort(prefix, offset):
        out = copy.deepcopy(record)
        data = out["dataset"]
        source = data["sources"][0]
        ids = [prefix + value for value in data["sample_ids"]]
        out["origin_ids"] = data["sample_ids"] = source["sample_ids"] = ids
        x = np.asarray(source["array"]["values"])
        x[:, 2] += offset * np.arange(1, len(ids) + 1)
        source["array"]["values"] = x.tolist()
        return out

    def spectra(cohort_record):
        return np.asarray(cohort_record["dataset"]["sources"][0]["array"]["values"], dtype=float)

    def features(x):
        snv = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
        return savgol_filter(snv, 5, 2, mode="interp", axis=1)

    def fit(x, y, count):
        return PLSRegression(count, tol=1e-14, max_iter=2000).fit(x, y)

    train_x = features(spectra(record))
    train_y = np.asarray(record["dataset"]["y"]["values"], dtype=float).ravel()
    # Two folds dealt in the order of the sorted sample IDs.
    fold = np.empty(len(train_y), dtype=int)
    fold[np.argsort(record["dataset"]["sample_ids"])] = np.arange(len(train_y)) % 2
    oof_rmse = {}
    for count in (1, 2):
        pooled = np.empty(len(train_y))
        for k in (0, 1):
            held = fold == k
            pooled[held] = fit(train_x[~held], train_y[~held], count).predict(train_x[held]).ravel()
        oof_rmse[count] = float(np.sqrt(np.mean((pooled - train_y) ** 2)))
    selected = min(oof_rmse, key=oof_rmse.get)
    model = fit(train_x, train_y, selected)

    calibration, test = cohort("cal.", 0.13), cohort("test.", -0.07)
    cal_points, test_points = (model.predict(features(spectra(c))).ravel() for c in (calibration, test))

    # Core is the code under test: its output is compared here and never stored.
    with tempfile.TemporaryDirectory() as folder:
        core_model = nirs4all_core.run(copy.deepcopy(record), archive=Path(folder) / "model.n4a")
        (patch,) = core_model.outcome["training_outcome"]["parameter_patches"]
        if patch["value"] != selected:
            raise SystemExit(f"conformal: Core selects {patch}, the independent workflow {selected} components")
        core_max_abs = 0.0
        for cohort_record, expected in ((calibration, cal_points), (test, test_points)):
            ids = cohort_record["dataset"]["sample_ids"]
            out = nirs4all_core.predict(core_model, spectra(cohort_record).tolist(), sample_ids=ids)
            (block,) = out["outputs"][0]["predictions"]
            assert block["sample_ids"] == ids
            core_max_abs = max(core_max_abs, max_abs(np.asarray(block["values"], dtype=float)[:, 0], expected))
    if not core_max_abs <= 1e-12:
        raise SystemExit(f"conformal: Core differs from the independent points by {core_max_abs}")

    calibration["dataset"]["y"]["values"] = (cal_points + cal_errors).tolist()
    write_data(root / "data/conformal_calibration_12x7.json", calibration)
    ids = test["dataset"]["sample_ids"]
    x = np.asarray(test["dataset"]["sources"][0]["array"]["values"])
    truth = test_points + test_errors
    for case, order in (("ordered", np.arange(len(ids))), ("permuted", np.roll(np.arange(len(ids)), 5))):
        ordered_ids = [ids[i] for i in order]
        write_data(
            root / f"data/conformal_query_{case}.json",
            {"sample_ids": ordered_ids, "x": x[order].tolist(), "y": truth[order].tolist()},
        )
        # The same rows as a prediction-only IO record (Node takes a record).
        predict = copy.deepcopy(test)
        data = predict["dataset"]
        predict["origin_ids"] = data["sample_ids"] = data["sources"][0]["sample_ids"] = ordered_ids
        data["sources"][0]["array"]["values"] = x[order].tolist()
        data["y"] = None
        data["partitions"] = {"dtype": "<U7", "shape": [len(ids)], "values": ["predict"] * len(ids)}
        predict["fold_ids"] = [None] * len(ids)
        write_data(root / f"data/conformal_query_{case}.record.json", predict)
    prov = {
        "method": "independent-composition",
        "tool": "tools/derive_workflow_scenarios.py",
        "owners": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit-learn": sklearn.__version__},
        "origin": "nirs4all-core/tests/parity/workflows/conformal.py (cohorts, CAL_ERRORS, TEST_ERRORS)",
        "reason": "the points pin the base workflow model only; calibration labels are points + known "
        "residuals, so the verifier derives quantiles, bands and metrics from the data",
        "selected_components": selected,
        "oof_rmse": {str(count): value for count, value in oof_rmse.items()},
        "cross_checks": {"nirs4all-core": nirs4all_core.__version__, "core_max_abs": core_max_abs},
    }
    anchor = {
        "provenance": prov,
        "calibration_points": dict(zip(calibration["dataset"]["sample_ids"], map(float, cal_points), strict=True)),
        "points": dict(zip(ids, map(float, test_points), strict=True)),
    }
    write(root / "anchors/native.conformal.json", anchor)


def main() -> None:
    core = PACK.parent
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else PACK / "scenarios"
    sdk = Path(os.environ.get("NIRS4ALL_SDK", core.parent / "nirs4all"))
    kennard_stone_130(root, sdk)
    kennard_stone_40(root, core)
    spxy(root, core)
    portable_selection(root, core)
    stacking(root, core)
    weighted_pls(root, core)
    tuning(root, core)
    conformal(root, core)


if __name__ == "__main__":
    main()
