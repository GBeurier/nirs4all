#!/usr/bin/env python3
"""Generate the shared node battery declaration and its numeric fixtures.

    python generate_nodes.py --write     # nodes.v0.json and fixtures/*.json
    python generate_nodes.py --check     # fail when a file on disk is stale

The node list, roles, parameters, defaults and inputs come from the compiled
Methods manifest (``n4m_method_manifest_json``), itself generated from
``nirs4all-methods/catalog/methods/*.yaml``. The only values written here are
data: the fixtures, and a value for each parameter that Methods declares
required without a default (``REQUIRED_VALUES``).

Direct outcomes (``run`` or the refusal text of Methods) are observed on the
Methods library. No numerical output is stored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_TRAIN, N_TEST, N_FEATURES, N_FOLDS = 48, 12, 12, 4
AXIS = [1400.0 + 10.0 * i for i in range(N_FEATURES)]

# Values for parameters that have no Methods default, or whose default does
# not fit twelve columns. Keys: parameter name, or method ID for one node.
REQUIRED_VALUES = {
    "alphas": [0.0, 1.0],
    # One band for each column of the fixture, which holds the concentration of one component.
    "band_amplitudes": [(2 + i) / 10 for i in range(N_FEATURES)],
    "band_centers": AXIS,
    "band_sigmas": [12.0 + i for i in range(N_FEATURES)],
    "chain_offsets": [0, 1, 2],
    "chain_params": [1.0],
    "edges": [0.3, 0.45, 0.6],
    "end": 10,
    "kernel_size": 5,
    "mode_j": 3,
    "mode_k": 4,
    "n_components_per_block": [1, 1, 1],
    "n_neighbors": 10,
    "n_unique_per_block": [1, 1, 1],
    "num_samples": 8,
    "op_kinds": [0, 7],
    "op_params": [1.0],
    "param_offsets": [0, 0, 1],
    "sigmas": [1.0, 2.0],
    "splices": [1435.0, 1475.0],
    "stage_offsets": [0, 1, 2],
    "start": 2,
    "top_k": 5,
    "wavelengths": [1395.0 + 8.0 * i for i in range(15)],
    "white_reference": [2.0] * N_FEATURES,
    "window_size": 20,
}
# Optional companions: set only together with a required parameter above.
COMPANIONS = {"chain_params": "op_kinds"}
NODE_VALUES = {
    # Default 32 is longer than the twelve-column spectrum.
    "preprocessing.alignment.cow_align": {"interval_size": 5, "max_shift": 2},
    # Methods refuses the defaults of these three on twelve columns or three targets.
    "models.multiblock.o2pls": {"n_predictive": 1},
    # A table of bands without this list holds one component.
    "preprocessing.signal_conversion.component_mixture": {"band_components": list(range(N_FEATURES))},
    "selection.bipls": {"n_intervals": 4},
    "selection.irf": {"n_components": 3, "window_size": 3, "initial_intervals": 5, "n_iterations": 100},
}
# The defaults of these nodes return their input unchanged on the fixtures (or
# by definition). The case ``active`` adds values for which the node acts.
ACTIVE_VALUES = {
    "augmentation.edge_artifacts.detector_rolloff": {"detector_model": "silicon_ccd"},
    "augmentation.environmental.temperature": {"temperature_delta": 10.0},
    "augmentation.scattering.batch_effect": {"offset_std": 0.02, "slope_std": 0.01, "gain_std": 0.02},
    "augmentation.scattering.dead_band": {"probability": 1.0, "width_low": 2, "width_high": 4},
    "filters.correlation": {"top_k": 5},
    "filters.variance": {"top_k": 5},
    "preprocessing.alignment.icoshift_align": {"interval_size": 4, "max_shift": 2, "reference": [0.0, 0.0, 1.0, 0.0] * 3},
    "preprocessing.resampling.resampler": {"target_wavelengths": [1405.0, 1425.0, 1445.0, 1465.0, 1485.0]},
    "preprocessing.wavelets.wavelet_denoise": {"family": "haar", "level": 1},
    "selection.interval": {"interval_size": 4, "step": 2},
    "selection.shaving": {"n_components": 2},
    "selection.sipls": {"interval_width": 3},
    "selection.st": {"n_components": 2, "shrink": [0.9]},
}
# Values other than the defaults, one set for each node: a parameter that an SDK
# drops, renames or replaces by the default changes the result. The case is
# ``options``. The sets come from the scripts of nirs4all-r that they are to cover.
OPTION_VALUES = {
    "augmentation.drift.linear_drift": {"distribution": "normal", "offset_mean": 0.01, "offset_std": 0.04, "slope_mean": 0.002, "slope_std": 0.008, "seed": 42},
    "augmentation.drift.poly_drift": {"distribution": "normal", "coeff_mean": [0.01, 0.0, 0.005], "coeff_std": [0.02, 0.01, 0.01], "seed": 42},
    "augmentation.noise.detector_noise": {"signal": "intensity", "reference_electrons": 5000, "dark_electrons": 40, "read_noise": 12, "flicker_noise": 30, "full_well": 4000, "adc_bits": 12, "seed": 42},
    "augmentation.noise.gaussian_noise": {"sigma": 0.03, "seed": 42},
    "augmentation.noise.multiplicative_noise": {"sigma_gain": 0.03, "seed": 42},
    "augmentation.wavelength.local_warp": {"distribution": "normal", "shift_std": 0.8, "seed": 42},
    "augmentation.wavelength.wavelength_shift": {"distribution": "normal", "shift_mean": 0.3, "shift_std": 0.8, "seed": 42},
    "augmentation.wavelength.wavelength_stretch": {"distribution": "normal", "stretch_mean": 1.01, "stretch_std": 0.02, "seed": 42},
    "models.ensembles.bagging_pls": {"n_estimators": 7, "seed": 13},
    "models.ensembles.boosting_pls": {"n_estimators": 7, "learning_rate": 0.3},
    "models.ensembles.random_subspace_pls": {"n_estimators": 7, "features_per_subspace": 5, "seed": 13},
    "models.regularized.ridge": {"alpha": 0.5},
    "models.specialized.koopman_pls": {"n_components": 3, "standardize": False, "feature_map": "rbf", "n_random_features": 20, "gamma": 2.0, "seed": 13},
    "models.sparse.fused_sparse_pls": {"l1_lambda": 0.05, "fusion_lambda": 0.5},
    "models.sparse.group_sparse_pls": {"keep_groups": [1]},
    "models.transfer.di_pls": {"di_lambda": 0.7},
    "preprocessing.baselines.detrend": {"polyorder": 2},
    "preprocessing.derivatives.savitzky_golay": {"window_length": 7, "polyorder": 2, "deriv": 1, "mode": "interp"},
    "preprocessing.scatter.area_normalization": {"method": "trapz"},
    "preprocessing.scatter.local_snv": {"window": 5, "pad_mode": "constant", "constant_value": 0.25},
    "preprocessing.scatter.robust_snv": {"with_center": False, "k": 1.7},
    "preprocessing.scatter.snv": {"ddof": 1},
    "preprocessing.signal_conversion.component_mixture": {"band_gammas": [4.0] * N_FEATURES, "band_components": list(range(N_FEATURES))[::-1], "band_scale": "area"},
    "preprocessing.signal_conversion.to_atr": {"crystal_index": 4.0, "sample_index": 1.4, "angle": 60.0, "reflections": 3.0, "polarization": "p", "path_length": 2.0},
    "selection.bipls": {"n_intervals": 3},
    "selection.bve": {"n_components": 2, "seed": 7},
    "selection.cars": {"n_runs": 8, "seed": 7},
    "selection.emcuve": {"noise_features": 12, "noise_seed": 7, "n_ensembles": 3},
    "selection.enpls_fs": {"top_k": 3, "n_runs": 12},
    "selection.ga": {"preset": "plsvarsel", "generations": 3, "binary_population_size": 8},
    "selection.interval_select": {"interval_width": 3},
    "selection.ipw": {"n_components": 2, "n_iterations": 3},
    "selection.irf": {"n_components": 2, "n_iterations": 8, "initial_intervals": 3},
    "selection.pso": {"n_swarm": 8, "n_iterations": 5},
    "selection.random_frog": {"n_components": 2, "n_iterations": 12, "initial_size": 3, "seed": 7},
    "selection.randomization": {"n_permutations": 20, "alpha": 0.5},
    "selection.rep": {"n_components": 2},
    "selection.scars": {"n_loops": 5, "n_monte_carlo": 8},
    "selection.spa": {"preset": "auswahl_0_9", "top_k": 5},
    "selection.stability": {"n_runs": 12, "seed": 7},
    "selection.swpa_pls": {"n_runs": 44, "window_size": 3, "alpha": 0.1},
    "selection.t2": {"n_components": 2, "alpha_thresholds": [0.1, 0.3, 0.5]},
    "selection.uve": {"noise_features": 12, "noise_seed": 7},
    "selection.vip_spa": {"vip_threshold": 0.3},
    "selection.vissa": {"n_components": 2, "n_submodels": 12, "ratio": 0.5},
    "selection.wvc": {"top_k": 3, "normalize": False},
    "splitters.binned_strat_group_kfold": {"n_splits": 3, "n_bins": 2, "seed": 42},
    "splitters.kbins_stratified": {"n_bins": 2, "seed": 42},
    "splitters.kennard_stone": {"test_size": 0.3},
    "splitters.kmeans": {"seed": 42},
    "splitters.split_splitter": {"seed": 42},
    "splitters.spxy_fold": {"n_splits": 3},
    "splitters.spxy_g_fold": {"n_splits": 3},
    "splitters.systematic_circular": {"seed": 42},
}
# The manifest declares ``y`` but not its meaning. The last two have no more components than targets.
TARGET_FIXTURE = {
    "models.heads.pls_cox": "survival",
    "models.multiblock.o2pls": "regression_multitarget",
    "models.pls.pls_canonical": "regression_multitarget",
    "models.pls.pls_svd": "regression_multitarget",
}
FIXTURE_FOR_INPUT = {
    "blocks": "regression_sources",
    "groups": "regression_groups",
    "sample_weight": "regression_weights",
    "target_domain": "regression_target_domain",
}


def r(values):
    """Multiples of 2**-12: exact in JSON, float64 and float32 feature storage."""
    return (np.round(np.asarray(values, dtype=float) * 4096.0) / 4096.0).tolist()


def fixtures() -> dict[str, dict]:
    """Small latent-factor spectra. Values are exact in JSON and in float32."""
    n = N_TRAIN + N_TEST
    rng = np.random.default_rng(20261222)
    scores = rng.normal(size=(n, 3)) * np.array([1.0, 0.7, 0.4])
    grid = np.linspace(0.0, 1.0, N_FEATURES)
    loadings = np.stack([np.exp(-((grid - c) ** 2) / w) for c, w in ((0.25, 0.03), (0.7, 0.05), (0.5, 0.3))])
    x = 0.5 + 0.08 * scores @ loadings + 0.05 * grid + 0.004 * rng.standard_normal((n, N_FEATURES))
    y = 10.0 + 2.0 * scores[:, 0] - 1.0 * scores[:, 1] + 0.05 * rng.standard_normal(n)
    # Fold numbers are interleaved, so a positional mistake changes the result.
    folds = [int(f) for f in rng.permutation(np.arange(N_TRAIN) % N_FOLDS)]
    # Row IDs are not in lexical order, so sorting them is visible.
    ids = [f"s{k}" for k in rng.permutation(n) + 1]
    base = {
        "schema": "nirs4all.battery-fixture.v0",
        "sample_ids": ids,
        "partition": ["train"] * N_TRAIN + ["test"] * N_TEST,
        "fold": folds + [None] * N_TEST,
        "axis": {"unit": "nm", "values": AXIS},
        "x": r(x),
    }
    out = {"regression": {**base, "y": r(y)}}

    y2 = np.column_stack([y, 5.0 + scores[:, 1] + 0.05 * rng.standard_normal(n), 1.0 + scores[:, 2] - 0.5 * scores[:, 0] + 0.05 * rng.standard_normal(n)])
    out["regression_multitarget"] = {**base, "y": r(y2)}

    order = np.argsort(np.argsort(scores[:, 0]))
    out["classification_binary"] = {**base, "labels": ["high" if k >= n // 2 else "low" for k in order]}
    out["classification_multiclass"] = {**base, "labels": [(1, 2, 5)[3 * k // n] for k in order]}

    # Three rows per group; folds never cut a group.
    group = np.repeat(np.arange(n // 3), 3)
    out["regression_groups"] = {**base, "y": r(y), "groups": [int(g) for g in group], "fold": [int(g) % N_FOLDS for g in group[:N_TRAIN]] + [None] * N_TEST}

    for name in ("classification_binary", "classification_multiclass"):
        out[name]["groups"] = [int(g) for g in group]

    # Repeated measurements of one physical sample share its target.
    rep_y = np.repeat(y[::3], 3)
    rep_x = np.repeat(x[::3], 3, axis=0) + 0.003 * rng.standard_normal((n, N_FEATURES))
    out["regression_repetitions"] = {
        **base, "x": r(rep_x), "y": r(rep_y), "groups": [int(g) for g in group],
        "physical_sample": [f"p{g}" for g in group], "repetition": [k % 3 for k in range(n)],
        "fold": out["regression_groups"]["fold"],
    }

    out["regression_sources"] = {**base, "y": r(y), "blocks": [4, 4, 4], "source_ids": ["source_a", "source_b", "source_c"]}
    out["regression_weights"] = {**base, "y": r(y), "sample_weight": r(rng.uniform(0.5, 2.0, n))}
    # The same samples on a second instrument, row for row.
    target = 1.05 * x + 0.02 + 0.01 * np.sin(6.0 * grid) + 0.002 * rng.standard_normal(x.shape)
    out["regression_target_domain"] = {**base, "y": r(y), "x_target": r(target)}
    # Known outliers: two spectra, two targets and one flat spectrum, all in training rows.
    bad_x, bad_y = x.copy(), y.copy()
    bad_x[5] += 0.5 * np.sin(9.0 * grid)
    bad_x[17] -= 0.3 * np.cos(14.0 * grid)
    bad_x[29] = 0.5
    bad_y[11] += 25.0
    bad_y[38] -= 25.0
    out["regression_outliers"] = {**base, "x": r(bad_x), "y": r(bad_y), "outliers": {"x": [ids[5], ids[17]], "y": [ids[11], ids[38]], "flat": [ids[29]]}}
    out["survival"] = {**base, "y": r(np.column_stack([np.exp(1.0 - 0.3 * (y - 10.0)), rng.permutation(n) % 4 != 0])), "y_columns": ["time", "event"]}
    return {name: {"id": name, **value} for name, value in out.items()}


def cases(method: dict) -> list[dict]:
    """Battery cases of one manifest entry: one per role, plus input variants."""
    needs = {name: level for name, level in method["inputs"].items() if level != "none"}
    parameters = {p["name"]: REQUIRED_VALUES[p["name"]] for p in method["params"] if p["required"]}
    names = {p["name"] for p in method["params"]}
    parameters |= {k: REQUIRED_VALUES[k] for k, partner in COMPANIONS.items() if k in names and partner in parameters}
    parameters |= NODE_VALUES.get(method["method_id"], {})
    defaults = {p["name"]: p["default"] for p in method["params"]}
    for condition in method["required_when"]:
        if parameters.get(condition["parameter"], defaults[condition["parameter"]]) in condition["values"]:
            needs[condition["input"]] = "required"
    required = {name for name, level in needs.items() if level == "required"}
    result = []

    active = ACTIVE_VALUES.get(method["method_id"])

    def add(role: str, variant: str, fixture: str, extra=(), values=None) -> None:
        inputs = {}
        for name in needs:
            # Rows carry a target and an axis: both are given when accepted.
            if name in required or name in extra or name in ("y", "axis"):
                inputs[name] = {"target_domain": "x_target", "axis": "axis.values"}.get(name, name)
        suffix = f".{variant}" if variant else ""
        result.append({"id": f"{method['method_id']}#{role}{suffix}", "role": role, "fixture": fixture, "parameters": {**parameters, **(values or {})}, "inputs": inputs})

    fixture = TARGET_FIXTURE.get(method["method_id"]) or next((FIXTURE_FOR_INPUT[n] for n in FIXTURE_FOR_INPUT if n in required), "regression")
    if "feature_groups" in required:
        fixture = "regression_sources"  # the block of a column is its feature group
    for role in method["roles"]:
        if role in ("transformer", "selector"):
            add("multi_source" if "blocks" in required else "transform", "transform" if "blocks" in required else "", fixture)
        elif role == "sample_filter":
            add("filter", "", "regression_outliers")
        elif role == "augmenter":
            add("augmenter", "", fixture)
        elif role == "splitter":
            add("splitter", "", fixture)
            if "groups" in required:
                add("splitter", "repetitions", "regression_repetitions")
        elif role == "classifier":
            add("classifier", "binary", "classification_binary")
            add("classifier", "multiclass", "classification_multiclass")
        elif role == "regressor":
            add("multi_source" if "blocks" in required else "regressor", "", fixture)
            if fixture == "regression":
                add("regressor", "multitarget", "regression_multitarget")
            if needs.get("sample_weight") == "optional":
                add("regressor", "weights", "regression_weights", ("sample_weight",))
            if needs.get("blocks") == "optional":
                add("multi_source", "", "regression_sources", ("blocks",))
    if active:
        add(result[0]["role"], "active", fixture, values=active)
    options = OPTION_VALUES.get(method["method_id"])
    if options:
        add(result[0]["role"], "options", result[0]["fixture"], values=options)
    return result


COMPARE = {
    "transform": ["transform"],
    "filter": ["keep_mask"],
    "augmenter": ["augmented_x"],
    "splitter": ["folds"],
    "regressor": ["predict"],
    "classifier": ["predict_labels"],
    "multi_source": ["predict"],
}


def compared(method: dict, case: dict) -> list[str]:
    if case["role"] == "multi_source" and case["id"].endswith(".transform"):
        return ["transform"]
    names = list(COMPARE[case["role"]])
    if "selector" in method["roles"]:
        names.append("selected_indices")
    if case["role"] == "classifier" and "predict_proba" in method["capabilities"]:
        names.append("predict_proba")
    if case["role"] == "augmenter" and method["inputs"]["y"] == "required":
        names.append("augmented_y")
    return names


def direct(roles, method: dict, case: dict, data: dict, *, drop: str | None = None, omit: str | None = None):
    """Run one node through the Methods binding on the training rows."""
    train = np.asarray(data["partition"]) == "train"
    test = ~train
    parameters = {k: v for k, v in case["parameters"].items() if k != omit}
    est = roles.method_class(method["method_id"])(**parameters)
    x = np.asarray(data["x"])
    fields = {
        "sample_weight": lambda: np.asarray(data["sample_weight"])[train],
        "groups": lambda: np.asarray(data["groups"])[train],
        "blocks": lambda: data["blocks"],
        "feature_groups": lambda: np.repeat(np.arange(len(data["blocks"])), data["blocks"]),
        "axis": lambda: data["axis"]["values"],
        "target_domain": lambda: np.asarray(data["x_target"])[train],
    }
    given = [name for name in case["inputs"] if name != drop]
    y = None
    if "labels" in given:
        y = np.asarray(data["labels"])[train]
    elif "y" in given:
        y = np.asarray(data["y"])[train]
    keywords = {("X_target" if n == "target_domain" else n): fields[n]() for n in given if n in fields}
    if case["role"] == "augmenter":
        return est.augment(x[train], y, **keywords)
    if case["role"] == "splitter":
        return list(est.split(x[train], y, **keywords))
    est.fit(x[train], y, **keywords)
    if case["role"] == "filter":
        return est.get_mask(x[train], y)
    if "transform" in case["compare"]:
        return est.transform(x[test])
    return est.predict(x[test])


def refusal(call) -> dict | None:
    """Status and owner detail of a refusal, without the Python class name."""
    from n4m import N4MError

    try:
        call()
    except N4MError as error:
        status, _, rest = str(error).partition(": ")
        return {"status": status, "detail": rest.partition(": ")[2]}
    return None


def build() -> dict[str, str]:
    import n4m
    from n4m import roles

    data = fixtures()
    manifest = roles.manifest()
    nodes, excluded = [], []
    for method in sorted(manifest["methods"], key=lambda m: m["method_id"]):
        if method["roles"] == ["generic"]:
            excluded.append({"id": method["method_id"], "reason": "generic procedure: no pipeline node kind in the Methods manifest"})
            continue
        built = cases(method)
        for case in built:
            case["compare"] = compared(method, case)
            refused = refusal(lambda case=case: direct(roles, method, case, data[case["fixture"]]))
            case["direct"] = {"outcome": "run"} if refused is None else {"outcome": "refused", **refused}
        # Owner refusals that every direct binding must reproduce.
        first = built[0]
        refusals = []
        for name in first["inputs"]:
            if method["inputs"][name] == "required":
                refused = refusal(lambda name=name: direct(roles, method, first, data[first["fixture"]], drop=name))
                refusals.append({"without_input": name, **refused})
        for parameter in method["params"]:
            if parameter["required"]:
                refused = refusal(lambda parameter=parameter: direct(roles, method, first, data[first["fixture"]], omit=parameter["name"]))
                refusals.append({"without_parameter": parameter["name"], **refused})
        nodes.append({
            "id": method["method_id"],
            "roles": method["roles"],
            "node_kinds": method["node_kinds"],
            "capabilities": method["capabilities"],
            "state_format": method["state_format"],
            "inputs": {k: v for k, v in method["inputs"].items() if v != "none"},
            "required_when": method["required_when"],
            "parameters": [{k: v for k, v in p.items() if (v is not None and v is not False and v != []) or k in ("default", "required")} for p in method["params"]],
            "refusals": refusals,
            "cases": built,
        })
    library = Path(n4m.library_path()).resolve()
    document = {
        "schema": "nirs4all.node-battery.v0",
        "generated_by": "generate_nodes.py",
        "methods": {"package": n4m.__version__, "abi": manifest["abi"], "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest()},
        "downstream": {
            "regression": {"method_id": "models.regularized.ridge", "parameters": {"alpha": 0.01}},
        },
        "counts": {
            "nodes": len(nodes),
            "cases": sum(len(n["cases"]) for n in nodes),
            "cases_by_role": {role: sum(c["role"] == role for n in nodes for c in n["cases"]) for role in COMPARE},
            "excluded": len(excluded),
        },
        "nodes": nodes,
        "excluded": excluded,
    }
    files = {"nodes.v0.json": json.dumps(document, indent=1, ensure_ascii=False) + "\n"}
    for name, value in data.items():
        files[f"fixtures/{name}.json"] = json.dumps(value, ensure_ascii=False) + "\n"
    return files


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", action="store_true")
    mode.add_argument("--check", action="store_true")
    options = parser.parse_args()
    stale = []
    for name, text in build().items():
        path = HERE / name
        if options.write:
            path.parent.mkdir(exist_ok=True)
            path.write_text(text, encoding="utf-8")
        elif not path.exists() or path.read_text(encoding="utf-8") != text:
            stale.append(name)
    if stale:
        print("stale: " + ", ".join(stale), file=sys.stderr)
    return bool(stale)


if __name__ == "__main__":
    sys.exit(main())
