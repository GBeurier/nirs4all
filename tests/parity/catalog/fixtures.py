"""Positive fixture inputs. Algorithm-specific values live only in test data."""

import functools
import operator

REQUIRED = {
    "polyorder": 2,
    "window_length": 5,
    "stage_offsets": [0, 1, 2],
    "op_kinds": [0],
    "param_offsets": [0, 0],
    "chain_offsets": [0, 1],
    "top_k": 3,
    "n_unique_per_block": [1, 1],
    "n_components_per_block": [1, 1],
    "mode_j": 2,
    "mode_k": 4,
    "window_size": 8,
    "n_neighbors": 6,
    "kernel_size": 3,
    "alphas": [0.5],
    "sigmas": [1.0],
    "white_reference": [50.0] * 8,
    "edges": [0.0, 10.0, 25.0, 50.0],
    "splices": [917.5],
    "start": 1,
    "end": 6,
    "num_samples": 6,
    "probabilities": [0.25, 0.5, 0.75],
    "offsets": [0, 6, 12, 24],
    "n_clusters_a": 2,
    "n_clusters_b": 2,
    "base_intercepts": [0.5, 0.125],
    "meta_weights": [0.25, 0.75],
    "meta_intercept": [0.0],
    # One band for each of the eight columns of the default matrix.
    "wavelengths": [900.0 + 5 * j for j in range(10)],
    "band_centers": [902.5 + 5 * j for j in range(8)],
    "band_sigmas": [4.0, 5.0, 6.0, 7.0, 4.5, 5.5, 6.5, 7.5],
    "band_amplitudes": [1.0, 0.75, 0.5, 0.25, 1.0, 0.75, 0.5, 0.25],
    "n_samples": 20,
    # One coefficient for each of the twelve columns of a procedure.
    "coefficients": [1.0, -2.0, 0.5, 0.25, -1.0, 0.75, 1.5, -0.5, 2.0, -0.25, 0.125, 1.25],
}

PARAMS = {
    "preprocessing.signal_conversion.component_mixture": {
        "band_components": list(range(8))
    },
    "splitters.kennard_stone": {"test_size": 0.25},
}

# Only compare a preset with explicit options when Methods publishes both.
# A preset can select internal controls that have no public parameter.
PRESETS = {
    "diagnostics.hdbscan": ("hdbscan_generic", None, {}),
    "models.specialized.ecr": ("libpls_1_95", None, {}),
    "models.transfer.di_pls": ("diplslib_2_5", None, {}),
    "preprocessing.alignment.icoshift_align": (
        "icoshift_octave",
        None,
        {"interval_size": 4, "max_shift": 1},
    ),
    "preprocessing.baselines.airpls": ("authors_m", None, {"lam": 10}),
    "preprocessing.signal_conversion.reflectance_from_references": (
        "plantcv",
        {"clip": "unit_interval"},
        {"white_reference": [20.0] * 8},
    ),
}

OPTIONS = {
    "augmentation.spectral.band_perturb": {"variation_scope": "batch", "bw_hi": 6},
    "splitters.kmeans": {"metric": "manhattan", "pca_components": 2},
    "splitters.binned_strat_group_kfold": {"strategy": "kmeans", "n_bins": 2},
    "utilities.transfer_metrics": {"compute_trust": False},
    "preprocessing.baselines.detrend": {"bp": [3, 5]},
    "preprocessing.scatter.emsc": {"degree": 0},
    "preprocessing.wavelets.wavelet": {"family": "db2", "mode": "reflect"},
    "models.pls.pls_regression": {"solver": "kernel_algorithm", "kernel_variant": "ikpls2"},
    "filters.x_outlier": {"diagnostics": True},
}


def fixture(row):
    role = row["role"]
    if role in ("dedicated", "composition", "generic"):
        return None
    name = row["method_id"]
    step = {
        "method_id": name,
        "role": role,
        "params": {k: REQUIRED[k] for k in row["required_params"]}
        | PARAMS.get(name, {}),
    }
    if name in {"aom_pop.aom_chain_screen_refit", "aom_pop.aom_staged_chain_campaign"}:
        step["params"].update(
            chain_offsets=[0, 1, 2],
            op_kinds=[0, 15],
            param_offsets=[0, 0, 1],
            chain_params=[1.0],
            cv=3,
            heads="ridge_pls",
            ridge_lambdas=[0.1, 10.0],
            pls_components=[1, 2],
            pls_score_mode="gcv_proxy",
            top_k=2,
            refit_per_head_top_k=1,
        )
        step["fit_inputs"] = {"fold_ids": {"metadata": "inner"}}
    if row["retention"]:
        step["allow_training_rows_in_artifact"] = True
    if role == "augmenter":
        step["augmentation_policy"] = {
            "sample_scope": "train_only",
            "feature_scope": "none",
        }
    available = {
        "target_domain": "standards",
        "axis": {"source": True, "unit": "nm"},
        "blocks": [3, 5],
        "feature_groups": {"source": True},
        "groups": {"relations": True},
    }
    inputs = {
        k: available[k]
        for k, v in row["inputs"].items()
        # A pipeline gives the axis of its source to each method that reads one.
        if (v == "required" or k == "axis") and k in available
    }
    if inputs:
        step["fit_inputs"] = inputs
    return [step]


def procedure(row, scope=0, paired=False):
    """Build ordered native arguments and separately keyed chart sources."""
    import random

    name = row["method_id"]
    params = {k: REQUIRED[k] for k in row["required_params"]}
    n = 48 if name != "diagnostics.factor_association_exact" else 10
    width = {
        "aom_pop.linear_stack_compress": 2,
        "diagnostics.bh_adjust": 1,
        "diagnostics.classification_metrics": 1,
        "diagnostics.holm_adjust": 1,
        "diagnostics.correlation_test": 1,
        # The scores of two models on the same samples.
        "diagnostics.paired_bootstrap": 2,
        "diagnostics.regression_metrics": 1,
        "diagnostics.regression_scores": 1,
        "model_selection.normalize_loss": 1,
        "model_selection.relative_gain": 2,
        # One row for each component: the parameter of its Dirichlet law.
        "utilities.concentration_sampler": 1,
        "utilities.ragged_summary": 1,
    }.get(name, 12)
    indices = list(range(n)) if not scope else list(range(scope - 1, n, 2))
    ids = [f"s{7 * i + 3:04}" for i in indices]
    params.update(row.get("options", {}))
    population = [
        [
            ((i + 1) * (j + 3) ** 2 + i * i + 3 * j) % 37 / 64 + (i + 1) / 256
            for j in range(width)
        ]
        for i in range(n)
    ]
    if name == "diagnostics.classification_metrics":
        population = [[float(i % 3)] for i in range(n)]
    x = [population[i] for i in indices]
    if name == "utilities.ragged_summary":
        params["offsets"] = [0, 5, 12, len(ids)]
    step = {"role": "procedure", "method_id": name, "params": params}
    operation = {"method_id": name, "params": params, "sample_ids": ids}
    fit = {
        "train_ids": ids,
        "x": x,
        "y": [],
        "probe": [],
        "sample_ids": ids,
        "first_uses_y": False,
    }
    for key in ["groups", "labels", "fold_ids"]:
        if row["inputs"].get(key) == "required":
            v = [
                i % 5
                if key == "fold_ids"
                else i // 2 % 2
                if key == "labels"
                else i // 4 % 2
                for i in indices
            ]
            operation[key] = {"sample_ids": ids[::-1], "values": v[::-1]}
            fit[key] = v
    if row["inputs"].get("y") == "required":
        y = [v[0] * 2 - v[-1] / 2 + 0.125 for v in x]
        if name == "diagnostics.classification_metrics":
            # Observed codes: one row in five has another class than predicted.
            y = [float((i + (i % 5 == 0)) % 3) for i in indices]
        fit.update(y=y, first_uses_y=True)
        operation["y"] = {"sample_ids": ids[::-1], "y": y[::-1], "cols": 1}
    if row["inputs"].get("target_domain") == "required":
        ref = [[u * 1.1 + 0.05 for u in v] for v in x]
        if paired:
            params["paired"] = True
        operation["target_domain"] = [
            "paired" if paired else "independent",
            {
                "sample_ids": ids[::-1] if paired else ["ref" + v for v in ids],
                "x": [cell for row in (ref[::-1] if paired else ref) for cell in row],
                "cols": width,
            },
        ]
        fit["target_domain"] = ref
    if params.get("preset") == "hdbscan_generic":
        # One recorded permutation of Prim edges per fit population.
        fit["draws"] = [list(reversed(range(len(ids) - 1)))]
    elif "draws" in row["inputs"] and "n_permutations" in row["defaults"]:
        rng = random.Random(135)
        fit["draws"] = [
            rng.sample(range(len(ids)), len(ids))
            for _ in range(row["defaults"]["n_permutations"])
        ]
    if "draws" in fit:
        operation["draws"] = {
            "node_id": "chart:procedure",
            "phase": "REFIT",
            "sample_ids": ids,
            "candidate": params,
            "records": fit["draws"],
        }
    source = {
        "sample_ids": [f"s{7 * i + 3:04}" for i in range(n)],
        "x": [cell for row in population for cell in row],
        "cols": width,
    }
    return {"operation": operation, "source": source, "pipeline": {"steps": [step]}}, [
        fit
    ]


SHAPES = {
    # Use the bounded random design. On the integer grid the default RBF
    # Gram matrix rounds to identity, leaving no orthogonal direction.
    "models.pls.kopls": (48, 16),
    "models.ensembles.random_subspace_pls": (48, 16),
    "models.multiblock.o2pls": (48, 16),
    "preprocessing.alignment.cow_align": (24, 128),
    # The default centered gap of five needs a neighbor for every channel.
    "preprocessing.derivatives.norris_williams": (24, 16),
    "preprocessing.scatter.emsc": (24, 32),
    "selection.bipls": (48, 20),
    "selection.bve": (64, 16),
    "selection.interval_select": (48, 30),
    "selection.ipw": (64, 16),
    "selection.irf": (48, 32),
    "selection.iriv": (64, 16),
    "selection.randomization": (64, 16),
    "selection.rep": (64, 16),
    "selection.sipls": (48, 30),
    "selection.t2": (64, 16),
}


def numerical(row, scope):
    """Independent ordered arrays and keyed, deliberately shuffled SDK operands."""
    name = row["method_id"]
    n = 64
    use = [i for i in range(n) if not scope or i % 2 == scope - 1]
    ids = [f"obs-{7 * i + 11}" for i in range(n)]
    keys = [ids[i] for i in use]
    x = [[(i // 2) % 2, (i // 4) % 2] for i in range(n)]
    groups = [[i // 8 + 2**53, (i // 2) % 3] for i in range(n)]
    y = [2 * a + b + 3 * a * b for a, b in x]
    op = {"method_id": name}
    background = {
        "sample_ids": ["b0", "b1", "b2", "b3"],
        "x": [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        "cols": 2,
    }
    if name == "model_selection.fanova":
        op.update(
            validation_scores={"sample_ids": ids[::-1], "y": y[::-1], "cols": 1},
            bounds=[[0, 1], [0, 1]],
            feature_types=[0, 2],
            num_trees=12,
            max_depth=8,
            min_samples_leaf=2,
            max_features=0,
            seed=9007199254740993,
            max_order=2,
            max_marginal_evaluations=1000000,
            evaluation={
                "source": background,
                "response": {
                    "sample_ids": background["sample_ids"][::-1],
                    "y": [6.0, 2.0, 1.0, 0.0],
                    "cols": 1,
                },
            },
        )
    elif name == "model_selection.mixed_effects":
        x = [[1.0, (i % 8) - 3.0] for i in range(n)]
        y = [
            3 + 2 * x[i][1] + (i // 8) % 4 + groups[i][1] + (i * i % 7) / 8
            for i in range(n)
        ]
        op.update(
            response={"sample_ids": ids[::-1], "y": y[::-1], "cols": 1},
            group_columns=[
                {"sample_ids": ids[::-1], "values": [g[j] for g in groups[::-1]]}
                for j in range(2)
            ],
            reml=scope != 2,
        )
    elif name == "diagnostics.preflight_qualification":
        op.update(kernel={"kind": "nearest_neighbors", "reference": background, "k": 2})
    elif name == "diagnostics.explain.linear_shap":
        op.update(
            model={
                "kind": "affine",
                "coefficients": [2.0, -3.0],
                "intercept": [1.0],
                "reference": [0.5, 0.5],
            },
            groups={"codes": [0, 0], "count": 1},
        )
    elif name == "diagnostics.explain.tree_shap":
        op.update(
            ensemble={
                "tree_offsets": [0, 3],
                "feature": [0, -1, -1],
                "threshold": [0.5, 0.0, 0.0],
                "left": [1, -1, -1],
                "right": [2, -1, -1],
                "default_left": [1, 0, 0],
                "cover": [8.0, 2.0, 6.0],
                "value": [0.0, 1.0, 3.0],
                "n_outputs": 1,
                "strictly_less": False,
                "base_offset": [0.25],
                "tree_scale": 0.5,
            }
        )
    elif name == "diagnostics.explain.model_agnostic":
        op.update(
            background=background,
            method="permutation",
            baseline="background",
            n_permutations=5,
            n_coalitions=0,
            max_batch_rows=7,
            seed=93,
        )
    else:
        raise ValueError(f"unknown numerical fixture {name}")
    source = {"sample_ids": ids, "x": functools.reduce(operator.iadd, x, []), "cols": 2}
    fit = {
        "train_ids": keys,
        "x": [x[i] for i in use],
        "y": [y[i] for i in use],
        "sample_ids": keys,
        "probe": [],
        "first_uses_y": True,
        "groups": functools.reduce(operator.iadd, [groups[i] for i in use], []),
    }
    return {"numerical": op, "source": source, "sample_ids": keys}, [fit]
