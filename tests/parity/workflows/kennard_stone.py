"""Compare portable distance-based split geometry and fitted predictions across hosts."""

import hashlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import workspace

HERE = Path(__file__).resolve().parent


def sdk_case():
    # Mount only test definitions from the pinned SDK checkout. The product
    # itself must still come from the installed wheel.
    sys.path.insert(
        0, str(Path(os.environ["NIRS4ALL_SDK_SOURCE"]) / "tests/integration")
    )
    try:
        from parity import cases_baseline  # noqa: F401 -- registers the case
        from parity._datasets import dataset_path
        from parity._registry import get

        case = get("baseline_kennard_stone_plsr")
        return case, dataset_path(case.dataset_key)
    finally:
        sys.path.pop(0)


def run():
    return run_order(True) + run_order(False) + run_scaler() + run_split_between()


def sdk_selection(recipe, matrix, targets, train, validation, scores, tolerances):
    """Read the actual SDK's positional prediction rows and DAG selection."""
    import nirs4all

    rank = np.argsort(scores)
    with nirs4all.run(
        pipeline=recipe,
        dataset=(matrix, targets),
        engine="dag-ml",
        refit=False,
        save_artifacts=False,
        save_charts=False,
        workspace_path=recipe.parent / "sdk",
        verbose=0,
    ) as result:
        rows = result.predictions.filter_predictions(partition="val", load_arrays=True)
        fitted = result.predictions.filter_predictions(
            partition="train", load_arrays=True
        )
        assert len(rows) == len(fitted) == len(scores)
        assert not result._dagml_refit_artifacts
        by_variant = {
            row["result_metadata"]["dagml_projection"]["variant_id"]: row
            for row in fitted
        }
        assert len(by_variant) == len(scores)
        decision = result._dagml_selection_decision
        assert decision["metric_name"] == "rmse" and decision["objective"] == "minimize"
        assert decision["evaluation_scope"] == "oof"
        ranked = decision["ranked_candidates"]
        assert [int(item["candidate_id"]) for item in ranked] == rank.tolist()
        assert int(decision["selected_candidate_id"]) == rank[0]
        np.testing.assert_allclose(
            [item["score"] for item in ranked],
            np.asarray(scores)[rank],
            rtol=0,
            atol=tolerances["rmse_abs"],
        )
        assert (
            abs(decision["selected_score"] - result.cv_best_score)
            <= tolerances["rmse_abs"]
        )
        validation_by_variant = {
            row["result_metadata"]["dagml_projection"]["variant_id"]: row
            for row in rows
        }
        assert len(validation_by_variant) == len(scores)
        variants = []
        for index in range(len(scores)):
            # DAG-ML projects the selected variant onto the base pipeline.
            # Resolve identities before comparing scores, even for near ties.
            variant = "variant:base" if index == rank[0] else f"variant:v{index}"
            row = validation_by_variant[variant]
            np.testing.assert_array_equal(by_variant[variant]["sample_indices"], train)
            np.testing.assert_array_equal(row["sample_indices"], validation)
            np.testing.assert_allclose(
                row["y_true"],
                targets[validation],
                rtol=0,
                atol=1e-6,
            )
            predicted = np.asarray(row["y_pred"])
            rmse = float(np.sqrt(np.mean((predicted - targets[validation]) ** 2)))
            assert abs(rmse - row["val_score"]) <= tolerances["rmse_abs"]
            variants.append(
                {"predictions": predicted.tolist(), "rmse": row["val_score"]}
            )
    return variants


def run_portable_selection(*, client=None):
    """Evaluate the same fixed PLS sweep from the two original recipe files."""
    from nirs4all_core import _execution
    from scipy.signal import savgol_filter
    from sklearn.cross_decomposition import PLSRegression

    name = "portable_methods_pipeline"
    oracle = json.loads(
        (HERE.parent / "expected/portable_python_oracle.json").read_bytes()
    )
    (reference,) = [case for case in oracle["cases"] if case["name"] == name]
    tolerances = oracle["metadata"]["tolerances"]
    dataset = oracle["dataset"]
    matrix = np.asarray(dataset["X"]).reshape(dataset["rows"], dataset["cols"])
    targets = np.asarray(dataset["y"])
    train = reference["split"]["trainIndices"]
    validation = reference["split"]["testIndices"]
    ids = [f"position_{i}" for i in range(len(matrix))]
    assert sorted(train + validation) == list(range(len(matrix)))

    snv = (matrix - matrix.mean(axis=1, keepdims=True)) / matrix.std(
        axis=1, keepdims=True
    )
    features = savgol_filter(snv, 11, 2, axis=1)
    components = [2, 4, 6, 8, 10]
    expected = []
    train_scores = []
    for count, frozen in zip(components, reference["variants"], strict=True):
        assert frozen["n_components"] == count
        model = PLSRegression(n_components=count).fit(features[train], targets[train])
        predicted = model.predict(features[validation]).ravel()
        rmse = float(np.sqrt(np.mean((predicted - targets[validation]) ** 2)))
        np.testing.assert_allclose(
            predicted, frozen["predictions"], rtol=0, atol=tolerances["predictions_abs"]
        )
        assert abs(rmse - frozen["rmse"]) <= tolerances["rmse_abs"]
        train_residual = model.predict(features[train]).ravel() - targets[train]
        train_scores.append(np.sqrt(np.mean(train_residual**2)))
        expected.append((predicted, rmse))

    scores = [score for _, score in expected]
    winner = int(np.argmin(scores))
    assert components[winner] == reference["selected"]["n_components"] == 6
    assert components[int(np.argmin(train_scores))] == 10
    score_gap = sorted(scores)[1] - scores[winner]
    assert score_gap > 100 * tolerances["rmse_abs"]

    observations = []
    by_host = {}

    def observe(host, representation, recipe, variants, semantic):
        errors = []
        for variant, (predicted, rmse) in zip(variants, expected, strict=True):
            observed = np.asarray(variant["predictions"])
            np.testing.assert_allclose(
                observed, predicted, rtol=0, atol=tolerances["predictions_abs"]
            )
            errors.append(float(np.max(np.abs(observed - predicted))))
            assert abs(variant["rmse"] - rmse) <= tolerances["rmse_abs"]
        if representation == "json":
            by_host[host] = semantic
        else:
            assert semantic == by_host[host], host
        observations.append(
            {
                "host": host,
                "operation": "select",
                "case": f"{name}_{representation}",
                "outcome": "passed",
                "recipe_sha256": hashlib.sha256(recipe.read_bytes()).hexdigest(),
                "candidate_order": components,
                "selected_components": components[winner],
                "validation_scores": [v["rmse"] for v in variants],
                "max_abs_reference": max(errors),
                "reference_selection_gap": score_gap,
                "in_sample_winner": 10,
            }
        )

    with tempfile.TemporaryDirectory() as folder:
        for representation in ("json", "yaml"):
            root = Path(folder) / representation
            root.mkdir()
            recipe_name = f"{name}.{representation}"
            recipe = root / recipe_name
            shutil.copyfile(HERE.parent / "fixtures" / recipe_name, recipe)
            (root / "dataset.json").write_text(json.dumps(dataset, allow_nan=False))
            if client in (None, "sdk"):
                sdk = sdk_selection(
                    recipe, matrix, targets, train, validation, scores, tolerances
                )
                observe("sdk", representation, recipe, sdk, sdk)
            results = []
            if client in (None, "python"):
                core = _execution.run_portable_pipeline(recipe, dataset)
                results.append(("python", core))
            if client not in ("python", "sdk"):
                results.extend(
                    workspace.portable_clients(
                        root, "kennard_stone", recipe_name, client=client
                    )
                )
            for host, result in results:
                assert result["split"] == reference["split"]
                assert result["evaluation"] == {
                    "scope": "selection_validation",
                    "independent_test": False,
                }
                identity = result["identities"]
                assert identity["sample_ids"] == ids
                assert identity["training_sample_ids"] == [ids[i] for i in train]
                assert identity["evaluation_sample_ids"] == [ids[i] for i in validation]
                np.testing.assert_allclose(
                    result["targets"],
                    targets[validation],
                    rtol=0,
                    atol=tolerances["targets_abs"],
                )
                variants = result["variants"]
                assert [v["n_components"] for v in variants] == components
                assert all(type(v["n_components"]) is int for v in variants)
                assert len({v["variant_id"] for v in variants}) == len(components)
                assert result["selected"] == variants[winner]
                decision = result["owner"]["decision"]
                assert (
                    decision["metric_name"] == "rmse"
                    and decision["objective"] == "minimize"
                )
                assert decision["selected_candidate_id"] == variants[winner]["ordinal"]
                assert decision["selected_score"] == variants[winner]["rmse"]
                semantic = (result["split"], result["targets"], variants, decision)
                observe(host, representation, recipe, variants, semantic)
    return observations


def run_order(snv_first):
    from nirs4all.data import DatasetConfigs

    case, path = sdk_case()
    dataset = DatasetConfigs(path, **case.dataset_kwargs)
    data = dataset.get_dataset_at(0)
    pool = {"partition": "train"}
    x = data.x(pool, layout="2d")
    y = data.y(pool).ravel()
    ids = np.asarray(data.index_column("sample", pool))
    assert x.shape == (130, 2151) and x.dtype == np.float32
    assert len(set(ids)) == len(x)
    external = data.index_column("sample", {"partition": "test"})
    assert len(external) == 59 and set(ids).isdisjoint(external)
    snv, splitter, step = case.pipeline
    # Kennard-Stone must see the row-local representation at its position.
    # No held-out target or fitted cross-row statistic enters that geometry.
    coordinates = snv.fit_transform(x) if snv_first else x
    ((train, valid),) = splitter.split(coordinates)
    assert (len(train), len(valid)) == (91, 39)
    assert sorted([*train, *valid]) == list(range(len(x)))
    assert step["model"].n_components == 10 and splitter.test_size == 0.3

    # The SDK transforms stored float32 spectra. The portable dense inputs
    # carry the same values through SNV at float64 precision.
    def reference(matrix):
        fit = snv.fit_transform(matrix[train])
        model = step["model"].fit(fit, y[train])
        return model.predict(snv.transform(matrix[valid])).ravel()

    sdk_expected = reference(x)
    portable_expected = reference(x.astype(np.float64))
    recipe = {
        "pipeline": [
            {"class": "n4m.SNV"},
            {"class": "n4m.KennardStone", "params": {"test_size": splitter.test_size}},
            {
                "model": {
                    "class": "sklearn.cross_decomposition.PLSRegression",
                    "params": {"n_components": step["model"].n_components},
                }
            },
        ]
    }
    pipeline = case.pipeline
    if not snv_first:
        pipeline[:2] = reversed(pipeline[:2])
        steps = recipe["pipeline"]
        steps[:2] = reversed(steps[:2])
    expected_hash = (
        "572fcf7f326bba9705bc170390fba479144e0889cf818ece19ed7f4aeede2a7d"
        if snv_first
        else "eab54f2e39f5a2d94b835ed369cc806abb7f63d73b86ab292a289654cd767d0b"
    )
    return check_clients(
        "snv_ks_pls10" if snv_first else "ks_snv_pls10",
        dataset,
        pipeline,
        recipe,
        x,
        y,
        ids,
        train,
        valid,
        sdk_expected,
        portable_expected,
        expected_hash,
        prefix_length=int(snv_first),
    )


def run_scaler():
    """Detect reuse of partitioning statistics in the final estimator."""
    from n4m.roles import KennardStone
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.preprocessing import StandardScaler

    data = json.loads(
        (HERE.parent / "expected/portable_python_oracle.json").read_bytes()
    )["dataset"]
    x = np.asarray(data["X"], dtype=np.float32).reshape(data["rows"], data["cols"])
    y = np.asarray(data["y"], dtype=np.float32)
    geometry = StandardScaler().fit_transform(x)
    ((train, valid),) = KennardStone(test_size=0.3).split(geometry)
    assert valid.tolist() == [1, 2, 5, 6, 9, 19, 21, 23, 33, 35, 37, 38]

    def predict(features):
        # Scaling inside PLS would mask a leaked scaler.
        model = PLSRegression(n_components=3, scale=False)
        return model.fit(features[train], y[train]).predict(features[valid]).ravel()

    expected = predict(StandardScaler().fit(x[train]).transform(x))
    assert np.max(np.abs(predict(geometry) - expected)) > 0.003
    pipeline = [
        StandardScaler(),
        KennardStone(test_size=0.3),
        {"model": PLSRegression(n_components=3, scale=False)},
    ]
    recipe = {
        "pipeline": [
            {"class": "n4m:preprocessing.scaling.standard_scale"},
            {"class": "n4m.KennardStone", "params": {"test_size": 0.3}},
            {
                "model": {
                    "class": "n4m.PLS",
                    "params": {"n_components": 3, "scale_x": False, "scale_y": False},
                }
            },
        ]
    }
    return check_clients(
        "scaler_ks_pls3",
        (x, y),
        pipeline,
        recipe,
        x,
        y,
        np.arange(len(x)),
        train,
        valid,
        expected,
        expected,
        prefix_length=1,
    )


def permuted_calibration():
    """Keep each spectrum and target paired with its declared identity."""
    data = json.loads(
        (HERE.parent / "expected/portable_python_oracle.json").read_bytes()
    )["dataset"]
    order = (np.arange(data["rows"]) * 17 + 13) % data["rows"]
    x = np.asarray(data["X"], dtype=np.float32).reshape(data["rows"], data["cols"])
    x = x[order]
    y = np.asarray(data["y"], dtype=np.float32)[order]
    ids = np.array([f"spectrum-{i:02}" for i in order])
    assert len(set(ids)) == len(x) and ids.tolist() != sorted(ids)
    return x, y, ids


def run_split_between():
    """Keep the scaler after KS and intervene on validation labels only."""
    from n4m.roles import SNV, KennardStone
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.preprocessing import StandardScaler

    x, y, ids = permuted_calibration()
    splitter = KennardStone(test_size=0.3)
    matrix = x.astype(np.float64)
    coordinates = (matrix - matrix.mean(axis=1, keepdims=True)) / matrix.std(
        axis=1, keepdims=True
    )
    ((train, valid),) = splitter.split(coordinates)
    calibration_scaled = StandardScaler().fit_transform(coordinates)
    ((_, wrong_valid),) = splitter.split(calibration_scaled)
    assert set(wrong_valid) != set(valid)

    def learner(features, labels):
        model = PLSRegression(n_components=3, scale=False)
        return model.fit(features[train], labels[train]).predict(features[valid])

    fold_scaled = StandardScaler().fit(coordinates[train]).transform(coordinates)
    expected = learner(fold_scaled, y)
    scaler_error = float(np.max(np.abs(learner(calibration_scaled, y) - expected)))
    assert scaler_error > 0.01

    recipe = {
        "pipeline": [
            {"class": "n4m.SNV"},
            {"class": "n4m.KennardStone", "params": {"test_size": 0.3}},
            {"class": "n4m:preprocessing.scaling.standard_scale"},
            {
                "model": {
                    "class": "n4m.PLS",
                    "params": {"n_components": 3, "scale_x": False, "scale_y": False},
                }
            },
        ]
    }
    changed = y.copy()
    changed[valid] += np.linspace(-2, 3, len(valid), dtype=y.dtype)
    assert np.array_equal(y[train], changed[train]) and np.all(
        y[valid] != changed[valid]
    )
    assert np.array_equal(learner(fold_scaled, changed), expected)
    rows = []
    for name, labels in (
        ("snv_ks_scaler_pls3", y),
        ("snv_ks_scaler_pls3_validation_labels", changed),
    ):
        rows.append(
            check_clients(
                name,
                (x, labels),
                [
                    SNV(),
                    splitter,
                    StandardScaler(),
                    {"model": PLSRegression(n_components=3, scale=False)},
                ],
                recipe,
                x,
                labels,
                ids,
                train,
                valid,
                expected,
                expected,
                "d8eae641a7e7f8a25b0a25cdb01a7fb64facf9158b379c136e86cfdc13514615",
                prefix_length=1,
                declared_ids=True,
            )
        )
    for before, after in zip(*rows, strict=True):
        assert before["host"] == after["host"]
        for field in ("split_sha256", "validation_prediction_sha256"):
            assert before[field] == after[field], field
        assert before["validation_target_sha256"] != after["validation_target_sha256"]
        score_delta = after["rmse"] - before["rmse"]
        assert score_delta > 0.5
        after["validation_label_intervention"] = {
            "baseline_rmse": before["rmse"],
            "rmse_delta": score_delta,
            "changed_targets": len(valid),
            "misplaced_scaler_membership_delta": len(set(wrong_valid) ^ set(valid)),
            "global_scaler_max_prediction_error": scaler_error,
        }
    return rows[0] + rows[1]


def spxy_reference(x, y, test_size):
    """Select by maximin distance in independently normalized X and y spaces."""
    dx = np.linalg.norm(x[:, None] - x[None, :], axis=2)
    dy = np.abs(y[:, None] - y[None, :])
    assert dx.max() > 0 and dy.max() > 0
    distance = dx / dx.max() + dy / dy.max()
    # Row-major first maximum and ascending candidate order match tie semantics.
    train = list(np.unravel_index(distance.argmax(), distance.shape))
    available = np.ones(len(x), dtype=bool)
    available[train] = False
    while len(train) < len(x) - int(np.ceil(test_size * len(x))):
        remaining = np.flatnonzero(available)
        next_row = remaining[distance[np.ix_(train, remaining)].min(axis=0).argmax()]
        train.append(next_row)
        available[next_row] = False
    return np.asarray(train), np.flatnonzero(available)


def run_spxy():
    """Compare SPXY before, after and between feature stages."""
    from n4m.roles import SNV, SPXY
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.preprocessing import StandardScaler

    x, y, ids = permuted_calibration()
    matrix, targets = x.astype(np.float64), y.astype(np.float64)
    test_size = 0.3
    snv = (matrix - matrix.mean(axis=1, keepdims=True)) / matrix.std(
        axis=1, keepdims=True
    )
    scaler_step = {"class": "n4m:preprocessing.scaling.standard_scale"}
    split_step = {"class": "n4m.SPXY", "params": {"test_size": test_size}}
    model_step = {
        "model": {
            "class": "n4m.PLS",
            "params": {"n_components": 3, "scale_x": False, "scale_y": False},
        },
    }

    rows = []
    validation_sets = []
    for snv_first, scaler_first, name, split_hash in (
        (
            False,
            False,
            "spxy_scaler_pls3",
            "553c9526e2edd43590fd2b004af0680a5df452038a1a6c852be4def389d7e88d",
        ),
        (
            False,
            True,
            "scaler_spxy_pls3",
            "996651df7bb8a4a7a5dbd5897347c5c57810c6b4cdc13b3c647189fa5b05e2bc",
        ),
        (
            True,
            False,
            "snv_spxy_scaler_pls3",
            "6b778e3c90f1eab395ee0dda0fe3aab1ff7270b3ec16623e63a9e5b94a86828c",
        ),
    ):
        features = snv if snv_first else matrix
        calibration_scaled = StandardScaler().fit_transform(features)
        coordinates = calibration_scaled if scaler_first else features
        train, valid = spxy_reference(coordinates, targets, test_size)
        _, misaligned = spxy_reference(coordinates, np.roll(targets, 1), test_size)
        alignment_delta = len(set(valid) ^ set(misaligned))
        assert alignment_delta > 0
        validation_sets.append(set(valid))

        model = PLSRegression(n_components=3, scale=False)
        transformed = StandardScaler().fit(features[train]).transform(features)
        expected = model.fit(transformed[train], targets[train]).predict(
            transformed[valid]
        )
        global_fitted = model.fit(calibration_scaled[train], targets[train])
        scaler_error = float(
            np.max(np.abs(global_fitted.predict(calibration_scaled[valid]) - expected))
        )
        assert scaler_error > 0.002

        sdk_scaler, sdk_split = StandardScaler(), SPXY(test_size=test_size)
        sdk_steps = [sdk_scaler, sdk_split] if scaler_first else [sdk_split, sdk_scaler]
        steps = [scaler_step, split_step] if scaler_first else [split_step, scaler_step]
        geometry_controls = {}
        if snv_first:
            sdk_steps.insert(0, SNV())
            steps.insert(0, {"class": "n4m.SNV"})
            _, raw_valid = spxy_reference(matrix, targets, test_size)
            _, scaled_valid = spxy_reference(calibration_scaled, targets, test_size)
            geometry_controls = {
                "missing_snv_membership_delta": len(set(valid) ^ set(raw_valid)),
                "misplaced_scaler_membership_delta": len(
                    set(valid) ^ set(scaled_valid)
                ),
            }
            assert all(geometry_controls.values())
            assert scaler_error > 0.01
        observations = check_clients(
            name,
            (x, y),
            [*sdk_steps, {"model": PLSRegression(n_components=3, scale=False)}],
            {"pipeline": [*steps, model_step]},
            x,
            y,
            ids,
            train,
            valid,
            expected,
            expected,
            split_hash,
            prefix_length=int(snv_first) + int(scaler_first),
            declared_ids=True,
            split_kind="SPXY",
        )
        for observation in observations:
            observation["misaligned_target_membership_delta"] = alignment_delta
            observation["global_scaler_max_prediction_error"] = scaler_error
            observation.update(geometry_controls)
        rows.extend(observations)
    assert validation_sets[0] != validation_sets[1]
    return rows


def portable_record(x, y, ids, *, reverse_source=False):
    """Use the declared-ID IO dataset format accepted by the portable clients."""
    # The reversed source leaves the dataset and target order untouched.
    source_ids, values = (ids[::-1], x[::-1]) if reverse_source else (ids, x)
    return {
        "schema": "nirs4all.dataset.v1",
        "schema_version": 1,
        "origin_ids": ids,
        "fold_ids": [None] * len(ids),
        "dataset": {
            "schema": "nirs4all.multimodal-dataset",
            "schema_version": 1,
            "name": "portable-split",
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
                    "array": {
                        "dtype": "float64",
                        "shape": list(x.shape),
                        "values": values.tolist(),
                    },
                }
            ],
            "y": {"dtype": "float64", "shape": [len(ids)], "values": y.tolist()},
            "groups": None,
            "partitions": {
                "dtype": "<U5",
                "shape": [len(ids)],
                "values": ["train"] * len(ids),
            },
            "target_names": ["y"],
            "task_type": "regression",
        },
    }


def check_clients(
    name,
    dataset,
    pipeline,
    recipe,
    x,
    y,
    ids,
    train,
    valid,
    sdk_expected,
    portable_expected,
    expected_hash=None,
    *,
    prefix_length,
    declared_ids=False,
    split_kind="KennardStone",
):
    import nirs4all
    from nirs4all_core import _execution

    portable = {
        "X": x.ravel().tolist(),
        "y": y.tolist(),
        "rows": len(x),
        "cols": x.shape[1],
    }
    record_payload = None
    if declared_ids:
        identity_kind, portable_ids = "declared", ids.tolist()
        portable["sample_ids"] = portable_ids
        # R carries declared identities through its public IO dataset constructor.
        record_payload = json.dumps(
            portable_record(x, y, portable_ids, reverse_source=split_kind == "SPXY"),
            allow_nan=False,
        ).encode()
    else:
        # Dense portable bindings assign position_i in input order.
        identity_kind = "positional"
        portable_ids = [f"position_{i}" for i in range(len(x))]
    payload = json.dumps(portable, allow_nan=False).encode()
    cohort_hash = hashlib.sha256(payload).hexdigest()
    r_input_hash = (
        hashlib.sha256(record_payload).hexdigest() if record_payload else cohort_hash
    )
    split_hash = hashlib.sha256(
        json.dumps([ids[train].tolist(), ids[valid].tolist()]).encode()
    ).hexdigest()
    if expected_hash:
        assert split_hash == expected_hash
    rows = []

    def observe(host, targets, predictions, score):
        expected = sdk_expected if host == "sdk" else portable_expected
        observed = np.asarray(predictions)
        assert np.shape(targets) == observed.shape == expected.shape == (len(valid),)
        assert np.allclose(targets, y[valid], atol=1e-12, rtol=0)
        error = float(np.max(np.abs(observed - expected)))
        rmse = float(np.sqrt(np.mean((observed - y[valid]) ** 2)))
        reference_rmse = float(np.sqrt(np.mean((expected - y[valid]) ** 2)))
        assert error <= 1e-5 and abs(score - reference_rmse) <= 1e-6
        assert abs(score - rmse) <= 1e-6
        sdk_error = float(np.max(np.abs(observed - validation["y_pred"])))
        assert sdk_error <= 1e-4 and abs(score - sdk.cv_best_score) <= 1e-5
        rows.append(
            {
                "host": host,
                "operation": "validate",
                "case": name,
                "outcome": "passed",
                "input_json_sha256": r_input_hash if host == "r" else cohort_hash,
                "split_sha256": split_hash,
                "max_abs_reference": error,
                "max_abs_sdk": sdk_error,
                "rmse": rmse,
                "rmse_abs_reference": abs(score - reference_rmse),
                "identity_kind": "positional"
                if declared_ids and host == "sdk"
                else identity_kind,
                "validation_prediction_sha256": hashlib.sha256(
                    np.asarray(predictions, dtype="<f8").tobytes()
                ).hexdigest(),
                "validation_target_sha256": hashlib.sha256(
                    np.asarray(targets, dtype="<f8").tobytes()
                ).hexdigest(),
            }
        )

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        sdk = nirs4all.run(
            pipeline=pipeline,
            dataset=dataset,
            engine="dag-ml",
            workspace_path=root / "sdk",
            verbose=0,
        )
        (validation,) = sdk.predictions.filter_predictions(partition="val")
        (training,) = [
            v
            for v in sdk.predictions.filter_predictions(partition="train")
            if v["fold_id"] == validation["fold_id"]
        ]
        sdk_ids = np.arange(len(ids)) if declared_ids else ids
        np.testing.assert_array_equal(training["sample_indices"], sdk_ids[train])
        np.testing.assert_array_equal(validation["sample_indices"], sdk_ids[valid])
        assert abs(validation["val_score"] - sdk.cv_best_score) <= 1e-6
        observe("sdk", validation["y_true"], validation["y_pred"], sdk.cv_best_score)

        (root / "dataset.json").write_bytes(payload)
        if record_payload is not None:
            (root / "record.json").write_bytes(record_payload)
        (root / "recipe.json").write_text(json.dumps(recipe))
        core = _execution.run_portable_pipeline(recipe, portable)
        design = {"type": split_kind, "params": {"test_size": 0.3}}
        if prefix_length:
            design["distance_prefix_length"] = prefix_length
        for host, result in [
            ("python", core),
            *workspace.portable_clients(root, "kennard_stone"),
        ]:
            assert result["splitter"] == design, (host, name, result.get("splitter"))
            assert result["split"] == {
                "kind": split_kind,
                "trainIndices": train.tolist(),
                "testIndices": valid.tolist(),
            }
            identity = result["identities"]
            assert (
                identity["kind"] == identity_kind
                and identity["sample_ids"] == portable_ids
            )
            assert identity["training_sample_ids"] == [portable_ids[i] for i in train]
            assert identity["evaluation_sample_ids"] == [portable_ids[i] for i in valid]
            assert result["evaluation"] == {
                "scope": "selection_validation",
                "independent_test": False,
            }
            selected = result["selected"]
            assert (
                selected["n_components"] == pipeline[-1]["model"].n_components
                and len(result["variants"]) == 1
            )
            assert selected["variant_id"] == core["selected"]["variant_id"]
            decision = result["owner"]["decision"]
            assert (
                decision["metric_name"] == "rmse"
                and decision["objective"] == "minimize"
            )
            assert abs(decision["selected_score"] - selected["rmse"]) <= 1e-6
            observe(host, result["targets"], selected["predictions"], selected["rmse"])
    return rows
