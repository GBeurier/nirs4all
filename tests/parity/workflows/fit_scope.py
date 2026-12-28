"""Intervene on excluded values and check each installed host's learned state."""

import hashlib
import json
from copy import deepcopy
from unittest import TestCase

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler


def read(root, name):
    return json.loads((root / f"{name}.json").read_bytes())


def prepare(root):
    """Provide one shared set of interventions, preserving all sample identities."""
    train = read(root, "train")
    pipeline = read(root, "pipeline")
    regression = train["dataset"].get("task_type") != "classification"
    if regression:
        train["dataset"]["partitions"]["values"][-2:] = ["test"] * 2
        # Put the better of these two candidates last in this fixture.
        pipeline["candidates"] = [{"alpha": 5.0}, {"alpha": 0.1}]
    masked = deepcopy(train)
    ds = masked["dataset"]
    for row, observed in zip(
        ds["y"]["values"], ds["target_mask"]["values"], strict=True
    ):
        for i, present in enumerate(observed):
            if not present:
                row[i] = 123456
    assert masked != train
    records = {"base": train, "masked": masked}
    refusals = {}
    if regression:
        changed = deepcopy(train)
        ds = changed["dataset"]
        ds["y"]["values"][-2:] = [[1000.0, -50.0], [-999.0, 5000.0]]
        for spectrum in ds["sources"][0]["array"]["values"][-2:]:
            spectrum[1] += 1000
        records["heldout"] = changed
        # Two nonadjacent visits per specimen. The explicit split differs
        # from alternating rows, and neither visit may cross the boundary.
        grouped = read(root, "train")
        grouped["origin_ids"] = [f"specimen{i % 6}" for i in range(12)]
        grouped["fold_ids"] = ["fold" + "011001"[i % 6] for i in range(12)]
        records["grouped"] = grouped
        # A single observed moisture change reverses its candidate ranking.
        # Protein must retain its own winner despite sharing the same folds.
        refit = deepcopy(grouped)
        refit["dataset"]["y"]["values"][1][1] += 5.0
        records["target_refit"] = refit
        refusals["cross_fold"] = deepcopy(grouped)
        refusals["cross_fold"]["fold_ids"][6] = "fold1"
        held = deepcopy(grouped)
        held["dataset"]["partitions"]["values"][-2:] = ["test"] * 2
        held["fold_ids"][-2:] = [None, None]
        refusals["cross_test"] = held
    for name, value in [
        *records.items(),
        *refusals.items(),
        ("pipeline", pipeline),
        ("cases", list(records)),
        ("refusals", list(refusals)),
    ]:
        (root / f"scope-{name}.json").write_text(json.dumps(value, allow_nan=False))


def fit_python(root):
    from nirs4all_core._native_multimodal import NativeMultimodal, run_multimodal

    for case in read(root, "scope-cases"):
        model = run_multimodal(
            read(root, f"scope-{case}"),
            read(root, "scope-pipeline"),
            read(root, "policies"),
            run_id=f"run:scope:python:{case}",
        )
        path = model.export(root / f"scope-python-{case}.json")
        if case == "target_refit":
            result = NativeMultimodal.load(path).predict(read(root, "predict-fresh"))
            (root / "refit-python.json").write_text(json.dumps(result, allow_nan=False))
    for case in read(root, "scope-refusals"):
        with TestCase().assertRaises(ValueError) as refusal:
            run_multimodal(
                read(root, f"scope-{case}"),
                read(root, "scope-pipeline"),
                read(root, "policies"),
                run_id=f"run:scope:python:{case}",
            )
        (root / f"scope-python-{case}.txt").write_text(str(refusal.exception))


def states(outcome):
    """The SHA-256 of each fitted state of the refit."""
    records = outcome["execution_bundle"]["refit_artifacts"]
    return [record["artifact"]["content_fingerprint"] for record in records]


def compare(before, after):
    """Exclude request fingerprints, provenance, wall time and run identifiers."""
    for key in (
        "training_influence",
        "oof_averages",
        "ensemble_averages",
        "score_set",
        "selected_variant_id",
    ):
        assert before[key] and before[key] == after[key], key
    assert before["effective_plan"]["fold_set"] == after["effective_plan"]["fold_set"]
    state = states(before)
    assert state and all(state)
    assert state == states(after), "refit state"


def verify_sdk_refit(root, features, check_refit):
    """Exercise the SDK's public multimodal facade on the same grouped request."""
    import nirs4all

    data = read(root, "scope-target_refit")
    model = nirs4all.run_multimodal(
        data,
        read(root, "scope-pipeline"),
        read(root, "policies"),
        run_id="run:scope:sdk:target_refit",
    )
    path = model.export(root / "scope-sdk-target_refit.json")
    targets = read(root, "scope-sdk-target_refit")["target_models"]
    assert [t["target_name"] for t in targets] == data["dataset"]["target_names"]
    restored = nirs4all.NativeMultimodal.load(path)
    replay = restored.predict(read(root, "predict-fresh"))
    (root / "refit-sdk.json").write_text(json.dumps(replay, allow_nan=False))
    winners = verify_target_refit(
        root,
        "sdk",
        data,
        [target["model"]["training_outcome"] for target in targets],
        features(),
        check_refit,
    )
    return {
        "host": "sdk",
        "operation": "fit_scope",
        "case": "target_refit",
        "outcome": "passed",
        "entrypoint": "nirs4all.run_multimodal",
        "selected_alphas": winners,
        "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def check_grouped(data, targets, features):
    """Independently reproduce both CV candidates with train-only scaling."""
    ids = data["dataset"]["sample_ids"]
    groups = dict(zip(ids, data["origin_ids"], strict=True))
    x, y, mask = features
    alphas = (5.0, 0.1)
    winners = []
    for t, target in enumerate(targets):
        folds = target["effective_plan"]["fold_set"]["folds"]
        assert len(folds) == 2
        predictions = np.empty((2, len(ids)))
        for i, fold in enumerate(folds):
            valid = np.array([0, 3, 4, 6, 9, 10] if i == 0 else [1, 2, 5, 7, 8, 11])
            train = np.setdiff1d(np.arange(len(ids)), valid)
            train_ids = [ids[j] for j in train]
            assert fold["train_sample_ids"] == train_ids
            assert fold["validation_sample_ids"] == [ids[j] for j in valid]
            origins = {groups[k] for k in train_ids}
            assert len(origins) == 3 and origins.isdisjoint(
                groups[ids[j]] for j in valid
            )
            records = [
                r
                for r in target["training_influence"]["entries"]
                if r["scope_id"] == "fit_cv:" + fold["fold_id"]
                and r["kind"] in ("model_fit", "transform_fit")
            ]
            assert {r["kind"] for r in records} == {"model_fit", "transform_fit"}
            for record in records:
                assert record["physical_sample_ids"] == sorted(train_ids)
                assert record["group_ids"] == sorted(origins)
            z = StandardScaler().fit(x[train]).transform(x)
            fit = train[mask[train, t]]
            for candidate, alpha in enumerate(alphas):
                estimator = Ridge(alpha).fit(z[fit], y[fit, t])
                predictions[candidate, valid] = estimator.predict(z[valid])
        observed = mask[:, t]
        rmse = np.sqrt(
            np.mean((predictions[:, observed] - y[observed, t]) ** 2, axis=1)
        )
        scores = {
            r["variant_id"]: r["metrics"]["rmse"]
            for r in target["score_set"]["reports"]
            if r["partition"] == "validation" and r["fold_id"] == "avg"
        }
        assert len(scores) == len(set(scores.values())) == 2
        by_alpha = {}
        for variant in target["effective_plan"]["variants"]:
            choice = variant["choices"]["native_model_params"]
            (patch,) = choice["param_overrides"]
            by_alpha[patch["params"]["alpha"]] = scores[variant["variant_id"]]
        assert set(by_alpha) == set(alphas)
        assert abs(rmse[0] - rmse[1]) > 1e-5
        np.testing.assert_allclose(
            [by_alpha[alpha] for alpha in alphas], rmse, rtol=2e-8, atol=2e-8
        )
        assert min(scores, key=scores.get) == target["selected_variant_id"]
        winners.append(alphas[rmse.argmin()])
        (avg,) = [
            a for a in target["oof_averages"] if a["predictions"]["fold_id"] == "avg"
        ]
        block = avg["predictions"]
        assert block["unit_ids"] == avg["y_true"]["unit_ids"]
        order = [ids.index(u["id"]) for u in block["unit_ids"]]
        assert sorted(order) == list(range(len(ids)))
        np.testing.assert_array_equal(
            np.array(avg["y_true"]["validity_masks"])[:, 0], observed[order]
        )
        np.testing.assert_allclose(
            block["values"],
            predictions[rmse.argmin(), order, None],
            rtol=2e-8,
            atol=2e-8,
        )
    return winners


def verify_target_refit(root, host, data, targets, features, check_refit):
    """Reproduce the two target-specific winners and check the reloaded fit."""
    x, y, mask = features
    y = y.copy()
    y[1, 1] += 5.0
    training = (x, y, mask)
    winners = check_grouped(data, targets, training)
    assert winners == [0.1, 5.0]
    check_refit(root, host, training, winners)
    return winners


def verify(root, hosts, features, check_refit):
    cases = read(root, "scope-cases")
    dataset = read(root, "scope-base")["dataset"]
    ids = dataset["sample_ids"]
    regression = "heldout" in cases
    pool = ids[:-2] if regression else ids

    def outcomes(host, case):
        record = read(root, f"scope-{host}-{case}")
        targets = record["target_models"]
        assert [t["target_name"] for t in targets] == dataset["target_names"]
        return [t["model"]["training_outcome"] for t in targets]

    for host in hosts:
        baseline = outcomes(host, "base")
        for case in read(root, "scope-refusals"):
            message = (root / f"scope-{host}-{case}.txt").read_text()
            assert "origin cannot cross partitions or folds" in message, message
            yield {
                "host": host,
                "operation": "fit_scope",
                "case": case,
                "outcome": "invalid_origin",
            }
        for case in cases[1:]:
            if case in ("grouped", "target_refit"):
                data = read(root, f"scope-{case}")
                targets = outcomes(host, case)
                if case == "target_refit":
                    winners = verify_target_refit(
                        root, host, data, targets, features(), check_refit
                    )
                else:
                    winners = check_grouped(data, targets, features())
                    assert winners == [0.1, 0.1]
                yield {
                    "host": host,
                    "operation": "fit_scope",
                    "case": case,
                    "outcome": "passed",
                    "selected_alphas": winners,
                }
                continue
            for i, (before, after) in enumerate(
                zip(baseline, outcomes(host, case), strict=True)
            ):
                assert after["run_id"] == f"run:scope:{host}:{case}:target:{i}"
                # The folds keep the order of the table.
                assert before["effective_plan"]["fold_set"]["sample_ids"] == list(pool)
                compare(before, after)
                if regression:
                    assert all(
                        set(entry["physical_sample_ids"]) <= set(pool)
                        for entry in before["training_influence"]["entries"]
                    )
                    scores = {
                        r["variant_id"]: r["metrics"]["rmse"]
                        for r in before["score_set"]["reports"]
                        if r["partition"] == "validation" and r["fold_id"] == "avg"
                    }
                    assert len(scores) == len(set(scores.values())) == 2
                    assert min(scores, key=scores.get) == before["selected_variant_id"]
                if case == "heldout":
                    assert before["data_identities"] != after["data_identities"]
                if host == "python" and i == 0:
                    damaged = deepcopy(after)
                    damaged["execution_bundle"]["refit_artifacts"] = []
                    with TestCase().assertRaisesRegex(AssertionError, "refit state"):
                        compare(before, damaged)
            yield {
                "host": host,
                "operation": "fit_scope",
                "case": case,
                "outcome": "passed",
                "artifact_sha256": hashlib.sha256(
                    (root / f"scope-{host}-{case}.json").read_bytes()
                ).hexdigest(),
            }
