"""Masked binary and multiclass PLS-LDA on dense spectra and ragged kinetics."""

import hashlib
import json
from copy import deepcopy

import numpy as np
from sklearn.cross_decomposition import PLSSVD
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler


def reference(x, y, observed, train, query):
    """Check the one-component SIMPLS direction by SVD of centered X'Y."""
    scaler = StandardScaler().fit(x[train])
    fit = train[observed[train]]
    labels, counts = np.unique(y[fit], return_counts=True)
    one_hot = (y[fit, None] == labels).astype(float)
    inputs = scaler.transform(x[fit])
    pls = PLSSVD(n_components=1, scale=False).fit(inputs, one_hot)
    scores = pls.transform(inputs).ravel()
    # Methods uses empirical priors and unbiased pooled within-class variance.
    groups = [scores[y[fit] == label] for label in labels]
    means = np.array([group.mean() for group in groups])
    variance = sum(np.sum((g - g.mean()) ** 2) for g in groups) / (
        len(fit) - len(labels)
    )
    distance = pls.transform(scaler.transform(query)) - means
    cost = distance**2 / (2 * variance) - np.log(counts / len(fit))
    return labels[cost.argmin(axis=1)]


def check_scores(report, name, y, predicted, observed, rows):
    assert report["row_count"] == len(rows) and report["target_names"] == [name]
    valid = rows[observed[rows]]
    truth, labels = y[valid], predicted[valid]
    scores = {
        "accuracy": accuracy_score(truth, labels),
        "balanced_accuracy": balanced_accuracy_score(truth, labels),
        "f1": f1_score(truth, labels, average="weighted"),
    }
    for key, expected in scores.items():
        for metric in (key, f"{key}:{name}"):
            np.testing.assert_allclose(
                report["metrics"][metric], expected, atol=1e-14, rtol=0
            )


def verify_target(outcome, name, ids, x, y, observed):
    index = {key: i for i, key in enumerate(ids)}
    rows = np.arange(len(ids))
    folds = outcome["effective_plan"]["fold_set"]
    assert folds["sample_ids"] == list(ids) and len(folds["folds"]) == 2
    assert outcome["score_set"]["selection_metric"] == "balanced_accuracy"
    policy_id = "selection:balanced_accuracy"
    selections = outcome["execution_bundle"]["selections"]
    assert list(selections) == [policy_id]
    selection = selections[policy_id]
    assert selection["policy_id"] == policy_id
    assert selection["metric_name"] == "balanced_accuracy"
    assert selection["objective"] == "maximize"
    assert selection["evaluation_scope"] == "oof"
    assert selection["selected_candidate_id"] == outcome["selected_variant_id"]
    assert [
        e["scope_id"]
        for e in outcome["training_influence"]["entries"]
        if e["kind"] == "hpo_selection"
    ] == [f"select:{policy_id}"]
    assert outcome["refit"]["status"] == "completed"
    expected = {}
    oof = np.empty_like(y)
    pool, weights = [], []
    scopes = {None: sorted(ids)}
    for i, fold in enumerate(folds["folds"]):
        key = fold["fold_id"]
        assert key == f"core.fold.{i}"
        valid, train = rows[i::2], rows[1 - i :: 2]
        assert fold["validation_sample_ids"] == list(ids[i::2])
        assert fold["train_sample_ids"] == list(ids[1 - i :: 2])
        scopes[key] = sorted(fold["train_sample_ids"])
        labels = reference(x, y, observed, train, x)
        oof[valid] = labels[valid]
        pool.append(labels)
        scored = valid[observed[valid]]
        weights.append(balanced_accuracy_score(y[scored], labels[scored]))
        expected["validation", key] = labels, valid
        expected["train", key] = labels, train
        expected["train_pool", key] = labels, rows

    np.testing.assert_allclose(
        selection["selected_score"],
        balanced_accuracy_score(y[observed], oof[observed]),
        atol=1e-14,
        rtol=0,
    )
    for key, training in scopes.items():
        scope = "refit:full" if key is None else f"fit_cv:{key}"
        fits = [
            e
            for e in outcome["training_influence"]["entries"]
            if e["scope_id"] == scope
        ]
        assert sorted(e["kind"] for e in fits) == ["model_fit", "transform_fit"]
        for fit in fits:
            assert fit["physical_sample_ids"] == training
            assert fit["group_ids"] == ["origin-" + key for key in training]
        (metrics,) = [
            e["metrics"]
            for e in outcome["lineage"]
            if e["phase"] == ("REFIT" if key is None else "FIT_CV")
            and e["fold_id"] == key
            and "native_fit_rows" in e["metrics"]
        ]
        assert metrics["native_fit_rows"] == len(training)
        assert metrics["native_observed_target_rows"] == sum(
            observed[index[k]] for k in training
        )

    # PLS-LDA emits labels. DAG's train ensembles vote over both complete
    # train_pool streams. With two voters a tie selects the smaller label.
    equal = np.minimum(*pool)
    weighted = equal if weights[0] == weights[1] else pool[np.argmax(weights)]
    averages = {
        ("validation", "avg"): oof,
        ("validation", "w_avg"): oof,
        ("train", "avg"): equal,
        ("train", "w_avg"): weighted,
    }
    for average in outcome["oof_averages"] + outcome["ensemble_averages"]:
        block, truth = average["predictions"], average["y_true"]
        key = block["partition"], block["fold_id"]
        labels = averages.pop(key)
        assert block["target_names"] == truth["target_names"] == [name]
        assert block["unit_ids"] == truth["unit_ids"]
        keys = [unit["id"] for unit in block["unit_ids"]]
        assert sorted(keys) == sorted(ids)
        order = np.array([index[key] for key in keys])
        np.testing.assert_array_equal(block["values"], labels[order, None])
        np.testing.assert_array_equal(truth["validity_masks"], observed[order, None])
        valid = observed[order]
        np.testing.assert_array_equal(
            np.array(truth["values"])[valid], y[order[valid], None]
        )
        expected[key] = labels, rows
    assert not averages

    refit = reference(x, y, observed, rows, x)
    (output,) = outcome["outputs"]
    (final,) = output["predictions"]
    assert final["partition"] == "final" and final["target_names"] == [name]
    assert sorted(final["sample_ids"]) == sorted(ids)
    np.testing.assert_array_equal(
        final["values"], refit[[index[k] for k in final["sample_ids"]], None]
    )
    expected["final", None] = refit, rows
    reports = outcome["score_set"]["reports"]
    for report in reports:
        ensemble = report["partition"] == "train" and report["fold_id"] in {
            "avg",
            "w_avg",
        }
        assert report.get("variant_id") == (
            None if ensemble else outcome["selected_variant_id"]
        )
        labels, subset = expected.pop((report["partition"], report["fold_id"]))
        check_scores(report, name, y, labels, observed, subset)
    assert not expected


def configure(data, pipeline, masks):
    """Use distinct, partially observed vocabularies with all classes in each fold."""
    ds = data["dataset"]
    y = np.column_stack([np.arange(12) // 2 % 2, np.repeat([3, 3, 7, 11, 11, 7], 2)])
    ds.update(target_names=["binary", "grade"], task_type="classification")
    ds["y"].update(dtype="int64", values=np.where(masks, y, 999).tolist())
    pipeline["steps"][-1] = {
        "method_id": "models.classification.pls_lda",
        "role": "classifier",
        "params": {"n_components": 1},
    }
    pipeline["candidates"] = [{}]


def verify_model(model, history, dataset, x):
    """Match the retained workspace projection to independently checked owner outcomes."""
    assert model["training_projection_provenance"] == history["projection"]
    assert history["projection"]["sample_ids"] == dataset["sample_ids"]
    assert (
        history["projection"]["source_projections"][1]["input_presence_mask"]
        == dataset["sources"][1]["presence_mask"]
    )
    y = np.asarray(dataset["y"]["values"])
    observed = np.asarray(dataset["target_mask"]["values"])
    for i, (name, entry, retained) in enumerate(
        zip(
            dataset["target_names"],
            model["target_models"],
            history["targets"],
            strict=True,
        )
    ):
        outcome = entry["model"]["training_outcome"]
        assert entry["target_name"] == retained["target_name"] == name
        assert retained["fold_set"] == outcome["effective_plan"]["fold_set"]
        for field in (
            "run_id",
            "outcome_fingerprint",
            "selected_variant_id",
            "data_identities",
            "training_influence",
            "score_set",
            "oof_averages",
        ):
            assert retained[field] == outcome[field]
        verify_target(outcome, name, dataset["sample_ids"], x, y[:, i], observed[:, i])


def replay_oracle(dataset, x, query):
    y = np.asarray(dataset["y"]["values"])
    masks = np.asarray(dataset["target_mask"]["values"])
    return [
        reference(x, y[:, t], masks[:, t], np.arange(len(x)), query)
        for t in range(y.shape[1])
    ]


def sdk_fit_and_replay(root, train, encode, check_replay):
    """Fit the same masked PLS-LDA through the public Python SDK facade."""
    import nirs4all

    from fit_scope import compare, read

    dataset = train["dataset"]
    x = encode(train)
    pipeline, policies = (read(root, name) for name in ("pipeline", "policies"))
    run_id = "run:sdk:masked-classification"
    path = nirs4all.run_multimodal(train, pipeline, policies, run_id=run_id).export(
        root / "sdk-classifier.json"
    )
    restored = nirs4all.NativeMultimodal.load(path)
    sources = restored.outcomes
    assert [outcome["run_id"] for outcome in sources] == [
        f"{run_id}:target:0",
        f"{run_id}:target:1",
    ]
    values = np.asarray(dataset["y"]["values"])
    observed = np.asarray(dataset["target_mask"]["values"])
    assert np.any(~observed, axis=0).all()
    for i, (name, outcome) in enumerate(
        zip(dataset["target_names"], sources, strict=True)
    ):
        verify_target(
            outcome, name, dataset["sample_ids"], x, values[:, i], observed[:, i]
        )
    archive = path.read_bytes()
    packed = [
        target["model"]["package"]["training_outcome"]
        for target in json.loads(archive)["target_models"]
    ]
    for outcome, locator in zip(sources, packed, strict=True):
        for key in (
            "outcome_id",
            "outcome_fingerprint",
            "training_request_fingerprint",
            "effective_plan_fingerprint",
        ):
            assert outcome[key] == locator[key]
    sha = hashlib.sha256(archive).hexdigest()
    rows = [
        {
            "host": "sdk",
            "operation": "fit",
            "case": "sdk",
            "outcome": "passed",
            "entrypoint": "nirs4all.run_multimodal",
            "artifact_sha256": sha,
        }
    ]

    changed = deepcopy(train)
    changed["dataset"]["y"]["values"] = np.where(observed, values, -999).tolist()
    poisoned = nirs4all.run_multimodal(changed, pipeline, policies, run_id=run_id)
    for before, after in zip(sources, poisoned.outcomes, strict=True):
        compare(before, after)
    rows.append(
        {"host": "sdk", "operation": "fit_scope", "case": "masked", "outcome": "passed"}
    )

    for label, name in (("original", "predict"), ("fresh", "predict-fresh")):
        record = read(root, name)
        query = record["dataset"]
        assert query["y"] is None and query["target_mask"] is None
        if label == "fresh":
            assert len(query["sample_ids"]) == 4
            assert set(query["sample_ids"]).isdisjoint(dataset["sample_ids"])
        expected = replay_oracle(dataset, x, encode(record))
        prediction = restored.predict(record)
        check_replay(prediction, query, dataset["target_names"], expected, packed)
        for i, target in enumerate(prediction["target_results"]):
            (block,) = target["replay"]["outputs"][0]["predictions"]
            classes = set(values[observed[:, i], i])
            assert all(row[0] in classes for row in block["values"]), block
        rows.append(
            {
                "host": "sdk",
                "operation": "predict",
                "case": f"sdk:{label}",
                "outcome": "passed",
                "artifact_sha256": sha,
                "predictions": [
                    target["replay"]["outputs"][0]["predictions"][0]
                    for target in prediction["target_results"]
                ],
            }
        )
    assert hashlib.sha256(path.read_bytes()).hexdigest() == sha

    heldout = deepcopy(train)
    heldout_index = 0  # Each training fold keeps more observed rows than classes.
    heldout_id = dataset["sample_ids"][heldout_index]
    heldout["dataset"]["partitions"]["values"][heldout_index] = "test"
    heldout["fold_ids"][heldout_index] = None
    fit = np.delete(np.arange(len(x)), heldout_index)
    run_id = "run:sdk:heldout-classification"
    base = nirs4all.run_multimodal(heldout, pipeline, policies, run_id=run_id)
    assert observed[heldout_index].all()
    assert heldout["dataset"]["y"]["values"][heldout_index] == [0, 3]
    heldout["dataset"]["y"]["values"][heldout_index] = [1, 7]
    intervention = nirs4all.run_multimodal(heldout, pipeline, policies, run_id=run_id)
    ids = dataset["sample_ids"]
    for i, (before, after) in enumerate(
        zip(base.outcomes, intervention.outcomes, strict=True)
    ):
        compare(before, after)
        assert before["effective_plan"]["fold_set"]["sample_ids"] == list(
            ids[j] for j in fit
        )
        assert all(
            heldout_id not in entry["physical_sample_ids"]
            for entry in before["training_influence"]["entries"]
        )
        assert all(
            report["partition"] != "test" for report in before["score_set"]["reports"]
        )
        (final,) = [
            block for output in before["outputs"] for block in output["predictions"]
        ]
        assert final["partition"] == "final"
        assert sorted(final["sample_ids"]) == sorted(ids[j] for j in fit)
        order = [ids.index(key) for key in final["sample_ids"]]
        expected = reference(x, values[:, i], observed[:, i], fit, x[order])
        np.testing.assert_array_equal(final["values"], expected[:, None])
        assert before["outputs"] == after["outputs"]
    rows.append(
        {
            "host": "sdk",
            "operation": "fit_scope",
            "case": "heldout",
            "outcome": "passed",
            "heldout_sample_id": heldout_id,
        }
    )
    return rows
