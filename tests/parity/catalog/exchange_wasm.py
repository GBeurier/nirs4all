"""Cross-load the same N4ME states without refitting at the destination."""

import json
from pathlib import Path

from operations import execute
from run import dataset, materialize


def compare(source, result):
    expected = source["outputs"][0]["predictions"][0]
    got = result["outputs"][0]["predictions"][0]
    assert all(got[k] == expected[k] for k in ("target_names", "sample_ids"))
    assert got["sample_ids"] == [f"new{i}" for i in range(5)]
    for key in ("classes", "probabilities"):
        assert got.get(key) == expected.get(key)
    errors = [
        abs(a - b)
        for u, v in zip(expected["values"], got["values"], strict=True)
        for a, b in zip(u, v, strict=True)
    ]
    assert max(errors) < 1e-12
    return max(errors)


def exchanges():
    """Cover both predictor roles and stateful upstream steps on new rows."""
    for method, role, params in [
        ("models.regularized.ridge", "regressor", {"alpha": 0.1}),
        ("models.pls.pls_regression", "regressor", {"n_components": 2}),
        ("models.classification.pls_lda", "classifier", {"n_components": 2}),
    ]:
        case, _ = materialize([{"method_id": method, "role": role, "params": params}])
        steps = case["pipeline"]["steps"]
        steps.insert(
            0,
            {
                "method_id": "preprocessing.scaling.standard_scale",
                "role": "transformer",
                "params": {},
            },
        )
        if method == "models.pls.pls_regression":
            steps.insert(
                1,
                {
                    "method_id": "selection.wvc",
                    "role": "selector",
                    "params": {"top_k": 5},
                },
            )
        probe = dataset(role == "classifier", n=5)
        raw = probe["dataset"]
        source = raw["sources"][0]
        names = [f"new{i}" for i in range(5)]
        source["sample_ids"] = raw["sample_ids"] = probe["origin_ids"] = names
        source["array"]["values"] = [
            [v + 0.03125 for v in row] for row in source["array"]["values"]
        ]
        raw["y"] = None
        raw["partitions"].update(dtype="<U7", values=["predict"] * len(names))
        train = case["dataset"]["dataset"]["sources"][0]
        for field in ("feature_names", "axis_units", "axis_coordinates"):
            source[field] = train[field]
        yield method, case, probe


if __name__ == "__main__":
    from browser import Browser

    browser = Browser(None, Path(__file__).with_name("catalog_wasm.mjs"))
    print(browser.manifest["build"])
    for method, case, probe in exchanges():
        names = probe["dataset"]["sample_ids"]
        x = probe["dataset"]["sources"][0]["array"]["values"]

        def native_predict(model, names=names, x=x):
            return execute(
                "predict", {"model": model, "sample_ids": names, "x": x}
            )

        def browser_predict(model, probe=probe):
            return browser.page.evaluate(
                "([text,data])=>catalog.exchange(text,data)", [json.dumps(model), probe]
            )

        wasm = json.loads(
            browser.page.evaluate("data=>catalog.exchange(null,data)", case)
        )
        native = execute("run", case)
        print(
            method,
            "WASM to native",
            compare(browser_predict(wasm), native_predict(wasm)),
            "native to WASM",
            compare(native_predict(native), browser_predict(native)),
        )
