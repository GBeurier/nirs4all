use super::*;
use crate::test_fixture::dense_training_record;

const RIDGE: &str = "n4m:models.regularized.ridge";
const PLS: &str = "n4m:models.pls.pls_regression";
const SNV: &str = "n4m:preprocessing.scatter.snv";
const SCALE: &str = "n4m:preprocessing.scaling.standard_scale";
const SAVGOL: &str = "n4m:preprocessing.derivatives.savitzky_golay";

fn library() -> std::path::PathBuf {
    std::env::var("NIRS4ALL_METHODS_LIB").unwrap().into()
}

/// The fixture with named features, declared folds that are not the default
/// ones, and sample names whose sorted order differs from the dataset order.
fn data() -> Value {
    let mut data = dense_training_record();
    let ids = (0..12)
        .map(|i| format!("s{:02}", (i * 5 + 3) % 12))
        .collect::<Vec<_>>();
    data["origin_ids"] = json!(ids);
    data["dataset"]["sample_ids"] = json!(ids);
    data["dataset"]["sources"][0]["sample_ids"] = json!(ids);
    data["dataset"]["sources"][0]["feature_names"] =
        json!(["f0", "f1", "f2", "f3", "f4", "f5", "f6"]);
    data["fold_ids"] = json!((0..12).map(|i| format!("f{}", i % 3)).collect::<Vec<_>>());
    data
}

fn run_with(dsl: Value, data: &Value, extra: Value) -> Result<Value, String> {
    let mut record = json!({
        "dataset": data,
        "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl},
    });
    for (key, value) in extra.as_object().unwrap() {
        record[key] = value.clone();
    }
    run_pipeline(&record, "spectra", &library(), "dsl-test")
}

fn run(dsl: Value, data: &Value) -> Result<Value, String> {
    run_with(dsl, data, json!({}))
}

fn run_steps(steps: Value, candidates: Value, data: &Value) -> Value {
    run_pipeline(
        &json!({"dataset": data, "pipeline": {"steps": steps, "candidates": candidates}}),
        "spectra",
        &library(),
        "steps-test",
    )
    .unwrap()
}

/// The out-of-fold rows of every variant, in declaration order.
fn oof(record: &Value) -> Vec<BTreeMap<String, Vec<f64>>> {
    let outcome = &record["training_outcome"];
    let averages = |blocks: &Value| {
        let block = &blocks[0]["predictions"];
        block["unit_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|unit| unit["id"].as_str().unwrap().to_string())
            .zip(serde_json::from_value::<Vec<Vec<f64>>>(block["values"].clone()).unwrap())
            .collect()
    };
    outcome["effective_plan"]["variants"]
        .as_array()
        .unwrap()
        .iter()
        .map(|variant| {
            // A single variant is only in `oof_averages`.
            outcome["variant_oof_averages"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|entry| entry["variant_id"] == variant["variant_id"])
                .map_or_else(
                    || {
                        assert_eq!(variant["variant_id"], outcome["selected_variant_id"]);
                        averages(&outcome["oof_averages"])
                    },
                    |entry| averages(&entry["oof_averages"]),
                )
        })
        .collect()
}

fn selected(record: &Value) -> usize {
    let outcome = &record["training_outcome"];
    outcome["effective_plan"]["variants"]
        .as_array()
        .unwrap()
        .iter()
        .position(|variant| variant["variant_id"] == outcome["selected_variant_id"])
        .unwrap()
}

/// Load the stored text and predict three rows that training never saw.
fn predict(record: &Value) -> Value {
    let stored =
        crate::native_pipeline_contract::parse_native_pipeline_record(&record.to_string()).unwrap();
    let x = (0..3)
        .map(|i| {
            (0..7)
                .map(|j| ((i * 7 + j) as f64 * 0.37).cos() + j as f64 * 0.2)
                .collect()
        })
        .collect::<Vec<Vec<f64>>>();
    let replay = predict_pipeline(
        &json!({"model": stored, "sample_ids": ["q2", "q0", "q1"], "x": x}),
        &library(),
        "dsl-replay",
    )
    .unwrap();
    replay["outputs"][0]["predictions"][0]["values"].clone()
}

#[test]
fn a_dsl_recipe_gives_the_numbers_of_the_same_steps_and_candidates() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    // The sample names of `data` are not in dataset order.
    for folds in ["declared", "default", "splitter"] {
        let mut data = data();
        let mut steps = vec![
            json!({"method_id": "preprocessing.scaling.standard_scale", "role": "transformer"}),
            json!({"method_id": "models.regularized.ridge", "role": "regressor", "params": {"scale_x": false}}),
        ];
        let mut dsl = vec![
            json!({"class": SCALE}),
            json!({"model": {"class": RIDGE, "params": {"scale_x": false, "alpha": {"_or_": [0.25, 4, 16.0]}}}}),
        ];
        if folds != "declared" {
            data["fold_ids"] = json!(vec![Value::Null; 12]);
        }
        if folds == "splitter" {
            let (method, params) = ("splitters.kennard_stone", json!({"test_size": 0.25}));
            steps.insert(
                0,
                json!({"method_id": method, "role": "splitter", "params": params}),
            );
            dsl.insert(
                0,
                json!({"split": {"class": format!("n4m:{method}"), "params": params}}),
            );
        }
        let old = run_steps(
            json!(steps),
            json!([{"alpha": 0.25}, {"alpha": 4.0}, {"alpha": 16.0}]),
            &data,
        );
        let new = run(json!(dsl), &data).unwrap();
        let assigned = |record: &Value| {
            let folds = &record["training_outcome"]["effective_plan"]["campaign"]
                ["split_invocation"]["fold_set"]["folds"];
            let rows = |rows: &Value| {
                let rows: BTreeSet<String> = serde_json::from_value(rows.clone()).unwrap();
                rows
            };
            let folds = folds.as_array().unwrap().iter();
            folds
                .map(|fold| {
                    (
                        rows(&fold["train_sample_ids"]),
                        rows(&fold["validation_sample_ids"]),
                    )
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(assigned(&new), assigned(&old), "{folds}");
        assert_eq!(oof(&new).len(), 3);
        assert_eq!(oof(&new), oof(&old), "{folds}");
        assert_eq!(selected(&new), selected(&old));
        assert_eq!(predict(&new), predict(&old));
        assert_eq!(
            new["training_outcome"]["effective_plan"]["campaign"]["split_invocation"]
                ["refit_scope"],
            old["training_outcome"]["effective_plan"]["campaign"]["split_invocation"]
                ["refit_scope"],
        );
    }
}

/// With one fold, the refit reads the training rows of that fold. A recipe that
/// asks for all rows is refused, and keeps them when the splitter gives several folds.
#[test]
fn a_declared_refit_scope_is_followed_or_refused() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    let holdout = json!({"class": "n4m:splitters.kennard_stone", "test_size": 0.25});
    let several = json!({"class": "n4m:splitters.spxy_fold", "n_splits": 3});
    let split = |params: &Value, scope: Value| {
        let mut split = json!({"id": "split:rows", "params": params});
        if !scope.is_null() {
            split["refit_scope"] = scope;
        }
        split
    };
    let train = |split: Value| {
        run(
            json!({"split_invocation": split,
                "pipeline": [{"model": {"class": RIDGE, "params": {"alpha": 0.5}}}]}),
            &data,
        )
    };
    // The number of folds, the rows of the only refit and the training rows of the first fold.
    let refit = |record: &Value| {
        let outcome = &record["training_outcome"];
        let rows =
            |rows: &Value| -> BTreeSet<String> { serde_json::from_value(rows.clone()).unwrap() };
        let refits = outcome["training_influence"]["entries"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|entry| entry["scope_id"].as_str().unwrap().starts_with("refit"))
            .map(|entry| rows(&entry["physical_sample_ids"]))
            .collect::<Vec<_>>();
        assert_eq!(refits.len(), 1);
        let folds = &outcome["effective_plan"]["campaign"]["split_invocation"]["fold_set"]["folds"];
        (
            folds.as_array().unwrap().len(),
            refits[0].clone(),
            rows(&folds[0]["train_sample_ids"]),
        )
    };

    let undeclared = train(split(&holdout, Value::Null)).unwrap();
    let (folds, fitted, fold_train) = refit(&undeclared);
    assert_eq!((folds, fitted.len()), (1, 9));
    assert_eq!(fitted, fold_train);
    let declared = train(split(&holdout, json!("holdout_train"))).unwrap();
    assert_eq!(refit(&declared), (folds, fitted, fold_train));
    assert_eq!(predict(&declared), predict(&undeclared));

    let full = split(&holdout, json!("full_train"));
    for refused in [
        full.clone(),
        split(&holdout, json!({"_or_": ["full_train"]})),
        json!({"_or_": [full, split(&holdout, Value::Null)]}),
    ] {
        let error = train(refused.clone()).unwrap_err();
        assert!(
            error.contains("declares `refit_scope: full_train`") && error.contains("one fold"),
            "{refused}: {error}"
        );
    }

    let undeclared = train(split(&several, Value::Null)).unwrap();
    let declared = train(split(&several, json!("full_train"))).unwrap();
    for record in [&undeclared, &declared] {
        let (folds, fitted, _) = refit(record);
        assert_eq!((folds, fitted.len()), (3, 12));
    }
    assert_eq!(predict(&declared), predict(&undeclared));
}

#[test]
fn generated_preprocessing_equals_one_run_for_each_choice() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let new = run(
        json!([{"_or_": [{"class": SNV}, {"class": SCALE}]},
            {"model": {"class": PLS, "params": {"n_components": {"_range_": [1, 3]}}}}]),
        &data,
    )
    .unwrap();
    let mut expected = Vec::new();
    for method in [
        "preprocessing.scatter.snv",
        "preprocessing.scaling.standard_scale",
    ] {
        for components in 1..=3 {
            let single = run_steps(
                json!([{"method_id": method, "role": "transformer"},
                    {"method_id": "models.pls.pls_regression", "role": "regressor", "params": {"n_components": components}}]),
                json!([{}]),
                &data,
            );
            expected.extend(oof(&single));
        }
    }
    let mut got = oof(&new);
    assert_eq!(got.len(), 6);
    // The expansion order belongs to DAG-ML; the set of runs belongs here.
    for block in expected {
        let position = got.iter().position(|other| *other == block);
        got.remove(position.expect("a choice was not trained as written"));
    }
}

#[test]
fn a_branched_pipeline_predicts_and_retrains_from_its_stored_record() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let dsl = json!([
        {"branch": {"raw": [{"class": SCALE}], "scatter": [{"class": SNV}, {"class": SCALE}]}},
        {"merge": "features"},
        {"model": {"class": RIDGE, "params": {"alpha": {"_or_": [0.5, 2.0]}}}},
    ]);
    let record = run(dsl, &data).unwrap();
    let predicted = predict(&record);
    let retrained = run_pipeline(
        &json!({"dataset": data, "pipeline": record["config"]["pipeline"]}),
        "spectra",
        &library(),
        "dsl-retrain",
    )
    .unwrap();
    assert_eq!(predict(&retrained), predicted);
    assert_eq!(oof(&retrained), oof(&record));

    let mut forged = record.clone();
    forged["config"]["pipeline"]["dsl"][2]["model"]["params"]["alpha"]["_or_"][0] = json!(0.75);
    assert!(validate_pipeline(&forged).unwrap_err().contains("signed"));
    let mut forged = record;
    forged["config"]["source_id"] = json!("other");
    assert!(validate_pipeline(&forged).unwrap_err().contains("source"));
}

/// Several variants with a join: DAG-ML compiles the signed recipe again and
/// requires the same graph.
#[test]
fn a_choice_selects_between_a_chain_and_merged_branches() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let branches = json!([
        {"branch": {"raw": [{"class": SCALE}], "scatter": [{"class": SNV}, {"class": SCALE}]}},
        {"merge": "features"},
    ]);
    let record = run(
        json!([{"_or_": [[{"class": SNV}], branches]}, {"model": {"class": RIDGE}}]),
        &data,
    )
    .unwrap();
    let variants = &record["training_outcome"]["effective_plan"]["variants"];
    assert_eq!(variants.as_array().unwrap().len(), 2);
    let retrained = run_pipeline(
        &json!({"dataset": data, "pipeline": record["config"]["pipeline"]}),
        "spectra",
        &library(),
        "dsl-retrain",
    )
    .unwrap();
    assert_eq!(predict(&retrained), predict(&record));
}

/// The columns of named branches are joined as written, whatever the names.
/// Savitzky-Golay after the merge makes the result depend on that order.
#[test]
fn named_branches_join_in_their_written_order() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    // The out-of-fold predictions by sample name, then those of the new rows.
    let predictions = |branches: Value| {
        let record = run(
            json!([
                {"branch": branches},
                {"merge": "features"},
                {"class": SAVGOL, "params": {"window_length": 5, "polyorder": 2, "mode": "interp"}},
                {"model": {"class": RIDGE, "params": {"alpha": 1.0, "scale_x": false}}},
            ]),
            &data,
        )
        .unwrap();
        let blocks = oof(&record);
        assert_eq!(blocks.len(), 1);
        let mut values = blocks[0].values().flatten().copied().collect::<Vec<f64>>();
        let new_rows: Vec<Vec<f64>> = serde_json::from_value(predict(&record)).unwrap();
        values.extend(new_rows.into_iter().flatten());
        values
    };
    let scaled = json!([{"class": SCALE}]);
    let scatter = json!([{"class": SNV}, {"class": SCALE}]);

    let written = predictions(json!({"zeta": scaled, "alpha": scatter}));
    let sorted_names = predictions(json!({"a_first": scaled, "b_second": scatter}));
    assert_eq!(written, sorted_names);

    // The same names and contents, written in the other order.
    let exchanged = predictions(json!({"alpha": scatter, "zeta": scaled}));
    assert_eq!(written.len(), exchanged.len());
    for (value, other) in written.iter().zip(&exchanged) {
        assert!((value - other).abs() > 1e-3, "{value} and {other}");
    }

    // NumPy, SciPy `savgol_filter` and scikit-learn `Ridge(alpha=1)`, with the
    // columns of `zeta` before those of `alpha`: 12 samples, then 3 new rows.
    let reference: [f64; 15] = [
        4.516898886287,
        -0.034396196094,
        2.886400353332,
        -0.694629903672,
        1.497092381556,
        4.877737650140,
        0.311148954564,
        3.832826078599,
        0.050847378086,
        2.041437875695,
        4.347198634834,
        1.074544244077,
        1.463884969404,
        -2.088495327637,
        -0.304289563317,
    ];
    assert_eq!(written.len(), reference.len());
    for (value, expected) in written.iter().zip(reference) {
        assert!((value - expected).abs() < 1e-9, "{value} and {expected}");
    }
}

#[test]
fn the_number_tokens_of_the_host_do_not_change_the_request() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let fingerprint = |components: Value, alpha: Value| {
        let record = run(
            json!([{"class": "n4m:preprocessing.feature_selection.flexible_pca", "params": {"n_components": components}},
                {"model": {"class": RIDGE, "params": {"alpha": {"_or_": [0.5, alpha]}}}}]),
            &data(),
        )
        .unwrap();
        record["package"]["training_request_fingerprint"].clone()
    };
    assert_eq!(
        fingerprint(json!(3), json!(4)),
        fingerprint(json!(3.0), json!(4.0))
    );
}

#[test]
fn a_named_target_is_the_predicted_one() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let single = data();
    let mut double = single.clone();
    let rows = single["dataset"]["y"]["values"].as_array().unwrap();
    double["dataset"]["y"] = json!({"dtype": "float64", "shape": [12, 2],
        "values": rows.iter().enumerate().map(|(i, y)| json!([i as f64 * 7.0, y])).collect::<Vec<_>>()});
    double["dataset"]["target_names"] = json!(["other", "response"]);
    let model = |fit_inputs: Value| {
        json!([{"class": SNV}, {"model": {"class": RIDGE,
            "params": {"alpha": {"_or_": [0.5, 2.0]}, "fit_inputs": fit_inputs}}}])
    };
    let named = run(model(json!({"y": {"target": "response"}})), &double).unwrap();
    let alone = run(model(json!({})), &single).unwrap();
    assert_eq!(oof(&named), oof(&alone));
    assert_eq!(predict(&named), predict(&alone));
    assert_eq!(
        named["package"]["output_bindings"][0]["target_names"],
        json!(["response"])
    );
    let error = run(model(json!({"y": {"target": "absent"}})), &double).unwrap_err();
    assert!(error.contains("absent"), "{error}");
}

#[test]
fn equal_pipelines_stay_separate_and_the_first_one_wins() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let record = run(
        json!([{"model": {"class": RIDGE, "params": {"alpha": {"_or_": [1e6, 0.5, 0.5]}}}}]),
        &data(),
    )
    .unwrap();
    let blocks = oof(&record);
    assert_eq!(blocks.len(), 3);
    assert_eq!(blocks[1], blocks[2]);
    assert_eq!(selected(&record), 1);
}

#[test]
fn the_guards_of_the_other_routes_hold() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = json!([{"model": {"class": RIDGE}}]);
    let refused = |dsl: Value, data: &Value, extra: Value, text: &str| {
        let error = run_with(dsl, data, extra).unwrap_err();
        assert!(error.contains(text), "expected `{text}` in: {error}");
    };
    let weights = json!({"operands": {"metadata": {"w": {"s00": 1.0}}}});
    refused(ridge.clone(), &data(), weights, "no pipeline step reads");
    let model = |params: Value| json!([{"model": {"class": RIDGE, "params": params}}]);
    refused(model(json!({"alhpa": 1.0})), &data(), json!({}), "alhpa");
    refused(
        json!([{"model": {"class": RIDGE}, "parmas": {"alpha": 1.0}}]),
        &data(),
        json!({}),
        "parmas",
    );
    // Beside the model instead of in `params`, the named target would be lost.
    refused(
        json!([{"model": {"class": RIDGE}, "fit_inputs": {"y": {"target": "response"}}}]),
        &data(),
        json!({}),
        "fit_inputs",
    );
    refused(
        model(json!({"native_target_index": 0})),
        &data(),
        json!({}),
        "written by Core",
    );
    refused(
        json!([{"model": {"class": SNV}}]),
        &data(),
        json!({}),
        "cannot be used",
    );
    refused(
        json!([{"model": {"class": "sklearn.linear_model.Ridge"}}]),
        &data(),
        json!({}),
        "sklearn",
    );

    // Two samples of one unit: no default folds, and no fold between them.
    let mut units = data();
    let unit = (0..12)
        .map(|i| format!("u{}", if i < 2 { 0 } else { i }))
        .collect::<Vec<_>>();
    units["dataset"]["independent_unit_ids"] = json!(unit);
    units["dataset"]["repetition_ids"] =
        json!((0..12).map(|i| format!("r{i}")).collect::<Vec<_>>());
    refused(
        ridge.clone(),
        &units,
        json!({}),
        "unit cannot cross partitions or folds",
    );
    let mut no_folds = units.clone();
    no_folds["fold_ids"] = json!(vec![Value::Null; 12]);
    refused(ridge.clone(), &no_folds, json!({}), "keeps them together");
    units["fold_ids"] = json!((0..12)
        .map(|i| format!("f{}", i.max(1) % 3))
        .collect::<Vec<_>>());
    run(ridge, &units).unwrap();
}

#[test]
fn test_rows_change_no_fit_and_no_selection() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let dsl = json!([{"class": SCALE}, {"model": {"class": RIDGE, "params": {"alpha": {"_or_": [0.5, 2.0]}}}}]);
    let mut rows = data();
    rows["dataset"]["partitions"]["values"][4] = json!("test");
    rows["dataset"]["partitions"]["values"][9] = json!("test");
    rows["fold_ids"][4] = Value::Null;
    rows["fold_ids"][9] = Value::Null;
    let first = run(dsl.clone(), &rows).unwrap();
    for block in oof(&first) {
        assert_eq!(block.len(), 10);
    }
    // Extreme test rows change no fit, no fold and no selection.
    rows["dataset"]["sources"][0]["array"]["values"][4] =
        json!([1e6, -1e6, 3.0, 9.0, 1e5, 2.0, 0.0]);
    rows["dataset"]["y"]["values"][9] = json!(-1e7);
    let second = run(dsl, &rows).unwrap();
    assert_eq!(oof(&first), oof(&second));
    assert_eq!(selected(&first), selected(&second));
    assert_eq!(predict(&first), predict(&second));
}
