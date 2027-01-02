use std::collections::BTreeMap;

use dag_ml_core::{FoldPartitionMode, OofAverageBlock, PredictionUnitId, VariantId};

use super::*;
use crate::native_pipeline_contract::validate_package;
use crate::test_fixture::{dense_training_record, request};
use crate::test_results::{score_of, Run};

#[path = "dsl_augmentation_tests.rs"]
mod augmentation;
#[path = "dsl_chart_tests.rs"]
mod charts;
#[path = "dsl_columns_tests.rs"]
mod columns;
#[path = "dsl_copied_rows_tests.rs"]
mod copied_rows;
#[path = "dsl_declaration_tests.rs"]
mod declarations;
#[path = "dsl_fold_words_tests.rs"]
mod fold_words;
#[path = "dsl_host_tests.rs"]
pub(crate) mod host;
#[path = "dsl_metadata_tests.rs"]
mod metadata;
#[path = "dsl_missing_values_tests.rs"]
mod missing_values;
#[path = "dsl_target_tests.rs"]
mod on_target;
#[path = "dsl_options_tests.rs"]
mod options;
#[path = "dsl_refit_tests.rs"]
mod refit;
#[path = "dsl_repetition_tests.rs"]
mod repetitions;
#[path = "dsl_residual_tests.rs"]
mod residual;
#[path = "dsl_search_tests.rs"]
mod search;
#[path = "dsl_sources_tests.rs"]
mod sources;
#[path = "dsl_stack_tests.rs"]
mod stack;
#[path = "dsl_test_rows_tests.rs"]
mod test_rows;
#[path = "dsl_transfer_tests.rs"]
mod transfer;
#[path = "dsl_validation_rows_tests.rs"]
mod validation_rows;

const RIDGE: &str = "n4m:models.regularized.ridge";
const PLS: &str = "n4m:models.pls.pls_regression";
const WEIGHTED_PLS: &str = "n4m:models.regularized.weighted_pls";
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

fn run_with(dsl: Value, data: &Value, extra: Value) -> Result<Run, String> {
    let mut record = json!({
        "dataset": data,
        "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl},
    });
    for (key, value) in extra.as_object().unwrap() {
        record[key] = value.clone();
    }
    let run = crate::test_results::run(&record, "spectra", &library(), "dsl-test");
    Ok(run?)
}

fn run(dsl: Value, data: &Value) -> Result<Run, String> {
    run_with(dsl, data, json!({}))
}

/// How the training of a model went.
fn outcome(model: &Trained) -> &TrainingOutcome {
    model.outcome.as_ref().unwrap()
}

/// The predictions of the first output, by the names of its rows.
fn averages(blocks: &[OofAverageBlock]) -> BTreeMap<String, Vec<f64>> {
    let block = &blocks[0].predictions;
    let names = block.unit_ids.iter().map(|unit| match unit {
        PredictionUnitId::Sample(id) => id.to_string(),
        PredictionUnitId::Target(id) => id.to_string(),
        PredictionUnitId::Group(id) => id.to_string(),
    });
    names
        .zip(block.values.iter().map(<[f64]>::to_vec))
        .collect()
}

/// The out-of-fold rows of every variant, in declaration order.
fn oof(model: &Trained) -> Vec<BTreeMap<String, Vec<f64>>> {
    let outcome = outcome(model);
    let variants = outcome.effective_plan.variants.iter();
    let rows = variants.map(|variant| {
        // A single variant is only in `oof_averages`.
        let mut others = outcome.variant_oof_averages.iter();
        match others.find(|entry| entry.variant_id == variant.variant_id) {
            Some(entry) => averages(&entry.oof_averages),
            None => {
                assert_eq!(variant.variant_id, outcome.selected_variant_id);
                averages(&outcome.oof_averages)
            }
        }
    });
    rows.collect()
}

/// The place of a variant in the plan.
fn place_of(model: &Trained, id: &VariantId) -> usize {
    let mut variants = outcome(model).effective_plan.variants.iter();
    variants
        .position(|variant| variant.variant_id == *id)
        .unwrap()
}

fn selected(model: &Trained) -> usize {
    place_of(model, &outcome(model).selected_variant_id)
}

/// Read the file of the model and predict three rows that training never saw.
fn predict(model: &Trained) -> Value {
    let stored = crate::native_pipeline_contract::read_pipeline(model).unwrap();
    let x = (0..3)
        .map(|i| {
            (0..7)
                .map(|j| ((i * 7 + j) as f64 * 0.37).cos() + j as f64 * 0.2)
                .collect()
        })
        .collect::<Vec<Vec<f64>>>();
    let rows = request(json!({"sample_ids": ["q2", "q0", "q1"], "x": x,
        "metadata": {"site": ["A", "B", "A"]}}));
    let replay =
        crate::pipeline_workflow::predict(&stored, &rows, &library(), "dsl-replay").unwrap();
    replay["outputs"][0]["predictions"][0]["values"].clone()
}

/// What the training of a model told.
fn warnings(model: &Trained) -> Vec<String> {
    outcome(model).warnings.clone()
}

/// The final model learns from every row of the folds, also with a splitter that gives one
/// fold. `holdout_train` keeps the held-out rows of that fold out of it.
#[test]
fn a_declared_refit_scope_is_followed() {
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
    let refit = |model: &Trained| {
        let outcome = outcome(model);
        let rows = |rows: &[SampleId]| rows.iter().cloned().collect::<BTreeSet<_>>();
        let entries = outcome.training_influence.entries.iter();
        let refits = entries
            .filter(|entry| entry.scope_id.starts_with("refit"))
            .map(|entry| rows(&entry.physical_sample_ids))
            .collect::<Vec<_>>();
        assert_eq!(refits.len(), 1);
        let split = outcome.effective_plan.campaign.split_invocation.as_ref();
        let folds = &split.unwrap().fold_set.as_ref().unwrap().folds;
        let first = rows(&folds[0].train_sample_ids);
        (folds.len(), refits[0].clone(), first)
    };

    let held = train(split(&holdout, json!("holdout_train"))).unwrap();
    let (folds, fitted, fold_train) = refit(&held);
    assert_eq!((folds, fitted.len()), (1, 9));
    assert_eq!(fitted, fold_train);
    // A list of one fold says the same beside `folds`.
    let folds = &outcome(&held)
        .effective_plan
        .fold_set
        .as_ref()
        .unwrap()
        .folds;
    let steps = json!([{"model": {"class": RIDGE, "params": {"alpha": 0.5}}}]);
    let listed = json!({"folds": folds, "refit_scope": "holdout_train"});
    let listed = run_with(steps.clone(), &data, listed).unwrap();
    assert_eq!(refit(&listed), refit(&held));
    assert_eq!(predict(&listed), predict(&held));
    assert_eq!(oof(&listed), oof(&held));
    let error = run_with(steps, &data, json!({"refit_scope": "holdout_train"})).unwrap_err();
    assert!(error.contains("belongs beside `folds`"), "{error}");

    let undeclared = train(split(&holdout, Value::Null)).unwrap();
    let declared = train(split(&holdout, json!("full_train"))).unwrap();
    for record in [&undeclared, &declared] {
        let (folds, fitted, _) = refit(record);
        assert_eq!((folds, fitted.len()), (1, 12));
    }
    assert_eq!(oof(&held), oof(&undeclared));
    assert_ne!(predict(&held), predict(&undeclared));
    // scikit-learn: `Ridge(alpha=0.5)` on the scaled rows, all 12 of them.
    let expected = [
        1.2205770647170178,
        -1.6451735857501566,
        -0.17124224324393467,
    ];
    let found: Vec<Vec<f64>> = serde_json::from_value(predict(&undeclared)).unwrap();
    for (found, expected) in found.iter().flatten().zip(expected) {
        assert!((found - expected).abs() < 1e-10, "{found} != {expected}");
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
            let pls = json!({"class": PLS, "params": {"n_components": components}});
            let single = run(
                json!([{"class": format!("n4m:{method}")}, {"model": pls}]),
                &data,
            )
            .unwrap();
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
fn choices_without_a_splitter_are_distinct_models() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let model = json!({"class": RIDGE, "params": {"scale_x": false}});
    for step in [
        json!({"model": model, "_zip_": {"center_y": [true, false], "alpha": [0.1, 5.0]}}),
        json!({"model": model, "_grid_": {"alpha": [0.1, 5.0]}}),
    ] {
        let run = run(json!([step]), &no_labels(data())).unwrap();
        let [first, second] = &run.store().models[..] else {
            panic!("{:#?}", run.store().models);
        };
        assert_ne!(first.id, second.id);
        assert_ne!(first.recipe_id, second.recipe_id);
        assert_eq!(
            [&first.choices["alpha"], &second.choices["alpha"]],
            [0.1, 5.0]
        );
        assert!(!first.choices.contains_key("scale_x"));
    }
}

/// The data has 7 bands, so 8 and 11 components cannot be fitted.
#[test]
fn a_range_of_components_beyond_the_bands_gives_the_best_possible_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let range = |last: u32| {
        let model = json!({"class": PLS, "params": {"n_components": {"_range_": [2, last, 3]}}});
        run(json!([{"class": SCALE}, {"model": model}]), &data)
    };
    let (all, possible) = (range(11).unwrap(), range(5).unwrap());
    let chosen = |model: &Trained| {
        let variants = &outcome(model).effective_plan.variants;
        variants[selected(model)].choices.clone()
    };
    assert_eq!(chosen(&all), chosen(&possible));
    assert_eq!(predict(&all), predict(&possible));

    let scores = &outcome(&all).score_set;
    let failed = &scores.failed_variants;
    assert_eq!(failed.len(), 2);
    for (variant, components) in failed.iter().zip([8, 11]) {
        let error = &variant.error;
        assert!(
            error.contains(&format!("got {components}, fold ")),
            "{error}"
        );
        for report in &scores.reports {
            assert_ne!(report.variant_id.as_ref(), Some(&variant.variant_id));
        }
    }
    let warning = &warnings(&all)[0];
    assert!(warning.starts_with("2 of 4 variants failed"), "{warning}");
    assert_eq!(warnings(&possible), Vec::<String>::new());
    assert!(outcome(&possible).score_set.failed_variants.is_empty());

    let error = run(
        json!([{"model": {"class": PLS, "params": {"n_components": {"_range_": [8, 9]}}}}]),
        &data,
    )
    .unwrap_err();
    assert!(error.contains("got 8"), "{error}");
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
    let retrained = crate::test_results::run(
        &json!({"dataset": data, "pipeline": record.config["pipeline"]}),
        "spectra",
        &library(),
        "dsl-retrain",
    )
    .unwrap();
    assert_eq!(predict(&retrained), predicted);
    assert_eq!(oof(&retrained), oof(&record));

    let refused = |path: &str, value: Value| {
        let mut forged = Value::clone(&record.config);
        *forged.pointer_mut(path).unwrap() = value;
        validate_package(&forged, record.package().unwrap()).unwrap_err()
    };
    let error = refused("/pipeline/dsl/2/model/params/alpha/_or_/0", json!(0.75));
    assert!(error.contains("signed"), "{error}");
    let error = refused("/source_id", json!("other"));
    assert!(error.contains("source"), "{error}");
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
    assert_eq!(outcome(&record).effective_plan.variants.len(), 2);
    let retrained = crate::test_results::run(
        &json!({"dataset": data, "pipeline": record.config["pipeline"]}),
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
        let package = record.package().unwrap();
        package.training_request_fingerprint.clone()
    };
    assert_eq!(
        fingerprint(json!(3), json!(4)),
        fingerprint(json!(3.0), json!(4.0))
    );
}

#[test]
fn a_dataset_written_again_keeps_its_unnamed_targets() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut raw = data();
    raw["dataset"]
        .as_object_mut()
        .unwrap()
        .remove("target_names");
    let fit = |rows: &Value| {
        let record = run(json!([{"model": {"class": RIDGE}}]), rows).unwrap();
        outcome(&record).effective_plan.clone()
    };
    let plan = fit(&raw);
    assert_eq!(plan.campaign.metadata["unnamed_targets"], true);
    assert_eq!(plan, fit(&crate::test_fixture::dataset(&raw).record()));
    raw["dataset"]["target_names"] = json!(["y"]);
    let named = fit(&raw);
    assert!(!named.campaign.metadata.contains_key("unnamed_targets"));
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
    let outputs = &named.package().unwrap().output_bindings;
    assert_eq!(outputs[0].target_names, ["response"]);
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
    // Beside the model, as in `params`, the named target must exist.
    refused(
        json!([{"model": {"class": RIDGE}, "fit_inputs": {"y": {"target": "response"}}}]),
        &data(),
        json!({}),
        "unknown target response",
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

    // Two samples of one unit: no fold between them.
    let mut units = data();
    let unit = (0..12)
        .map(|i| format!("u{}", if i < 2 { 0 } else { i }))
        .collect::<Vec<_>>();
    units["dataset"]["independent_unit_ids"] = json!(unit);
    units["dataset"]["repetition_ids"] =
        json!((0..12).map(|i| format!("r{i}")).collect::<Vec<_>>());
    units["dataset"]["y"]["values"][1] = units["dataset"]["y"]["values"][0].clone();
    let weighted = json!([{"model": {"class": WEIGHTED_PLS, "params": {"n_components": 2}}}]);
    refused(
        weighted.clone(),
        &units,
        json!({}),
        "unit cannot cross partitions or folds",
    );
    let mut no_folds = units.clone();
    no_folds["fold_ids"] = json!(vec![Value::Null; 12]);
    // Without folds, the units alternate.
    let record = run(weighted.clone(), &no_folds).unwrap();
    let mut declared = units.clone();
    declared["fold_ids"] = json!((0..12_usize)
        .map(|i| format!("f{}", i.saturating_sub(1) % 2))
        .collect::<Vec<_>>());
    assert_eq!(
        oof(&record),
        oof(&run(weighted.clone(), &declared).unwrap())
    );
    units["fold_ids"] = json!((0..12)
        .map(|i| format!("f{}", i.max(1) % 3))
        .collect::<Vec<_>>());
    run(weighted, &units).unwrap();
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

/// Name row `i` of `data()`.
fn row(i: usize) -> String {
    format!("s{:02}", (i * 5 + 3) % 12)
}

/// Folds that train on every row that they neither validate nor leave out.
fn listed(held: &[&[usize]], outside: &[usize]) -> Value {
    let folds = held.iter().enumerate().map(|(index, validation)| {
        let train = (0..12).filter(|i| !validation.contains(i) && !outside.contains(i));
        json!({
            "fold_id": format!("visit{index}"),
            "train_sample_ids": train.map(row).collect::<Vec<_>>(),
            "validation_sample_ids": validation.iter().copied().map(row).collect::<Vec<_>>(),
        })
    });
    folds.collect::<Vec<_>>().into()
}

/// Two scaled ridges on these folds.
fn run_listed(folds: &Value, data: &Value) -> Result<Run, RunError> {
    // The rows of an independent unit need a model that takes weights.
    let units = data["dataset"]["independent_unit_ids"].is_array();
    let mut dsl = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [
        {"class": SCALE},
        {"model": {"class": RIDGE, "params": {"scale_x": false, "alpha": {"_or_": [0.25, 4.0]}}}},
    ]});
    if units {
        let params = json!({"n_components": {"_or_": [1, 2]}});
        dsl["dsl"] = json!([{"model": {"class": WEIGHTED_PLS, "params": params}}]);
    }
    crate::test_results::run(
        &json!({"dataset": data, "pipeline": dsl, "folds": folds}),
        "spectra",
        &library(),
        "folds-test",
    )
}

fn no_labels(mut data: Value) -> Value {
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    data
}

/// The mean prediction of each row over the folds that hold it out, and its RMSE, for candidate 0.
fn average(run: &Run) -> (BTreeMap<String, Vec<f64>>, f64) {
    let rmse = score_of(run.store(), 0, "cv_average.rmse").unwrap();
    (oof(run).swap_remove(0), rmse)
}

#[test]
fn listed_folds_average_the_visits_of_a_row() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = no_labels(data());
    // Row 3 is trained on and never validated. No fold names row 11.
    let held: [&[usize]; 5] = [
        &[0, 1, 2, 4],
        &[5, 6, 7],
        &[0, 5, 8],
        &[1, 2, 6, 10],
        &[0, 6, 9],
    ];
    let run = run_listed(&listed(&held, &[11]), &data).unwrap();
    // A fold of one validation visit: a clean partition whose first fold is `held[k]`.
    let mut visits = BTreeMap::<String, Vec<f64>>::new();
    for validation in held {
        let rest: Vec<usize> = (0..11).filter(|i| !validation.contains(i)).collect();
        let alone = run_listed(&listed(&[validation, &rest], &[11]), &data);
        let values = average(&alone.unwrap()).0;
        for &i in validation {
            visits.entry(row(i)).or_default().push(values[&row(i)][0]);
        }
    }
    assert_eq!(visits[&row(0)].len(), 3);
    let truth: BTreeMap<_, _> = (0..12)
        .map(|i| (row(i), data["dataset"]["y"]["values"][i].as_f64().unwrap()))
        .collect();
    {
        let (values, rmse) = average(&run);
        assert!(values.keys().eq(visits.keys()));
        assert!(!values.contains_key(&row(3)) && !values.contains_key(&row(11)));
        let mut squares = 0.0;
        for (id, value) in &values {
            let mean = visits[id].iter().sum::<f64>() / visits[id].len() as f64;
            assert!((value[0] - mean).abs() < 1e-12, "{id}");
            squares += (mean - truth[id]).powi(2);
        }
        assert!((rmse - (squares / values.len() as f64).sqrt()).abs() < 1e-12);
        assert_eq!(
            warnings(&run),
            ["1 of 12 training rows are in no fold, so the final model does not learn from them either"]
        );
    }

    // The row outside the folds changes no value and no final model.
    let mut other = data.clone();
    other["dataset"]["sources"][0]["array"]["values"][11] =
        json!([1e3, -1e3, 3.0, 9.0, 1e2, 2.0, 0.0]);
    other["dataset"]["y"]["values"][11] = json!(-1e4);
    let other = run_listed(&listed(&held, &[11]), &other).unwrap();
    assert_eq!(oof(&run), oof(&other));
    assert_eq!(predict(&run), predict(&other));
}

/// Folds that hold a row out several times give two scores: the one of its mean prediction, and
/// the one that counts each prediction.
#[test]
fn the_choice_of_a_model_gives_the_score_that_it_names() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let held: [&[usize]; 3] = [&[0, 1, 2, 3, 4, 5], &[4, 5, 6, 7, 8], &[8, 9, 10, 11, 0]];
    let run = run_listed(&listed(&held, &[]), &no_labels(data())).unwrap();
    let store = run.store();
    let selection = store.selection.as_ref().unwrap();
    assert_eq!(selection.ranked.len(), 2);
    for one in &selection.ranked {
        let score = score_of(store, one.model, &selection.score).unwrap();
        let name = &selection.score;
        assert!(
            (one.value - score).abs() < 1e-12,
            "{name}: {} {score}",
            one.value
        );
    }
}

#[test]
fn listed_folds_of_one_visit_equal_the_fold_labels() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let labelled = data();
    let folds = listed(&[&[0, 3, 6, 9], &[1, 4, 7, 10], &[2, 5, 8, 11]], &[]);
    {
        let run = run_listed(&folds, &no_labels(data())).unwrap();
        let same = crate::test_results::run(
            &json!({"dataset": labelled, "pipeline": run.config["pipeline"]}),
            "spectra",
            &library(),
            "labels-test",
        )
        .unwrap();
        assert_eq!(warnings(&run), Vec::<String>::new());
        assert_eq!(oof(&run), oof(&same));
        assert_eq!(selected(&run), selected(&same));
        assert_eq!(predict(&run), predict(&same));
    }
}

#[test]
fn one_listed_fold_scores_its_validation_rows_and_refits_on_every_row() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = no_labels(data());
    let folds = listed(&[&[1, 4, 7], &[0, 2, 3, 5, 6, 8, 9, 10, 11]], &[]);
    let both = run_listed(&folds, &data).unwrap();
    let run = run_listed(&json!([folds[0]]), &data).unwrap();
    {
        let set = outcome(&run).effective_plan.fold_set.as_ref().unwrap();
        assert_eq!(set.folds[0].fold_id.as_str(), "visit0");
        assert_eq!(set.partition_mode, FoldPartitionMode::Resampled);
        let (values, rmse) = average(&run);
        assert!(values.keys().eq(&BTreeSet::from([1, 4, 7].map(row))));
        let mut squares = 0.0;
        for i in [1, 4, 7] {
            // The same fold beside another one gives the same predictions.
            assert_eq!(values[&row(i)], average(&both).0[&row(i)]);
            let truth = data["dataset"]["y"]["values"][i].as_f64().unwrap();
            squares += (values[&row(i)][0] - truth).powi(2);
        }
        assert!((rmse - (squares / 3.0).sqrt()).abs() < 1e-12);
        let store = run.store();
        assert_eq!(store.folds.len(), 1);
        assert_eq!(store.folds[0].name, "visit0");
        assert!((score_of(store, 0, "cv.rmse").unwrap() - rmse).abs() < 1e-12);
    }
}

#[test]
fn listed_folds_that_break_a_rule_are_refused() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let refused = |folds: &Value, data: &Value, expected: &str| {
        let error = run_listed(folds, data).unwrap_err();
        assert!(error.message.contains(expected), "{error} lacks {expected}");
    };
    let clean = no_labels(data());
    let folds = listed(&[&[0, 1, 2, 3], &[4, 5, 6, 7], &[8, 9, 10, 11]], &[]);
    let edited = |side: &str, id: &str| {
        let mut folds = folds.clone();
        folds[0][side].as_array_mut().unwrap().push(json!(id));
        folds
    };
    let train = "train_sample_ids";
    refused(
        &edited(train, &row(0)),
        &clean,
        "in its training and in its validation",
    );
    refused(&edited(train, &row(5)), &clean, "duplicate");
    let unknown =
        "The fold 0 attached to the dataset has 1 rows that the dataset does not have, as s99";
    refused(&edited(train, "s99"), &clean, unknown);
    refused(&folds, &data(), "given twice");
    refused(&json!([]), &clean, "no folds");
    let mut untrained = json!([folds[0]]);
    untrained[0][train] = json!([]);
    refused(&untrained, &clean, "has no training");
    refused(&json!([folds[0], folds[0]]), &clean, "duplicate fold id");
    refused(&json!([{"fold_id": "a"}]), &clean, "train_sample_ids");

    let mut test_row = clean.clone();
    test_row["dataset"]["partitions"]["values"][5] = json!("test");
    let named = format!(
        "has 1 rows of the partition `test` or `predict`, as {}. A fold has training rows only",
        row(5)
    );
    refused(&folds, &test_row, &named);

    // Rows 0 and 4 share a group, an independent unit or an origin. Folds that separate a
    // group run with a warning (`listed_folds_that_separate_groups_run_with_the_numbers`).
    let pairs = |prefix: &str| -> Value {
        (0..12)
            .map(|i| format!("{prefix}{}", if i == 4 { 0 } else { i }))
            .collect()
    };
    let together = listed(&[&[0, 4, 5], &[1, 2], &[0, 4, 9], &[3, 6]], &[11]);
    let mut groups = clean.clone();
    groups["dataset"]["groups"] = json!({"dtype": "<U3", "shape": [12], "values": pairs("g")});
    let mut units = clean.clone();
    units["dataset"]["independent_unit_ids"] = pairs("u");
    units["dataset"]["repetition_ids"] = (0..12).map(|i| format!("r{i}")).collect();
    units["dataset"]["y"]["values"][4] = units["dataset"]["y"]["values"][0].clone();
    let mut origins = clean.clone();
    origins["origin_ids"] = pairs("o");
    for (data, label) in [(groups, "group"), (units, "unit"), (origins, "origin")] {
        if label != "group" {
            refused(&folds, &data, "cannot cross partitions or folds");
        }
        let run = run_listed(&together, &data).unwrap();
        assert_eq!(average(&run).0.len(), 8, "{label}");
    }

    // One fold label validates every row and trains on none.
    let mut label = clean;
    label["fold_ids"] = json!(vec!["only"; 12]);
    let error = run(json!([{"model": {"class": RIDGE}}]), &label).unwrap_err();
    assert!(error.contains("has no training samples"), "{error}");
}

const MSC: &str = "n4m:preprocessing.scatter.msc";

/// Methods names a row by its place in one fit: the rows 1, 2, 4, 5 and 7 are the first ones that
/// train the first fold.
#[test]
fn an_error_on_a_row_names_its_sample() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    data["dataset"]["sources"][0]["array"]["values"][7] = json!(vec![0.5; 7]);
    let name = data["dataset"]["sample_ids"][7].as_str().unwrap();
    let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
    let error = run(json!([{"class": MSC}, ridge]), &data).unwrap_err();
    let row = format!("row 4 (sample {name}): the slope on the reference spectrum is zero");
    assert!(error.contains(&row), "{error}");
    assert!(
        error.contains("leave the sample out with `exclude`"),
        "{error}"
    );
}

/// It learns from the training rows, and flags five of the twelve rows of `data`.
fn leverage() -> Value {
    json!({"class": "n4m:filters.high_leverage", "params": {"n_components": 2, "threshold_multiplier": 1.0}})
}

/// It flags the rows whose highest value is above `max_value`.
fn below(max_value: f64) -> Value {
    json!({"class": "n4m:filters.spectral_quality", "params": {"max_value": max_value}})
}

/// Rows that `filter` keeps go to `kept`, the others to `flagged`.
fn by_filter(filter: Value, kept: Value, flagged: Value) -> Value {
    json!([
        {"branch": {"by_filter": filter, "names": ["low", "high"], "steps": {"low": kept, "high": flagged}}},
        {"merge": "features"},
        {"model": {"class": RIDGE, "params": {"alpha": 0.5}}},
    ])
}

/// Rows that a filter flagged in each fold and in the refit.
fn flagged(model: &Trained) -> BTreeMap<String, f64> {
    let nodes = outcome(model).lineage.iter().filter_map(|node| {
        let count = *node.metrics.get("native_flagged_rows")?;
        let fold = node.fold_id.as_ref().map_or("refit", |fold| fold.as_str());
        Some((fold.to_owned(), count))
    });
    nodes.collect()
}

/// The values of row `i` of `data()`.
fn values(data: &Value, i: usize) -> Vec<f64> {
    serde_json::from_value(data["dataset"]["sources"][0]["array"]["values"][i].clone()).unwrap()
}

/// Both chains hold the same step, which learns nothing: the join must give each
/// row once, in its place, in every fold, in the refit and for new rows.
#[test]
fn a_row_branch_puts_every_row_back_in_its_place() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let snv = json!([{"class": SNV}]);
    let branched = run(by_filter(leverage(), snv.clone(), snv.clone()), &data).unwrap();
    let plain = run(
        json!([{"class": SNV}, {"model": {"class": RIDGE, "params": {"alpha": 0.5}}}]),
        &data,
    )
    .unwrap();
    assert!(flagged(&branched)
        .values()
        .all(|count| (1.0..8.0).contains(count)));
    assert_eq!(flagged(&branched).len(), 4);
    assert_eq!(oof(&branched), oof(&plain));
    assert_eq!(predict(&branched), predict(&plain));
    assert_eq!(warnings(&branched), Vec::<String>::new());

    // The rows of each mark take their own chain: MSC for one mark moves the result.
    let routed = run(by_filter(leverage(), snv, json!([{"class": MSC}])), &data).unwrap();
    assert_ne!(oof(&routed), oof(&plain));
    let retrained = crate::test_results::run(
        &json!({"dataset": data, "pipeline": routed.config["pipeline"]}),
        "spectra",
        &library(),
        "dsl-retrain",
    )
    .unwrap();
    assert_eq!(oof(&retrained), oof(&routed));
    assert_eq!(predict(&retrained), predict(&routed));
}

/// `tag` then `by_tag` is the same analysis, and one list of steps marks the rows
/// without separating them.
#[test]
fn a_tag_routes_rows_or_only_counts_them() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let model = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
    let (kept, high) = (
        json!([{"class": SNV}]),
        json!([{"class": MSC}, {"class": SCALE}]),
    );
    let filtered = run(by_filter(leverage(), kept.clone(), high.clone()), &data).unwrap();
    let tagged = run(
        json!([{"tag": {"outlier": leverage()}},
            {"branch": {"by_tag": "outlier", "values": {"far": true, "near": false}, "steps": {"far": high, "near": kept}}},
            {"merge": "concat"}, model]),
        &data,
    )
    .unwrap();
    assert_eq!(oof(&tagged), oof(&filtered));
    assert_eq!(predict(&tagged), predict(&filtered));
    assert_eq!(flagged(&tagged), flagged(&filtered));

    let names = |run: &Run| {
        let steps = run.store().models[0].steps.iter();
        let filters = steps.filter(|step| step.operator.contains(":filters."));
        filters
            .map(|step| step.name.clone())
            .collect::<BTreeSet<_>>()
    };
    // Only row 0 lies beyond the IQR fences in the two folds that train on it.
    data["dataset"]["y"]["values"][0] = json!(100.0);
    let filter =
        json!({"class": "n4m:filters.y_outlier", "params": {"method": "iqr", "threshold": 1.5}});
    let exclude = json!({"sample_filter": {"filters": [filter], "mode": "any"}});
    let tagged = run(
        json!([{"tag": {"y_outliers": filter}}, exclude, {"class": SCALE}, model]),
        &data,
    )
    .unwrap();
    let excluded = run(json!([exclude, {"class": SCALE}, model]), &data).unwrap();
    assert_eq!(average(&tagged).1, average(&excluded).1);
    assert!(names(&tagged).contains("y_outliers"));

    // A filter that reads y can only count.
    let plain = run(json!([{"class": SCALE}, model]), &data).unwrap();
    assert_ne!(oof(&excluded), oof(&plain));
    for (name, filter) in [
        ("y_outlier", filter),
        ("x_outlier", json!({"class": "n4m:filters.x_outlier"})),
    ] {
        let counted = run(json!([{"tag": filter}, {"class": SCALE}, model]), &data).unwrap();
        assert_eq!(oof(&counted), oof(&plain));
        assert_eq!(predict(&counted), predict(&plain));
        assert_eq!(flagged(&counted).len(), 4);
        assert_eq!(average(&counted).1, average(&plain).1);
        assert_eq!(names(&counted), BTreeSet::from([name.to_string()]));
        let scale = json!([{"class": SCALE}]);
        let routed = run(by_filter(filter, scale.clone(), scale), &data);
        assert_eq!(routed.is_ok(), name == "x_outlier");
    }
    // Two filters are two steps, and no filter sees the marks of the other.
    let target = json!({"class": "n4m:filters.y_outlier"});
    for tags in [
        json!([leverage(), target]),
        json!({"far": leverage(), "odd": target}),
    ] {
        let counted = run(json!([{"tag": tags}, {"class": SCALE}, model]), &data).unwrap();
        assert_eq!(oof(&counted), oof(&plain));
        assert_eq!(predict(&counted), predict(&plain));
        if tags.is_object() {
            assert_eq!(
                names(&counted),
                BTreeSet::from(["far".into(), "odd".into()])
            );
        }
        let nodes = outcome(&counted).lineage.iter();
        let counts = nodes.filter(|node| node.metrics.contains_key("native_flagged_rows"));
        assert_eq!(counts.count(), 8);
    }
}

/// The filter and the chains learn from the training rows of the fold only: one
/// validation row that changes its branch moves no other row of its fold.
#[test]
fn a_validation_row_changes_no_mark_and_no_state_of_its_fold() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let recipe = || {
        by_filter(
            leverage(),
            json!([{"class": SCALE}]),
            json!([{"class": MSC}]),
        )
    };
    let before = run(recipe(), &data).unwrap();
    // Row 4 is in fold f1, with the rows 1, 7 and 10.
    let moved = (0..7).map(|j| f64::from(j) * 9.0 - 20.0 * f64::from(j % 2));
    data["dataset"]["sources"][0]["array"]["values"][4] = json!(moved.collect::<Vec<_>>());
    let after = run(recipe(), &data).unwrap();
    let (first, second) = (&oof(&before)[0], &oof(&after)[0]);
    for i in [1, 7, 10] {
        assert_eq!(first[&row(i)], second[&row(i)]);
    }
    assert_ne!(first[&row(4)], second[&row(4)]);
    assert_ne!(
        first[&row(0)],
        second[&row(0)],
        "the row trains the other folds"
    );
}

/// Marks belong to one variant: each choice of the filter gives the numbers that
/// it gives alone.
#[test]
fn each_variant_uses_its_own_marks() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let recipe = |max: Value| {
        let mut filter = below(0.0);
        filter["params"]["max_value"] = max;
        by_filter(filter, json!([{"class": SNV}]), json!([{"class": SCALE}]))
    };
    let both = run(recipe(json!({"_or_": [1.96, 2.83]})), &data).unwrap();
    let alone = [1.96, 2.83].map(|max| run(recipe(json!(max)), &data).unwrap());
    let blocks = oof(&both);
    assert_eq!(blocks, [oof(&alone[0]).remove(0), oof(&alone[1]).remove(0)]);
    assert_ne!(blocks[0], blocks[1]);
    assert_eq!(predict(&both), predict(&alone[selected(&both)]));
}

/// Row 8 has the highest value of the data. In its own fold, no training row is
/// flagged: the branch learns from all training rows, as if there was no branch.
#[test]
fn a_branch_without_training_rows_learns_from_all_of_them_and_says_so() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let scale = json!([{"class": SCALE}]);
    let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
    let plain = run(json!([{"class": SCALE}, ridge]), &data).unwrap();
    let record = run(by_filter(below(3.02), scale.clone(), scale.clone()), &data).unwrap();
    let counts = [
        ("fold:declared:0", 1.0),
        ("fold:declared:1", 1.0),
        ("fold:declared:2", 0.0),
        ("refit", 1.0),
    ];
    let counts = counts.map(|(fold, count)| (fold.to_string(), count));
    assert_eq!(flagged(&record), BTreeMap::from(counts));
    for i in [2, 5, 8, 11] {
        assert_eq!(oof(&record)[0][&row(i)], oof(&plain)[0][&row(i)]);
    }
    let [warning] = warnings(&record).try_into().unwrap();
    assert!(
        warning.contains("`high`")
            && warning.contains("1 fit(s) have none: fold:declared:2 (8 rows)"),
        "{warning}"
    );

    // No row at all, in any fit: the rows of the other branch come back once.
    let record = run(by_filter(below(99.0), scale.clone(), scale.clone()), &data).unwrap();
    assert_eq!(oof(&record), oof(&plain));
    assert_eq!(predict(&record), predict(&plain));
    let [warning] = warnings(&record).try_into().unwrap();
    assert!(
        warning.contains("4 fit(s) have none") && warning.contains("refit (12 rows)"),
        "{warning}"
    );
    // SNV learns nothing from the rows: nothing to say.
    let record = run(
        by_filter(below(99.0), scale, json!([{"class": SNV}])),
        &data,
    )
    .unwrap();
    assert_eq!(oof(&record), oof(&plain));
    assert_eq!(warnings(&record), Vec::<String>::new());
}

/// New rows take the branch of their own mark, also when one branch gets none.
#[test]
fn new_rows_do_not_depend_on_the_rows_beside_them() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let record = run(
        by_filter(
            leverage(),
            json!([{"class": SCALE}, {"class": SNV}]),
            json!([{"class": MSC}]),
        ),
        &data,
    )
    .unwrap();
    let ask = |rows: &[usize]| {
        let names = rows.iter().map(|i| format!("q{i}")).collect::<Vec<_>>();
        let x = rows.iter().map(|i| values(&data, *i)).collect::<Vec<_>>();
        let asked = request(json!({"sample_ids": names, "x": x}));
        let replay = crate::pipeline_workflow::predict(&record, &asked, &library(), "dsl-replay");
        let replay = replay.unwrap();
        let rows = &replay["outputs"][0]["predictions"][0]["values"];
        serde_json::from_value::<Vec<Vec<f64>>>(rows.clone()).unwrap()
    };
    let together = ask(&(0..12).collect::<Vec<_>>());
    for (i, row) in together.iter().enumerate() {
        assert_eq!(&ask(&[i])[0], row, "row {i}");
    }
    let reversed = ask(&(0..12).rev().collect::<Vec<_>>());
    assert_eq!(reversed.into_iter().rev().collect::<Vec<_>>(), together);
}

#[test]
fn a_row_branch_refuses_what_it_cannot_do() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let refused = |dsl: Value, text: &str| {
        let error = run(dsl, &data).unwrap_err();
        assert!(error.contains(text), "expected `{text}` in: {error}");
    };
    let snv = json!([{"class": SNV}]);
    let pca = json!([{"class": "n4m:preprocessing.feature_selection.flexible_pca", "params": {"n_components": 2}}]);
    refused(
        by_filter(leverage(), snv.clone(), pca),
        "the branch of the kept rows gives 7 columns, the branch of the flagged rows 2",
    );
    // The rows of new samples have no y, and no filter to load.
    let y = json!({"class": "n4m:filters.y_outlier"});
    refused(
        by_filter(y, snv.clone(), snv.clone()),
        "cannot choose the branch of new rows: it needs y",
    );
    let x = json!({"class": "n4m:filters.x_outlier"});
    run(by_filter(x, snv.clone(), snv.clone()), &data).unwrap();

    // The marks of a filter belong to one fit, and a stack has inner folds.
    let mut stack = by_filter(leverage(), snv.clone(), snv);
    let model = json!({"model": {"class": RIDGE}});
    stack[2] = json!({"branch": {"a": [model], "b": [{"class": SCALE}, model]}});
    let steps = stack.as_array_mut().unwrap();
    steps.extend([json!({"merge": "predictions"}), model.clone()]);
    refused(
        stack,
        "a stack after a branch by filter, tag or metadata does not run",
    );
}

#[test]
fn a_run_records_the_default_seed_and_the_constraints_without_effect() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let steps = |more: Value| {
        let mut choice = json!({"_or_": [{"class": SNV}, {"class": SCALE}], "count": 1});
        for (key, value) in more.as_object().unwrap() {
            choice[key] = value.clone();
        }
        json!([choice, {"model": {"class": RIDGE, "params": {"scale_x": false}}}])
    };
    let drawn = run(steps(json!({"_mutex_": [["snw", "msc"]]})), &data()).unwrap();
    let told = warnings(&drawn);
    let has = |text: &str| told.iter().any(|warning| warning.contains(text));
    assert!(has("_mutex_[0][0]: 'snw' not in choices"), "{told:?}");
    // One notice for the seed of the run, which the choice took too.
    assert!(!has("seed"), "{told:?}");
    let notices = drawn.store().run.notices.join("\n");
    assert_eq!(notices.matches("Core set it to 91").count(), 1, "{notices}");
}

/// IO takes this column for the names of the samples, also when nobody declared it.
#[test]
fn a_repeated_sample_id_is_told() {
    let steps = json!([{"class": SNV}, {"model": {"class": RIDGE, "params": {"alpha": 0.5}}}]);
    let mut data = data();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    let samples = (0..12).map(|i| format!("L{}", i / 2)).collect::<Vec<_>>();
    data["origin_ids"] = json!(samples);
    data["dataset"]["metadata"] = json!({"sample_id": samples});
    let record = run_with(steps, &data, json!({"repetition": "sample_id"})).unwrap();
    let notices = record.store().run.notices.join("\n");
    let told = "the metadata column `sample_id` names 6 samples for 12 rows";
    assert!(notices.contains(told), "{notices}");
}
