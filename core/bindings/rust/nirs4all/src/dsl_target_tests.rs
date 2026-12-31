//! Steps on the target against the same model fitted alone on targets transformed by hand.
use super::residual::{
    everything, full_table, oof_cells, oof_rows, predict_rows, spectrum, table, target, ROWS,
};
use super::*;

const NORMALIZE: &str = "n4m:preprocessing.scaling.normalize";
const NEW: [usize; 3] = [101, 102, 103];

/// Without an intercept, the origin of the target matters to this model.
fn origin_ridge() -> Value {
    json!({"model": {"class": RIDGE, "params":
        {"alpha": 0.3, "center_x": false, "scale_x": false, "center_y": false}}})
}

/// The fixture with a target far from zero, on which `outlier` is an error of measurement.
fn shifted(outlier: Option<usize>) -> Value {
    let mut data = full_table();
    let y = everything().into_iter().map(|row| far(row, outlier));
    data["dataset"]["y"]["values"] = json!(y.collect::<Vec<_>>());
    data
}

fn far(row: usize, outlier: Option<usize>) -> f64 {
    50.0 + 4.0 * target(row) + if outlier == Some(row) { 1e3 } else { 0.0 }
}

fn mean_and_deviation(y: &[f64]) -> (f64, f64) {
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    let squares = y.iter().map(|y| (y - mean).powi(2)).sum::<f64>();
    (mean, (squares / y.len() as f64).sqrt())
}

/// The model alone on the standardized targets of `rows`, back in the original unit.
fn by_hand(rows: &[usize], new: &[usize]) -> BTreeMap<usize, f64> {
    let y = rows.iter().map(|row| far(*row, None)).collect::<Vec<_>>();
    let (mean, deviation) = mean_and_deviation(&y);
    let scaled = y.iter().map(|y| (y - mean) / deviation).collect::<Vec<_>>();
    let record = run(json!([origin_ridge()]), &table(rows, &scaled, None)).unwrap();
    let predicted = predict_rows(&record, new).into_iter();
    predicted
        .map(|(row, value)| (row, value * deviation + mean))
        .collect()
}

fn largest_gap(left: &BTreeMap<usize, f64>, right: &BTreeMap<usize, f64>) -> f64 {
    assert!(left.keys().eq(right.keys()));
    let gaps = left.iter().map(|(row, value)| (value - right[row]).abs());
    gaps.fold(0.0, f64::max)
}

/// Fold `f` holds the rows `row % 3 == f` out.
fn out_of_fold_by_hand(outlier: Option<usize>) -> BTreeMap<usize, f64> {
    let held = |fold: usize| everything().into_iter().filter(move |row| row % 3 == fold);
    let folds = (0..3).flat_map(|fold| {
        let rows = everything().into_iter();
        let fitted = rows.filter(|row| row % 3 != fold && Some(*row) != outlier);
        by_hand(&fitted.collect::<Vec<_>>(), &held(fold).collect::<Vec<_>>())
    });
    folds.collect()
}

#[test]
fn each_fit_learns_its_own_target_scale_and_predicts_in_the_original_unit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = shifted(None);
    let scale = json!({"y_processing": {"class": SCALE}});
    let record = run(json!([scale, origin_ridge()]), &data).unwrap();
    assert!(largest_gap(&oof_rows(&record, 0), &out_of_fold_by_hand(None)) < 1e-9);
    let expected = by_hand(&everything(), &NEW);
    assert!(largest_gap(&predict_rows(&record, &NEW), &expected) < 1e-9);
    let plain = run(json!([origin_ridge()]), &data).unwrap();
    assert!(largest_gap(&oof_rows(&record, 0), &oof_rows(&plain, 0)) > 1.0);
    let request = plain["training_outcome"].to_string();
    assert!(!request.contains("target_transformer"));

    // The score is the one of these predictions, against the observed target.
    let squares = oof_rows(&record, 0)
        .iter()
        .map(|(row, value)| (value - far(*row, None)).powi(2))
        .sum::<f64>();
    let (_, score) = average(&record);
    assert!((score - (squares / ROWS as f64).sqrt()).abs() < 1e-9);

    // A chain is inverted from its last step to its first one. An affine step before the
    // standardization changes nothing, and one after it moves the origin.
    let chain = |steps: Value| {
        let record = run(json!([{"y_processing": steps}, origin_ridge()]), &data).unwrap();
        predict_rows(&record, &NEW)
    };
    let before = chain(json!([{"class": NORMALIZE}, {"class": SCALE}]));
    assert!(largest_gap(&before, &expected) < 1e-9);
    let unit = json!({"class": NORMALIZE, "params": {"feature_min": 0.0}});
    let after = chain(json!([{"class": SCALE}, unit.clone()]));
    assert!(largest_gap(&after, &expected) > 1e-3);
    assert!(largest_gap(&after, &chain(json!([unit.clone()]))) < 1e-9);

    // A choice of steps is a choice of pipelines.
    let choice = json!({"y_processing": {"_or_": [unit, {"class": SCALE}]}});
    let choice = run(json!([choice, origin_ridge()]), &data).unwrap();
    assert_eq!(oof_rows(&choice, 1), oof_rows(&record, 0));
    assert_ne!(oof_rows(&choice, 0), oof_rows(&record, 0));
}

/// `y_processing` before the filter or after it: the filter judges the original target,
/// and the scale does not learn from the row that it removes.
#[test]
fn a_filter_judges_the_original_target_and_the_scale_learns_the_kept_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let outlier = Some(7);
    let data = shifted(outlier);
    let scale = json!({"y_processing": {"class": SCALE}});
    // The limits are in the original unit. No standardized target reaches them.
    let filter = json!({"exclude": {"class": "n4m:filters.y_outlier",
        "params": {"method": "zscore", "threshold": 3.0}}});
    let expected = out_of_fold_by_hand(outlier);
    for dsl in [
        json!([scale, filter, origin_ridge()]),
        json!([filter, scale, origin_ridge()]),
    ] {
        let record = run(dsl, &data).unwrap();
        assert!(largest_gap(&oof_rows(&record, 0), &expected) < 1e-9);
    }
}

/// The base learns the transformed target. Its predictions are in the original unit, so
/// the learner fits differences in this unit and has no step on the target.
#[test]
fn a_residual_model_adds_its_correction_in_the_original_unit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = shifted(None);
    let residual = json!({"residual": {
        "base": {"class": PLS, "params": {"n_components": 1}},
        "learner": origin_ridge()["model"]}});
    let centre = json!({"class": SCALE});
    let plain = run(json!([centre, residual]), &data).unwrap();
    let step = json!({"y_processing": {"class": SCALE}});
    let scaled = run(json!([centre, step, residual]), &data).unwrap();
    // The step does not change what the base predicts. It would change the learner.
    assert!(largest_gap(&oof_rows(&scaled, 0), &oof_rows(&plain, 0)) < 1e-9);
    let new = predict_rows(&plain, &NEW);
    assert!(largest_gap(&predict_rows(&scaled, &NEW), &new) < 1e-9);
}

/// Each column has its own scale, and a model of one target takes the scale of this one.
#[test]
fn several_targets_and_a_named_one_keep_their_own_scales() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let single = shifted(None);
    let mut double = single.clone();
    let y = everything().into_iter();
    let y = y.map(|row| json!([1e3 * spectrum(row)[2], far(row, None)]));
    double["dataset"]["y"] =
        json!({"dtype": "float64", "shape": [ROWS, 2], "values": y.collect::<Vec<_>>()});
    double["dataset"]["target_names"] = json!(["other", "response"]);
    let scale = json!({"y_processing": {"class": SCALE}});
    let alone = run(json!([scale, origin_ridge()]), &single).unwrap();
    let both = run(json!([scale, origin_ridge()]), &double).unwrap();
    for (row, value) in oof_rows(&alone, 0) {
        assert!((oof_cells(&both, 0)[&row][1] - value).abs() < 1e-9);
    }
    let mut named = origin_ridge();
    named["model"]["params"]["fit_inputs"] = json!({"y": {"target": "response"}});
    let named = run(json!([scale, named]), &double).unwrap();
    assert_eq!(oof_rows(&named, 0), oof_rows(&alone, 0));
    assert_eq!(predict_rows(&named, &NEW), predict_rows(&alone, &NEW));
}

#[test]
fn a_stored_model_never_predicts_without_the_states_of_its_target() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let steps = json!([{"class": NORMALIZE}, {"class": SCALE}]);
    let data = shifted(None);
    let record = run(json!([{"y_processing": steps}, origin_ridge()]), &data).unwrap();
    let states = |record: &Value| {
        let states = record["package"]["execution_bundle"]["refit_artifacts"].clone();
        let states = states.as_array().unwrap().clone();
        states
            .into_iter()
            .map(|state| state["artifact"].clone())
            .collect::<Vec<_>>()
    };
    let methods = states(&record)
        .iter()
        .map(|state| state["native_estimator_descriptor"]["method_id"].clone())
        .collect::<Vec<_>>();
    assert_eq!(methods.len(), 3);
    validate_pipeline(&record).unwrap();

    // The closure of the recipe needs every state, in the order of the steps.
    let package: PortablePredictorPackage =
        serde_json::from_value(record["package"].clone()).unwrap();
    let closure = |edit: &dyn Fn(&mut Vec<dag_ml_core::RefitArtifactRecord>)| {
        let mut package = package.clone();
        edit(&mut package.execution_bundle.refit_artifacts);
        crate::native_pipeline_contract::dsl::validate(&record["config"], &package)
    };
    closure(&|_| ()).unwrap();
    let on_target =
        |state: &dag_ml_core::RefitArtifactRecord| state.artifact.id.as_str().contains(":target:");
    for edit in [
        &(|states: &mut Vec<_>| states.retain(|state| !on_target(state))) as &dyn Fn(&mut Vec<_>),
        &|states| {
            let last = states.iter().rposition(on_target).unwrap();
            states.remove(last);
        },
        &|states| {
            let places = (0..states.len()).filter(|i| on_target(&states[*i]));
            let places = places.collect::<Vec<_>>();
            let first = states[places[0]].artifact.id.clone();
            states[places[0]].artifact.id = states[places[1]].artifact.id.clone();
            states[places[1]].artifact.id = first;
        },
    ] {
        let error = closure(edit).unwrap_err();
        assert!(
            error.contains("differs from its signed operator"),
            "{error}"
        );
    }

    let retrained = crate::pipeline_workflow::run(
        &json!({"dataset": data, "pipeline": record["config"]["pipeline"]}),
        "spectra",
        &library(),
        "dsl-retrain",
    )
    .unwrap();
    assert_eq!(states(&retrained), states(&record));
    assert_eq!(oof(&retrained), oof(&record));
}

#[test]
fn a_target_step_that_cannot_be_inverted_or_learned_is_refused() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = shifted(None);
    let on_target = |class: &str| json!({"y_processing": {"class": class}});
    let error = |dsl: Value, data: &Value| run(dsl, data).unwrap_err();
    let inverse = error(json!([on_target(SNV), origin_ridge()]), &data);
    assert!(
        inverse.contains("snv cannot be used in `y_processing`: it has no inverse"),
        "{inverse}"
    );
    let after = error(json!([origin_ridge(), on_target(SCALE)]), &data);
    assert!(after.contains("before the model"), "{after}");
    let mut classes = full_table();
    let labels = everything().into_iter().map(|row| row / 2 % 2);
    classes["dataset"]["y"] =
        json!({"dtype": "int64", "shape": [ROWS], "values": labels.collect::<Vec<_>>()});
    classes["dataset"]["task_type"] = json!("classification");
    let model = json!({"model": {"class": "n4m:models.classification.pls_lda"}});
    // The unit of a class means nothing, so the step has no effect.
    let record = run(json!([on_target(SCALE), model]), &classes).unwrap();
    let alone = run(json!([model]), &classes).unwrap();
    assert_eq!(oof(&record), oof(&alone));
    let warned = record["training_outcome"]["warnings"].to_string();
    assert!(warned.contains("leaves the step out"), "{warned}");
    // The short form, without the keyword, is still a step on the spectra.
    run(
        json!([on_target(SCALE), {"class": SCALE}, origin_ridge()]),
        &data,
    )
    .unwrap();
}

/// The points are written, so the classes are the same in every fold.
#[test]
fn a_cut_target_gives_the_run_of_its_classes() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = shifted(None);
    let mut y = everything().into_iter().map(|row| far(row, None));
    let mut sorted = y.clone().collect::<Vec<_>>();
    sorted.sort_by(f64::total_cmp);
    // A value on a point belongs to the interval above it.
    let edges = [sorted[ROWS / 3], sorted[2 * ROWS / 3]];
    let mut classes = data.clone();
    let numbers = y.by_ref();
    let numbers = numbers.map(|y| edges.iter().filter(|edge| y >= **edge).count());
    classes["dataset"]["y"]["values"] = json!(numbers.collect::<Vec<_>>());
    classes["dataset"]["y"]["dtype"] = json!("int64");
    classes["dataset"]["task_type"] = json!("classification");

    let cut = |params| {
        let class = "n4m:preprocessing.resampling.range_discretizer";
        json!({"y_processing": {"class": class, "params": params}})
    };
    let model = json!({"model": {"class": "n4m:models.classification.pls_lda"}});
    let steps = json!([{"class": NORMALIZE}, cut(json!({"edges": edges})), model]);
    let record = run(steps.clone(), &data).unwrap();
    let by_hand = run(json!([{"class": NORMALIZE}, model]), &classes).unwrap();
    assert_eq!(oof(&record), oof(&by_hand));
    let predicted = predict_rows(&record, &NEW);
    assert_eq!(predicted, predict_rows(&by_hand, &NEW));
    assert!(predicted
        .values()
        .all(|class| [0.0, 1.0, 2.0].contains(class)));
    // The stored recipe cuts a new dataset of numbers.
    assert_eq!(record["config"]["pipeline"]["dsl"], steps);

    let refused = |steps: Value, data: &Value| run(steps, data).unwrap_err();
    let learned = json!({"y_processing": NORMALIZE});
    let error = refused(json!([learned, model]), &data);
    assert!(
        error.contains("Cut the target at points that you write"),
        "{error}"
    );
    let ridge = json!({"model": {"class": RIDGE}});
    let cut = cut(json!({"edges": edges}));
    let error = refused(json!([ridge, cut, model]), &data);
    assert!(
        error.contains("one pipeline for each of the two tasks"),
        "{error}"
    );
    let error = refused(json!([cut, learned, model]), &data);
    assert!(error.contains("remove that step"), "{error}");
    let error = refused(json!([cut, model]), &classes);
    assert!(error.contains("already has classes"), "{error}");
}

/// The points of `low` are far from those of `high`, so an exchange gives other classes.
#[test]
fn learned_points_follow_the_name_of_their_target() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let of = |names: [&str; 2]| {
        let mut data = shifted(None);
        let value = |row: usize, name: &str| match name {
            "low" => far(row, None),
            _ => 900.0 - far(row, None),
        };
        let rows = everything().into_iter();
        let rows = rows.map(|row| names.map(|name| value(row, name).to_string()));
        let rows = rows.collect::<Vec<_>>();
        let dataset = &mut data["dataset"];
        dataset["y"] = json!({"dtype": "object", "shape": [rows.len(), 2], "values": rows});
        dataset["target_names"] = json!(names);
        dataset["task_type"] = json!("regression");
        data
    };
    let params = json!({"n_bins": 2, "strategy": "uniform"});
    let class = "n4m:preprocessing.resampling.kbins_discretizer";
    let cut = json!({"y_processing": {"class": class, "params": params}});
    let labels = json!({"labels": {"target": "high"}});
    let model = json!({"model": {"class": "n4m:models.classification.pls_logistic",
        "params": {"n_components": 2, "fit_inputs": labels}}});
    let record = run(json!([cut, model]), &of(["low", "high"])).unwrap();
    let library = library();
    let budget = crate::n4a::N4aMemoryBudget::host_allocator();
    let report = |names| {
        let asked = json!({"model": record, "dataset": of(names), "scenarios": []}).to_string();
        let robust = crate::pipeline_robustness::robustness;
        let report = robust(&asked, None, &library, "cut", budget).unwrap();
        report["reference"]["metrics"][0]["metrics"]["accuracy"].clone()
    };
    let accuracy = report(["low", "high"]);
    assert!(accuracy.as_f64().unwrap() > 0.7, "{accuracy}");
    assert_eq!(accuracy, report(["high", "low"]));
}

/// The points come once from the training rows, so the run is the one of the written points.
#[test]
fn points_learned_from_the_training_rows_give_the_run_of_the_written_points() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = shifted(None);
    // The test rows are far from the others: with them, every point would be another one.
    let tested = |row: usize| row % 5 == 4;
    for row in everything().into_iter().filter(|row| tested(*row)) {
        data["dataset"]["partitions"]["values"][row] = json!("test");
        data["dataset"]["y"]["values"][row] = json!(1e3 + row as f64);
        data["fold_ids"][row] = Value::Null;
    }
    let trained = everything().into_iter().filter(|row| !tested(*row));
    let mut y = trained.map(|row| far(row, None)).collect::<Vec<_>>();
    y.sort_by(f64::total_cmp);
    let (low, high) = (y[0], y[y.len() - 1]);
    let quantile = |share: f64| {
        let place = share * (y.len() - 1) as f64;
        let (below, part) = (place.floor(), place.fract());
        let above = y[(below as usize + 1).min(y.len() - 1)];
        y[below as usize] + part * (above - y[below as usize])
    };
    let cut = |class: &str, params: Value| {
        let class = format!("n4m:preprocessing.resampling.{class}");
        json!({"y_processing": {"class": class, "params": params}})
    };
    let model = json!({"model": {"class": "n4m:models.classification.pls_lda"}});
    for (strategy, edges) in [
        (
            "uniform",
            [1.0, 2.0].map(|bin| low + bin * (high - low) / 3.0),
        ),
        ("quantile", [1.0, 2.0].map(|bin| quantile(bin / 3.0))),
    ] {
        let learned = cut(
            "kbins_discretizer",
            json!({"n_bins": 3, "strategy": strategy}),
        );
        let written = cut("range_discretizer", json!({"edges": edges}));
        let steps = json!([{"class": NORMALIZE}, learned, model]);
        let record = run(steps.clone(), &data).unwrap();
        let expected = run(json!([{"class": NORMALIZE}, written, model]), &data).unwrap();
        assert_eq!(oof(&record), oof(&expected));
        assert_eq!(predict_rows(&record, &NEW), predict_rows(&expected, &NEW));
        assert_eq!(record["config"]["pipeline"]["dsl"], steps);
        let notices = &record["results"]["manifest"]["run"]["notices"];
        let told = notices.as_array().unwrap().iter().filter_map(Value::as_str);
        let told = told.filter(|text| text.contains("learned the points of its cut"));
        let [told] = told.collect::<Vec<_>>().try_into().unwrap();
        let points = told.rsplit(": ").next().unwrap().split(", ");
        let points = points.map(|point| point.parse::<f64>().unwrap());
        for (point, edge) in points.zip(edges) {
            assert!((point - edge).abs() < 1e-9, "{told}");
        }
    }
    // Half of the rows have the lowest value: two of the three classes would be the same one.
    let mut repeated = data.clone();
    for row in everything().into_iter().filter(|row| !tested(*row)) {
        repeated["dataset"]["y"]["values"][row] = json!([0.0, 1.0, 0.0, 2.0, 0.0, 3.0][row % 6]);
    }
    let asked = |bins: usize, strategy: &str| {
        let params = json!({"n_bins": bins, "strategy": strategy});
        run(json!([cut("kbins_discretizer", params), model]), &repeated)
    };
    let error = asked(3, "quantile").unwrap_err();
    assert!(
        error.contains("asks for 3 classes, and the repeated values of the target leave 2"),
        "{error}"
    );
    asked(2, "quantile").unwrap();
    asked(3, "uniform").unwrap();
    let onehot = cut(
        "kbins_discretizer",
        json!({"n_bins": 3, "encode": "onehot"}),
    );
    let error = run(json!([onehot, model]), &data).unwrap_err();
    assert!(error.contains("write `encode: ordinal`"), "{error}");
}
