//! A stack against the same stack written by hand with NumPy and scikit-learn: each fold
//! learns its final model from predictions of rows that the branch models did not see.
use super::*;

type Named = BTreeMap<String, f64>;

/// 36 training rows in three declared folds of 9, 10 and 17 rows, and 4 test rows.
fn spectra() -> Value {
    let path = "../../../conformance/scenarios/data/native_spectra_40x28.json";
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn pls(n_components: u32) -> Value {
    json!({"model": {"class": PLS, "params": {"n_components": n_components,
        "solver": "nipals", "scale_x": true, "scale_y": true}}})
}

fn ridge(alpha: f64) -> Value {
    json!({"model": {"class": RIDGE, "params": {"alpha": alpha, "scale_x": false}}})
}

/// SNV and MSC, one PLS after each, and `last` on their predictions.
fn stack(last: Value) -> Value {
    json!([
        {"branch": {"snv": [{"class": SNV}, pls(3)], "msc": [{"class": MSC}, pls(3)]}},
        {"merge": "predictions"},
        last,
    ])
}

fn names(data: &Value) -> Vec<String> {
    serde_json::from_value(data["dataset"]["sample_ids"].clone()).unwrap()
}

pub(super) fn truth(data: &Value) -> Named {
    let y: Vec<f64> = serde_json::from_value(data["dataset"]["y"]["values"].clone()).unwrap();
    names(data).into_iter().zip(y).collect()
}

/// The held-out predictions of the output of the selected variant.
pub(super) fn held_out(record: &Value) -> Named {
    let outcome = &record["training_outcome"];
    let output = &outcome["outputs"][0]["binding"]["node_id"];
    let mut blocks = outcome["oof_averages"].as_array().unwrap().iter();
    let block = blocks.find(|block| {
        let block = &block["predictions"];
        block["fold_id"] == "avg" && block["producer_node"] == *output
    });
    let block = &block.unwrap()["predictions"];
    let units = block["unit_ids"].as_array().unwrap().iter();
    let units = units.map(|unit| unit["id"].as_str().unwrap().to_string());
    let values: Vec<Vec<f64>> = serde_json::from_value(block["values"].clone()).unwrap();
    units.zip(values.into_iter().map(|row| row[0])).collect()
}

fn error(oof: &Named, data: &Value) -> f64 {
    let y = truth(data);
    let squares = oof.iter().map(|(id, value)| (value - y[id]).powi(2));
    (squares.sum::<f64>() / oof.len() as f64).sqrt()
}

/// The predictions of the stored model for the test rows, without their targets.
fn new_rows(record: &Value, data: &Value) -> Vec<f64> {
    let partition = data["dataset"]["partitions"]["values"].as_array().unwrap();
    let rows = (0..40).filter(|row| partition[*row] == "test");
    let rows = rows.collect::<Vec<_>>();
    let pick = |values: &Value| rows.iter().map(|row| values[*row].clone()).collect();
    let ids: Vec<Value> = pick(&data["dataset"]["sample_ids"]);
    let x: Vec<Value> = pick(&data["dataset"]["sources"][0]["array"]["values"]);
    let stored = crate::native_pipeline_contract::read_pipeline(&record.to_string()).unwrap();
    let request = json!({"model": stored, "sample_ids": ids, "x": x});
    let replay = crate::pipeline_workflow::predict(&request, &library(), "stack-replay").unwrap();
    let block = &replay["outputs"][0]["predictions"][0];
    assert_eq!(block["sample_ids"], json!(ids));
    let values: Vec<Vec<f64>> = serde_json::from_value(block["values"].clone()).unwrap();
    values.into_iter().map(|value| value[0]).collect()
}

fn assert_near(left: f64, right: f64) {
    assert!((left - right).abs() < 1e-7, "{left} and {right}");
}

fn assert_rows(left: &[f64], right: &[f64]) {
    assert_eq!(left.len(), right.len());
    for (left, right) in left.iter().zip(right) {
        assert_near(*left, *right);
    }
}

/// No model of a regression has a metric of classes, the first models of a stack included.
fn only_quantities(record: &Value) {
    let reports = record["results"]["score_set"]["reports"].as_array();
    for report in reports.unwrap() {
        let names = report["metrics"].as_object().unwrap().keys();
        let names = names.filter(|name| !name.contains(':'));
        let names = names.cloned().collect::<BTreeSet<_>>();
        assert_eq!(names, ["mae", "mse", "r2", "rmse"].map(String::from).into());
    }
}

/// The values of scikit-learn alone. A final model that learns from rows which its
/// branches trained on gives 0.250483611087, and a refit on two inner folds gives
/// 1.171262687 for the first test row.
#[test]
fn a_stack_gives_the_values_of_scikit_learn() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let two = stack(pls(2));
    let mut three = stack(pls(2));
    three[0]["branch"]["snv"] = json!([{"class": SNV}, pls(3), ridge(0.1)]);
    for (dsl, score, test) in [
        (
            &two,
            0.190063263427,
            [1.173924012, 0.291868929, 0.364571449, 1.095639832],
        ),
        (
            &stack(ridge(0.5)),
            0.197015956699,
            [1.12459548, 0.331342297, 0.396594674, 1.054160888],
        ),
        (
            &three,
            0.204173578829,
            [1.188877368, 0.274233054, 0.392072327, 1.15964186],
        ),
    ] {
        let record = run(dsl.clone(), &data).unwrap();
        let rows = held_out(&record);
        assert_eq!(rows.len(), 36);
        assert_near(error(&rows, &data), score);
        only_quantities(&record);
        let tests = crate::results(
            &record["results"],
            &json!({"name": "query", "filters": {"partition": "test"}, "arrays": true}),
        )
        .unwrap();
        assert!(!tests.is_empty());
        for row in tests {
            let predictions = row["y_pred"].as_array().unwrap();
            assert_eq!(predictions.len(), 4);
            assert!(predictions.iter().all(|v| v.as_f64().unwrap().is_finite()));
        }
        // Export, load, predict.
        assert_rows(&new_rows(&record, &data), &test);
    }

    // The final model learns the target in its unit, and each model has its state.
    let mut scaled = two.clone();
    scaled
        .as_array_mut()
        .unwrap()
        .insert(0, json!({"y_processing": {"class": SCALE}}));
    let record = run(scaled, &data).unwrap();
    assert_near(error(&held_out(&record), &data), 0.190063263427);
    let edges = record["package"]["template"]["graph"]["edges"].as_array();
    let on_target = edges
        .unwrap()
        .iter()
        .filter(|edge| edge["contract"]["kind"] == "target");
    let models = on_target.map(|edge| edge["target"]["node_id"].as_str().unwrap());
    let models = models.collect::<Vec<_>>();
    assert_eq!(models.len(), 2, "{models:?}");
}

/// A step or a residual model after `merge: all` reads the features and the predictions, as a
/// model just after it does.
#[test]
fn later_steps_read_the_features_and_the_predictions_too() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let mut direct = stack(pls(2));
    direct[1]["merge"] = json!("all");
    let direct = run(direct, &data).unwrap();
    let (rows, new) = (held_out(&direct), new_rows(&direct, &data));

    // A PLS puts its columns on one scale by itself.
    let mut scaled = stack(json!({"class": SCALE}));
    scaled[1]["merge"] = json!("all");
    scaled.as_array_mut().unwrap().push(pls(2));
    let scaled = run(scaled, &data).unwrap();
    // The learner has no weight: the base alone predicts.
    let (base, learner) = (pls(2), ridge(0.5));
    let residual = json!({"base": base["model"], "learner": learner["model"], "lam": 0, "gate": 1});
    let mut dsl = stack(json!({"residual": residual}));
    dsl[1]["merge"] = json!("all");
    let residual = run(dsl.clone(), &data).unwrap();
    for (name, record) in [("scaled", &scaled), ("residual", &residual)] {
        let own = held_out(record);
        assert_eq!(own.len(), rows.len());
        for (id, value) in &own {
            assert!(
                (value - rows[id]).abs() < 1e-9,
                "{name} {id}: {value} {}",
                rows[id]
            );
        }
    }
    // The final fit of a residual model has inner folds, so its new rows are not those of a stack.
    assert_rows(&new_rows(&scaled, &data), &new);
    dsl[2]["residual"]["lam"] = json!(1);
    let learned = run(dsl, &data).unwrap();
    assert_ne!(held_out(&learned), rows);
}

/// SNV and MSC, one PLS after each, and the mean of their predictions.
fn average(merge: Value) -> Value {
    let mut dsl = stack(Value::Null);
    dsl.as_array_mut().unwrap().pop();
    dsl[1]["merge"] = merge;
    dsl
}

/// The values of scikit-learn alone. The branch with SNV gives 0.171402247 by itself.
#[test]
fn an_average_gives_the_values_of_scikit_learn() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let expected = [0.925986518, 0.461097969, 0.586267878, 0.905827185];
    let mut on_target = average(json!("mean"));
    let step = json!({"y_processing": {"class": SCALE}});
    on_target.as_array_mut().unwrap().insert(0, step);
    let spelled = json!({"predictions": "all", "aggregate": "mean"});
    for dsl in [average(json!("mean")), average(spelled), on_target] {
        let record = run(dsl, &data).unwrap();
        let mut named = record["results"]["predictions"].as_array().unwrap().iter();
        assert!(named.any(|row| row["model_name"] == "mean of 2 pls_regression"));
        let rows = held_out(&record);
        assert_eq!(rows.len(), 36);
        assert_near(error(&rows, &data), 0.876060831528);
        assert_rows(&new_rows(&record, &data), &expected);
        let again = json!({"dataset": data, "pipeline": record["config"]["pipeline"]});
        let again =
            crate::pipeline_workflow::run(&again, "spectra", &library(), "mean-retrain").unwrap();
        assert_eq!(held_out(&again), rows);
        assert_eq!(new_rows(&again, &data), new_rows(&record, &data));
        // The file needs the fitted model of each branch.
        let mut cut = record;
        let states = &mut cut["package"]["execution_bundle"]["refit_artifacts"];
        states.as_array_mut().unwrap().pop();
        let cut = crate::native_pipeline_contract::read_pipeline(&cut.to_string());
        assert!(cut.is_err());
    }
}

/// An average, a stack and one model in one competition. PLS(3) and PLS(2) after SNV
/// give 0.171402247 and 0.172473255 alone, and their mean is better.
#[test]
fn an_average_competes_with_a_stack_and_a_single_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let single = json!([{"class": SNV}, pls(3)]);
    let mut other = average(json!("mean"));
    other[0]["branch"]["msc"] = json!([{"class": SNV}, pls(2)]);
    let choices = json!([single, stack(pls(2)), other]);
    let record = run(json!([{"_or_": choices}]), &data).unwrap();
    assert_eq!(selected(&record), 2);
    assert_near(error(&held_out(&record), &data), 0.166235788381);
    only_quantities(&record);
    let expected = [1.111015177, 0.263438747, 0.433847085, 1.037222684];
    assert_rows(&new_rows(&record, &data), &expected);
}

#[test]
fn a_stack_is_trained_again_on_the_same_and_on_other_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let record = run(stack(pls(2)), &data).unwrap();
    let again = json!({"dataset": data, "pipeline": record["config"]["pipeline"]});
    let again =
        crate::pipeline_workflow::run(&again, "spectra", &library(), "stack-retrain").unwrap();
    assert_eq!(held_out(&again), held_out(&record));
    assert_eq!(new_rows(&again, &data), new_rows(&record, &data));

    // The first 24 training rows, without folds: two alternating outer folds.
    let mut some = data.clone();
    let partition = data["dataset"]["partitions"]["values"].as_array().unwrap();
    let rows = (0..40).filter(|row| partition[*row] == "train").take(24);
    let rows = rows.collect::<Vec<_>>();
    let pick = |values: &mut Value| {
        let picked = rows.iter().map(|row| values[*row].clone());
        *values = picked.collect();
    };
    let dataset = &mut some["dataset"];
    for path in ["sample_ids", "y", "partitions"] {
        match path {
            "sample_ids" => pick(&mut dataset[path]),
            _ => {
                pick(&mut dataset[path]["values"]);
                dataset[path]["shape"][0] = json!(24);
            }
        }
    }
    let source = &mut dataset["sources"][0];
    pick(&mut source["sample_ids"]);
    pick(&mut source["array"]["values"]);
    source["array"]["shape"][0] = json!(24);
    pick(&mut some["origin_ids"]);
    some["fold_ids"] = json!(vec![Value::Null; 24]);
    let other = json!({"dataset": some, "pipeline": record["config"]["pipeline"]});
    let other =
        crate::pipeline_workflow::run(&other, "spectra", &library(), "stack-other").unwrap();
    assert_near(error(&held_out(&other), &some), 0.215986115270);
    let expected = [1.060395284, 0.213963709, 0.308507314, 0.930348085];
    assert_rows(&new_rows(&other, &data), &expected);
}

/// A splitter, then the folds that it made as a list. Each row has its own origin here.
#[test]
fn a_stack_takes_the_folds_of_a_splitter() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = spectra();
    data["fold_ids"] = json!(vec![Value::Null; 40]);
    let split = json!({"split": {"class": "n4m:splitters.kennard_stone",
        "params": {"test_size": 0.3}}});
    let mut dsl = stack(pls(2));
    dsl.as_array_mut().unwrap().insert(0, split);
    let record = run(dsl, &data).unwrap();
    let set = &record["training_outcome"]["effective_plan"]["fold_set"];
    let [fold] = set["folds"].as_array().unwrap().as_slice() else {
        panic!("one fold");
    };
    let folds = json!({"folds": set["folds"]});
    let listed = run_with(stack(pls(2)), &data, folds).unwrap();
    let (split, listed) = (held_out(&record), held_out(&listed));
    assert_eq!(
        split.len(),
        fold["validation_sample_ids"].as_array().unwrap().len()
    );
    for (id, value) in &split {
        assert_near(*value, listed[id]);
    }
    assert_eq!(new_rows(&record, &data).len(), 4);
}

/// Groups of three neighbouring names. Inner folds that cut them give 0.181058817915.
#[test]
fn a_stack_keeps_the_groups_whole_in_the_inner_folds() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = spectra();
    let names = names(&data);
    let plots = names.iter().map(|name| {
        let number = name.strip_prefix("nir-").unwrap().parse::<usize>().unwrap();
        format!("plot{:02}", number / 3)
    });
    let plots = plots.collect::<Vec<_>>();
    let known = plots.iter().collect::<BTreeSet<_>>();
    let known = known.into_iter().collect::<Vec<_>>();
    for (row, plot) in plots.iter().enumerate() {
        let fold = known.iter().position(|one| *one == plot).unwrap() % 3;
        if !data["fold_ids"][row].is_null() {
            data["fold_ids"][row] = json!(["a", "b", "c"][fold]);
        }
    }
    data["dataset"]["groups"] = json!({"dtype": "<U6", "shape": [plots.len()], "values": plots});
    let record = run(stack(pls(2)), &data).unwrap();
    assert_near(error(&held_out(&record), &data), 0.194333246389);
    let expected = [1.145728168, 0.30748688, 0.351354973, 1.065204655];
    assert_rows(&new_rows(&record, &data), &expected);
}

/// Other targets on held-out and on test rows change nothing that must not see them.
#[test]
fn no_held_out_row_of_a_stack_changes_its_own_prediction() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let record = run(stack(pls(2)), &data).unwrap();
    let before = held_out(&record);
    let fold = |row: usize| data["fold_ids"][row].as_str();
    let mut moved = data.clone();
    for row in (0..40).filter(|row| fold(*row) == Some("a")) {
        moved["dataset"]["y"]["values"][row] = json!(50.0 + row as f64);
    }
    let after = held_out(&run(stack(pls(2)), &moved).unwrap());
    for (row, name) in names(&data).iter().enumerate() {
        match fold(row) {
            Some("a") => assert_eq!(before[name], after[name], "{name}"),
            Some(_) => assert_ne!(before[name], after[name], "{name}"),
            None => assert!(!before.contains_key(name)),
        }
    }
    let mut test = data.clone();
    for row in (0..40).filter(|row| fold(*row).is_none()) {
        test["dataset"]["y"]["values"][row] = json!(-70.0);
        test["dataset"]["sources"][0]["array"]["values"][row] = json!((0..28)
            .map(|channel| 9.0 * channel as f64)
            .collect::<Vec<_>>());
    }
    let other = run(stack(pls(2)), &test).unwrap();
    assert_eq!(held_out(&other), before);
    assert_eq!(new_rows(&other, &data), new_rows(&record, &data));
}

/// The row with an absurd target keeps its place in the inner folds and its prediction,
/// and trains no model. If only the final model kept it, the error would be 144.7.
#[test]
fn an_excluded_row_trains_no_model_of_a_stack() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = spectra();
    let row = names(&data).iter().position(|name| name == "nir-19");
    data["dataset"]["y"]["values"][row.unwrap()] = json!(1000.0);
    let mut dsl = stack(pls(2));
    let filter = json!({"exclude": {"class": "n4m:filters.y_outlier",
        "params": {"method": "iqr", "threshold": 20.0}}});
    dsl.as_array_mut().unwrap().insert(0, filter);
    let record = run(dsl, &data).unwrap();
    let mut rows = held_out(&record);
    assert_eq!(rows.len(), 36);
    rows.remove("nir-19");
    assert_near(error(&rows, &data), 0.193581580057);
    let expected = [1.185907867, 0.305527223, 0.36519502, 1.107318122];
    assert_rows(&new_rows(&record, &data), &expected);
}

/// The filter learns in each fit, and marks other rows in each. Marks of the inner fits in
/// the final model give 0.569573295249, and a final model on all rows 0.472628143135.
#[test]
fn the_final_model_leaves_out_the_rows_marked_in_its_own_fit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let filter = json!({"exclude": {"class": "n4m:filters.y_outlier",
        "params": {"method": "zscore", "threshold": 1.6}}});
    let filtered = |last: Value| {
        let mut dsl = stack(pls(2));
        dsl[0]["branch"]["msc"][1]["model"]["params"]["n_components"] = last;
        dsl.as_array_mut().unwrap().insert(0, filter.clone());
        run(dsl, &data).unwrap()
    };
    let mut mean = average(json!("mean"));
    mean.as_array_mut().unwrap().insert(0, filter.clone());
    let mean = run(mean, &data).unwrap();
    assert_near(error(&held_out(&mean), &data), 1.209986543632);

    let three = filtered(json!(3));
    let score = error(&held_out(&three), &data);
    assert_near(score, 0.570311722908);
    let expected = [1.068327688, 0.245136866, 0.431051055, 0.984218423];
    assert_rows(&new_rows(&three, &data), &expected);
    // Each variant has its own marks, the first one and the second one.
    let one = filtered(json!(1));
    let best = if error(&held_out(&one), &data) < score {
        one
    } else {
        three
    };
    for choice in [json!([1, 3]), json!([3, 1])] {
        let chosen = filtered(json!({"_or_": choice}));
        assert_eq!(held_out(&chosen), held_out(&best));
        assert_eq!(new_rows(&chosen, &data), new_rows(&best, &data));
    }
}

/// The filter comes before a stack in a branch, and before a branch that gives its columns:
/// the values of the same recipes by hand with scikit-learn. A step that marks no row, or that
/// only tags, changes nothing. Without the filter, the errors are 0.233158756318 and 0.314829520632.
#[test]
fn a_filter_before_the_branches_serves_every_stack_and_its_columns() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let mut inner = stack(ridge(0.5));
    inner[0]["branch"] = json!({"snv": [{"class": SNV}, pls(1)], "msc": [{"class": MSC}, pls(2)]});
    let nested = json!([{"branch": {"both": inner, "msc": [{"class": MSC}, pls(2)]}},
        {"merge": "predictions"}, ridge(0.5)]);
    let mixed = json!([{"branch": {"snv": [{"class": SNV}, pls(3)], "msc": [{"class": MSC}]}},
        {"merge": {"predictions": ["snv"], "features": ["msc"]}}, ridge(0.5)]);
    let filter = |threshold: f64| {
        json!({"class": "n4m:filters.y_outlier",
            "params": {"method": "zscore", "threshold": threshold}})
    };
    let nested_rows = [0.953005837, 0.273637063, 0.456803735, 0.915603601];
    let mixed_rows = [1.017588341, 0.299380551, 0.483303118, 0.953239693];
    for (dsl, score, rows, all) in [
        (nested, 0.347530274754, nested_rows, 0.233158756318),
        (mixed, 0.501883800831, mixed_rows, 0.314829520632),
    ] {
        let after = |step: Value| {
            let mut dsl = dsl.clone();
            dsl.as_array_mut().unwrap().insert(0, step);
            run(dsl, &data).unwrap()
        };
        let record = after(json!({"exclude": filter(1.6)}));
        assert_near(error(&held_out(&record), &data), score);
        assert_rows(&new_rows(&record, &data), &rows);
        for step in [
            json!({"exclude": filter(99.0)}),
            json!({"tag": {"far": filter(1.6)}}),
        ] {
            assert_near(error(&held_out(&after(step)), &data), all);
        }
    }
}

/// Two stacks below a last model predict as each does alone, also when their inner folds differ.
#[test]
fn stacks_side_by_side_have_their_own_inner_folds() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let own = |name: &str, folds: &Value| {
        let mut last = ridge(0.5);
        last["name"] = json!(name);
        last["inner_cv"] = folds.clone();
        stack(last)
    };
    let predicted = |dsl: Value, name: &str| {
        let record = run(dsl, &data).unwrap();
        let filters = json!({"model_name": name, "partition": "val", "fold_id": "avg"});
        let rows = crate::results(
            &record["results"],
            &json!({"name": "query", "filters": filters, "arrays": true}),
        );
        let values = rows.unwrap()[0]["y_pred"].clone();
        assert_eq!(values.as_array().unwrap().len(), 36);
        values
    };
    let kfold = |n: u32| json!({"kind": "kfold", "n_splits": n});
    let shuffled =
        |seed: u32| json!({"kind": "kfold", "n_splits": 2, "shuffle": true, "seed": seed});
    for folds in [
        [kfold(2), kfold(3)],
        [shuffled(1), shuffled(2)],
        [shuffled(1), shuffled(1)],
    ] {
        let [a, b] = [("a", &folds[0]), ("b", &folds[1])].map(|(name, folds)| own(name, folds));
        let both = json!([{"branch": {"a": a, "b": b}}, {"merge": "predictions"}, ridge(0.5)]);
        for (name, alone) in [("a", a), ("b", b)] {
            assert_eq!(predicted(both.clone(), name), predicted(alone, name));
        }
    }
}

/// A mean counts every model of its branches once: a model that another step follows, and one
/// that learns from fewer rows. Each gives what it gives alone.
#[test]
fn a_mean_reads_every_model_of_its_branches() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let filter = json!({"exclude": {"class": "n4m:filters.y_outlier",
        "params": {"method": "zscore", "threshold": 1.6}}});
    let (snv, msc) = (json!({"class": SNV}), json!({"class": MSC}));
    let branches = json!([[snv, pls(2), msc, ridge(0.5)], [filter, msc, pls(3)]]);
    let mean = run(json!([{"branch": branches}, {"merge": "mean"}]), &data).unwrap();
    let alone = [
        json!([snv, pls(2)]),
        json!([snv, msc, ridge(0.5)]),
        json!([filter, msc, pls(3)]),
    ];
    let alone = alone.map(|dsl| run(dsl, &data).unwrap());
    let oof = alone.each_ref().map(held_out);
    let kept = held_out(&run(json!([msc, pls(3)]), &data).unwrap());
    assert!((error(&kept, &data) - error(&oof[2], &data)).abs() > 1e-4);
    let expected = |id: &String| oof.iter().map(|rows| rows[id]).sum::<f64>() / 3.0;
    let rows = held_out(&mean);
    assert_eq!(rows.len(), 36);
    for (id, value) in &rows {
        assert_near(*value, expected(id));
    }
    let new = alone.each_ref().map(|record| new_rows(record, &data));
    let new = (0..4).map(|row| new.iter().map(|rows| rows[row]).sum::<f64>() / 3.0);
    assert_rows(&new_rows(&mean, &data), &new.collect::<Vec<_>>());
}

/// The text order of the names (`b1`, `b10`, `b11`, `b2`) is not the written order.
#[test]
fn eleven_branches_keep_one_column_for_each_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let branches = (1..=11).map(|n| {
        let (step, size) = if n < 7 { (SNV, n) } else { (MSC, n - 6) };
        (format!("b{n}"), json!([{"class": step}, pls(size)]))
    });
    let branches = branches.collect::<serde_json::Map<_, _>>();
    let dsl = json!([{"branch": branches}, {"merge": "predictions"}, ridge(0.5)]);
    let record = run(dsl, &data).unwrap();
    assert_near(error(&held_out(&record), &data), 0.293263745917);
    let expected = [1.138762309, 0.290978647, 0.441127297, 1.083184709];
    assert_rows(&new_rows(&record, &data), &expected);
}

/// Each choice in a branch is one complete stack, ranked beside a single model.
#[test]
fn a_choice_in_a_branch_makes_one_stack_for_each_value() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let single = json!([{"class": SNV}, pls(3)]);
    let mut choice = stack(pls(2));
    choice[0]["branch"]["msc"][1]["model"]["params"]["n_components"] = json!({"_or_": [1, 3]});
    let record = run(json!([{"_or_": [choice, single]}]), &data).unwrap();
    let mut one = stack(pls(2));
    one[0]["branch"]["msc"][1] = pls(1);
    let alone = [one, stack(pls(2)), single].map(|dsl| held_out(&run(dsl, &data).unwrap()));
    let scores = alone.each_ref().map(|rows| error(rows, &data));
    let variants = &record["training_outcome"]["effective_plan"]["variants"];
    assert_eq!(variants.as_array().unwrap().len(), 3);
    let best = (0..3).min_by(|a, b| scores[*a].total_cmp(&scores[*b]));
    assert_eq!(selected(&record), best.unwrap());
    assert_near(scores[1], 0.190063263427);
    assert_near(scores[2], 0.171402247);
}

/// The values of `conformance/tools/derive_stack_scenarios.py`, computed without this code:
/// the held-out rows and the new rows of the model with the best score.
fn assert_anchor(name: &str, dsl: Value, data: &str, query: &str) -> Value {
    let read = |path: String| -> Value {
        let path = format!("../../../conformance/scenarios/{path}.json");
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    };
    let (data, query) = (read(format!("data/{data}")), read(format!("data/{query}")));
    let anchor = read(format!("anchors/{name}"));
    let record = run(dsl, &data).unwrap();
    let expected: Named = serde_json::from_value(anchor["oof"].clone()).unwrap();
    let rows = held_out(&record);
    assert_eq!(rows.len(), expected.len());
    for (id, value) in &expected {
        assert_near(rows[id], *value);
    }
    let stored = crate::native_pipeline_contract::read_pipeline(&record.to_string()).unwrap();
    let mut request = query;
    request["model"] = json!(stored);
    let replay = crate::pipeline_workflow::predict(&request, &library(), "anchor-replay").unwrap();
    let values = replay["outputs"][0]["predictions"][0]["values"].clone();
    let values: Vec<Vec<f64>> = serde_json::from_value(values).unwrap();
    let values = values.iter().map(|value| value[0]).collect::<Vec<_>>();
    let expected: Vec<f64> = serde_json::from_value(anchor["replay"]["values"].clone()).unwrap();
    assert_rows(&values, &expected);
    record
}

const QUERY: &str = "native_spectra_40x28.query";

#[test]
fn a_final_model_reads_features_and_chosen_models() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut dsl = stack(ridge(0.5));
    dsl[0]["branch"]["msc"][1] = pls(2);
    dsl[1]["merge"] = json!("all");
    let data = "native_spectra_40x28";
    assert_anchor("native.merge.all", dsl.clone(), data, QUERY);
    dsl[0]["branch"]["snv"] = json!([{"class": SNV}, pls(1), pls(3)]);
    dsl[1]["merge"] =
        json!({"predictions": [{"branch": "snv", "select": "best"}, {"branch": "msc"}]});
    assert_anchor("native.merge.predictions.selectors", dsl, data, QUERY);
}

/// A step that changes no value.
pub(super) fn neutral() -> Value {
    json!({"class": SCALE, "params": {"with_mean": false, "with_std": false}})
}

/// Each branch gives its columns to `merge: all`, also one that holds only a model. A neutral
/// step after the merge changes nothing.
#[test]
fn a_final_model_reads_the_columns_of_a_branch_without_a_step() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let steps = json!([[ridge(0.1)], [{"class": SNV}, pls(2)], [ridge(5.0)]]);
    let named = json!({"weak": steps[0], "snv": steps[1], "strong": steps[2]});
    let all = json!({"features": "all", "predictions": "all"});
    for (branch, merge) in [
        (&steps, json!("all")),
        (&named, json!("all")),
        (&named, all),
    ] {
        let name = "native.merge.all.models_only";
        let direct = json!([{"branch": branch}, {"merge": merge}, ridge(0.5)]);
        let after = json!([{"branch": branch}, {"merge": merge}, neutral(), ridge(0.5)]);
        for dsl in [direct, after] {
            assert_anchor(name, dsl, "native_spectra_40x28", QUERY);
        }
    }
}

/// The same for classes: a neutral step in the branches or after the merge changes nothing.
#[test]
fn a_final_classifier_reads_the_columns_of_a_branch_without_a_step() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = graded(three);
    let models = [classifier(LOGISTIC, 1), classifier(LOGISTIC, 2)];
    let last = classifier(LOGISTIC, 2);
    let scores = |dsl: Value| class_scores(&run(dsl, &data).unwrap(), &data);
    let branch = json!({"branch": models.each_ref().map(|model| json!([model]))});
    let stepped = json!({"branch": models.each_ref().map(|model| json!([neutral(), model]))});
    let expected = scores(json!([stepped, {"merge": "all"}, last]));
    let once = json!({"merge": {"predictions": "all", "include_original": true}});
    assert_ne!(scores(json!([branch, once, last])).1, expected.1);
    for dsl in [
        json!([branch, {"merge": "all"}, last]),
        json!([branch, {"merge": "all"}, neutral(), last]),
    ] {
        let found = scores(dsl);
        assert_eq!(found.0, expected.0);
        assert_near(found.1, expected.1);
    }
}

/// With `test_aggregation`, the record has the branch models of the folds, and new rows are
/// read with them alone.
#[test]
fn a_stack_reads_the_fold_models_for_new_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut mean = stack(ridge(0.5));
    mean[0]["branch"]["msc"][1] = pls(2);
    let mut weighted = mean.clone();
    let mut best = mean.clone();
    mean[1] =
        json!({"merge": {"features": "all", "predictions": "all", "test_aggregation": "mean"}});
    weighted[0]["branch"]["snv"] = json!([{"class": SNV}, pls(1), pls(3)]);
    weighted[1] = json!({"merge": {"predictions": "all", "test_aggregation": "weighted_mean"}});
    let mut inside = best.clone();
    inside[0]["branch"]["snv"] = json!([{"class": SNV}, pls(1)]);
    best[0]["branch"] = json!({"inside": inside, "msc": [{"class": MSC}, pls(2)]});
    best[1] = json!({"merge": {"predictions": "all", "test_aggregation": "best_fold"}});
    // Three models with their scatter step in three folds, or the best fold of each branch.
    for (rule, dsl, folds) in [
        ("mean", mean, 3),
        ("weighted_mean", weighted, 3),
        ("best_fold", best, 1),
    ] {
        let name = format!("native.stack.new_rows.{rule}");
        let record = assert_anchor(&name, dsl, "native_spectra_40x28", QUERY);
        let states = &record["package"]["execution_bundle"]["refit_artifacts"];
        let states = states.as_array().unwrap();
        let of = |folds: bool| {
            let own = states.iter();
            let own = own.filter(|state| state.get("fold_id").is_some() == folds);
            own.map(|state| state["node_id"].as_str().unwrap().to_owned())
                .collect::<Vec<_>>()
        };
        let (by_fold, last) = (of(true), of(false));
        let nodes = by_fold.iter().collect::<BTreeSet<_>>();
        assert_eq!(
            nodes.len() + 1,
            last.len(),
            "{rule}: all but the final model"
        );
        for node in nodes {
            let count = by_fold.iter().filter(|own| *own == node).count();
            assert!(count >= folds, "{rule}: {node} has {count} fold models");
        }
    }
}

/// A ridge with an intercept does not change when its features are centred, so the same stack
/// with this step before its final model gives the same values, and reads the same fold models.
#[test]
fn the_steps_after_a_merge_read_the_fold_models_for_new_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let run_with = |rule: Option<&str>, centre: bool| {
        let mut dsl = stack(ridge(0.5));
        if let Some(rule) = rule {
            dsl[1] = json!({"merge": {"predictions": "all", "test_aggregation": rule}});
        }
        if centre {
            let step = json!({"class": SCALE, "params": {"with_std": false}});
            dsl.as_array_mut().unwrap().insert(2, step);
        }
        let record = run(dsl, &data).unwrap();
        let rows = held_out(&record).into_values().collect::<Vec<_>>();
        (rows, new_rows(&record, &data))
    };
    let (_, last) = run_with(None, true);
    for rule in ["mean", "weighted_mean", "best_fold"] {
        let (plain, centred) = (run_with(Some(rule), false), run_with(Some(rule), true));
        assert_rows(&plain.0, &centred.0);
        assert_rows(&plain.1, &centred.1);
        let apart = last.iter().zip(&centred.1).map(|(a, b)| (a - b).abs());
        assert!(apart.fold(0.0, f64::max) > 1e-4, "{rule}");
    }
}

/// The fold models keep their own parameters: `refit_params` changes the final branch models only,
/// which a stack with this rule does not read, and a search chooses for each fold.
#[test]
fn the_fold_models_of_a_stack_keep_their_parameters() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let mut plain = stack(ridge(0.5));
    plain[1] = json!({"merge": {"predictions": "all", "test_aggregation": "mean"}});
    let mut other_refit = plain.clone();
    other_refit[0]["branch"]["snv"][1]["refit_params"] = json!({"n_components": 1});
    let mut searched = plain.clone();
    searched[0]["branch"]["snv"][1]["finetune_params"] = json!({"n_trials": 3, "sampler": "grid",
        "approach": "single", "model_params": {"n_components": [1, 2, 3]}});
    let read = |dsl: Value| new_rows(&run(dsl, &data).unwrap(), &data);
    assert_rows(&read(plain), &read(other_refit));
    let record = run(searched, &data).unwrap();
    let searches = record["training_outcome"]["fold_searches"].as_array();
    let outer = searches.unwrap().iter().filter_map(|search| {
        let fold = search["fold_id"].as_str().unwrap_or("final");
        (!fold.contains("inner")).then(|| search["params"]["n_components"].clone())
    });
    // The three folds, then the final model. The values are those of scikit-learn.
    assert_eq!(outer.collect::<Vec<_>>(), [1, 3, 1, 3]);
    let expected = [
        1.0293759904397861,
        0.3188286469123708,
        0.4832121287972843,
        0.994076421008749,
    ];
    assert_rows(&new_rows(&record, &data), &expected);
}

/// The base and the learner of a residual model read these predictions too. The values are those
/// of scikit-learn, with the inner folds of the final fit and the mean of the fold models.
#[test]
fn a_residual_model_reads_the_fold_models_for_new_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let mut dsl = stack(json!({"residual": {
        "base": {"class": RIDGE, "params": {"alpha": 20.0, "scale_x": false}},
        "learner": {"class": RIDGE, "params": {"alpha": 1.0, "scale_x": false}}, "gate": false}}));
    dsl[1] = json!({"merge": {"predictions": "all", "test_aggregation": "mean"}});
    let expected = [
        1.11579639501508,
        0.34166901741257105,
        0.40027544487815647,
        1.0561440005271063,
    ];
    assert_rows(&new_rows(&run(dsl, &data).unwrap(), &data), &expected);
}

#[test]
fn each_final_model_of_a_recipe_has_its_rank() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let named = |size: u32, name: &str| {
        let mut step = pls(size);
        step["name"] = json!(name);
        step
    };
    let merge = json!({"predictions": [{"select": ["small", "large"]}]});
    let stack = json!([named(1, "small"), named(3, "large"), {"merge": merge}, ridge(0.5)]);
    let branches = json!({"alone": [named(2, "middle")], "stack": stack});
    let dsl = json!([{"class": SNV}, {"branch": branches}]);
    let name = "native.models.several_finals";
    let record = assert_anchor(name, dsl, "native_spectra_40x28", QUERY);
    let variants = &record["training_outcome"]["effective_plan"]["variants"];
    assert_eq!(variants.as_array().unwrap().len(), 2);
    let rows = record["results"]["predictions"].as_array().unwrap().iter();
    let scored = rows.filter(|row| row["fold_id"] == "avg" && row["partition"] == "val");
    let scored = scored.map(|row| row["model_name"].as_str().unwrap());
    let scored = scored.collect::<BTreeSet<_>>();
    assert!(
        scored.contains("middle") && scored.contains("ridge"),
        "{scored:?}"
    );
}

#[test]
fn classifiers_give_their_mean_and_one_model_for_each_group() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    for merge in ["proba_mean", "mean"] {
        let mut dsl = class_stack(classifier(LOGISTIC, 1), Value::Null);
        dsl.as_array_mut().unwrap().pop();
        dsl[1]["merge"] = json!(merge);
        let data = "native_spectra_text_classes";
        assert_anchor("native.merge.proba_mean", dsl, data, QUERY);
    }
    let steps = json!([classifier(LOGISTIC, 1)]);
    let branch = json!({"branch": {"by_metadata": "site", "steps": steps}});
    for dsl in [json!([branch]), json!([branch, {"merge": "concat"}])] {
        assert_anchor(
            "native.models.by_metadata.classes",
            dsl,
            "native_sites_40x28.classes",
            "native_sites_40x28.query",
        );
    }
}

/// The models of a mean give one probability for each class.
#[test]
fn a_mean_names_the_class_that_a_fold_cannot_learn() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    // The validation rows of one fold hold every row of the class.
    let data = few_low_rows(0);
    let mut dsl = class_stack(classifier(LOGISTIC, 1), Value::Null);
    dsl.as_array_mut().unwrap().pop();
    for merge in ["proba_mean", "mean"] {
        dsl[1]["merge"] = json!(merge);
        let error = run(dsl.clone(), &data).unwrap_err();
        assert!(
            error.contains("in the training part of every fold, and fold `fold:declared:"),
            "{error}"
        );
        assert!(
            error.contains("has no training row of class `low`"),
            "{error}"
        );
    }
}

/// Two ways to write the same fits.
#[test]
fn a_short_form_gives_the_values_of_the_long_one() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let residual = |learner: Value, options: Value| {
        let mut step = json!({"base": pls(1)["model"], "learner": learner["model"], "gate": false});
        let step_options = step.as_object_mut().unwrap();
        step_options.extend(options.as_object().unwrap().clone());
        json!([{"residual": step}])
    };
    let trained = |alpha: f64| {
        let mut step = ridge(0.5);
        step["train_params"] = json!({"alpha": alpha});
        stack(step)
    };
    let scale = json!({"class": SCALE});
    let snv = json!({"class": SNV});
    let merge = json!({"merge": "features"});
    let options = json!({"train_params": {"alpha": 4.0}});
    for (short, long) in [
        // A branch without steps gives the features that enter the branches.
        (
            json!([scale, {"branch": [[], [snv]]}, merge, ridge(0.5)]),
            json!([{"branch": [[scale], [scale, snv]]}, merge, ridge(0.5)]),
        ),
        // The same without a merge: one model for each branch.
        (
            json!([scale, {"branch": {"snv": [snv], "raw": []}}, ridge(0.5)]),
            json!([scale, {"branch": {"snv": [snv, ridge(0.5)], "raw": [ridge(0.5)]}}]),
        ),
        // The parameters of a fit win over those of the model, also in a model that reads others.
        (
            residual(ridge(1.0), options),
            residual(ridge(4.0), json!({})),
        ),
        (trained(9.0), stack(ridge(9.0))),
    ] {
        let data = spectra();
        let [short, long] = [short, long].map(|dsl| held_out(&run(dsl, &data).unwrap()));
        assert!(short.keys().eq(long.keys()));
        let [short, long] = [short, long].map(|rows| rows.into_values().collect::<Vec<_>>());
        assert_rows(&short, &long);
    }
    // A ridge follows the scale of its target, so the steps on it change nothing.
    let model = json!({"model": {"class": "n4m:models.regularized.ridge",
        "params": {"alpha": 1.0, "scale_x": false}}});
    let steps = json!([scale, {"y_processing": scale}, model]);
    assert_anchor(
        "native.models.by_metadata",
        json!([{"branch": {"by_metadata": "site", "steps": steps}}, {"merge": "concat"}]),
        "native_sites_40x28",
        "native_sites_40x28.query",
    );
}

#[test]
fn stacks_that_cannot_run_are_refused_before_any_fit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = spectra();
    let refused = |dsl: Value, text: &str| {
        let error = run(dsl, &data).unwrap_err();
        assert!(error.contains(text), "expected `{text}` in: {error}");
    };
    let plain = stack(pls(2));
    let mut open = plain.clone();
    open.as_array_mut().unwrap().pop();
    refused(open, "write one model after this merge, or `merge: mean`");
    // A model after the mean reads the mean.
    let after = |merge: Value| {
        let mut steps = average(merge);
        steps.as_array_mut().unwrap().push(ridge(0.5));
        held_out(&run(steps, &data).unwrap())
    };
    let chosen = after(json!({"predictions": [{"aggregate": "mean"}]}));
    assert_eq!(after(json!("mean")), chosen);
    let weighted = average(json!("weighted_mean"));
    refused(
        weighted,
        "write `mean`, or a model after `merge: predictions`",
    );

    let mut one_row = data.clone();
    for row in 0..40 {
        one_row["fold_ids"][row] = match row {
            0 => json!("b"),
            _ if data["fold_ids"][row].is_null() => Value::Null,
            _ => json!("a"),
        };
    }
    let error = run(plain, &one_row).unwrap_err();
    let text =
        "a stack makes two inner folds, and fold `fold:declared:0` has only one training row";
    assert!(error.contains(text), "{error}");
}

const LOGISTIC: &str = "n4m:models.classification.pls_logistic";
const QDA: &str = "n4m:models.classification.pls_qda";
const LDA: &str = "n4m:models.classification.pls_lda";

fn classifier(class: &str, n_components: u32) -> Value {
    json!({"model": {"class": class, "params": {"n_components": n_components}}})
}

/// SNV and `first`, MSC and PLS-logistic with two components, and `last` on the
/// probabilities of both.
fn class_stack(first: Value, last: Value) -> Value {
    json!([
        {"branch": {"snv": [{"class": SNV}, first],
            "msc": [{"class": MSC}, classifier(LOGISTIC, 2)]}},
        {"merge": "predictions"},
        last,
    ])
}

#[test]
fn a_merge_keeps_the_best_classifier_by_a_metric_of_its_probabilities() {
    let data = graded(two);
    let models = [classifier(LOGISTIC, 1), classifier(LOGISTIC, 3)];
    let stack = |branch: Value, selector: Value| {
        let steps = json!([{"branch": [branch, [classifier(LOGISTIC, 2)]]},
            {"merge": {"predictions": [selector, {"branch": 1}]}}, classifier(LOGISTIC, 1)]);
        run(steps, &data).unwrap()
    };
    let alone = |model: &Value| held_out(&stack(json!([model]), json!({"branch": 0})));
    let alone = models.each_ref().map(alone);
    for metric in ["roc_auc", "log_loss"] {
        let best = json!({"branch": 0, "select": "best", "metric": metric});
        assert!(
            alone.contains(&held_out(&stack(json!(models), best))),
            "{metric}"
        );
    }
    // With two candidates in each branch, every fold scores all four, including
    // the one discarded by the first branch before the probability mean.
    for (metric, key) in [("f1", "f1"), ("auc", "roc_auc"), ("log_loss", "log_loss")] {
        let steps = json!([{"branch": [models, [classifier(LOGISTIC, 1), classifier(LOGISTIC, 2)]]},
            {"merge":{"predictions":[
                {"branch": 0, "select": "best", "metric": metric, "aggregate": "proba_mean"},
                {"branch": 1, "aggregate": "proba_mean"}]}}, classifier(LOGISTIC, 1)]);
        let record = run(steps, &data).unwrap();
        let rows = crate::results(
            &record["results"],
            &json!({"name": "query", "filters": {"partition": "val"}}),
        )
        .unwrap();
        assert!(rows.iter().any(|r| r["fold_id"] == "avg"
            && r["branch_name"].is_null()
            && r["val_score"].as_f64().unwrap().is_finite()));
        for fold in ["fold0", "fold1", "fold2"] {
            let base = rows
                .iter()
                .filter(|r| r["fold_id"] == fold && !r["branch_name"].is_null());
            assert_eq!(base.clone().count(), 4);
            for row in base {
                assert!(row["scores"]["val"][key].as_f64().unwrap().is_finite());
            }
        }
    }
}

/// The rows of `spectra` in the same folds with three classes, under other names.
fn graded(name: impl Fn(&str) -> &'static str) -> Value {
    let path = "../../../conformance/scenarios/data/native_spectra_text_classes.json";
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    let mut data: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    for class in data["dataset"]["y"]["values"].as_array_mut().unwrap() {
        *class = json!(name(class.as_str().unwrap()));
    }
    data
}

fn three(name: &str) -> &'static str {
    ["high", "low", "medium"]
        .into_iter()
        .find(|known| *known == name)
        .unwrap()
}

fn two(name: &str) -> &'static str {
    if name == "high" {
        "rich"
    } else {
        "poor"
    }
}

/// The balanced accuracy of the held-out labels, and the sum of the probability of the
/// true class of each row.
fn class_scores(record: &Value, data: &Value) -> (f64, f64) {
    let outcome = &record["training_outcome"];
    let output = &outcome["outputs"][0]["binding"];
    let names: Vec<String> = serde_json::from_value(output["class_labels"][0].clone()).unwrap();
    let truth = self::names(data)
        .into_iter()
        .zip(data["dataset"]["y"]["values"].as_array().unwrap());
    let truth = truth.collect::<BTreeMap<_, _>>();
    let truth = |id: &str| names.iter().position(|name| truth[id] == name).unwrap();
    let mut counts = vec![(0.0, 0.0); names.len()];
    for (id, label) in held_out(record) {
        let class = truth(&id);
        counts[class].0 += f64::from(label == class as f64);
        counts[class].1 += 1.0;
    }
    let shares = counts.iter().map(|(right, all)| right / all).sum::<f64>();
    let mut blocks = outcome["oof_averages"].as_array().unwrap().iter();
    let block = blocks.find(|block| {
        let block = &block["predictions"];
        block["fold_id"] == "avg" && block["producer_node"] == output["node_id"]
    });
    let block = &block.unwrap()["classification_probabilities"];
    let ids: Vec<String> = serde_json::from_value(block["sample_ids"].clone()).unwrap();
    let values: Vec<Vec<f64>> = serde_json::from_value(block["values"].clone()).unwrap();
    let own = ids.iter().zip(&values).map(|(id, row)| row[truth(id)]);
    (shares / names.len() as f64, own.sum())
}

/// The names and the probabilities of the classes for the four test rows.
fn new_classes(record: &Value, data: &Value) -> (Vec<String>, Vec<Vec<f64>>) {
    let partition = data["dataset"]["partitions"]["values"].as_array().unwrap();
    let rows = (0..40).filter(|row| partition[*row] == "test");
    let rows = rows.collect::<Vec<_>>();
    let pick = |values: &Value| rows.iter().map(|row| values[*row].clone()).collect();
    let ids: Vec<Value> = pick(&data["dataset"]["sample_ids"]);
    let x: Vec<Value> = pick(&data["dataset"]["sources"][0]["array"]["values"]);
    let stored = crate::native_pipeline_contract::read_pipeline(&record.to_string()).unwrap();
    let request = json!({"model": stored, "sample_ids": ids, "x": x});
    let replay = crate::pipeline_workflow::predict(&request, &library(), "classes-replay").unwrap();
    let labels = serde_json::from_value(replay["labels"].clone()).unwrap();
    let block = &replay["classification_probabilities"][0]["values"];
    (
        labels,
        serde_json::from_value(block.clone()).unwrap_or_default(),
    )
}

/// The values of StackingClassifier(stack_method="predict_proba", cv=<the three folds>) for
/// the test rows, and of the same estimators by hand for the held-out rows. The PLS-QDA of
/// Methods divides a covariance by n - 1, and so does the reference; scikit-learn by n. A final model
/// that learns from rows which its branches trained on gives (0.888500388500, 28.1245933977)
/// for the first stack.
#[test]
fn a_stack_of_classifiers_gives_the_values_of_scikit_learn() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (three, two) = (graded(three), graded(two));
    let names = ["high", "low", "medium", "high"];
    for (data, last, (score, own), first, labels) in [
        (
            &three,
            classifier(LOGISTIC, 2),
            (0.805167055167, 26.8752858178),
            vec![0.923701925, 0.0, 0.076298075],
            names,
        ),
        (
            &three,
            classifier(QDA, 1),
            (0.749611499611, 24.0152748226),
            vec![0.992746550, 0.0, 0.007253450],
            names,
        ),
        (
            &two,
            classifier(LOGISTIC, 1),
            (0.901337792642, 30.7657435020),
            vec![0.046374756, 0.953625244],
            ["rich", "poor", "poor", "rich"],
        ),
    ] {
        let dsl = class_stack(classifier(QDA, 1), last);
        let record = run(dsl.clone(), data).unwrap();
        let (left, right) = class_scores(&record, data);
        assert_near(left, score);
        assert_near(right, own);
        // Export, load, predict, and a full training again.
        let new = new_classes(&record, data);
        assert_eq!(new.0, labels);
        assert_eq!(new.1.len(), 4);
        assert_rows(&new.1[0], &first);
        let again = json!({"dataset": data, "pipeline": record["config"]["pipeline"]});
        let again = crate::pipeline_workflow::run(&again, "spectra", &library(), "classes-retrain")
            .unwrap();
        assert_eq!(held_out(&again), held_out(&record));
        assert_eq!(new_classes(&again, data), new);
    }
    // PLS-LDA has labels only. It can end a stack, and it cannot be a branch model.
    let last = class_stack(classifier(QDA, 1), classifier(LDA, 2));
    let record = run(last, &three).unwrap();
    let names_of = held_out(&record);
    assert_eq!(names_of.len(), 36);
    assert_eq!(new_classes(&record, &three).0, names);
    let dsl = class_stack(classifier(LDA, 1), classifier(LOGISTIC, 2));
    let error = run(dsl, &three).unwrap_err();
    let text = "`models.classification.pls_lda` gives no class probabilities; a stack or a mean of classifiers needs them";
    assert!(error.contains(text), "{error}");
}

/// Discriminant models read the classes in any order. The new names sort the other way.
#[test]
fn other_names_of_the_classes_give_the_same_stack_of_classifiers() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let other = |name: &str| match name {
        "high" => "C",
        "medium" => "B",
        _ => "A",
    };
    let (data, renamed) = (graded(three), graded(other));
    let dsl = class_stack(classifier(QDA, 1), classifier(QDA, 1));
    let dsl = {
        let mut dsl = dsl;
        dsl[0]["branch"]["msc"][1] = classifier(QDA, 1);
        dsl
    };
    let runs = [&data, &renamed].map(|data| run(dsl.clone(), data).unwrap());
    let codes = held_out(&runs[0]);
    // high 0, low 1, medium 2; then A 0 (low), B 1 (medium), C 2 (high).
    for (id, code) in held_out(&runs[1]) {
        assert_eq!([1.0, 2.0, 0.0][code as usize], codes[&id], "{id}");
    }
    let (first, second) = (
        class_scores(&runs[0], &data),
        class_scores(&runs[1], &renamed),
    );
    assert_near(first.0, second.0);
    assert_near(first.1, second.1);
    let names = new_classes(&runs[0], &data).0;
    let names = names.iter().map(|name| other(name)).collect::<Vec<_>>();
    assert_eq!(new_classes(&runs[1], &renamed).0, names);
}

/// Three classes, with `count` rows of the class `low` for the training of the fold `a`.
fn few_low_rows(count: usize) -> Value {
    let mut data = graded(three);
    let mut kept = 0;
    for row in 0..40 {
        let fold = data["fold_ids"][row].clone();
        if data["dataset"]["y"]["values"][row] == "low" && !fold.is_null() && fold != "a" {
            if kept == count {
                data["fold_ids"][row] = json!("a");
            } else {
                kept += 1;
            }
        }
    }
    data
}

/// Groups of neighbouring names. Inner folds that cut the groups of three rows give
/// (0.769230769231, 28.8611048817).
#[test]
fn a_stack_of_classifiers_keeps_groups_whole_and_every_class_in_each_fit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let grouped = |mut data: Value, size: usize| {
        let plots = names(&data).into_iter().map(|name| {
            let number = name.strip_prefix("nir-").unwrap().parse::<usize>().unwrap();
            format!("plot{:02}", number / size)
        });
        let plots = plots.collect::<Vec<_>>();
        let known = plots.iter().collect::<BTreeSet<_>>();
        let known = known.into_iter().collect::<Vec<_>>();
        for (row, plot) in plots.iter().enumerate() {
            let fold = known.iter().position(|one| *one == plot).unwrap() % 3;
            if !data["fold_ids"][row].is_null() {
                data["fold_ids"][row] = json!(["a", "b", "c"][fold]);
            }
        }
        data["dataset"]["groups"] =
            json!({"dtype": "<U6", "shape": [plots.len()], "values": plots});
        data
    };
    let dsl = class_stack(classifier(LOGISTIC, 1), classifier(LOGISTIC, 1));
    let data = grouped(graded(two), 3);
    let (score, own) = class_scores(&run(dsl.clone(), &data).unwrap(), &data);
    assert_near(score, 0.956521739130);
    assert_near(own, 32.0537405656);

    let error = run(dsl.clone(), &grouped(graded(three), 2)).unwrap_err();
    let text = "a stack makes two inner folds, and fold `fold:declared:";
    assert!(error.contains(text), "{error}");
    assert!(error.contains("group of class `"), "{error}");
    let few = few_low_rows(1);
    let error = run(dsl.clone(), &few).unwrap_err();
    let text = "has only one training row of class `low`";
    assert!(error.contains(text), "{error}");
    // A training row without a class takes no part in the run.
    let mut unknown = graded(three);
    let row = (0..40).find(|row| !unknown["fold_ids"][*row].is_null());
    let known = (0..40).map(|one| Some(one) != row).collect::<Vec<_>>();
    unknown["dataset"]["target_mask"] = json!({"dtype": "bool", "shape": [40], "values": known});
    let model = run(dsl, &unknown).unwrap();
    let told = &model["training_outcome"]["warnings"];
    assert!(told.to_string().contains("1 without a target"), "{told}");
}

/// Two models in one choice, in a branch and at the end, each with the rows of its own run.
#[test]
fn a_choice_makes_one_stack_of_classifiers_for_each_value() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = graded(three);
    for (path, models) in [
        ("first", [classifier(QDA, 1), classifier(LOGISTIC, 1)]),
        ("last", [classifier(QDA, 1), classifier(LOGISTIC, 2)]),
    ] {
        let dsl = |model: Value| match path {
            "first" => class_stack(model, classifier(LOGISTIC, 2)),
            _ => class_stack(classifier(QDA, 1), model),
        };
        let alone = models.each_ref().map(|model| {
            let record = run(dsl(model.clone()), &data).unwrap();
            (class_scores(&record, &data).0, held_out(&record))
        });
        let record = run(dsl(json!({"_or_": models})), &data).unwrap();
        let best = usize::from(alone[1].0 > alone[0].0);
        assert_eq!(selected(&record), best, "{path}");
        assert_eq!(held_out(&record), alone[best].1);
    }
}

/// A stack as the first branch of another one, by hand with scikit-learn. A stack whose
/// models see the rows that the next one learns from gives (0.939799331104, 33.9779659313)
/// for the classes.
#[test]
fn a_stack_in_a_branch_gives_the_values_of_the_hand_version() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = graded(two);
    let nested = |inner: Value, model: Value, last: Value| {
        json!([{"branch": {"both": inner, "msc": [{"class": MSC}, model]}},
            {"merge": "predictions"}, last])
    };
    let last = || classifier(LOGISTIC, 1);
    let dsl = nested(class_stack(last(), last()), last(), last());
    let record = run(dsl.clone(), &data).unwrap();
    let (score, own) = class_scores(&record, &data);
    assert_near(score, 0.901337792642);
    assert_near(own, 29.5292614242);
    let new = new_classes(&record, &data);
    assert_rows(&new.1[0], &[0.009963877, 0.990036123]);
    assert_rows(&new.1[3], &[0.011469481, 0.988530519]);
    let again = json!({"dataset": data, "pipeline": record["config"]["pipeline"]});
    let again =
        crate::pipeline_workflow::run(&again, "spectra", &library(), "nested-retrain").unwrap();
    assert_eq!(new_classes(&again, &data), new);
    // Three rows of a class are enough for one level and too few for two.
    let few = few_low_rows(3);
    run(class_stack(last(), last()), &few).unwrap();
    let refused = run(dsl, &few).unwrap_err();
    let text = "has only one training row of class `low`";
    assert!(refused.contains(text), "{refused}");

    // On numbers, such a leak gives 0.327029720040.
    let data = spectra();
    let mut inner = stack(ridge(0.5));
    inner[0]["branch"] = json!({"snv": [{"class": SNV}, pls(1)], "msc": [{"class": MSC}, pls(2)]});
    let record = run(nested(inner, pls(2), ridge(0.5)), &data).unwrap();
    assert_near(error(&held_out(&record), &data), 0.233158756318);
    let expected = [1.031378658, 0.261884455, 0.454138824, 0.99938087];
    assert_rows(&new_rows(&record, &data), &expected);
}

#[test]
fn a_choice_of_stacks_keeps_the_models_in_order() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let path = "../../../conformance/scenarios/native.stack.choice.yaml";
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    let scenario: Value = serde_yaml::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let steps = &scenario["recipe"]["dsl"];
    let choices = &steps[1]["_or_"];
    let (light, strong) = (&choices[0][1], &choices[1][1]);
    let shared = json!([steps[0], {"merge":"predictions"}, {"_or_":[[light],[strong]]}]);
    let data = spectra();
    let scores = |steps: &Value| {
        let record = run(steps.clone(), &data).unwrap();
        let variants = &record["training_outcome"]["effective_plan"]["variants"];
        assert_eq!(variants.as_array().unwrap().len(), 2);
        let rows = record["results"]["predictions"].as_array().unwrap().iter();
        let avg = rows.filter(|r| r["fold_id"] == "avg" && r["partition"] == "val");
        avg.map(|r| (r["model_name"].clone(), r["val_score"].as_f64().unwrap()))
            .collect::<Vec<_>>()
    };
    let expected = scores(steps);
    assert_eq!(expected[2].0, "light");
    assert_eq!(expected[5].0, "strong");
    assert_eq!(scores(&shared), expected);

    // Without an explicit branch, a stack reads all earlier models.
    let short = json!([pls(2), ridge(5.), steps[1]]);
    let plain = json!([{"branch":[[pls(2)],[ridge(5.)]]}, {"merge":"predictions"},
        {"model":{"_or_":[light["model"],strong["model"]]}}]);
    assert_eq!(
        held_out(&run(short, &data).unwrap()),
        held_out(&run(plain, &data).unwrap())
    );
}

#[test]
fn picking_two_models_keeps_each_prediction_merge() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let branch = stack(ridge(1.))[0].clone();
    let merge = json!({"merge":"predictions"});
    let residual =
        json!({"residual":{"base":ridge(2.)["model"],"learner":ridge(0.4)["model"],"gate":false}});
    let before = vec![branch.clone(), merge.clone()];
    let choices = [residual, ridge(1.)].map(|step| vec![branch.clone(), merge.clone(), step]);
    let (mut steps, choices) =
        crate::generation::choice_steps(before, choices.into(), Value::eq, |step| {
            serde_json::to_value(&step["merge"])
        })
        .unwrap();
    steps.push(json!({"_or_":choices,"pick":2}));
    let error = run(json!(steps), &spectra()).unwrap_err();
    assert!(
        error.contains("a stack cannot read a residual model"),
        "{error}"
    );
}
