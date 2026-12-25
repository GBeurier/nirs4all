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

fn truth(data: &Value) -> Named {
    let y: Vec<f64> = serde_json::from_value(data["dataset"]["y"]["values"].clone()).unwrap();
    names(data).into_iter().zip(y).collect()
}

/// The held-out predictions of the output of the selected variant.
fn held_out(record: &Value) -> Named {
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
    let stored =
        crate::native_pipeline_contract::parse_native_pipeline_record(&record.to_string()).unwrap();
    let request = json!({"model": stored, "sample_ids": ids, "x": x});
    let replay = predict_pipeline(&request, &library(), "stack-replay").unwrap();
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
        let rows = held_out(&record);
        assert_eq!(rows.len(), 36);
        assert_near(error(&rows, &data), 0.876060831528);
        assert_rows(&new_rows(&record, &data), &expected);
        let again = json!({"dataset": data, "pipeline": record["config"]["pipeline"]});
        let again = run_pipeline(&again, "spectra", &library(), "mean-retrain").unwrap();
        assert_eq!(held_out(&again), rows);
        assert_eq!(new_rows(&again, &data), new_rows(&record, &data));
        // The file needs the fitted model of each branch.
        let mut cut = record;
        let states = &mut cut["package"]["execution_bundle"]["refit_artifacts"];
        states.as_array_mut().unwrap().pop();
        let cut = crate::native_pipeline_contract::parse_native_pipeline_record(&cut.to_string());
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
    let again = run_pipeline(&again, "spectra", &library(), "stack-retrain").unwrap();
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
    let other = run_pipeline(&other, "spectra", &library(), "stack-other").unwrap();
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
        test["dataset"]["sources"][0]["array"]["values"][row] = json!(vec![9.0; 28]);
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
    let mut all = plain.clone();
    all[1] = json!({"merge": "all"});
    refused(all, "`merge: all` does not run yet");
    let mut after = average(json!("mean"));
    after.as_array_mut().unwrap().push(pls(2));
    refused(after, "the mean of the branches ends a recipe");
    let weighted = average(json!("weighted_mean"));
    refused(
        weighted,
        "write `mean`, or a model after `merge: predictions`",
    );
    let mut step = plain.clone();
    step.as_array_mut()
        .unwrap()
        .insert(2, json!({"class": SCALE}));
    refused(step, "the final model reads the predictions directly");
    let mut searched = plain.clone();
    searched[2]["model"]["finetune_params"] = json!({"n_trials": 2,
        "model_params": {"n_components": [1, 2]}});
    refused(searched, "finetune_params");
    let mut residual = plain.clone();
    residual[2] = json!({"residual": {"base": pls(1)["model"], "learner": pls(1)["model"]}});
    refused(residual, "residual");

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
