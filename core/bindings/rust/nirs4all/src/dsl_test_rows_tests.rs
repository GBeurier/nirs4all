//! Rows that have no target.
use super::*;
use crate::run_store::tests::{data, ridges, run, TEST};
use crate::test_results::{line_score, numbers};

/// The dataset without the target of these rows.
fn without_target(rows: &[usize]) -> Value {
    without_target_in(data(), rows)
}

fn without_target_in(mut data: Value, rows: &[usize]) -> Value {
    let y = data["dataset"]["y"].clone();
    let shape = &y["shape"];
    let known = (0..12).map(|row| !rows.contains(&row));
    let known: Vec<_> = known
        .map(|known| {
            if shape.as_array().unwrap().len() == 1 {
                json!(known)
            } else {
                json!([known])
            }
        })
        .collect();
    data["dataset"]["target_mask"] = json!({"dtype": "bool", "shape": shape, "values": known});
    for row in rows {
        data["dataset"]["y"]["values"][*row] = if shape.as_array().unwrap().len() == 1 {
            Value::Null
        } else {
            json!([null])
        };
    }
    data
}

fn tested(run: &Run) -> Vec<Value> {
    run.lines(json!({"partition": "test"}))
}

/// What each fit and each mean of the folds gives for the test rows.
fn predicted(run: &Run) -> Vec<Value> {
    let lines = tested(run).into_iter();
    lines.map(|line| line["predicted"].clone()).collect()
}

#[test]
fn a_test_row_without_a_target_is_predicted_and_not_scored() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (all, some) = (run(ridges(), &data()), run(ridges(), &without_target(&[5])));
    let (whole, lines) = (tested(&all), tested(&some));
    // Both variants: three folds and their two means. The chosen one has its refit too.
    assert_eq!((whole.len(), lines.len()), (11, 11));
    for (all, line) in whole.iter().zip(&lines) {
        assert_eq!(
            (&all["model"], &all["fold"]),
            (&line["model"], &line["fold"])
        );
        assert_eq!(line["places"], json!(TEST));
        let measured = numbers(&all["measured"]);
        assert_eq!(line["measured"], json!([measured[0], null, measured[2]]));
        if line["fold"] != "weighted_average" {
            assert_eq!(line["predicted"], all["predicted"]);
        }
        let predicted = numbers(&line["predicted"]);
        let score = [0, 2].map(|row| (measured[row] - predicted[row]).powi(2));
        let score = (score.iter().sum::<f64>() / 2.0).sqrt();
        let found = line_score(some.store(), line, "rmse").unwrap();
        assert!((found - score).abs() < 1e-12, "{found} {score}");
    }
    let warnings = some.store().run.warnings.join("\n");
    assert!(
        warnings.contains("1 of 3 test rows have a target without a value"),
        "{warnings}"
    );
}

/// A target without a value in the test rows has no score there, so neither have both together.
/// The other one has its own.
#[test]
fn a_target_that_no_test_row_has_leaves_the_score_of_the_other() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let first = data["dataset"]["y"]["values"].as_array().unwrap().clone();
    let first = first.iter().map(|cell| cell.get(0).unwrap_or(cell).clone());
    let y = first.map(|cell| json!([cell, cell])).collect::<Vec<_>>();
    data["dataset"]["y"] = json!({"dtype": "float64", "shape": [12, 2], "values": y});
    let known = (0..12).map(|row| json!([true, !TEST.contains(&row)]));
    let mask = json!({"dtype": "bool", "shape": [12, 2], "values": known.collect::<Vec<_>>()});
    let both = run(ridges(), &data);
    data["dataset"]["target_mask"] = mask;
    let one = run(ridges(), &data);
    assert_eq!(tested(&one).len(), tested(&both).len());
    let score = |run: &Run, model: u32, target: Option<usize>, name: &str| {
        let mut select = vec![json!({"op": "get", "models": [model]})];
        if let Some(target) = target {
            let target = &run.store().samples.targets[target].name;
            select.push(json!({"op": "score_on", "target": target}));
        }
        let what = json!({"what": "score", "score": name});
        run.ask(json!(select), what).unwrap().record
    };
    let chosen = one.store().selection.as_ref().unwrap().chosen.unwrap();
    let means = ["test_mean", "test_average", "test_weighted_average"];
    let means = means.map(|name| [(0, name), (1, name)]);
    for (model, partition) in means.into_iter().flatten().chain([(chosen, "test")]) {
        let name = format!("{partition}.rmse");
        // The two targets are equal, so the mean of both scores is the score of one.
        let expected = score(&both, model, None, &name)["value"].as_f64().unwrap();
        let found = score(&one, model, Some(0), &name)["value"]
            .as_f64()
            .unwrap();
        assert!(
            (found - expected).abs() < 1e-12,
            "{name}: {found} {expected}"
        );
        for target in [None, Some(1)] {
            let none = score(&one, model, target, &name);
            assert!(
                none["value"].is_null() && none["reason"].is_string(),
                "{none}"
            );
        }
    }
}

/// Two classes, which the first feature separates.
fn classes(hidden: &[usize]) -> Value {
    let mut data = data();
    data["dataset"]["task_type"] = json!("classification");
    data["dataset"]["y"]["dtype"] = json!("int64");
    for row in 0..12 {
        let class = json!(3 + (row / 2) % 2);
        data["dataset"]["y"]["values"][row] = class;
    }
    without_target_in(data, hidden)
}

#[test]
fn a_test_row_without_a_class_is_predicted_and_not_scored() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let model = json!([{"model": {"class": "n4m:models.classification.pls_lda"}}]);
    let whole = run(model.clone(), &classes(&[]));
    assert!(whole.score("cv.balanced_accuracy").is_finite());
    let refit = |run: &Run| run.line(json!({"partition": "test", "fold": "refit"}));
    for hidden in [vec![5], TEST.to_vec()] {
        let record = run(model.clone(), &classes(&hidden));
        let last = refit(&record);
        assert_eq!(last["predicted"], refit(&whole)["predicted"]);
        let unmeasured = last["measured"].as_array().unwrap().iter();
        let unmeasured = unmeasured.map(Value::is_null).collect::<Vec<_>>();
        assert_eq!(unmeasured, TEST.map(|row| hidden.contains(&row)));
        let score = line_score(record.store(), &last, "accuracy");
        assert_eq!(score.is_err(), hidden.len() == 3, "{score:?}");
    }
}

#[test]
fn test_rows_without_any_target_are_predicted_without_a_score() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (all, none) = (
        run(ridges(), &data()),
        run(ridges(), &without_target(&TEST)),
    );
    let fits = |run: &Run| {
        let mut lines = tested(run);
        lines.retain(|line| line["fold"] != "weighted_average");
        lines
    };
    let (whole, lines) = (fits(&all), fits(&none));
    // The three folds of both variants, their mean, and the final model.
    assert_eq!((whole.len(), lines.len()), (9, 9));
    for (all, line) in whole.iter().zip(&lines) {
        assert_eq!(
            (&all["model"], &all["fold"]),
            (&line["model"], &line["fold"])
        );
        assert_eq!(line["predicted"], all["predicted"]);
        assert_eq!(line["measured"], json!([null, null, null]));
        assert!(line_score(none.store(), line, "rmse").is_err());
    }
}

#[test]
fn a_file_without_a_target_says_how_to_name_it() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("all.csv");
    std::fs::write(
        &path,
        "1000;protein;1010\n1;5;2\n2;7;3\n3;9;4\n4;11;5\n5;13;6\n",
    )
    .unwrap();
    let (data, _) = crate::dataset_read::read_dataset(json!({"input":path})).unwrap();
    let mut record = data.item();
    record["pipeline"] = json!({"schema":"dag-ml.pipeline-dsl.v1","dsl":[
        {"split":"kfold","n_splits":5},{"model":{"class":RIDGE}}
    ]});
    let error = crate::test_results::run(&record, "", &library(), "run:unnamed")
        .unwrap_err()
        .to_string();
    assert!(error.contains("target_column"), "{error}");
}

/// A splitter places the rows that have a target. The run equals the one without the others.
#[test]
fn a_training_row_without_a_target_is_in_no_fold_of_a_splitter() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    let mut steps = ridges();
    let split = json!({"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 3}}});
    steps.as_array_mut().unwrap().insert(0, split);
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps});
    let fit = |data: &Value| {
        let record = json!({"dataset": data, "pipeline": recipe});
        crate::test_results::run(&record, "spectra", library.as_ref(), "run:unmeasured")
    };
    let mut fewer = data();
    fewer["dataset"]["partitions"]["dtype"] = json!("<U7");
    for row in [0, 7] {
        fewer["dataset"]["partitions"]["values"][row] = json!("predict");
    }
    let (some, expected) = (fit(&without_target(&[0, 7])).unwrap(), fit(&fewer).unwrap());
    assert_eq!(
        some["training_outcome"]["oof_averages"],
        expected["training_outcome"]["oof_averages"]
    );
    assert!(!predicted(&some).is_empty());
    assert_eq!(predicted(&some), predicted(&expected));
    let told = some["training_outcome"]["warnings"].to_string();
    let text = "2 of 9 training rows take no part in the run: 2 without a target";
    assert!(told.contains(text), "{told}");
    let none = Vec::from_iter((0..12).filter(|row| !TEST.contains(row)));
    let refused = fit(&without_target(&none)).unwrap_err().to_string();
    assert!(refused.contains("target"), "{refused}");
}

#[test]
fn successive_models_share_the_measured_rows_of_a_fold_file() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("folds.json");
    let folds = json!([
        {"train":[0,1,2,3,4,5],"val":[6,7,8,9,10,11]},
        {"train":[6,7,8,9,10,11],"val":[0,1,2,3,4,5]}
    ]);
    std::fs::write(&file, folds.to_string()).unwrap();
    let steps = json!([
        {"split": file},
        {"model": {"class": PLS, "params": {"n_components": 3}}},
        {"model": {"class": RIDGE}}
    ]);
    let data = without_target_in(dense_training_record(), &[3, 10]);
    let result = super::run(steps, &data).unwrap();
    let held = result.lines(json!({"partition": "cv", "fold": "folds"}));
    let held = held.iter().map(|line| &line["places"]);
    let measured = json!([0, 1, 2, 4, 5, 6, 7, 8, 9, 11]);
    assert_eq!(held.collect::<Vec<_>>(), [&measured, &measured]);
}

/// A model of two targets learns from the rows that have both. The run equals the one without the
/// other rows, and says it.
#[test]
fn a_training_row_with_one_of_two_targets_takes_no_part() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    let mut data = data();
    let y = data["dataset"]["y"]["values"].as_array().unwrap().iter();
    let y = Vec::from_iter(y.map(|cell| cell.get(0).unwrap_or(cell).as_f64().unwrap()));
    let mut both = Vec::from_iter(y.iter().map(|value| json!([value, 2.0 * value])));
    both[0][1] = Value::Null;
    let known = Vec::from_iter((0..12).map(|row| [true, row != 0]));
    data["dataset"]["y"] = json!({"dtype": "float64", "shape": [12, 2], "values": both});
    data["dataset"]["target_mask"] = json!({"dtype": "bool", "shape": [12, 2], "values": known});
    let fit = |data: &Value| {
        let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": ridges()});
        let record = json!({"dataset": data, "pipeline": recipe});
        crate::test_results::run(&record, "spectra", library.as_ref(), "run:partial").unwrap()
    };
    let some = fit(&data);
    let told = some["training_outcome"]["warnings"].to_string();
    let text =
        "1 of 9 training rows take no part in the run: 1 without a value for one of the targets";
    assert!(told.contains(text), "{told}");
    data["dataset"]["partitions"]["dtype"] = json!("<U7");
    data["dataset"]["partitions"]["values"][0] = json!("predict");
    let fewer = fit(&data);
    for field in ["oof_averages", "ensemble_averages"] {
        assert_eq!(
            some["training_outcome"][field],
            fewer["training_outcome"][field]
        );
    }
    assert!(!predicted(&some).is_empty());
    assert_eq!(predicted(&some), predicted(&fewer));
}

/// No model can predict a class that it never saw, and the test score says nothing of it.
#[test]
fn a_class_that_only_test_rows_have_is_named() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let model = json!([{"model": {"class": "n4m:models.classification.pls_lda"}}]);
    let warnings = |data: &Value| {
        let record = run(model.clone(), data);
        record["training_outcome"]["warnings"].to_string()
    };
    let mut data = classes(&[]);
    let said = "which no training row has";
    assert!(!warnings(&data).contains(said));
    let partitions = data["dataset"]["partitions"]["values"].clone();
    let tests = (0..12).filter(|row| partitions[*row] == "test");
    let tests = tests.collect::<Vec<_>>();
    for row in &tests[..2] {
        data["dataset"]["y"]["values"][*row] = json!(9);
    }
    let told = warnings(&data);
    assert!(
        told.contains("2 test rows have the class `9` of `"),
        "{told}"
    );
    assert_eq!(told.matches(said).count(), 1, "{told}");
}
