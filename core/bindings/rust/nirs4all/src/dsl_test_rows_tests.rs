//! Rows that have no target.
use super::*;
use crate::run_result::tests::{data, numbers, ridges, run, stored, TEST};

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

fn test_rows(record: &Value) -> Vec<Value> {
    let rows = record["results"]["predictions"].as_array().unwrap().iter();
    rows.filter(|row| row["partition"] == "test")
        .cloned()
        .collect()
}

#[test]
fn a_test_row_without_a_target_is_predicted_and_not_scored() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (all, some) = (run(ridges(), &data()), run(ridges(), &without_target(&[5])));
    let (all, some_rows) = (test_rows(&all), test_rows(&some));
    assert_eq!(all.len(), some_rows.len());
    assert!(!all.is_empty());
    for (all, some) in all.iter().zip(&some_rows) {
        assert_eq!(all["fold_id"], some["fold_id"]);
        assert_eq!(some["sample_indices"], json!(TEST));
        assert_eq!(some["y_true_mask"], json!([true, false, true]));
        if some["fold_id"] != "w_avg" {
            assert_eq!(some["y_pred"], all["y_pred"]);
        }
        let (truth, predicted) = (numbers(&all["y_true"]), numbers(&some["y_pred"]));
        let score = [0, 2].map(|row| (truth[row] - predicted[row]).powi(2));
        let score = (score.iter().sum::<f64>() / 2.0).sqrt();
        assert!((some["test_score"].as_f64().unwrap() - score).abs() < 1e-12);
    }
    let warnings = some["results"]["manifest"]["run"]["warnings"].to_string();
    assert!(
        warnings.contains("1 of 3 test rows have a target without a value"),
        "{warnings}"
    );
    stored(&some["results"]);
}

/// A target without a value in the test rows has no score there, and the other one has its own.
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
    let both = test_rows(&run(ridges(), &data));
    data["dataset"]["target_mask"] = mask;
    let record = run(ridges(), &data);
    let one = test_rows(&record);
    assert_eq!(one.len(), both.len());
    for (one, both) in one.iter().zip(&both) {
        // The two targets are equal, so the mean of both scores is the score of one.
        let [one, both] = [one, both].map(|row| row["test_score"].as_f64().unwrap());
        assert!((one - both).abs() < 1e-12, "{one} {both}");
    }
    stored(&record["results"]);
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
    let record = run(model.clone(), &classes(&[]));
    let reports = record["results"]["score_set"]["reports"]
        .as_array()
        .unwrap();
    assert!(reports
        .iter()
        .any(|r| r["metrics"]["balanced_accuracy"].is_number()));
    let whole = test_rows(&record);
    for hidden in [vec![5], TEST.to_vec()] {
        let record = run(model.clone(), &classes(&hidden));
        let rows = test_rows(&record);
        let last = rows.iter().find(|row| row["fold_id"] == "final").unwrap();
        let all = whole.iter().find(|row| row["fold_id"] == "final").unwrap();
        assert_eq!(last["y_pred"], all["y_pred"]);
        let seen = TEST.map(|row| !hidden.contains(&row));
        assert_eq!(last["y_true_mask"], json!(seen));
        assert_eq!(last["test_score"].is_null(), hidden.len() == 3);
        stored(&record["results"]);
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
    let (all, rows) = (test_rows(&all), test_rows(&none));
    // The three folds of both variants and the final model. Averages weigh and score the folds,
    // so there are none.
    assert_eq!(rows.len(), 7);
    let name = |row: &Value| (row["variant_id"].clone(), row["fold_id"].clone());
    for row in &rows {
        let all = all.iter().find(|all| name(all) == name(row)).unwrap();
        assert_eq!(row["y_pred"], all["y_pred"]);
        assert_eq!(row["test_score"], Value::Null);
    }
    stored(&none["results"]);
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
    let (mut record, _) = crate::dataset_read::read_dataset(json!({"input":path})).unwrap();
    record["pipeline"] = json!({"schema":"dag-ml.pipeline-dsl.v1","dsl":[
        {"split":"kfold","n_splits":5},{"model":{"class":RIDGE}}
    ]});
    let error = crate::pipeline_workflow::run(&record, "", &library(), "run:unnamed")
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
        crate::pipeline_workflow::run(&record, "spectra", library.as_ref(), "run:unmeasured")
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
    let values = |record: &Value| {
        let rows = test_rows(record);
        Vec::from_iter(rows.iter().map(|row| numbers(&row["y_pred"])))
    };
    assert_eq!(values(&some), values(&expected));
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
    let rows = result["results"]["predictions"].as_array().unwrap().iter();
    let averages = rows.filter(|r| r["partition"] == "val" && r["fold_id"] == "avg");
    let held = averages.map(|r| {
        let mut ids: Vec<usize> = serde_json::from_value(r["sample_indices"].clone()).unwrap();
        ids.sort_unstable();
        ids
    });
    let measured = vec![0, 1, 2, 4, 5, 6, 7, 8, 9, 11];
    assert_eq!(held.collect::<Vec<_>>(), [measured.clone(), measured]);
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
        crate::pipeline_workflow::run(&record, "spectra", library.as_ref(), "run:partial").unwrap()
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
    let values = |record: &Value| {
        let rows = test_rows(record);
        Vec::from_iter(rows.iter().map(|row| numbers(&row["y_pred"])))
    };
    assert!(!values(&some).is_empty());
    assert_eq!(values(&some), values(&fewer));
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
