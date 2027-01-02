//! The folds that a recipe names by a word. DAG-ML checks them against scikit-learn; here they meet
//! a dataset, whose sample names are not in the order of its rows.
use dag_ml_core::FoldAssignment;

use super::*;

fn free_data() -> Value {
    let mut data = data();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    data
}

/// The folds that the run made.
fn folds(model: &Trained) -> &[FoldAssignment] {
    let split = outcome(model)
        .effective_plan
        .campaign
        .split_invocation
        .as_ref();
    &split.unwrap().fold_set.as_ref().unwrap().folds
}

/// The numbers of the validation rows of each fold.
fn held(data: &Value, split: Value) -> Result<Vec<Vec<usize>>, String> {
    let record = run_with(
        json!({"pipeline": [split, {"model": {"class": RIDGE}}]}),
        data,
        json!({}),
    )?;
    let ids: Vec<String> = serde_json::from_value(data["dataset"]["sample_ids"].clone()).unwrap();
    let folds = folds(&record).iter().map(|fold| {
        let mut rows = fold
            .validation_sample_ids
            .iter()
            .map(|name| ids.iter().position(|id| id == name.as_str()).unwrap())
            .collect::<Vec<_>>();
        rows.sort_unstable();
        rows
    });
    Ok(folds.collect())
}

#[test]
fn a_word_makes_the_folds_in_the_order_of_the_dataset() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = free_data();
    let blocks = vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7], vec![8, 9, 10, 11]];
    assert_eq!(
        held(&data, json!({"split": "kfold", "n_splits": 3})).unwrap(),
        blocks
    );
    let alone = held(&data, json!({"split": "leave_one_out"})).unwrap();
    assert_eq!(alone, (0..12).map(|row| vec![row]).collect::<Vec<_>>());

    // Every word keeps the groups of the dataset whole.
    let mut grouped = data.clone();
    let groups = (0..12).map(|i| format!("g{}", i % 4)).collect::<Vec<_>>();
    grouped["dataset"]["groups"] = json!({"dtype": "<U2", "shape": [12], "values": groups});
    let four = (0..4).map(|group| vec![group, group + 4, group + 8]);
    let four = four.collect::<Vec<_>>();
    for word in ["kfold", "leave_one_out", "leave_one_group_out"] {
        let split = match word {
            "kfold" => json!({"split": word, "n_splits": 4}),
            _ => json!({"split": word}),
        };
        assert_eq!(held(&grouped, split).unwrap(), four, "{word}");
    }
    let refused = held(&data, json!({"split": "leave_one_group_out"})).unwrap_err();
    assert!(refused.contains("group"), "{refused}");
}

#[test]
fn stratified_folds_have_the_classes_of_the_dataset() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = free_data();
    let split = json!({"split": "stratified_kfold", "n_splits": 2});
    let refused = held(&data, split.clone()).unwrap_err();
    assert!(refused.contains("write `kfold`"), "{refused}");

    let labels = ["a", "a", "a", "a", "a", "a", "a", "a", "b", "b", "b", "b"];
    data["dataset"]["y"] = json!({"dtype": "<U1", "shape": [12], "values": labels});
    data["dataset"]["task_type"] = json!("classification");
    let model = json!({"model": {"class": "n4m:models.classification.pls_lda", "params": {"n_components": 2}}});
    let record = run(json!({"pipeline": [split, model]}), &data).unwrap();
    let ids = data["dataset"]["sample_ids"].as_array().unwrap();
    for (fold, rows) in folds(&record)
        .iter()
        .zip([[0, 1, 2, 3, 8, 9], [4, 5, 6, 7, 10, 11]])
    {
        let expected = rows
            .map(|row| ids[row].as_str().unwrap())
            .into_iter()
            .collect::<BTreeSet<_>>();
        let found = fold.validation_sample_ids.iter().map(|id| id.as_str());
        assert_eq!(found.collect::<BTreeSet<_>>(), expected);
    }
}

#[test]
fn the_first_of_two_words_makes_the_test_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let steps = json!({"root_seed": 3, "pipeline": [
        {"split": "shuffle_split", "n_splits": 1, "test_size": 0.25},
        {"split": "kfold", "n_splits": 3},
        {"model": {"class": RIDGE}},
    ]});
    let record = run(steps, &free_data()).unwrap();
    let folds = folds(&record);
    assert_eq!(folds.len(), 3);
    let first = &folds[0];
    let sizes = (
        first.train_sample_ids.len(),
        first.validation_sample_ids.len(),
    );
    assert_eq!(sizes, (6, 3));
}
