//! The test rows that a recipe takes from the training rows of a dataset without test rows:
//! those that the first of two splitters holds out, or those of the only fold of a file. They
//! reach no fit and no choice.
use dag_ml_core::FoldSet;
use serde_json::{json, Value};
use std::collections::BTreeSet;

pub(super) const UNUSED: &str = "The first of the two splitters is not used: it chooses the test rows, and the dataset has its own. All its training rows go to the second splitter.";

fn parts(record: &Value) -> impl Iterator<Item = &Value> {
    let parts = record["dataset"]["partitions"]["values"].as_array();
    parts.into_iter().flatten()
}

pub(super) fn has_test_rows(record: &Value) -> bool {
    parts(record).any(|part| part == "test")
}

/// The held-out rows of the first splitter become test rows.
pub(super) fn hold_out(record: &mut Value, folds: &FoldSet) -> Result<Vec<String>, String> {
    let [fold] = folds.folds.as_slice() else {
        return Err(format!(
            "the first of two splitters chooses the test rows, and this one makes {} folds: write one that splits once, such as `n4m:splitters.kennard_stone`, or keep one of the two",
            folds.folds.len()
        ));
    };
    let ids = |ids: &[dag_ml_core::SampleId]| ids.iter().map(ToString::to_string).collect();
    let (train, test) = (
        ids(&fold.train_sample_ids),
        ids(&fold.validation_sample_ids),
    );
    let known = ids(&folds.sample_ids);
    change(record, &train, &test, &known, "the first splitter")
}

/// The validation rows of the only fold of a file become test rows.
pub(super) fn hold_out_listed(record: &mut Value, fold: &Value) -> Result<Vec<String>, String> {
    let ids = |key: &str| {
        let ids = fold[key].as_array().into_iter().flatten();
        ids.filter_map(Value::as_str).map(String::from).collect()
    };
    let (train, test) = (ids("train_sample_ids"), ids("validation_sample_ids"));
    let rows = record["dataset"]["sample_ids"].as_array();
    let rows = rows.into_iter().flatten().filter_map(Value::as_str);
    let known = rows.map(String::from).collect();
    change(record, &train, &test, &known, "the only fold of the file")
}

/// `test` leaves the training rows of `known`, and so do the rows that are in neither part.
fn change(
    record: &mut Value,
    train: &BTreeSet<String>,
    test: &BTreeSet<String>,
    known: &BTreeSet<String>,
    who: &str,
) -> Result<Vec<String>, String> {
    if train.is_empty() || test.is_empty() || !train.is_disjoint(test) {
        return Err(format!(
            "{who} gives {} training rows and {} test rows, {} of them in both: it needs rows on each side, and none on both",
            train.len(),
            test.len(),
            train.intersection(test).count()
        ));
    }
    let ids = record["dataset"]["sample_ids"].as_array();
    let ids = ids.into_iter().flatten().filter_map(Value::as_str);
    let ids = ids.map(String::from).collect::<Vec<_>>();
    if let Some(id) = test.iter().find(|id| !ids.contains(id)) {
        return Err(format!(
            "{who} chooses the test row `{id}`, which a step makes from several rows of the dataset: give the test rows in the dataset, and keep one splitter"
        ));
    }
    let mut left = 0;
    let given = parts(record)
        .map(Value::as_str)
        .chain(std::iter::repeat(None));
    let values = ids.iter().zip(given).map(|(id, part)| {
        match part.unwrap_or("train") {
            "train" if test.contains(id) => "test",
            "train" if known.contains(id) && !train.contains(id) => {
                left += 1;
                "val"
            }
            part => part,
        }
        .to_owned()
    });
    let values = values.collect::<Vec<_>>();
    let shape = [values.len()];
    record["dataset"]["partitions"] = json!({"dtype": "<U5", "shape": shape, "values": values});
    let mut told = vec![format!(
        "{} of the {} training rows are the test rows, which {who} chooses. No model learns from them, and they take no part in a choice",
        test.len(),
        train.len() + test.len() + left
    )];
    if left > 0 {
        super::dsl_validation_rows::leave_out(record);
        told.push(format!(
            "{left} training rows are not used: {who} has them in neither part"
        ));
    }
    Ok(told)
}
