//! The rows that a dataset keeps for the validation (partition `val`) and the folds that it
//! declares, as the recipe reads them. DAG-ML decides, and IO writes the record.
use std::borrow::Cow;
use std::collections::BTreeSet;

use dag_ml_core::plan::RefitScope;
use dag_ml_core::{DeclaredValidation, DslHostNeeds, ValidationRows};
use nirs4all_io_core::training_record::{leave_out_partition, partitions, rename_partition};
use serde_json::{json, Value};

/// The dataset that the recipe trains on. `folds` and `refit_scope` are those of the request.
pub(super) fn read<'a>(
    needs: &DslHostNeeds,
    record: &'a Value,
    folds: &mut Option<Value>,
    refit_scope: &mut Option<RefitScope>,
    warnings: &mut Vec<String>,
) -> Result<Cow<'a, Value>, String> {
    if refit_scope.is_some() && folds.is_none() {
        return Err("`refit_scope` belongs beside `folds`".into());
    }
    let count = |part: &str| partitions(record).filter(|value| *value == part).count();
    let labels = record["fold_ids"].as_array().into_iter().flatten();
    let labels = labels.filter_map(Value::as_str).collect::<BTreeSet<_>>();
    let listed = folds.as_ref().and_then(Value::as_array).map(Vec::len);
    let declared = DeclaredValidation {
        folds: listed.unwrap_or(labels.len()),
        rows: count("val"),
        test_rows: count("test"),
    };
    let choice = needs.validation(declared);
    let mut given = Cow::Borrowed(record);
    if !choice.uses_folds {
        (*folds, *refit_scope) = (None, None);
        if !labels.is_empty() {
            let labels = given.to_mut()["fold_ids"].as_array_mut();
            labels
                .into_iter()
                .for_each(|labels| labels.fill(Value::Null));
        }
    }
    warnings.extend(choice.warnings);
    if declared.rows == 0 {
        return Ok(given);
    }
    match choice.rows {
        ValidationRows::Holdout => {
            let of = |part| -> Vec<&Value> {
                let ids = record["dataset"]["sample_ids"].as_array();
                let rows = ids.into_iter().flatten().zip(partitions(record));
                // A copy trains with its row, and no fold lists it.
                let copies = record["copy_of"].as_array();
                let copied = |row: usize| copies.is_some_and(|copies| !copies[row].is_null());
                rows.enumerate()
                    .filter(|(row, (_, value))| *value == part && !copied(*row))
                    .map(|(_, (id, _))| id)
                    .collect()
            };
            // The seeds of a fold come from its name.
            *folds = Some(json!([{
                "fold_id": "fold0",
                "train_sample_ids": of("train"),
                "validation_sample_ids": of("val"),
            }]));
            *refit_scope = Some(RefitScope::HoldoutTrain);
            rename_partition(given.to_mut(), "val", "train");
        }
        ValidationRows::Test => rename_partition(given.to_mut(), "val", "test"),
        ValidationRows::Unused => leave_out_partition(given.to_mut(), "val"),
    }
    Ok(given)
}
