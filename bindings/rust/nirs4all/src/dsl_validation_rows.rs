//! The rows that a dataset keeps for the validation (partition `val`) and the folds that it
//! declares, as the recipe reads them. DAG-ML decides; this module writes the record.
use std::borrow::Cow;
use std::collections::BTreeSet;

use dag_ml_core::plan::RefitScope;
use dag_ml_core::{DeclaredValidation, DslHostNeeds, ValidationRows};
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
    let count = |part: &str| parts(record).filter(|value| *value == part).count();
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
                let rows = ids.into_iter().flatten().zip(parts(record));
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
            rename(given.to_mut(), "train");
        }
        ValidationRows::Test => rename(given.to_mut(), "test"),
        ValidationRows::Unused => leave_out(given.to_mut()),
    }
    Ok(given)
}

fn parts(record: &Value) -> impl Iterator<Item = &Value> {
    let parts = record["dataset"]["partitions"]["values"].as_array();
    parts.into_iter().flatten()
}

/// The validation rows become rows of the partition `part`.
fn rename(record: &mut Value, part: &str) {
    let parts = record["dataset"]["partitions"]["values"].as_array_mut();
    for value in parts.into_iter().flatten().filter(|value| *value == "val") {
        *value = json!(part);
    }
}

/// Take the validation rows out of the record.
pub(super) fn leave_out(record: &mut Value) {
    let kept = parts(record).map(|part| part != "val").collect::<Vec<_>>();
    let ids = record["dataset"]["sample_ids"].as_array();
    let left = ids.into_iter().flatten().zip(&kept);
    let left = left.filter(|(_, kept)| !**kept).map(|(id, _)| id.clone());
    let left = left.collect::<Vec<_>>();
    for key in ["origin_ids", "fold_ids", "copy_of"] {
        keep(record.get_mut(key), &kept);
    }
    let raw = &mut record["dataset"];
    for key in ["sample_ids", "independent_unit_ids", "repetition_ids"] {
        keep(raw.get_mut(key), &kept);
    }
    for key in ["y", "target_mask", "groups", "partitions"] {
        keep_array(raw.get_mut(key), &kept);
    }
    let columns = raw.get_mut("metadata").and_then(Value::as_object_mut);
    for column in columns.into_iter().flat_map(|columns| columns.values_mut()) {
        keep(Some(column), &kept);
    }
    for source in raw["sources"].as_array_mut().into_iter().flatten() {
        // A source can have fewer samples than the dataset, in another order.
        let ids = source["sample_ids"].as_array().into_iter().flatten();
        let kept = ids.map(|id| !left.contains(id)).collect::<Vec<_>>();
        keep(source.get_mut("sample_ids"), &kept);
        keep_array(source.get_mut("presence_mask"), &kept);
        let offsets = source["offsets"]["values"].as_array();
        let offsets = offsets.into_iter().flatten().filter_map(Value::as_u64);
        let offsets = offsets.collect::<Vec<_>>();
        if offsets.is_empty() {
            keep_array(source.get_mut("array"), &kept);
            continue;
        }
        // Series of different lengths, one after the other.
        let lengths = offsets.windows(2).map(|ends| ends[1] - ends[0]);
        let lengths = lengths.zip(&kept).collect::<Vec<_>>();
        let points = lengths
            .iter()
            .flat_map(|(length, kept)| (0..*length).map(|_| **kept));
        let points = points.collect::<Vec<_>>();
        for key in ["array", "time_coordinates", "value_validity"] {
            keep_array(source.get_mut(key), &points);
        }
        let mut ends = vec![0];
        for (length, _) in lengths.iter().filter(|(_, kept)| **kept) {
            ends.push(ends[ends.len() - 1] + length);
        }
        source["offsets"]["shape"] = json!([ends.len()]);
        source["offsets"]["values"] = json!(ends);
    }
}

/// Keep some of the values of a list. An absent field stays absent.
fn keep(values: Option<&mut Value>, kept: &[bool]) {
    if let Some(values) = values.and_then(Value::as_array_mut) {
        let mut kept = kept.iter();
        values.retain(|_| kept.next().is_none_or(|kept| *kept));
    }
}

fn keep_array(array: Option<&mut Value>, kept: &[bool]) {
    if let Some(array) = array.filter(|array| array.is_object()) {
        keep(array.get_mut("values"), kept);
        array["shape"][0] = json!(array["values"].as_array().map_or(0, Vec::len));
    }
}
