//! Rows that a request gives beside its dataset: `score_data`, which scores the trials of
//! `tuning`, `calibration_data`, which calibrates the intervals of each trial, and `test_data`.
//! IO joins them to the dataset, and DAG-ML decides what they do. IO also joins the scans of a
//! dataset whose sources have their own rows.
use nirs4all_io_core::public_dataset::row_parent;
use nirs4all_io_core::source_scans::joined_record;
use nirs4all_io_core::training_record::append_rows;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

/// Where a request lists rows of its dataset.
const LISTED_ROWS: [&str; 3] = [
    "/folds",
    "/pipeline/tuning/score_sample_ids",
    "/pipeline/tuning/calibration_sample_ids",
];

/// Write the new names of rows that IO `moved` in the lists of a value.
fn rename_listed(value: &mut Value, moved: &BTreeMap<String, String>) {
    match value {
        Value::String(name) => {
            if let Some(new) = moved.get(name) {
                name.clone_from(new);
            }
        }
        Value::Array(names) => names.iter_mut().for_each(|name| rename_listed(name, moved)),
        Value::Object(fields) => fields
            .values_mut()
            .for_each(|value| rename_listed(value, moved)),
        _ => {}
    }
}

/// The same for a table with one cell for each row. A cell stays as it is.
fn rename_rows(table: &mut Value, moved: &BTreeMap<String, String>) {
    if let Value::Object(cells) = table {
        let given = std::mem::take(cells).into_iter();
        cells.extend(given.map(|(row, cell)| (moved.get(&row).cloned().unwrap_or(row), cell)));
    }
}

/// The same for a request: its lists of rows, the columns of its metadata and its domains.
fn rename(fields: &mut Value, moved: &BTreeMap<String, String>) {
    for list in LISTED_ROWS {
        if let Some(names) = fields.pointer_mut(list) {
            rename_listed(names, moved);
        }
    }
    for (group, part) in [
        ("metadata", ""),
        ("domains", "/rows"),
        ("domains", "/origins"),
    ] {
        let tables = fields.pointer_mut(&format!("/operands/{group}"));
        for table in tables.and_then(Value::as_object_mut).into_iter().flatten() {
            if let Some(table) = table.1.pointer_mut(part) {
                rename_rows(table, moved);
            }
        }
    }
}

/// How many rows of a record another one has too, from what IO says of both.
fn shared(rows: &Value, other: &Value) -> usize {
    let places = |parent: &Value| {
        let rows = parent["rows"].as_array().into_iter().flatten();
        rows.map(Value::to_string).collect::<BTreeSet<_>>()
    };
    if rows["dataset"] != other["dataset"] {
        return 0;
    }
    places(rows).intersection(&places(other)).count()
}

/// The dataset with these rows, which leave the fields of the request. None without any.
pub(super) fn join(
    dataset: &Value,
    fields: &mut Value,
    warnings: &mut Vec<String>,
) -> Result<Option<Value>, String> {
    let mut joined = None;
    if let Some((record, drawn)) = joined_record(dataset)? {
        warnings.extend(drawn);
        joined = Some(record);
    }
    let mut known = Vec::new();
    for (field, partition, listed) in [
        ("score_data", "train", Some("score_sample_ids")),
        ("calibration_data", "train", Some("calibration_sample_ids")),
        ("test_data", "test", None),
    ] {
        let given = fields.as_object_mut().and_then(|all| all.remove(field));
        let Some(rows) = given.filter(|rows| !rows.is_null()) else {
            continue;
        };
        let label = field.trim_end_matches("_data");
        if known.is_empty() {
            known.push(("dataset", row_parent(dataset)?));
        }
        let own = row_parent(&rows).map_err(|error| format!("`{label}`: {error}"))?;
        for (other, parent) in &known {
            let count = shared(&own, parent);
            if count > 0 {
                return Err(format!(
                    "`{label}`: {count} of its rows are also in `{other}`"
                ));
            }
        }
        known.push((field, own));
        let whole = joined.get_or_insert_with(|| dataset.clone());
        let (names, moved) = append_rows(whole, &rows, partition, label, warnings)?;
        rename(fields, &moved);
        if let Some(listed) = listed {
            let tuning = &mut fields["pipeline"]["tuning"];
            if !tuning.is_object() || !tuning[listed].is_null() {
                let does = match field {
                    "score_data" => "scores the trials",
                    _ => "calibrates the intervals of the trials",
                };
                return Err(format!(
                    "`{field}` {does} of `tuning`, instead of `{listed}`"
                ));
            }
            tuning[listed] = json!(names);
        }
    }
    Ok(joined)
}

#[cfg(test)]
#[path = "dsl_scans_tests.rs"]
mod tests;
