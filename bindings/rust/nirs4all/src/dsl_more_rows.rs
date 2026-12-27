//! Rows that a request gives beside its dataset: `score_data`, which scores the trials of
//! `tuning`, `calibration_data`, which calibrates the intervals of each trial, and `test_data`.
//! IO joins them to the dataset, and DAG-ML decides what they do. IO also joins the scans of a
//! dataset whose sources have their own rows.
use crate::methods::NotGiven;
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

/// What can give the groups of a row, in the order in which IO takes them.
const GROUPS: [&str; 3] = [
    "/dataset/groups",
    "/dataset/independent_unit_ids",
    "/origin_ids",
];

/// The columns that an input gives with its rows: its metadata and its [`GROUPS`]. Its groups can
/// become the metadata column `groups`.
fn columns_of(input: &Value) -> BTreeSet<String> {
    let given = |place: &&&str| {
        let cells = input.pointer(place).filter(|cells| !cells.is_null());
        cells.is_some_and(|cells| *cells != input["dataset"]["sample_ids"])
    };
    let groups = GROUPS.iter().filter(given).map(|place| place.to_string());
    let metadata = input["dataset"]["metadata"].as_object();
    let names = metadata.into_iter().flatten().map(|(name, _)| name.clone());
    let moved = !input["dataset"]["groups"].is_null();
    let moved = moved.then(|| "groups".to_owned());
    groups.chain(names).chain(moved).collect()
}

/// The rows of `record` whose input lacks a column of another input. `inputs` has the columns and
/// the number of rows of each one, in the order of the rows.
fn not_given(inputs: &[(BTreeSet<String>, usize)], record: &Value) -> NotGiven {
    let names = [&record["dataset"]["sample_ids"], &record["origin_ids"]];
    let names = names.map(|names| names.as_array().map_or(&[][..], Vec::as_slice));
    let mut without = BTreeMap::new();
    for column in inputs.iter().flat_map(|(columns, _)| columns) {
        let (mut rows, mut start) = (BTreeSet::new(), 0);
        for (columns, count) in inputs {
            let own = names.iter().flat_map(|names| &names[start..start + count]);
            let own = own.filter(|_| !columns.contains(column));
            rows.extend(own.filter_map(Value::as_str).map(str::to_owned));
            start += count;
        }
        without.insert(column.clone(), rows);
    }
    if let Some(rows) = GROUPS.iter().find_map(|place| without.remove(*place)) {
        without.insert(NotGiven::GROUPS.into(), rows);
    }
    NotGiven(without)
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

/// The dataset with these rows, which leave the fields of the request: None without any. And
/// the columns that some rows were given without.
pub(super) fn join(
    dataset: &Value,
    mut parent: Option<Value>,
    fields: &mut Value,
    warnings: &mut Vec<String>,
) -> Result<(Option<Value>, NotGiven), String> {
    let mut joined = None;
    let mut inputs = Vec::new();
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
            known.push((
                "dataset",
                parent.take().map_or_else(|| row_parent(dataset), Ok)?,
            ));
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
        if inputs.is_empty() {
            let count = whole["dataset"]["sample_ids"]
                .as_array()
                .map_or(0, Vec::len);
            inputs.push((columns_of(whole), count));
        }
        let (names, moved) = append_rows(whole, &rows, partition, label, warnings)?;
        inputs.push((columns_of(&rows), names.len()));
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
    let not_given = joined.as_ref().map(|record| not_given(&inputs, record));
    Ok((joined, not_given.unwrap_or_default()))
}

#[cfg(test)]
#[path = "dsl_scans_tests.rs"]
mod tests;
