//! Rows that a request gives beside its dataset: `score_data`, which scores the trials of
//! `tuning`, `calibration_data`, which calibrates the intervals of each trial, and `test_data`.
//! IO joins them to the dataset, and DAG-ML decides what they do.
use crate::methods::NotGiven;
use crate::request::Request;
use dag_ml_data_crate::Codes;
use nirs4all_io_core::dataset::{CheckedDataset, Dataset, Name};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Where a request lists rows of its dataset.
const LISTED_ROWS: [&str; 2] = [
    "/pipeline/tuning/score_sample_ids",
    "/pipeline/tuning/calibration_sample_ids",
];

/// Write the new names of rows that IO `moved` in the request: in its lists of rows, and in the
/// metadata of its operands, which have one cell for each row. A cell stays as it is.
fn rename(fields: &mut Value, moved: &BTreeMap<String, String>) {
    if moved.is_empty() {
        return;
    }
    for list in LISTED_ROWS {
        let names = fields.pointer_mut(list).and_then(Value::as_array_mut);
        for name in names.into_iter().flatten() {
            if let Some(new) = name.as_str().and_then(|name| moved.get(name)) {
                *name = json!(new);
            }
        }
    }
    let columns = fields.pointer_mut("/operands/metadata");
    let columns = columns.and_then(Value::as_object_mut).into_iter().flatten();
    for cells in columns.filter_map(|(_, cells)| cells.as_object_mut()) {
        let given = std::mem::take(cells).into_iter();
        cells.extend(given.map(|(row, cell)| (moved.get(&row).cloned().unwrap_or(row), cell)));
    }
}

/// The same in the domains, whose rows name samples of the dataset.
fn rename_domains(
    data: CheckedDataset,
    moved: &BTreeMap<String, String>,
) -> Result<CheckedDataset, String> {
    if moved.is_empty() || data.domains.is_empty() {
        return Ok(data);
    }
    let new = |name: &Name| match moved.get(&**name) {
        Some(new) => new.as_str().into(),
        None => Arc::clone(name),
    };
    let mut renamed = Dataset::clone(&data);
    for domain in renamed.domains.values_mut() {
        domain.names = domain.names.iter().map(new).collect();
        let origins = (0..domain.names.len()).map(|row| domain.origins.text(row));
        let origins = origins.map(|name| {
            let name = name?;
            Some(moved.get(name).map_or(name, String::as_str))
        });
        domain.origins = Codes::of(origins);
    }
    data.changed(renamed)
}

/// What can give the groups of a row, in the order in which IO takes them: the groups, the units and
/// the samples.
const GROUPS: [&str; 3] = ["/groups", "/units", "/origins"];

/// The columns that an input gives with its rows: its metadata and its [`GROUPS`]. Its groups can
/// become the metadata column `groups`.
fn columns_of(input: &CheckedDataset) -> BTreeSet<String> {
    let rows = &input.rows;
    let own = |units: &Codes| {
        let mut names = rows.names.iter().enumerate();
        names.all(|(row, name)| units.text(row) == Some(name.as_str()))
    };
    let given = [
        rows.groups.is_some(),
        rows.units.as_ref().is_some_and(|units| !own(units)),
        rows.origins.is_some(),
    ];
    let groups = GROUPS.iter().zip(given).filter(|(_, given)| *given);
    let groups = groups.map(|(place, _)| place.to_string());
    let moved = rows.groups.as_ref().map(|_| "groups".to_owned());
    let metadata = input.metadata.keys().cloned();
    groups.chain(metadata).chain(moved).collect()
}

/// The rows of `data` whose input lacks a column of another input. `inputs` has the columns and the
/// number of rows of each one, in the order of the rows.
fn not_given(inputs: &[(BTreeSet<String>, usize)], data: &CheckedDataset) -> NotGiven {
    let rows = &data.rows;
    let mut without = BTreeMap::new();
    for column in inputs.iter().flat_map(|(columns, _)| columns) {
        let (mut lacking, mut start) = (BTreeSet::new(), 0);
        for (columns, count) in inputs {
            let own = (start..start + count).filter(|_| !columns.contains(column));
            lacking.extend(own.flat_map(|row| [rows.names[row].as_str(), rows.origin(row)]));
            start += count;
        }
        let lacking = lacking.into_iter().map(str::to_owned).collect();
        without.insert(column.clone(), lacking);
    }
    if let Some(rows) = GROUPS.iter().find_map(|place| without.remove(*place)) {
        without.insert(NotGiven::GROUPS.into(), rows);
    }
    NotGiven(without)
}

/// The dataset with the rows that the request gives beside it, which leave the request, and the
/// columns that some rows were given without.
pub(super) fn join(
    dataset: &CheckedDataset,
    request: &mut Request,
    warnings: &mut Vec<String>,
) -> Result<(CheckedDataset, NotGiven), String> {
    let mut joined = dataset.clone();
    let (mut inputs, mut known) = (Vec::new(), Vec::new());
    let Request {
        fields, datasets, ..
    } = request;
    for (field, partition, listed) in [
        ("score_data", "train", Some("score_sample_ids")),
        ("calibration_data", "train", Some("calibration_sample_ids")),
        ("test_data", "test", None),
    ] {
        let given = fields
            .as_object_mut()
            .and_then(|all| all.shift_remove(field));
        let label = field.trim_end_matches("_data");
        let named = |error: String| format!("`{label}`: {error}");
        let given = given.unwrap_or_default();
        let Some(rows) = datasets.given(&given).map_err(named)? else {
            continue;
        };
        if known.is_empty() {
            known.push(("dataset", dataset.parent()));
            inputs.push((columns_of(dataset), dataset.len()));
        }
        let own = rows.parent();
        for (other, parent) in &known {
            let count = own.shared(parent);
            if count > 0 {
                return Err(named(format!("{count} of its rows are also in `{other}`")));
            }
        }
        known.push((field, own));
        let (both, added) = joined.append(rows, partition, label, warnings)?;
        joined = rename_domains(both, &added.moved)?;
        inputs.push((columns_of(rows), rows.len()));
        rename(fields, &added.moved);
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
            let names = added.rows.map(|row| joined.rows.names[row].as_str());
            tuning[listed] = names.collect();
        }
    }
    let not_given = not_given(&inputs, &joined);
    Ok((joined, not_given))
}

#[cfg(test)]
#[path = "dsl_scans_tests.rs"]
mod tests;
