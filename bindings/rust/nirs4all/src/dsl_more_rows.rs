//! Rows that a request gives beside its dataset: `score_data`, which scores the trials of
//! `tuning`, `calibration_data`, which calibrates the intervals of each trial, and `test_data`.
//! IO joins them to the dataset, and DAG-ML decides what they do. IO also joins the scans of a
//! dataset whose sources have their own rows.
use nirs4all_io_core::public_dataset::NUMBERED;
use nirs4all_io_core::source_scans::joined_record;
use nirs4all_io_core::training_record::append_rows;
use serde_json::{json, Value};
use std::collections::BTreeMap;

/// Where a request names rows of its dataset.
const NAMED_ROWS: [&str; 5] = [
    "/folds",
    "/operands/metadata",
    "/operands/domains",
    "/pipeline/tuning/score_sample_ids",
    "/pipeline/tuning/calibration_sample_ids",
];

/// Write the new names of rows that IO `moved`, as keys and as values.
fn rename(names: &mut Value, moved: &BTreeMap<String, String>) {
    match names {
        Value::String(name) => {
            if let Some(new) = moved.get(name) {
                name.clone_from(new);
            }
        }
        Value::Array(names) => names.iter_mut().for_each(|name| rename(name, moved)),
        Value::Object(names) => {
            let given = std::mem::take(names).into_iter();
            names.extend(given.map(|(name, mut value)| {
                rename(&mut value, moved);
                (moved.get(&name).cloned().unwrap_or(name), value)
            }));
        }
        _ => {}
    }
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
        // The same spectra under the same numbers are the same rows.
        let same = |record: &Value| {
            rows[NUMBERED] == true && record["dataset"]["sources"] == rows["dataset"]["sources"]
        };
        let others = [
            ("dataset", dataset),
            ("calibration_data", &fields["calibration_data"]),
            ("test_data", &fields["test_data"]),
        ];
        if let Some((other, _)) = others.into_iter().find(|(_, other)| same(other)) {
            return Err(format!("`{label}`: its rows are those of `{other}`"));
        }
        let whole = joined.get_or_insert_with(|| dataset.clone());
        let (names, moved) = append_rows(whole, &rows, partition, label, warnings)?;
        for name in NAMED_ROWS {
            if let Some(names) = fields.pointer_mut(name) {
                rename(names, &moved);
            }
        }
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
