//! Rows that a request gives beside its dataset: `score_data`, which scores the trials of
//! `tuning`, and `test_data`. IO joins them to the dataset, and DAG-ML decides what they do.
use nirs4all_io_core::training_record::append_rows;
use serde_json::{json, Value};

/// The dataset with these rows, which leave the fields of the request. None without any.
pub(super) fn join(
    dataset: &Value,
    fields: &mut Value,
    warnings: &mut Vec<String>,
) -> Result<Option<Value>, String> {
    let mut joined = None;
    for (field, partition) in [("score_data", "train"), ("test_data", "test")] {
        let given = fields.as_object_mut().and_then(|all| all.remove(field));
        let Some(rows) = given.filter(|rows| !rows.is_null()) else {
            continue;
        };
        let label = field.trim_end_matches("_data");
        let whole = joined.get_or_insert_with(|| dataset.clone());
        let names = append_rows(whole, &rows, partition, label, warnings)?;
        if field == "score_data" {
            let tuning = &mut fields["pipeline"]["tuning"];
            if !tuning.is_object() || !tuning["score_sample_ids"].is_null() {
                return Err(
                    "`score_data` scores the trials of `tuning`, instead of `score_sample_ids`"
                        .into(),
                );
            }
            tuning["score_sample_ids"] = json!(names);
        }
    }
    Ok(joined)
}
