//! Deterministic raw training cohort for native qualification tests, and the datasets and the
//! requests that the tests write as JSON.
use nirs4all_io_core::dataset::{CheckedDataset, Dataset};
use serde_json::{json, Value};

use crate::request::Request;

/// The dataset of a record, which the tests write in an earlier form, or which
/// `CheckedDataset::record` made.
pub(crate) fn dataset(record: &Value) -> CheckedDataset {
    let built = Dataset::from_record(&written(record.clone())).expect("a dataset");
    built.dataset.check().expect("a dataset without an error")
}

/// The request of these fields, with their records as [`dataset`] reads them.
pub(crate) fn request(fields: Value) -> Request {
    Request::of_json(written(fields)).expect("a request")
}

/// The present written form of each record of `value`.
pub(crate) fn written(mut value: Value) -> Value {
    upgrade(&mut value);
    value
}

fn upgrade(value: &mut Value) {
    match value {
        Value::Array(items) => items.iter_mut().for_each(upgrade),
        Value::Object(fields) => {
            let schema = fields.get("schema").and_then(Value::as_str);
            let earlier = ["v1", "v2", "v3"].map(|form| format!("nirs4all.dataset.{form}"));
            if schema.is_some_and(|schema| earlier.iter().any(|one| one == schema)) {
                fields.insert("schema".into(), json!("nirs4all.dataset.v4"));
                fields.insert("schema_version".into(), json!(4));
                let rows = fields.get_mut("dataset").and_then(Value::as_object_mut);
                let rows = rows.expect("the rows of a record");
                rows.shift_remove("schema");
                rows.shift_remove("schema_version");
            }
            fields.values_mut().for_each(upgrade);
        }
        _ => {}
    }
}

pub fn dense_training_record() -> Value {
    let x = (0..12)
        .map(|row| {
            (0..7)
                .map(|col| {
                    (((row + 1) * (col + 1)) as f64 * 0.13).sin()
                        + row as f64 * 0.11
                        + col as f64 * 0.2
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let y = x
        .iter()
        .enumerate()
        .map(|(i, row)| 2.0 * row[0] - row[2] + i as f64 * 0.13)
        .collect::<Vec<_>>();
    let ids = (0..12).map(|i| format!("s{i}")).collect::<Vec<_>>();
    json!({"schema":"nirs4all.dataset.v1", "schema_version":1, "origin_ids":ids, "fold_ids":vec![Value::Null;12],
        "dataset":{"schema":"nirs4all.multimodal-dataset", "schema_version":1, "name":"native-qualification", "sample_ids":ids,
            "sources":[{"name":"spectra", "sample_ids":ids, "representation_id":"signal_1d", "axes":["sample","wavelength"],
                "feature_names":null, "axis_units":{}, "axis_coordinates":{}, "array":{"dtype":"float64", "shape":[12,7], "values":x}}],
            "y":{"dtype":"float64", "shape":[12], "values":y}, "groups":null,
            "partitions":{"dtype":"<U5", "shape":[12], "values":vec!["train";12]}}})
}
