//! Series of variable length. The reference is a run on the table of their summaries, which is
//! computed here from the observations.
use super::super::super::sources::two;
use super::*;
use crate::pipeline_workflow::dsl_series::SUMMARY;

/// The series of a sample: `3 + row % 4` observations of two channels.
fn observations(row: usize) -> Vec<[f64; 2]> {
    let count = 3 + row % 4;
    let at = |step: usize| (row * 7 + step * 5) as f64;
    let value = |step: usize| [at(step).sin() + row as f64, (at(step) * 0.3).cos()];
    (0..count).map(value).collect()
}

/// The mean, the standard deviation, the least and the greatest value of each channel, and the
/// number of observations.
fn summary_of(rows: &[[f64; 2]]) -> Vec<f64> {
    let count = rows.len() as f64;
    let channel = |at: usize| {
        let values = rows.iter().map(move |row| row[at]);
        let mean = values.clone().sum::<f64>() / count;
        let squares = values.clone().map(|value| (value - mean).powi(2));
        let spread = (squares.sum::<f64>() / count).sqrt();
        let least = values.clone().fold(f64::INFINITY, f64::min);
        [
            mean,
            spread,
            least,
            values.fold(f64::NEG_INFINITY, f64::max),
        ]
    };
    [&channel(0)[..], &channel(1), &[count]].concat()
}

fn series(ids: &Value, rows: &[usize]) -> Value {
    let observed = rows
        .iter()
        .map(|row| observations(*row))
        .collect::<Vec<_>>();
    let ends = observed.iter().scan(0, |end, rows| {
        *end += rows.len();
        Some(*end)
    });
    let offsets = std::iter::once(0).chain(ends).collect::<Vec<_>>();
    let ids = rows.iter().map(|row| &ids[*row]).collect::<Vec<_>>();
    let values = observed.concat();
    json!({
        "name": "kinetics", "source_kind": "ragged_series", "sample_ids": ids,
        "representation_id": "series_mv", "axes": ["sample", "time", "variable"],
        "array": {"dtype": "float64", "shape": [values.len(), 2], "values": values},
        "offsets": {"dtype": "int64", "shape": [offsets.len()], "values": offsets},
        "time_coordinates": null, "channel_names": ["co2", "ph"], "time_unit": null,
        "presence_mask": {"dtype": "bool", "shape": [rows.len()], "values": vec![true; rows.len()]},
    })
}

fn table(ids: &Value, rows: &[usize]) -> Value {
    let values = rows.iter().map(|row| summary_of(&observations(*row)));
    let ids = rows.iter().map(|row| &ids[*row]).collect::<Vec<_>>();
    json!({
        "name": "kinetics", "sample_ids": ids,
        "representation_id": "tabular_numeric", "axes": ["sample", "feature"],
        "feature_names": null, "axis_units": {}, "axis_coordinates": {},
        "array": {"dtype": "float64", "shape": [rows.len(), 9], "values": values.collect::<Vec<_>>()},
    })
}

/// The dataset `two`, whose last source is `made`. Alone, it has no other one.
fn with(made: fn(&Value, &[usize]) -> Value, alone: bool) -> Value {
    let mut data = two();
    data["schema"] = json!("nirs4all.dataset.v2");
    data["schema_version"] = json!(2);
    let turned = (0..12).map(|row| (row * 5 + 2) % 12).collect::<Vec<_>>();
    let made = made(&data["dataset"]["sample_ids"], &turned);
    let sources = data["dataset"]["sources"].as_array_mut().unwrap();
    sources[1] = made;
    if alone {
        sources.remove(0);
    }
    data
}

fn trained(steps: &Value, data: &Value) -> Result<Value, String> {
    let record = json!({
        "dataset": data,
        "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps},
    });
    Ok(run_pipeline(&record, "", &library(), "series")?)
}

fn asked(record: &Value, data: &Value) -> Result<Value, String> {
    let request = json!({"model": record, "dataset": data});
    let answer = predict_pipeline(&request, &library(), "series-replay")?;
    Ok(answer["outputs"][0]["predictions"][0].clone())
}

pub(super) fn close(left: &Rows, right: &Rows) {
    assert_eq!(left.len(), right.len());
    for (id, row) in left {
        for (a, b) in row.iter().zip(&right[id]) {
            assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()), "{id}: {a} != {b}");
        }
    }
}

fn step() -> Value {
    json!({"class": SUMMARY, "params": {"include_duration": false, "include_presence": false}})
}

#[test]
fn a_summary_replaces_the_series_in_a_run_and_in_its_file() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
    let lanes = |steps: Value| {
        let lanes = json!({"swir": [SNV], "kinetics": steps});
        json!({"branch": {"by_source": true, "steps": lanes}})
    };
    let concat = json!({"merge": {"sources": "concat"}});
    for (alone, summed, plain) in [
        (true, json!([step(), SCALE, ridge]), json!([SCALE, ridge])),
        (
            false,
            json!([lanes(json!([step(), SCALE])), concat, ridge]),
            json!([lanes(json!([SCALE])), concat, ridge]),
        ),
        (
            false,
            json!([lanes(json!([step()])), concat, ridge]),
            json!([lanes(json!([])), concat, ridge]),
        ),
    ] {
        let data = with(series, alone);
        let record = trained(&summed, &data).unwrap_or_else(|error| panic!("{summed}: {error}"));
        let expected = trained(&plain, &with(table, alone)).unwrap();
        for (left, right) in oof(&record).iter().zip(oof(&expected)) {
            close(left, &right);
        }
        let rows = in_the_run(&record);
        close(&rows, &in_the_run(&expected));
        // The recipe is stored as written, and new rows go through the same step.
        assert_eq!(record["config"]["pipeline"]["dsl"], summed);
        let answer = asked(&record, &data).unwrap();
        let ids: Vec<String> = serde_json::from_value(answer["sample_ids"].clone()).unwrap();
        let values: Vec<Vec<f64>> = serde_json::from_value(answer["values"].clone()).unwrap();
        close(&ids.into_iter().zip(values).collect(), &rows);
        let archive = sealed(&record);
        close(&replayed(&archive, &data).unwrap().0, &rows);
        let made = again(&archive, &data, RetrainMode::Full).unwrap();
        close(&replayed(&made.container, &data).unwrap().0, &rows);
        // This file holds its rows, whose series are summed when they predict.
        close(&stored_rows(&made.container).unwrap().0, &rows);
        let transfer = RetrainMode::Transfer { new_model: None };
        let made = again(&archive, &data, transfer).unwrap();
        close(&replayed(&made.container, &data).unwrap().0, &rows);
    }
}

#[test]
fn another_first_step_on_a_series_is_named() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = json!({"model": {"class": RIDGE}});
    let refused = |steps: Value, alone: bool| trained(&steps, &with(series, alone)).unwrap_err();
    let error = refused(json!([SNV, step(), ridge]), true);
    assert!(error.contains(SUMMARY) && error.contains(SNV), "{error}");
    assert!(
        error.contains("source `kinetics` have different lengths"),
        "{error}"
    );
    let error = refused(json!([ridge]), true);
    assert!(error.contains(RIDGE), "{error}");
    let error = refused(json!([{"_or_": [step(), SUMMARY]}, ridge]), true);
    assert!(error.contains("_or_"), "{error}");
    let error = refused(json!([step(), ridge]), false);
    assert!(
        error.contains("one list of steps for each source"),
        "{error}"
    );
    let given = json!({"class": SUMMARY, "params": {"offsets": [0, 3]}});
    let error = refused(json!([given, ridge]), true);
    assert!(error.contains("the dataset gives it"), "{error}");
}

/// A sample without a series has no row of zeros unless the recipe asks for it.
#[test]
fn a_sample_without_a_series_needs_a_rule() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = with(series, false);
    let ids = data["dataset"]["sample_ids"].clone();
    let present = (0..12).filter(|row| *row != 4).collect::<Vec<_>>();
    data["dataset"]["sources"][1] = series(&ids, &present);
    data["dataset"]["source_alignment"] = json!("left");
    let steps = |merge: Value| {
        let lanes = json!({"swir": [SNV], "kinetics": [step()]});
        json!([{"branch": {"by_source": true, "steps": lanes}}, {"merge": merge}, {"model": {"class": RIDGE}}])
    };
    let error = trained(&steps(json!({"sources": "concat"})), &data).unwrap_err();
    assert!(error.contains("has no row for 1 sample(s)"), "{error}");
    let filled =
        json!({"sources": {"strategy": "concat", "missing_source_policy": "zero_with_indicator"}});
    let record = trained(&steps(filled), &data).unwrap();
    close(
        &replayed(&sealed(&record), &data).unwrap().0,
        &in_the_run(&record),
    );
}
