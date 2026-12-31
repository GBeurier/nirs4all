//! Series of variable length. The reference is a run on the table of their summaries, which is
//! computed here from the observations.
use super::super::super::sources::two;
use super::*;
use crate::pipeline_workflow::dsl_series::{summarized, SUMMARY};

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
    Ok(crate::pipeline_workflow::run(
        &record,
        "",
        &library(),
        "series",
    )?)
}

fn asked(record: &Value, data: &Value) -> Result<Value, String> {
    let request = json!({"model": record, "dataset": data});
    let answer = crate::pipeline_workflow::predict(&request, &library(), "series-replay")?;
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

/// A series that no step reads needs no summary, in the run and in its file.
#[test]
fn a_series_that_nothing_reads_needs_no_step() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
    let swir = json!({"merge": {"sources": ["swir"]}});
    let data = with(series, false);
    let mut alone = data.clone();
    alone["dataset"]["sources"].as_array_mut().unwrap().pop();
    let steps = json!([SNV, swir, ridge]);
    let record = trained(&steps, &data).unwrap();
    let expected = trained(&json!([SNV, ridge]), &alone).unwrap();
    for (left, right) in oof(&record).iter().zip(oof(&expected)) {
        close(left, &right);
    }
    let rows = in_the_run(&record);
    close(&rows, &in_the_run(&expected));
    assert_eq!(record["config"]["pipeline"]["dsl"], steps);
    for data in [&data, &alone] {
        let answer = asked(&record, data).unwrap();
        let ids: Vec<String> = serde_json::from_value(answer["sample_ids"].clone()).unwrap();
        let values: Vec<Vec<f64>> = serde_json::from_value(answer["values"].clone()).unwrap();
        close(&ids.into_iter().zip(values).collect(), &rows);
    }
    let archive = sealed(&record);
    close(&replayed(&archive, &data).unwrap().0, &rows);
    let transfer = RetrainMode::Transfer { new_model: None };
    for mode in [RetrainMode::Full, transfer] {
        let made = again(&archive, &data, mode).unwrap();
        close(&replayed(&made.container, &data).unwrap().0, &rows);
        close(&stored_rows(&made.container).unwrap().0, &rows);
    }
    // No number is computed for it.
    let (made, ..) = summarized(&data, &steps, "").unwrap().unwrap();
    let made = &made["dataset"]["sources"][1]["array"]["values"];
    assert!(!made.to_string().contains(['1', '2', '3']), "{made}");
    let halves = json!([{"split": {"class": "toy:lib.Halves"}}, swir, ridge]);
    with_toys(&[&toy("toy")], || trained(&halves, &data)).unwrap();
    let spxy = json!({"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 2}}});
    let concat = json!({"merge": {"sources": "concat"}});
    // The first splitter chooses the test rows from the spectra of every source, too.
    let test =
        json!({"split": {"class": "n4m:splitters.kennard_stone", "params": {"test_size": 0.25}}});
    let folds = json!({"split": {"class": "toy:lib.Halves"}});
    for steps in [
        json!([concat, ridge]),
        json!([spxy, swir, ridge]),
        json!([test, folds, swir, ridge]),
    ] {
        let error = with_toys(&[&toy("toy")], || trained(&steps, &data)).unwrap_err();
        assert!(error.contains("different lengths"), "{steps}: {error}");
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

/// The trained model of a summary with these parameters, and new rows of 12 samples with times.
fn timed(params: Value) -> (OwnedN4a, Value) {
    let mut data = with(series, false);
    let rows = data["dataset"]["sources"][1]["array"]["shape"][0].as_u64();
    let times = (0..rows.unwrap()).map(|row| row as f64 * 0.5);
    let source = &mut data["dataset"]["sources"][1];
    source["time_unit"] = json!("s");
    source["time_coordinates"] =
        json!({"dtype": "float64", "shape": [rows], "values": times.collect::<Vec<_>>()});
    let lanes = json!({"swir": [SNV], "kinetics": [{"class": SUMMARY, "params": params}]});
    let merge =
        json!({"sources": {"strategy": "concat", "missing_source_policy": "zero_with_indicator"}});
    let steps = json!([
        {"branch": {"by_source": true, "steps": lanes}}, {"merge": merge},
        {"model": {"class": RIDGE, "params": {"alpha": 0.5}}},
    ]);
    (sealed(&trained(&steps, &data).unwrap()), data)
}

/// A duration in milliseconds, or in observations, would be read as one in seconds.
#[test]
fn a_duration_keeps_the_unit_of_the_training() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (archive, data) = timed(json!({"include_duration": true, "include_presence": true}));
    replayed(&archive, &data).unwrap();
    for (field, value, named) in [
        ("time_unit", json!("ms"), "duration:s"),
        ("time_coordinates", Value::Null, "duration:s"),
    ] {
        let mut other = data.clone();
        other["dataset"]["sources"][1][field] = value;
        let error = replayed(&archive, &other).unwrap_err();
        assert!(
            error.contains(named) && error.contains("kinetics"),
            "{error}"
        );
    }
    // The other statistics do not read the times.
    let (archive, mut data) = timed(json!({"include_duration": false}));
    let expected = replayed(&archive, &data).unwrap().0;
    data["dataset"]["sources"][1]["time_unit"] = json!("ms");
    close(&replayed(&archive, &data).unwrap().0, &expected);
}

#[test]
fn a_file_keeps_the_limits_of_a_summary_and_predicts_without_any_series() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (archive, data) = timed(json!({
        "include_duration": false, "min_observations": 3, "channel_bounds": [-20, 20, -2, 2],
    }));
    let whole = replayed(&archive, &data).unwrap().0;
    let source = |change: &dyn Fn(&mut Value)| {
        let mut data = data.clone();
        change(&mut data["dataset"]["sources"][1]);
        replayed(&archive, &data)
    };
    let error = source(&|own| own["array"]["values"][0][1] = json!(2.5)).unwrap_err();
    assert!(error.contains("channel_bounds"), "{error}");
    // The first series has more observations than its neighbour, which keeps two.
    let error = source(&|own| {
        let second = own["offsets"]["values"][2].as_u64().unwrap();
        own["offsets"]["values"][1] = json!(second - 2);
    });
    let error = error.unwrap_err();
    assert!(error.contains("min_observations"), "{error}");
    let none = source(&|own| {
        own["array"] = json!({"dtype": "float64", "shape": [0, 2], "values": []});
        own["time_coordinates"] = json!({"dtype": "float64", "shape": [0], "values": []});
        own["offsets"]["values"] = json!(vec![0; 13]);
        own["presence_mask"]["values"] = json!(vec![false; 12]);
    });
    let (rows, warnings) = none.unwrap();
    assert!(rows.values().flatten().all(|cell| cell.is_finite()) && rows != whole);
    assert!(
        warnings
            .iter()
            .any(|text| text.contains("no row for 12 of 12")),
        "{warnings:?}"
    );
}
