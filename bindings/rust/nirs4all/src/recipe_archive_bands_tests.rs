//! New rows come with the bands of the training in another order, and with one band more. The
//! target is a known sum of the bands and PLS keeps every component, so the predictions are
//! this sum, computed here from the rows by the name of each band.
use super::*;
use crate::pipeline_robustness::robustness;
use crate::pipeline_uncertainty::calibrate;

const TRAINED: [u32; 4] = [1000, 1100, 1200, 1400];
const TURNED: [u32; 5] = [1400, 1300, 1200, 1100, 1000];
const LEFT_OUT: &str = "1 column(s) of the source `nir` are left out, \
                        because the training data does not have them: 1300";

/// The coefficient of a band.
fn weight(band: u32) -> f64 {
    match band {
        1000 => 100.0,
        1100 => 400.0,
        1200 => -250.0,
        1400 => 150.0,
        _ => 0.0,
    }
}

/// The value of a band in the row `at` of the set `set`.
fn cell(set: usize, at: usize, band: u32) -> f64 {
    let place = (band / 100) as usize;
    1.0 + ((at * 7 + set * 13 + place * place * (at + 3)) % 17) as f64 / 20.0
}

fn target(set: usize, at: usize) -> f64 {
    let parts = TRAINED.map(|band| weight(band) * cell(set, at, band));
    parts.iter().sum()
}

fn source(set: usize, name: &str, bands: &[u32]) -> Value {
    let row = |at| Vec::from_iter(bands.iter().map(|band| cell(set, at, *band)));
    let ids = (0..12).map(|at| format!("{set}:{at}"));
    json!({
        "name": name, "sample_ids": ids.collect::<Vec<_>>(),
        "representation_id": "tabular_numeric", "axes": ["sample", "feature"],
        "feature_names": null, "axis_units": {"feature": "nm"},
        "axis_coordinates": {"feature": bands},
        "array": {"dtype": "float64", "shape": [12, bands.len()],
            "values": (0..12).map(row).collect::<Vec<_>>()},
    })
}

fn dataset(set: usize, sources: Value) -> Value {
    let mut data = data();
    let ids = sources[0]["sample_ids"].clone();
    data["origin_ids"] = ids.clone();
    data["dataset"]["sample_ids"] = ids;
    data["dataset"]["sources"] = sources;
    data["dataset"]["y"]["values"] = (0..12).map(|at| target(set, at)).collect();
    data
}

fn one(set: usize, bands: &[u32]) -> Value {
    dataset(set, json!([source(set, "nir", bands)]))
}

fn fit(data: &Value) -> Value {
    let pls = json!([{"model": {"class": PLS, "params": {"n_components": 4}}}]);
    let record =
        json!({"dataset": data, "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": pls}});
    crate::pipeline_workflow::run(&record, "", &library(), "bands").unwrap()
}

/// The predictions of the model for a dataset, and the warnings.
fn ask(record: &Value, data: &Value) -> Result<(Rows, Vec<String>), String> {
    let request = json!({"model": record, "dataset": data});
    let answer = crate::pipeline_workflow::predict(&request, &library(), "bands-replay")?;
    let block = &answer["outputs"][0]["predictions"][0];
    let ids: Vec<String> = serde_json::from_value(block["sample_ids"].clone()).unwrap();
    let values: Vec<Vec<f64>> = serde_json::from_value(block["values"].clone()).unwrap();
    let warnings = serde_json::from_value(answer["warnings"].clone()).unwrap();
    Ok((ids.into_iter().zip(values).collect(), warnings))
}

fn assert_known(rows: &Rows, set: usize) {
    assert_eq!(rows.len(), 12);
    for at in 0..12 {
        let (value, known) = (rows[&format!("{set}:{at}")][0], target(set, at));
        assert!((value - known).abs() < 1e-6, "{at}: {value} != {known}");
    }
}

fn budget() -> N4aMemoryBudget {
    N4aMemoryBudget::host_allocator()
}

#[test]
fn a_prediction_reads_the_bands_of_the_training() {
    let record = fit(&one(0, &TRAINED));
    let archive = sealed(&record);
    for (bands, warned) in [(&[1200, 1000, 1400, 1100][..], false), (&TURNED, true)] {
        let new = one(1, bands);
        for (rows, warnings) in [
            ask(&record, &new).unwrap(),
            replayed(&archive, &new).unwrap(),
        ] {
            assert_known(&rows, 1);
            let expected = Vec::from_iter(warned.then_some(LEFT_OUT));
            assert_eq!(warnings, expected);
        }
    }
    for (bands, text) in [
        (
            &[1000, 1200, 1300, 1400][..],
            "lacks 1 band(s) of the training data: 1100",
        ),
        (
            &[1000, 1100],
            "lacks 2 band(s) of the training data: 1200, 1400",
        ),
        (
            &[1000, 1100, 1250, 1400],
            "the nearest band to 1200 is 1250",
        ),
    ] {
        for error in [
            ask(&record, &one(1, bands)).unwrap_err(),
            replayed(&archive, &one(1, bands)).unwrap_err(),
        ] {
            assert!(error.contains(text), "{error}");
        }
    }
}

#[test]
fn a_matrix_is_read_by_position_with_a_notice() {
    let record = fit(&one(0, &TRAINED));
    let matrix = |bands: &[u32]| {
        let source = source(1, "nir", bands);
        let request = json!({"model": record, "sample_ids": source["sample_ids"],
            "x": source["array"]["values"]});
        crate::pipeline_workflow::predict(&request, &library(), "bands-matrix")
    };
    let answer = matrix(&TRAINED).unwrap();
    let value = answer["outputs"][0]["predictions"][0]["values"][3][0].as_f64();
    assert!((value.unwrap() - target(1, 3)).abs() < 1e-6);
    let notice = answer["warnings"][0].as_str().unwrap();
    assert!(
        notice.starts_with("cannot check the bands of `nir`"),
        "{notice}"
    );
    assert!(matrix(&TURNED).is_err());
}

#[test]
fn each_of_several_sources_has_its_bands() {
    let two = |set, first: &[u32], second: &[u32]| {
        let sources = json!([source(set, "nir", first), source(set, "swir", second)]);
        dataset(set, sources)
    };
    let record = fit(&two(0, &[1000, 1100], &[1200, 1400]));
    let new = two(1, &[1300, 1100, 1000], &[1400, 1200]);
    for (rows, warnings) in [
        ask(&record, &new).unwrap(),
        replayed(&sealed(&record), &new).unwrap(),
    ] {
        assert_known(&rows, 1);
        assert_eq!(warnings, [LEFT_OUT]);
    }
    let error = ask(&record, &two(1, &[1000, 1100], &[1200, 1300])).unwrap_err();
    assert!(
        error.contains("the source `swir` lacks 1 band(s)"),
        "{error}"
    );
}

/// The attribution of a linear model is its coefficient times the distance to the mean.
#[test]
fn an_explanation_names_the_bands_of_the_training() {
    let record = fit(&one(0, &TRAINED));
    let request = json!({"model": record, "dataset": one(1, &TURNED), "options": {}});
    let answer = crate::pipeline_workflow::explain(&request, &library(), "bands-explain").unwrap();
    let names = TRAINED.map(|band| band.to_string());
    assert_eq!(answer["feature_names"], json!(names));
    assert_eq!(answer["warnings"], json!([LEFT_OUT]));
    for (place, band) in TRAINED.into_iter().enumerate() {
        let mean = (0..12).map(|at| cell(1, at, band)).sum::<f64>() / 12.0;
        for at in 0..12 {
            let own = answer["attributions"][at][place][0].as_f64().unwrap();
            let known = weight(band) * (cell(1, at, band) - mean);
            assert!((own - known).abs() < 1e-6, "{at} {band}: {own} != {known}");
        }
    }
}

/// The model is right on the calibration rows, so an interval has no width.
#[test]
fn a_calibration_and_its_intervals_read_the_bands_of_the_training() {
    let record = fit(&one(0, &TRAINED));
    let ask = |set, key: &str, value: Value| {
        let request = json!({"model": record, "dataset": one(set, &TURNED), key: value});
        calibrate(
            &request.to_string(),
            None,
            None,
            &library(),
            "bands-calibration",
            budget(),
        )
        .unwrap()
    };
    let options = json!({"coverages": [0.8], "multi_target_policy": "marginal",
        "small_sample_policy": "error"});
    let calibration = ask(1, "options", options);
    let radius = &calibration["calibrators"][0]["[]"]["scores"];
    for score in radius.as_array().unwrap() {
        assert!(score.as_f64().unwrap().abs() < 1e-6, "{radius}");
    }
    assert_eq!(calibration["warnings"], json!([LEFT_OUT]));
    let answer = ask(2, "calibration", calibration);
    assert_eq!(answer["warnings"], json!([LEFT_OUT]));
    assert!((answer["predictions"][5][0].as_f64().unwrap() - target(2, 5)).abs() < 1e-6);
}

/// A slope of 0.3 adds -0.15, -0.05, 0.05 and 0.15 to the four bands of the model, so every
/// prediction moves by -15 - 20 - 12.5 + 22.5 = -25.
#[test]
fn a_scenario_changes_the_columns_in_the_order_of_the_model() {
    let record = fit(&one(0, &TRAINED));
    for bands in [&TRAINED[..], &TURNED] {
        let request = json!({"model": record, "dataset": one(1, bands), "mode": "clean_frozen",
            "scenarios": [{"kind": "spectral_slope", "severity": 0.3}]});
        let report = robustness(
            &request.to_string(),
            None,
            &library(),
            "bands-robustness",
            budget(),
        )
        .unwrap();
        let rmse = |case: &Value| case["metrics"][0]["metrics"]["rmse"].as_f64().unwrap();
        assert!(rmse(&report["reference"]) < 1e-6);
        assert!((rmse(&report["scenarios"][0]) - 25.0).abs() < 1e-6);
        let expected = Vec::from_iter((bands.len() == 5).then_some(LEFT_OUT));
        assert_eq!(report["warnings"], json!(expected));
    }
}

#[test]
fn a_transfer_keeps_the_bands_of_its_first_training() {
    let archive = sealed(&fit(&one(0, &TRAINED)));
    let transfer = || RetrainMode::Transfer { new_model: None };
    let made = again(&archive, &one(1, &TURNED), transfer()).unwrap();
    assert!(made.warnings.contains(&LEFT_OUT.to_owned()));
    let (rows, _) = replayed(&made.container, &one(2, &TURNED)).unwrap();
    assert_known(&rows, 2);
    // The archive holds the rows as the model read them.
    assert_known(&stored_rows(&made.container).unwrap().0, 1);
    let other = one(1, &[1000, 1200, 1300, 1400]);
    let error = again(&archive, &other, transfer());
    let error = error.err().unwrap();
    assert!(
        error.contains("lacks 1 band(s) of the training data: 1100"),
        "{error}"
    );
    // A full training fits every step again, so it takes the bands of its rows.
    again(&archive, &one(1, &TURNED), RetrainMode::Full).unwrap();
    again(&archive, &other, RetrainMode::Full).unwrap();
}
