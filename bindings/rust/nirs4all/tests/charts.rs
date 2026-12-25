//! Numbers of the chart descriptions, against values computed by hand or with NumPy 2.4.6.
use nirs4all::charts::{chart_json, describe, draw_svg, Chart, Color, Marks};
use serde_json::{json, Value};

fn chart(request: Value) -> Chart {
    describe(&serde_json::from_value(request).unwrap()).unwrap()
}

fn refusal(request: Value) -> String {
    describe(&serde_json::from_value(request).unwrap()).unwrap_err()
}

fn bars(chart: &Chart, panel: usize) -> Vec<(Vec<f64>, Vec<f64>)> {
    let series = chart.panels[panel].series.iter();
    let bars = series.filter_map(|series| match &series.marks {
        Marks::Bars { x, height, .. } => Some((x.clone(), height.clone())),
        _ => None,
    });
    bars.collect()
}

/// 24 spectra of 3 wavenumbers, y = ((7 i) mod 24)^2 / 10, every fourth sample in `test`.
fn dataset(y: Value, task: &str) -> Value {
    let ids: Vec<String> = (0..24).map(|i| format!("s{i}")).collect();
    let folds: Vec<Value> = (0..24)
        .map(|i| {
            if i % 4 == 0 {
                Value::Null
            } else {
                json!(["even", "odd"][i % 2])
            }
        })
        .collect();
    let spectra: Vec<[f64; 3]> = (0..24).map(|i| [f64::from(i), 1.0, 2.0]).collect();
    json!({
        "schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids, "fold_ids": folds,
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "corn",
            "sample_ids": ids, "groups": null, "target_names": ["protein"], "task_type": task, "y": y,
            "partitions": {"dtype": "<U5", "shape": [24], "values":
                (0..24).map(|i| if i % 4 == 0 { "test" } else { "train" }).collect::<Vec<_>>()},
            "sources": [{
                "name": "nir", "sample_ids": ids, "representation_id": "signal_1d",
                "axes": ["sample", "wavelength"], "feature_names": null,
                "axis_units": {"wavelength": "cm-1"},
                "axis_coordinates": {"wavelength": [9000.0, 8000.0, 7000.0]},
                "array": {"dtype": "float64", "shape": [24, 3], "values": spectra},
            }],
        }
    })
}

fn regression() -> Value {
    let y: Vec<f64> = (0..24)
        .map(|i| f64::from(i * 7 % 24).powi(2) / 10.0)
        .collect();
    dataset(
        json!({"dtype": "float64", "shape": [24], "values": y}),
        "regression",
    )
}

#[test]
fn spectra_keep_units_and_direction_and_follow_the_target() {
    let spectra = chart(json!({"chart": "spectra", "dataset": regression()}));
    let panel = &spectra.panels[0];
    assert_eq!(
        (panel.x.label.as_str(), panel.x.unit.as_deref()),
        ("Wavenumber", Some("cm-1"))
    );
    assert!(panel.x.reversed);
    let Marks::Lines { x, y, .. } = &panel.series[0].marks else {
        panic!("lines")
    };
    assert_eq!(x, &[9000.0, 8000.0, 7000.0]);
    // y is 0, 0.1 and 0.4 for the samples 0, 7 and 14.
    assert_eq!(panel.series[0].names[..3], ["s0", "s7", "s14"]);
    assert_eq!(y[1], [Some(7.0), Some(1.0), Some(2.0)]);
    let Color::Values(values) = &panel.series[0].color else {
        panic!("coloured by target")
    };
    assert_eq!(values[..3], [Some(0.0), Some(0.1), Some(0.4)]);
    assert_eq!(panel.color_scale.as_ref().unwrap().high, 52.9);
}

#[test]
fn folds_count_each_sample_once() {
    let folds = chart(json!({"chart": "folds", "dataset": regression()}));
    // Fold 0 validates i % 4 = 2, fold 1 validates i % 4 = 1 and 3.
    let expected = ["T0 (12)", "V0 (6)", "T1 (6)", "V1 (12)", "Test (6)"];
    assert_eq!(folds.panels[0].x.categories.as_ref().unwrap(), &expected);
    let total: usize = bars(&folds, 0).iter().map(|bar| bar.1.len()).sum();
    assert_eq!(total, 12 + 6 + 6 + 12 + 6);

    // The folds of a run replace those of the dataset. One segment for each sample, by class.
    let run = json!({"training_outcome": {"effective_plan": {"fold_set": {"folds": [
        {"fold_id": "f", "train_sample_ids": ["s1", "s2", "s4"], "validation_sample_ids": ["s3"]}]}}}});
    let y: Vec<&str> = (0..24).map(|i| ["low", "high", "medium"][i % 3]).collect();
    let classes = dataset(
        json!({"dtype": "<U6", "shape": [24], "values": y}),
        "classification",
    );
    let folds = chart(json!({"chart": "folds", "dataset": classes, "result": run}));
    let expected = ["T0 (3)", "V0 (1)", "Test (6)"];
    assert_eq!(folds.panels[0].x.categories.as_ref().unwrap(), &expected);
    let colors: Vec<_> = folds.legend.iter().map(|entry| entry.0.as_str()).collect();
    assert_eq!(colors, ["high", "medium", "low"]);
    assert_eq!(bars(&folds, 0)[0], (vec![0.0; 2], vec![1.0; 2]));
}

#[test]
fn a_description_draws_the_same_svg_after_its_json() {
    let request = json!({"chart": "spectra", "dataset": regression()});
    let mut drawn = chart(request);
    drawn.title = "a < b & c".into();
    let svg = draw_svg(&drawn).unwrap();
    assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
    assert!(svg.contains("a &lt; b &amp; c") && svg.contains("Wavenumber (cm-1)"));
    let json = serde_json::to_string(&drawn).unwrap();
    assert_eq!(chart_json(&json, "svg").unwrap(), svg);
    assert_eq!(chart_json(&json, "description").unwrap(), json);
    assert!(chart_json(&json, "pdf").is_err());
    assert!(refusal(json!({"chart": "pie"})).contains("unknown chart"));
}
