//! Sources that measured a sample another number of times. IO joins their scans: a run, a
//! prediction and a new training then see the rows that IO makes.
use super::super::{predict_pipeline, retrain_pipeline, run_pipeline};
use crate::native_pipeline_contract::parse_native_pipeline_record;
use nirs4all_io_core::source_scans::joined_record;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

fn library() -> std::path::PathBuf {
    std::env::var("NIRS4ALL_METHODS_LIB").unwrap().into()
}

/// Ten samples, the last two for the test. `a` measures each one twice and `b` three times.
fn data(how: Value) -> Value {
    let samples = (0..10).map(|i| format!("S{i}")).collect::<Vec<_>>();
    let scans = |name: &str, count: usize, shift: f64| {
        let every = (0..10 * count).map(|row| (row / count, row % count));
        let x = |(sample, scan): (usize, usize)| {
            let level = (sample * 7 % 10) as f64;
            [
                level + 0.3 * (scan as f64 + shift).sin(),
                (level * shift).cos() + 0.1 * scan as f64,
            ]
        };
        json!({
            "name": name, "representation_id": "tabular_numeric", "axes": ["sample", "feature"],
            "axis_units": {}, "axis_coordinates": {}, "feature_names": null,
            "sample_ids": every.clone().map(|(sample, _)| &samples[sample]).collect::<Vec<_>>(),
            "array": {"dtype": "float64", "shape": [10 * count, 2], "values": every.map(x).collect::<Vec<_>>()}
        })
    };
    let y = (0..10).map(|i| 1.5 * (i * 7 % 10) as f64 + (i as f64).cos());
    let parts = (0..10).map(|i| if i < 8 { "train" } else { "test" });
    let folds = (0..10).map(|i| (i < 8).then(|| format!("f{}", i % 4)));
    json!({
        "schema": "nirs4all.dataset.v1", "schema_version": 1,
        "origin_ids": samples, "fold_ids": folds.collect::<Vec<_>>(),
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "scans",
            "sample_ids": samples, "groups": null, "repetitions": how,
            "sources": [scans("a", 2, 0.7), scans("b", 3, 1.9)],
            "y": {"dtype": "float64", "shape": [10], "values": y.collect::<Vec<_>>()},
            "partitions": {"dtype": "<U5", "shape": [10], "values": parts.collect::<Vec<_>>()}
        }
    })
}

fn ridge() -> Value {
    json!({"model": {"class": "n4m:models.regularized.ridge", "params": {"alpha": 0.5, "scale_x": false}}})
}

/// One ridge for each source, and one on their predictions.
fn stack() -> Value {
    json!([
        {"branch": {"by_source": true, "missing_source_policy": "zero_with_indicator", "steps": [ridge()]}},
        {"merge": "predictions"},
        ridge(),
    ])
}

fn fit(dsl: &Value, data: &Value) -> Result<Value, String> {
    let pipeline = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
    let record = json!({"dataset": data, "pipeline": pipeline});
    Ok(run_pipeline(&record, "", &library(), "scans")?)
}

fn best(run: &Value) -> Value {
    crate::results_read::read_results(&run["results"], &json!({"name": "best"})).unwrap()[0].clone()
}

#[test]
fn every_way_runs_as_the_rows_that_io_joins() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    for (join, recipe, rows) in [
        ("mean", json!([ridge()]), 8),
        ("median", json!([ridge()]), 8),
        ("columns", json!([ridge()]), 8),
        ("combinations", json!([ridge()]), 48),
        ("rows", stack(), 40),
    ] {
        let scans = data(json!({"join": join}));
        let run = fit(&recipe, &scans).unwrap_or_else(|error| panic!("{join}: {error}"));
        let shown = best(&run);
        assert_eq!(
            shown["cv"]["sample_ids"].as_array().unwrap().len(),
            rows,
            "{join}"
        );
        let (joined, drawn) = joined_record(&scans).unwrap().unwrap();
        assert_eq!(drawn, None);
        let by_hand = best(&fit(&recipe, &joined).unwrap());
        for part in ["cv", "final"] {
            assert_eq!(shown[part]["y_pred"], by_hand[part]["y_pred"], "{join}");
        }

        if !["combinations", "rows"].contains(&join) {
            continue;
        }
        // New scans are joined as those of the training, and so are the rows of a new training.
        let stored = parse_native_pipeline_record(&run.to_string()).unwrap();
        let ask = |rows: &Value| {
            let request = json!({"model": stored, "dataset": rows});
            predict_pipeline(&request, &library(), "scans-replay").unwrap()["outputs"].take()
        };
        assert_eq!(ask(&scans), ask(&joined), "{join}");
        if join == "rows" {
            continue;
        }
        let again = |rows: &Value| {
            let model = retrain_pipeline(&run, rows, None, &library(), "scans-again").unwrap();
            let request = json!({"model": model, "dataset": joined});
            predict_pipeline(&request, &library(), "scans-replay").unwrap()["outputs"].take()
        };
        assert_eq!(again(&scans), again(&joined), "{join}");
    }
}

/// The final model of the stack reads one prediction of each source for each sample.
#[test]
fn the_rows_of_a_sample_get_one_prediction_below_and_above_the_stack() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let run = fit(&stack(), &data(json!({"join": "rows"}))).unwrap();
    let shown = best(&run);
    for part in ["cv", "final"] {
        let ids = shown[part]["sample_ids"].as_array().unwrap();
        let mut samples = BTreeMap::<&str, BTreeSet<String>>::new();
        for (id, value) in ids.iter().zip(shown[part]["y_pred"].as_array().unwrap()) {
            let sample = id.as_str().unwrap().split(':').next().unwrap();
            samples.entry(sample).or_default().insert(value.to_string());
        }
        assert!(samples.len() > 1);
        assert!(
            samples.values().all(|values| values.len() == 1),
            "{samples:?}"
        );
    }
}

#[test]
fn a_draw_is_told_with_its_seed() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let how = json!({"join": "combinations", "limit": 4, "seed": 7});
    let run = fit(&json!([ridge()]), &data(how)).unwrap();
    let warnings = run["training_outcome"]["warnings"].to_string();
    assert!(warnings.contains("The seed is 7"), "{warnings}");
    assert_eq!(best(&run)["cv"]["sample_ids"].as_array().unwrap().len(), 32);
}
