//! Calibration from the predictions of any model. Every quantile here is read by hand.
use nirs4all::conformal::{conformal_request, PredictionCalibration};
use serde_json::{json, Value};

fn request(value: Value) -> Result<Value, String> {
    conformal_request(&value.to_string())
}

fn options(coverages: Value) -> Value {
    json!({"coverages": coverages, "multi_target_policy": "marginal",
        "small_sample_policy": "error", "training_ids": []})
}

fn with(mut value: Value, changes: Value) -> Value {
    for (key, change) in changes.as_object().unwrap() {
        value[key] = change.clone();
    }
    value
}

fn calibrate(rows: &Value, options: &Value) -> Result<Value, String> {
    request(json!({"rows": rows, "options": options}))
}

fn apply(calibration: &Value, rows: Value) -> Result<Value, String> {
    request(json!({"calibration": calibration, "rows": rows}))
}

/// Three samples, two scans each. The errors are 1 5, 2 2 and 3 4.
fn scans() -> Value {
    json!({"sample_ids": ["a", "a", "b", "b", "c", "c"],
        "predictions": [[10.0], [10.0], [20.0], [20.0], [30.0], [30.0]],
        "truth": [[11], [5], [22], [18], [33], [34]]})
}

fn finite(value: f64) -> Value {
    json!({"status": "finite", "value": value})
}

#[test]
fn a_sample_gives_one_score_whatever_its_number_of_scans() {
    // Scores 2, 4, 5. Rank ceil(4 * 0.5) = 2 gives 4, rank ceil(4 * 0.75) = 3 gives 5.
    let calibration = calibrate(&scans(), &options(json!([0.75, 0.5, 0.75]))).unwrap();
    let part = &calibration["calibrators"][0]["[]"];
    assert_eq!(calibration["options"]["coverages"], json!([0.5, 0.75]));
    assert_eq!(part["scores"].as_array().unwrap().len(), 3);
    assert_eq!(part["radii"], json!([finite(4.0), finite(5.0)]));
    assert_eq!(calibration["guarantee"], "active");
    assert_eq!(calibration["warnings"], json!([]));

    // Scans taken as samples have the scores 1 2 2 3 4 5: rank ceil(7 * 0.5) = 4 gives 3.
    let split = with(
        scans(),
        json!({"sample_ids": ["1", "2", "3", "4", "5", "6"]}),
    );
    let split = calibrate(&split, &options(json!([0.5]))).unwrap();
    assert_eq!(split["calibrators"][0]["[]"]["radii"], json!([finite(3.0)]));

    // Sample d is covered, one scan of sample e is not: 3 rows of 4, 1 sample of 2.
    let new = json!({"sample_ids": ["d", "d", "e", "e"], "truth": [[4], [-4], [0], [4.5]],
        "predictions": [[0.0], [0.0], [0.0], [0.0]]});
    let result = apply(&calibration, new).unwrap()["results"][0].clone();
    assert_eq!(result["cells"][0][0]["lower"], -4.0);
    assert_eq!(result["cells"][0][0]["upper"], 4.0);
    assert_eq!(result["row_metrics"]["observed_coverage"], 0.75);
    assert_eq!(result["row_metrics"]["mean_width"], 8.0);
    assert_eq!(
        [&result["n_covered_units"], &result["n_units"]],
        [&json!(1), &json!(2)]
    );
    assert_eq!(result["unit_coverage"], 0.5);
}

#[test]
fn a_named_unit_holds_whole_samples() {
    // Plots p (samples a and b, score 5) and q (c, score 4): rank ceil(3 * 0.5) = 2 gives 5.
    let plots = |ids: Value| with(scans(), json!({"unit_ids": ids}));
    let by_plot = with(options(json!([0.5])), json!({"unit": "plot"}));
    let rows = plots(json!(["p", "p", "p", "p", "q", "q"]));
    let unchecked = calibrate(&rows, &by_plot).unwrap();
    let part = &unchecked["calibrators"][0]["[]"];
    assert_eq!(part["radii"], json!([finite(5.0)]));
    // The training samples are known here, not their plots.
    assert_eq!(unchecked["training_overlap"], "not checked");

    let error = calibrate(&plots(json!(["p", "q", "p", "p", "q", "q"])), &by_plot).unwrap_err();
    assert!(error.contains("sample a is in two units"), "{error}");
    let error = calibrate(&scans(), &by_plot).unwrap_err();
    assert!(error.contains("must give the plot of each row"), "{error}");
    assert!(calibrate(&rows, &options(json!([0.5]))).is_err());

    // A new sample of a calibration plot is not a new unit.
    let new = json!({"sample_ids": ["d"], "unit_ids": ["q"], "predictions": [[0.0]]});
    let error = apply(&unchecked, new).unwrap_err();
    assert!(error.contains("used to calibrate: q"), "{error}");
}

#[test]
fn each_group_has_its_own_rank() {
    // north: scores 1 2 3, rank 2 is 2. south: 10 20 30, rank 2 is 20.
    let rows = json!({"sample_ids": ["a", "b", "c", "d", "e", "f"],
        "predictions": [[0.0], [0.0], [0.0], [0.0], [0.0], [0.0]],
        "truth": [[1], [2], [3], [10], [20], [30]],
        "groups": {"site": ["n", "n", "n", "s", "s", "s"], "year": [1, 1.0, "1", 2, 2, 2]}});
    let by_site = with(options(json!([0.5])), json!({"group_by": ["site", "year"]}));
    let calibration = calibrate(&rows, &by_site).unwrap();
    let new = |site: &str| json!({"sample_ids": ["x"], "predictions": [[0.0]], "groups": {"site": [site], "year": [2]}});
    let result = apply(&calibration, new("s")).unwrap();
    assert_eq!(result["results"][0]["cells"][0][0]["upper"], 20.0);
    let error = apply(&calibration, new("w")).unwrap_err();
    assert!(error.contains(r#"[\"w\",\"2\"]"#), "{error}");

    // Three units do not reach 0.8, which needs four.
    let large = with(by_site, json!({"coverages": [0.5, 0.8]}));
    let error = calibrate(&rows, &large).unwrap_err();
    assert!(
        error.contains(r#"group ["n","1"] has 3 independent units, coverage 0.8 needs 4"#),
        "{error}"
    );
    let large = with(large, json!({"small_sample_policy": "unbounded"}));
    let calibration = calibrate(&rows, &large).unwrap();
    assert_eq!(calibration["warnings"].as_array().unwrap().len(), 2);
    let result = apply(&calibration, new("s")).unwrap();
    assert_eq!(result["results"][0]["cells"][0][0]["upper"], 20.0);
    assert_eq!(
        result["results"][1]["cells"],
        json!([[{"status": "unbounded"}]])
    );
}

#[test]
fn several_targets_have_one_radius_each_or_one_together() {
    // Errors: 1 6, 2 5, 3 4. Each target: rank 2 gives 2 and 5. Together: 6 5 4 gives 5.
    let rows = json!({"sample_ids": ["a", "b", "c"], "predictions": [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        "truth": [[1, 6], [2, 5], [3, 4]]});
    let new = json!({"sample_ids": ["d"], "predictions": [[0.0, 0.0]], "truth": [[2, 5.5]]});
    let marginal = calibrate(&rows, &options(json!([0.5]))).unwrap();
    let result = apply(&marginal, new.clone()).unwrap();
    assert_eq!(result["results"][0]["columns"], json!([0]));
    assert_eq!(result["results"][0]["cells"][0][0]["upper"], 2.0);
    assert_eq!(result["results"][0]["unit_coverage"], 1.0);
    assert_eq!(result["results"][1]["cells"][0][0]["upper"], 5.0);
    assert_eq!(result["results"][1]["unit_coverage"], 0.0);
    let joint = with(
        options(json!([0.5])),
        json!({"multi_target_policy": "joint_max"}),
    );
    let result = apply(&calibrate(&rows, &joint).unwrap(), new).unwrap();
    assert_eq!(result["results"].as_array().unwrap().len(), 1);
    assert_eq!(result["results"][0]["cells"][0][0]["upper"], 5.0);
    assert_eq!(result["results"][0]["unit_coverage"], 0.0);
}

#[test]
fn class_sets_hold_the_observed_class() {
    // Mass above the observed class: 0, 0.5 (tie of 1 and 2) and 0.75. Rank 2 of 3 is 0.5.
    let rows = json!({"sample_ids": ["a", "b", "c"], "truth": [["1"], [2], [2.0]],
        "predictions": [[0.75, 0.25, 0.0], [0.25, 0.25, 0.5], [0.75, 0.25, 0.0]]});
    let classes = with(options(json!([0.5])), json!({"classes": [1, 2, 3]}));
    let calibration = calibrate(&rows, &classes).unwrap();
    let part = &calibration["calibrators"][0]["[]"];
    assert_eq!(part["radii"], json!([finite(0.5)]));
    let new = json!({"sample_ids": ["d", "e"], "truth": [[1], [2]],
        "predictions": [[0.25, 0.25, 0.5], [0.75, 0.125, 0.125]]});
    let result = apply(&calibration, new).unwrap();
    assert_eq!(
        result["results"][0]["sets"],
        json!([[true, true, true], [true, false, false]])
    );
    assert_eq!(result["results"][0]["unit_coverage"], 0.5);
    let error = calibrate(&with(rows, json!({"truth": [[1], [2], [4]]})), &classes).unwrap_err();
    assert!(error.contains("row 2: the model has no class 4"), "{error}");
}

#[test]
fn rows_that_trained_the_model_invalidate_the_guarantee() {
    let trained = |ids: Value| with(options(json!([0.5])), json!({"training_ids": ids}));
    let calibration = calibrate(&scans(), &trained(json!(["c", "z"]))).unwrap();
    assert_eq!(calibration["guarantee"], "invalidated");
    let warning = calibration["warnings"][0].as_str().unwrap();
    assert!(
        warning
            .starts_with("1 of 3 calibration samples were used to train or select this model: c."),
        "{warning}"
    );
    assert!(calibration["options"].get("training_ids").is_none());
    let new = json!({"sample_ids": ["d"], "predictions": [[0.0]]});
    assert_eq!(
        apply(&calibration, new).unwrap()["guarantee"],
        "invalidated"
    );

    // A copy under another name still comes from sample c.
    let names = json!({"sample_ids": ["1", "2", "3", "4", "5", "6"],
        "origin_ids": ["a", "a", "b", "b", "c", "c"]});
    let copies = calibrate(&with(scans(), names), &trained(json!(["c"]))).unwrap();
    assert_eq!(copies["guarantee"], "invalidated");
    assert_eq!(copies["sample_ids"], json!(["a", "b", "c"]));

    // Plot "c" and training sample "c" are different things.
    let plots = with(
        scans(),
        json!({"sample_ids": ["1", "1", "2", "2", "3", "3"],
        "unit_ids": ["a", "a", "b", "b", "c", "c"]}),
    );
    let by_plot = |units: Value| {
        with(
            trained(json!(["c"])),
            json!({"unit": "plot", "training_unit_ids": units}),
        )
    };
    let other = calibrate(&plots, &by_plot(json!(["z"]))).unwrap();
    assert_eq!(other["training_overlap"], "none");
    let same = calibrate(&plots, &by_plot(json!(["c"]))).unwrap();
    assert_eq!(same["guarantee"], "invalidated");

    let mut unknown = options(json!([0.5]));
    unknown.as_object_mut().unwrap().remove("training_ids");
    let unknown = calibrate(&scans(), &unknown).unwrap();
    assert_eq!(unknown["guarantee"], "active");
    assert_eq!(unknown["training_overlap"], "not checked");
    assert_eq!(unknown["warnings"].as_array().unwrap().len(), 1);
}

#[test]
fn rows_without_a_measured_value_are_refused_by_name() {
    let refused =
        |changes: Value| calibrate(&with(scans(), changes), &options(json!([0.5]))).unwrap_err();
    let error = refused(json!({"augmented": [false, false, true, true, false, false]}));
    assert!(
        error.contains("2 of 6 rows are augmented copies"),
        "{error}"
    );
    assert!(error.ends_with(": b"), "{error}");
    let error = refused(json!({"truth": [[11], [5], [22], [null], [33], [34]]}));
    assert!(error.contains("truth of row 3 is not a number"), "{error}");
    assert!(refused(json!({"truth": [[1]]})).contains("6 rows"));
    assert!(refused(json!({"truth": null})).contains("measured truth"));
    let calibration = calibrate(&scans(), &options(json!([0.5]))).unwrap();
    let error = apply(&calibration, scans()).unwrap_err();
    assert!(
        error.contains("3 samples or units were used to calibrate: a, b, c"),
        "{error}"
    );
}

#[test]
fn a_stored_calibration_is_complete() {
    let calibration = calibrate(&scans(), &options(json!([0.5]))).unwrap();
    let text = calibration.to_string();
    let read = PredictionCalibration::from_value(serde_json::from_str(&text).unwrap()).unwrap();
    assert_eq!(json!(read), calibration);
    let mut other = calibration.clone();
    other["calibrators"][0]["[]"]["radii"] = json!([]);
    assert!(PredictionCalibration::from_value(other).is_err());
    assert!(
        PredictionCalibration::from_value(with(calibration, json!({"calibrators": []}))).is_err()
    );
}

/// Normal numbers from SplitMix64, by the Box-Muller transform.
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn next(&mut self) -> f64 {
        let radius = (-2.0 * (1.0 - self.uniform()).ln()).sqrt();
        radius * (std::f64::consts::TAU * self.uniform()).cos()
    }
}

#[test]
fn calibration_by_sample_keeps_its_promise_and_calibration_by_scan_does_not() {
    const SCANS: usize = 5;
    let mut normal = Normal(20261226);
    // The scans of one sample share its error and add their own.
    let mut rows = |prefix: &str, samples: usize, by_scan: bool| {
        let (mut ids, mut truth) = (Vec::new(), Vec::new());
        for sample in 0..samples {
            let shared = normal.next();
            for scan in 0..SCANS {
                let end = if by_scan {
                    format!(".{scan}")
                } else {
                    String::new()
                };
                ids.push(format!("{prefix}{sample}{end}"));
                truth.push([shared + normal.next()]);
            }
        }
        json!({"sample_ids": ids, "predictions": vec![[0.0]; ids.len()], "truth": truth})
    };
    // 19 samples: rank 18, so that the exact coverage of a new sample is 18 / 20 = 0.9.
    let mut coverage = |by_scan: bool| {
        let total = (0..400).map(|_| {
            let calibration = calibrate(&rows("c", 19, by_scan), &options(json!([0.9]))).unwrap();
            let result = apply(&calibration, rows("n", 20, false)).unwrap();
            result["results"][0]["unit_coverage"].as_f64().unwrap()
        });
        total.sum::<f64>() / 400.0
    };
    let (by_sample, by_scan) = (coverage(false), coverage(true));
    // The standard error of the 400 repetitions is 0.004.
    assert!((by_sample - 0.9).abs() < 0.015, "by sample: {by_sample}");
    assert!(by_scan < 0.8, "by scan: {by_scan}");
}

#[test]
fn a_file_keeps_the_calibration_with_its_model() {
    use nirs4all::conformal::conformal_archive_request;
    let library = std::env::var_os("N4M_LIBRARY_PATH").expect("exact Methods library");
    let library = std::fs::canonicalize(library).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = |name: &str| directory.path().join(name);
    let ids = (0..12).map(|i| format!("t{i:02}")).collect::<Vec<_>>();
    let x = (0..12)
        .map(|row| {
            (0..7)
                .map(|col| (((row + 1) * (col + 1)) as f64 * 0.13).sin() + row as f64 * 0.11)
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let y = x
        .iter()
        .map(|row| 2.0 * row[0] - row[2])
        .collect::<Vec<_>>();
    let record = json!({"schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids, "fold_ids": vec![Value::Null; 12],
        "dataset": {"schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "rows", "sample_ids": ids,
            "sources": [{"name": "spectra", "sample_ids": ids, "representation_id": "signal_1d", "axes": ["sample", "wavelength"],
                "feature_names": null, "axis_units": {}, "axis_coordinates": {}, "array": {"dtype": "float64", "shape": [12, 7], "values": x}}],
            "y": {"dtype": "float64", "shape": [12], "values": y}, "groups": null,
            "partitions": {"dtype": "<U5", "shape": [12], "values": vec!["train"; 12]}}});
    nirs4all::run_dense_regression_workflow(nirs4all::DenseRegressionWorkflowRequest {
        dataset: &nirs4all_io_crate::core::public_dataset::dense_dataset_package(
            &record, "spectra",
        )
        .unwrap(),
        source_id: "spectra",
        components: &[1, 2],
        preprocessing: nirs4all::DenseRegressionPreprocessing::Raw,
        methods_library_path: &library,
        archive_path: &path("model.n4a"),
        run_id: "run:rust:rows",
    })
    .unwrap();
    let keep = |rows: Value, source: &str, target: &str| {
        let request = json!({"rows": rows, "options": options(json!([0.5]))}).to_string();
        conformal_archive_request(
            &request,
            &path(source),
            Some(&path(target)),
            Default::default(),
        )
    };
    let calibration = keep(scans(), "model.n4a", "calibrated.n4a").unwrap();
    assert_eq!(calibration["training_overlap"], "none");
    let new = json!({"sample_ids": ["d"], "predictions": [[0.0]]});
    let read = |file: &str| {
        let request = json!({"rows": new}).to_string();
        conformal_archive_request(&request, &path(file), None, Default::default())
    };
    assert_eq!(read("calibrated.n4a"), apply(&calibration, new.clone()));
    assert!(read("model.n4a")
        .unwrap_err()
        .contains("no readable calibration"));
    assert!(keep(scans(), "calibrated.n4a", "twice.n4a").is_err());
    assert!(!path("twice.n4a").exists());

    // The file names its own training samples: the caller does not need to give them.
    let known = with(
        scans(),
        json!({"sample_ids": ["t03", "t03", "b", "b", "c", "c"]}),
    );
    let known = keep(known, "model.n4a", "known.n4a").unwrap();
    assert_eq!(known["guarantee"], "invalidated");
    assert_eq!(read("known.n4a").unwrap()["guarantee"], "invalidated");

    // The model still predicts from the new file.
    let archive =
        nirs4all::n4a_native_package::load_native_predictor_package(&path("calibrated.n4a"));
    assert!(archive.is_ok(), "{:?}", archive.err());
}
