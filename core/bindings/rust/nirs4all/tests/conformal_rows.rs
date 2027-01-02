//! Calibration from the predictions of any model. Every quantile here is read by hand.
use nirs4all::conformal::{calibrate_predictions, PredictionCalibration};
use serde_json::{json, Value};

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
    let rows = serde_json::from_value(rows.clone()).map_err(|e| e.to_string())?;
    let options = serde_json::from_value(options.clone()).map_err(|e| e.to_string())?;
    Ok(json!(calibrate_predictions(&rows, &options)?))
}

fn apply(calibration: &Value, rows: Value) -> Result<Value, String> {
    let rows = serde_json::from_value(rows).map_err(|e| e.to_string())?;
    PredictionCalibration::from_value(calibration.clone())?.apply(&rows)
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
fn a_space_around_a_name_does_not_hide_a_sample() {
    let calibration = calibrate(&scans(), &options(json!([0.5]))).unwrap();
    let new = json!({"sample_ids": ["a "], "predictions": [[1.0]]});
    let refused = |answer: Result<Value, String>| {
        let error = answer.unwrap_err();
        assert!(error.contains("spaces around it"), "{error}");
    };
    refused(apply(&calibration, new));
    let padded = with(
        scans(),
        json!({"sample_ids": ["a", "a", "b", "b", " c", " c"]}),
    );
    refused(calibrate(&padded, &options(json!([0.5]))));
    let sites = with(
        scans(),
        json!({"groups": {"site": ["n", "n", "n ", "n ", "n", "n"]}}),
    );
    let by_site = with(options(json!([0.5])), json!({"group_by": ["site"]}));
    refused(calibrate(&sites, &by_site));

    // The samples of a model can come from a file with such names.
    let trained = with(options(json!([0.5])), json!({"training_ids": [" b "]}));
    let calibration = calibrate(&scans(), &trained).unwrap();
    assert_eq!(calibration["guarantee"], "invalidated");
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
    let without = |groups: Value| apply(&calibration, with(new("s"), json!({"groups": groups})));
    let error = without(json!({"year": [2], "site": [null]})).unwrap_err();
    assert!(error.contains("null"), "{error}");
    // Every new row says its group.
    for groups in [json!({"year": [2]}), json!({"site": [], "year": [2]})] {
        let error = apply(&calibration, with(new("s"), json!({"groups": groups}))).unwrap_err();
        assert!(error.contains("must give the site of each row"), "{error}");
    }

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
fn a_unit_in_two_groups_has_a_score_in_each() {
    // Samples a, b and c are measured on both instruments. Rank 2 of 3 on each one:
    // the errors 1 2 3 give 2, and 10 20 30 give 20.
    let rows = json!({"sample_ids": ["a", "b", "c", "a", "b", "c"],
        "predictions": vec![[0.0]; 6], "truth": [[1], [2], [3], [10], [20], [30]],
        "groups": {"instrument": ["x", "x", "x", "y", "y", "y"]}});
    let by_instrument = with(options(json!([0.5])), json!({"group_by": ["instrument"]}));
    let calibration = calibrate(&rows, &by_instrument).unwrap();
    let radii = |group: &str| calibration["calibrators"][0][group]["radii"][0].clone();
    assert_eq!(radii(r#"["x"]"#), finite(2.0));
    assert_eq!(radii(r#"["y"]"#), finite(20.0));
    let warning = calibration["warnings"][0].as_str().unwrap();
    assert!(
        warning.starts_with("3 units have rows in several groups."),
        "{warning}"
    );

    // Sample d is covered on x and not on y, sample e is measured on y only and covered.
    let new = json!({"sample_ids": ["d", "d", "e"], "predictions": vec![[0.0]; 3],
        "truth": [[1], [25], [5]], "groups": {"instrument": ["x", "y", "y"]}});
    let result = apply(&calibration, new).unwrap()["results"][0].clone();
    assert_eq!(
        result["groups"],
        json!({r#"["x"]"#: {"n_covered_units": 1, "n_units": 1, "unit_coverage": 1.0},
            r#"["y"]"#: {"n_covered_units": 1, "n_units": 2, "unit_coverage": 0.5}})
    );
    assert_eq!(result["n_covered_units"], 2);
    assert_eq!(result["n_units"], 3);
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
        warning.starts_with("1 of 3 calibration samples were used to train or select this model."),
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
    let turned = with(
        scans(),
        json!({"sample_ids": ["c", "c", "a", "a", "b", "b"]}),
    );
    let turned = calibrate(&turned, &options(json!([0.5]))).unwrap();
    assert_eq!(turned["sample_ids"], json!(["c", "a", "b"]));
    let mut other = calibration.clone();
    other["calibrators"][0]["[]"]["radii"] = json!([]);
    assert!(PredictionCalibration::from_value(other).is_err());
    // Two groups that exchange their names would exchange their intervals.
    let of_groups = with(
        scans(),
        json!({"groups": {"site": ["a", "a", "b", "b", "a", "a"]}}),
    );
    let of_groups = calibrate(
        &of_groups,
        &json!({"coverages": [0.5], "group_by": ["site"]}),
    );
    let mut other = of_groups.unwrap();
    let groups = other["calibrators"][0].as_object_mut().unwrap();
    let (first, second) = (groups["[\"a\"]"].take(), groups["[\"b\"]"].take());
    assert_ne!(first, second);
    groups["[\"a\"]"] = second;
    groups["[\"b\"]"] = first;
    let error = PredictionCalibration::from_value(other).unwrap_err();
    assert!(error.contains("was changed after it was made"), "{error}");
    // Rows that trained the model leave no guarantee, and a file cannot give it back.
    let trained = with(options(json!([0.5])), json!({"training_ids": ["a"]}));
    let trained = calibrate(&scans(), &trained).unwrap();
    assert_eq!(
        (&trained["guarantee"], &calibration["guarantee"]),
        (&json!("invalidated"), &json!("active"))
    );
    for change in [
        json!({"guarantee": calibration["guarantee"]}),
        json!({"sample_ids": []}),
        json!({"unit_ids": []}),
        json!({"calibrators": []}),
    ] {
        let changed = PredictionCalibration::from_value(with(trained.clone(), change.clone()));
        assert!(changed.is_err(), "{change}");
    }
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
fn a_unit_in_two_groups_keeps_the_promise_in_each_group() {
    // Each sample is measured on x, and 70 % of them on y too, three times larger. The two
    // errors of a sample share a part, so its two scores are not independent.
    let mut normal = Normal(20261227);
    let mut rows = |prefix: &str, samples: usize| {
        let (mut ids, mut truth, mut groups) = (Vec::new(), Vec::new(), Vec::new());
        for sample in 0..samples {
            let shared = normal.next();
            for (group, scale) in [("x", 1.0), ("y", 3.0)] {
                let error = scale * (shared + 0.5 * normal.next());
                if group == "x" || sample * 10 < samples * 7 {
                    ids.push(format!("{prefix}{sample}"));
                    truth.push([error]);
                    groups.push(group);
                }
            }
        }
        json!({"sample_ids": ids, "predictions": vec![[0.0]; ids.len()], "truth": truth,
            "groups": {"instrument": groups}})
    };
    // x has 30 samples: rank 28 of 31. y has 21: rank 20 of 22.
    let by_instrument = with(options(json!([0.9])), json!({"group_by": ["instrument"]}));
    let mut sums = [0.0; 2];
    for _ in 0..600 {
        let calibration = calibrate(&rows("c", 30), &by_instrument).unwrap();
        let result = apply(&calibration, rows("n", 20)).unwrap()["results"][0]["groups"].clone();
        for (sum, group) in sums.iter_mut().zip([r#"["x"]"#, r#"["y"]"#]) {
            *sum += result[group]["unit_coverage"].as_f64().unwrap() / 600.0;
        }
    }
    // The standard error of the 600 repetitions is 0.004.
    assert!((sums[0] - 28.0 / 31.0).abs() < 0.015, "x: {}", sums[0]);
    assert!((sums[1] - 20.0 / 22.0).abs() < 0.015, "y: {}", sums[1]);
}

/// The mean coverage of the new units of `rows`, over 400 calibrations.
fn mean_coverage(options: &Value, mut rows: impl FnMut(&str) -> Value) -> Vec<f64> {
    let mut sums = Vec::new();
    for _ in 0..400 {
        let calibration = calibrate(&rows("c"), options).unwrap();
        let answer = apply(&calibration, rows("n")).unwrap();
        let results = answer["results"].as_array().unwrap();
        sums.resize(results.len(), 0.0);
        for (sum, result) in sums.iter_mut().zip(results) {
            *sum += result["unit_coverage"].as_f64().unwrap() / 400.0;
        }
    }
    sums
}

#[test]
fn a_named_unit_keeps_its_promise() {
    // 30 plots of 3 samples. A part of the error belongs to the plot.
    let mut normal = Normal(20261228);
    let coverage = mean_coverage(
        &with(options(json!([0.8])), json!({"unit": "plot"})),
        |prefix| {
            let plot = |at: usize| format!("{prefix}{}", at / 3);
            let mut own = 0.0;
            let mut error = |at: usize| {
                if at.is_multiple_of(3) {
                    own = normal.next();
                }
                [own + normal.next()]
            };
            json!({"sample_ids": (0..90).map(|at| format!("{}.{at}", plot(at))).collect::<Vec<_>>(),
            "unit_ids": (0..90).map(plot).collect::<Vec<_>>(),
            "predictions": vec![[0.0]; 90], "truth": (0..90).map(&mut error).collect::<Vec<_>>()})
        },
    );
    // Rank 25 of 31.
    assert!((coverage[0] - 25.0 / 31.0).abs() < 0.015, "{coverage:?}");
}

#[test]
fn two_targets_keep_their_promise_alone_or_together() {
    let mut normal = Normal(20261229);
    let mut rows = |prefix: &str| {
        let mut row = |_| {
            let first = normal.next();
            [first, 5.0 * (0.5 * first + normal.next())]
        };
        json!({"sample_ids": (0..30).map(|at| format!("{prefix}{at}")).collect::<Vec<_>>(),
            "predictions": vec![[0.0, 0.0]; 30], "truth": (0..30).map(&mut row).collect::<Vec<_>>()})
    };
    for policy in ["marginal", "joint_max"] {
        let options = with(
            options(json!([0.8])),
            json!({"multi_target_policy": policy}),
        );
        let coverage = mean_coverage(&options, &mut rows);
        assert_eq!(coverage.len(), if policy == "marginal" { 2 } else { 1 });
        for one in &coverage {
            assert!((one - 25.0 / 31.0).abs() < 0.015, "{policy}: {coverage:?}");
        }
    }
}

#[test]
fn class_sets_keep_their_promise_with_a_model_that_is_too_sure() {
    // The classes follow the shares `p`, and the model announces their squares.
    let mut normal = Normal(20261230);
    let changes = json!({"classes": ["a", "b", "c"]});
    let coverage = mean_coverage(&with(options(json!([0.8])), changes), |prefix| {
        let (mut shares, mut truth) = (Vec::new(), Vec::new());
        for _ in 0..30 {
            let share = [(); 3].map(|()| normal.next().exp());
            let total = share.iter().sum::<f64>();
            let draw = normal.uniform() * total;
            let class = usize::from(draw > share[0]) + usize::from(draw > share[0] + share[1]);
            truth.push([["a", "b", "c"][class]]);
            let squares = share.map(|one| one * one);
            shares.push(squares.map(|one| one / squares.iter().sum::<f64>()));
        }
        json!({"sample_ids": (0..30).map(|at| format!("{prefix}{at}")).collect::<Vec<_>>(),
            "predictions": shares, "truth": truth})
    });
    // Rows whose first class is right all have the score 0, so the coverage can be above the rank.
    assert!(
        coverage[0] > 25.0 / 31.0 - 0.015 && coverage[0] < 0.9,
        "{coverage:?}"
    );
}

use nirs4all::request::{self, Request};
#[path = "../src/test_fixture.rs"]
#[allow(dead_code)]
mod test_fixture;

#[test]
fn a_file_keeps_the_calibration_with_its_model() {
    use nirs4all::conformal::{calibrate_n4a_predictions, load_n4a_calibration};
    let library = std::env::var_os("N4M_LIBRARY_PATH").expect("exact Methods library");
    let library = std::fs::canonicalize(library).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let path = |name: &str| directory.path().join(name);
    let request = test_fixture::request(json!({"dataset":test_fixture::dense_training_record(),
    "pipeline":{"schema":"dag-ml.pipeline-dsl.v1","dsl":[
        {"model":{"class":"n4m:models.pls.pls_regression","params":{"n_components":1}}}
    ]}}));
    let run =
        nirs4all::pipeline_workflow::run(&request, "spectra", &library, "run:rust:rows").unwrap();
    let trained = run.model(None).unwrap();
    let model = nirs4all::n4a_owner_native::recipe_archive(&trained, Default::default()).unwrap();
    std::fs::write(path("model.n4a"), model.archive_bytes()).unwrap();
    let keep_with = |rows: Value, options: Value, source: &str, target: &str| {
        let calibration = calibrate_n4a_predictions(
            &path(source),
            &serde_json::from_value(rows).unwrap(),
            serde_json::from_value(options).unwrap(),
            &path(target),
            Default::default(),
        )?;
        Ok::<_, String>(json!(calibration))
    };
    let keep = |rows, source, target| keep_with(rows, options(json!([0.5])), source, target);
    // The file of a model does not name the samples of its training, nor those of a calibration.
    let mut unknown = options(json!([0.5]));
    unknown.as_object_mut().unwrap().remove("training_ids");
    let unknown = keep_with(scans(), unknown, "model.n4a", "unknown.n4a").unwrap();
    assert_eq!(unknown["training_overlap"], "not checked");
    let calibration = keep(scans(), "model.n4a", "calibrated.n4a").unwrap();
    assert_eq!(calibration["training_overlap"], "none");
    let stored = load_n4a_calibration(&path("calibrated.n4a"), Default::default()).unwrap();
    assert!(stored.sample_ids.is_empty() && stored.unit_ids.is_empty());
    let new = json!({"sample_ids": ["d"], "predictions": [[0.0]]});
    let read = |file: &str| {
        load_n4a_calibration(&path(file), Default::default())?
            .apply(&serde_json::from_value(new.clone()).unwrap())
    };
    assert_eq!(read("calibrated.n4a"), apply(&calibration, new.clone()));
    assert!(read("model.n4a")
        .unwrap_err()
        .contains("no readable calibration"));
    // A second calibration takes the place of the first one: errors of 2, 4 and 6 give 4 and not 2.
    let wider = with(
        scans(),
        json!({"truth": [[12], [10], [24], [20], [36], [30]]}),
    );
    let second = keep(wider, "calibrated.n4a", "twice.n4a").unwrap();
    let read_again = read("twice.n4a").unwrap();
    assert_eq!(read_again, apply(&second, new.clone()).unwrap());
    assert_eq!(read_again["results"][0]["cells"][0][0]["upper"], 4.0);

    // The caller who knows the samples of the training gives them.
    let known = with(
        scans(),
        json!({"sample_ids": ["s3", "s3", "b", "b", "c", "c"]}),
    );
    let trained = with(options(json!([0.5])), json!({"training_ids": ["s3", "s4"]}));
    let known = keep_with(known, trained, "model.n4a", "known.n4a").unwrap();
    assert_eq!(known["guarantee"], "invalidated");
    assert_eq!(read("known.n4a").unwrap()["guarantee"], "invalidated");

    // The model still predicts from the new file.
    let bytes = std::fs::read(path("calibrated.n4a")).unwrap();
    let archive = nirs4all::n4a::open_owned_n4a_bytes(bytes.into(), Default::default()).unwrap();
    let rows = json!({"x":[[1.,2.,3.,1.,2.,3.,1.]],"sample_ids":["fresh"]});
    let rows = Request::of_json(rows).unwrap();
    let predict = |file| {
        nirs4all::n4a_owner_native::predict_rows(file, &rows, &library, "run:predict").unwrap()
    };
    assert_eq!(predict(&archive)["outputs"], predict(&model)["outputs"]);
}
