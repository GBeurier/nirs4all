//! Check the same observations through the array and model reports.
use super::*;
use crate::diagnostics::diagnostics;
use crate::test_fixture::{dataset, request};
use crate::test_results::{line_score, Run};

#[test]
fn declared_negative() {
    if !available() {
        return;
    }
    for (kind, points) in [
        ("labels", json!([0, 0])),
        ("probabilities", json!([0.1, 0.2])),
    ] {
        let scores = diagnostics(&json!({"task":"classification","truth":[0,0],
            "predicted":points,"prediction_kind":kind,"class_labels":[0,1]}))
        .unwrap();
        assert_eq!(scores["specificity"], 1.);
    }
}

/// A dataset with these measured values, or lists of them. `origins` has the sample of each row.
fn labelled(
    names: &[String],
    mut truth: Value,
    targets: &[String],
    origins: Value,
    partitions: Value,
    copies: Value,
) -> CheckedDataset {
    let count = names.len();
    let rows = truth.as_array_mut().unwrap();
    let shape = match rows[0].as_array() {
        Some(row) => vec![count, row.len()],
        None => vec![count],
    };
    // Numbers beside a number that is written as a text are texts too.
    for column in 0..shape.get(1).copied().unwrap_or(1) {
        let cells = rows.iter_mut().map(|row| match row {
            Value::Array(row) => &mut row[column],
            cell => cell,
        });
        let cells = cells.collect::<Vec<_>>();
        if cells.iter().any(|cell| cell.is_string()) {
            let numbers = cells.into_iter().filter(|cell| cell.is_number());
            numbers.for_each(|cell| *cell = cell.to_string().into());
        }
    }
    dataset(&json!({
        "schema": "nirs4all.dataset.v4", "schema_version": 4,
        "origin_ids": origins, "fold_ids": vec![Value::Null; count], "copy_of": copies,
        "dataset": {
            "name": "scored", "sample_ids": names, "groups": null, "target_names": targets,
            "sources": [{
                "name": "x", "sample_ids": names, "representation_id": "signal_1d",
                "axes": ["sample", "wavelength"], "feature_names": null, "axis_units": {},
                "axis_coordinates": {},
                "array": {"dtype": "float64", "shape": [count, 1], "values": vec![[0.]; count]},
            }],
            "y": {"dtype": "object", "shape": shape, "values": truth},
            "partitions": {"dtype": "<U5", "shape": [count], "values": partitions},
        },
    }))
}

fn named(classes: &[Value]) -> Option<Column> {
    let points = json!({"sample_ids": [], "values": [], "labels": classes});
    Points::deserialize(points).unwrap().labels
}

fn read(truth: Value, mut points: Points, copies: Value) -> (Observed, Vec<Value>) {
    points.sample_ids = (0..points.values.len()).map(|i| i.to_string()).collect();
    let names = points
        .target_names
        .clone()
        .unwrap_or_else(|| vec!["y".into()]);
    // A copy is of the sample of its row.
    let origins = points.sample_ids.iter().enumerate();
    let origins = origins.map(|(row, name)| match &copies[row] {
        Value::Null => json!(name),
        copied => copied.clone(),
    });
    let (origins, parts) = (origins.collect(), json!(vec!["train"; points.values.len()]));
    let data = labelled(&points.sample_ids, truth, &names, origins, parts, copies);
    let mut options = no_intervals();
    let seen = points.rows(&data, None, &mut options, &[]).unwrap();
    let scores = metrics(&seen, &points.targets(&data), &options.classes).unwrap();
    (seen, scores)
}

#[test]
fn a_selector_counts_the_copies_it_leaves_out() {
    let points = Points {
        values: vec![vec![0.]; 4],
        sample_ids: ["a", "b", "c", "d"].map(String::from).to_vec(),
        ..Default::default()
    };
    let data = labelled(
        &points.sample_ids,
        json!([1., 2., 3., 3.]),
        &["y".into()],
        json!(["a", "b", "c", "c"]),
        json!(["test", "test", "train", "train"]),
        json!([null, null, null, "c"]),
    );
    let rows = |selector: Value| points.rows(&data, Some(&selector), &mut no_intervals(), &[]);
    let seen = rows(json!({"partition":"train"})).unwrap();
    assert_eq!(seen.rows.sample_ids, ["c"]);
    assert_eq!(
        seen.rows.warnings,
        ["Excluded 1 copy of training rows from the observations"]
    );
    assert!(rows(json!({"sample":"d"}))
        .err()
        .unwrap()
        .contains("No observations remain"));
}

#[test]
fn text_targets() {
    if !available() {
        return;
    }
    let points = Points {
        values: vec![vec![0.]; 2],
        ..Default::default()
    };
    let (_, score) = read(json!(["3", "4"]), points, Value::Null);
    assert_eq!(score[0]["n_samples"], 2);
    assert_eq!(score[0]["metrics"]["rmse"], 12.5_f64.sqrt());
}

#[test]
fn singleton() {
    if !available() {
        return;
    }
    let points = Points {
        values: vec![vec![0.]],
        ..Default::default()
    };
    let (_, score) = read(json!([3]), points, Value::Null);
    assert_eq!(score[0]["metrics"]["r2"], Value::Null);
}

#[test]
fn class_order() {
    if !available() {
        return;
    }
    for (truth, values, labels, n) in [
        (json!([2, 10]), vec![vec![1., 0.]; 2], None, 2),
        (
            json!([2, null]),
            vec![vec![]; 2],
            named(&[json!(2), json!(2)]),
            1,
        ),
    ] {
        let points = Points {
            values,
            labels,
            classes: vec![json!(2), json!(10)],
            ..Default::default()
        };
        let (_, score) = read(truth, points, Value::Null);
        assert_eq!(score[0]["n_samples"], n);
        assert_eq!(score[0]["metrics"]["specificity_binary"], 1.);
    }
}

#[test]
fn copies_are_not_observations() {
    if !available() {
        return;
    }
    let points = Points {
        values: vec![vec![0.], vec![1.], vec![100.], vec![101.]],
        ..Default::default()
    };
    let (seen, score) = read(json!([0, 1, 0, 1]), points, json!([null, null, "0", "1"]));
    assert_eq!(score[0]["metrics"]["rmse"], 0.);
    assert_eq!(seen.rows.sample_ids, ["0", "1"]);
    assert!(seen.rows.warnings[0].contains("2 copies"));
}

fn available() -> bool {
    let Some(path) = std::env::var_os("NIRS4ALL_METHODS_LIB") else {
        return false;
    };
    configure_methods_runtime_for_source(Path::new(&path)).unwrap();
    true
}

fn fixture() -> Value {
    serde_json::from_str(include_str!("../tests/fixtures/methods/scoring.json")).unwrap()
}

fn check(actual: &Value, expected: &Value, case: &str) {
    for (name, want) in expected.as_object().unwrap() {
        let got = &actual[name];
        let ok = match want.as_f64() {
            Some(x) => got.as_f64().is_some_and(|v| (v - x).abs() < 1e-11),
            None => got.is_null() || got["float"] == "nan",
        };
        assert!(ok, "{case} {name}: {got}, expected {want}");
    }
}

/// scikit-learn gives 0 or 1 to a score that has nothing to compare. A run gives it no value.
fn withhold_undefined(
    expected: &mut Value,
    truth: &[Value],
    predicted: &[Value],
    classes: &[Value],
) {
    let one_class = |values: &[Value]| values.iter().all(|value| *value == values[0]);
    if one_class(truth) || one_class(predicted) {
        expected["matthews_corrcoef"] = Value::Null;
    }
    let no_negative = match classes {
        [negative, _] => !truth.contains(negative),
        // The first of the two classes that the rows show is the negative one.
        [_] => {
            let seen = Vec::from_iter(truth.iter().chain(predicted));
            let first = seen
                .iter()
                .min_by(|a, b| a.as_f64().partial_cmp(&b.as_f64()).unwrap());
            let alone = seen.iter().all(|value| *value == seen[0]);
            alone || first.is_some_and(|first| !truth.contains(first))
        }
        _ => one_class(truth),
    };
    if no_negative {
        expected["specificity"] = Value::Null;
    }
}

fn probabilities(case: &Value) -> Vec<Vec<f64>> {
    case["probabilities"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|row| match row.as_f64() {
            Some(p) => vec![1. - p, p],
            None => serde_json::from_value(row.clone()).unwrap(),
        })
        .collect()
}

#[test]
fn arrays_and_robustness_match_sklearn() {
    if !available() {
        return;
    }
    let fixture = fixture();
    for (i, case) in fixture["cases"].as_array().unwrap().iter().enumerate() {
        let truth = case["truth"].as_array().unwrap();
        let predicted = case["predicted"].as_array().unwrap();
        let expected = &case["expected"];
        let mut points = Points::default();
        if case["task"] == "regression" {
            points.values = serde_json::from_value(case["predicted"].clone()).unwrap();
            let names: Vec<_> = (0..points.values[0].len())
                .map(|i| format!("y{i}"))
                .collect();
            points.target_names = Some(names);
            if truth
                .iter()
                .flat_map(|row| row.as_array().unwrap())
                .any(|v| !v.is_number())
            {
                assert!(diagnostics(case).is_err());
                for column in 0..points.values[0].len() {
                    let pairs = truth.iter().zip(predicted);
                    let (y, p): (Vec<_>, Vec<_>) = pairs
                        .filter_map(|(a, b)| {
                            let text = |text: &str| text.parse().ok();
                            let measured = a[column].as_str().map_or(a[column].as_f64(), text);
                            Some((measured?, &b[column]))
                        })
                        .unzip();
                    let got =
                        diagnostics(&json!({"task":"regression","truth":y,"predicted":p})).unwrap();
                    check(
                        &got,
                        case["columns"].get(column).unwrap_or(expected),
                        &format!("column {i}"),
                    );
                }
            } else {
                check(&diagnostics(case).unwrap(), expected, &format!("array {i}"));
            }
        } else {
            points.classes = case["class_labels"].as_array().unwrap().clone();
            points.values = probabilities(case);
            let mut array = case.clone();
            if points.values.is_empty() {
                points.labels = named(predicted);
                points.values = vec![vec![]; truth.len()];
            } else {
                array["prediction_kind"] = json!("probabilities");
                array["predicted"] = case["probabilities"].clone();
            }
            let codes = |rows: &[Value]| {
                rows.iter()
                    .map(|value| points.classes.iter().position(|v| v == value).unwrap() as f64)
                    .collect::<Vec<_>>()
            };
            let labels: Vec<_> = (0..points.classes.len()).map(|i| i as f64).collect();
            let rows = dag_ml_core::ScoredRows {
                truth: &codes(truth),
                predicted: &codes(predicted),
                classes: None,
                class_labels: Some(&labels),
                mask: None,
                width: 1,
                probabilities: &probabilities(case).concat(),
                scales: None,
            };
            let metrics = dag_ml_core::RegressionMetricKind::for_task(true);
            let stored = metrics.map(|metric| (metric.name(), rows.score(metric, None).ok()));
            let stored = json!(BTreeMap::from_iter(stored));
            let mut wanted = expected.clone();
            withhold_undefined(&mut wanted, truth, predicted, &points.classes);
            check(&stored, &wanted, &format!("stored {i}"));
            check(
                &diagnostics(&array).unwrap(),
                expected,
                &format!("array {i}"),
            );
        }
        let (_, reports) = read(case["truth"].clone(), points, Value::Null);
        for (j, report) in reports.iter().enumerate() {
            let mut expected = case["columns"].get(j).unwrap_or(expected).clone();
            for name in ["roc_auc", "log_loss"] {
                expected.as_object_mut().unwrap().remove(name);
            }
            check(
                &report["metrics"],
                &expected,
                &format!("robustness {i} target {j}"),
            );
        }
    }
}

#[test]
fn pooled_scores_match_sklearn_in_every_order() {
    if !available() {
        return;
    }
    let fixture = fixture();
    for (i, pool) in fixture["pools"].as_array().unwrap().iter().enumerate() {
        for order in fixture["orders"].as_array().unwrap() {
            let cases = pool["cases"].as_array().unwrap();
            let mut folds = Vec::new();
            for at in order.as_array().unwrap() {
                let j = at.as_u64().unwrap() as usize;
                let mut fold = fixture["cases"][cases[j].as_u64().unwrap() as usize].clone();
                if pool["partial"] == true && j == 0 {
                    fold["class_labels"] = json!([fold["predicted"][0]]);
                    fold["probabilities"] = json!([[1.]]);
                }
                folds.push(fold);
            }
            let task = folds[0]["task"].clone();
            let mut request = json!({"task":task,"folds":folds});
            if task == "regression" {
                request["metric"] = json!("rmse");
                check(
                    &diagnostics(&request).unwrap(),
                    &json!({"pooled":pool["rmsecv"]}),
                    "rmsecv",
                );
            } else {
                for (key, value) in pool["expected"].as_object().unwrap() {
                    request["metric"] = json!(key);
                    check(
                        &diagnostics(&request).unwrap(),
                        &json!({"pooled":value}),
                        &format!("pool {i} {key} {order}"),
                    );
                }
            }
            run_scores(&folds, pool, i);
        }
    }
}

// Keep numeric labels as given. A run encodes text labels as model class numbers.
fn run_scores(folds: &[Value], pool: &Value, i: usize) {
    use dag_ml_core as dag;
    let axis = pool["class_labels"].as_array();
    let codes = |v: &Value| {
        v.as_array()
            .unwrap()
            .iter()
            .map(|name| {
                name.as_f64()
                    .unwrap_or_else(|| axis.unwrap().iter().position(|x| x == name).unwrap() as f64)
            })
            .collect::<Vec<_>>()
    };
    let matrix = |v: &Value| match axis {
        Some(_) => codes(v).into_iter().map(|c| vec![c]).collect::<Vec<_>>(),
        None => serde_json::from_value(v.clone()).unwrap(),
    };
    let metrics: Vec<_> = pool["expected"]
        .as_object()
        .unwrap()
        .keys()
        .filter_map(|k| dag::RegressionMetricKind::from_name(k))
        .collect();
    let mut predictions = Vec::new();
    let mut distributions = Vec::new();
    let mut records = Vec::new();
    for (j, f) in folds.iter().enumerate() {
        let values = matrix(&f["predicted"]);
        let block = dag::PredictionBlock {
            prediction_id: None,
            producer_node: dag::NodeId::new("model").unwrap(),
            producer_port: None,
            partition: dag::PredictionPartition::Validation,
            fold_id: Some(dag::FoldId::new(format!("f{j}")).unwrap()),
            sample_ids: (0..values.len())
                .map(|r| dag::SampleId::new(format!("s{j}-{r}")).unwrap())
                .collect(),
            target_names: (0..values[0].len()).map(|k| format!("y{k}")).collect(),
            values: values.into(),
        };
        let targets = dag::RegressionTargetBlock {
            level: dag::PredictionLevel::Sample,
            validity_masks: None,
            values: matrix(&f["truth"]).into(),
            unit_ids: block
                .sample_ids
                .iter()
                .cloned()
                .map(dag::PredictionUnitId::Sample)
                .collect(),
            target_names: block.target_names.clone(),
        };
        let mut expected = f["expected"].clone();
        let report = if axis.is_some() {
            let probs = dag::ClassificationProbabilityBlock {
                point_is_class_label: true,
                producer_node: block.producer_node.clone(),
                producer_port: None,
                partition: block.partition.clone(),
                fold_id: block.fold_id.clone(),
                sample_ids: block.sample_ids.clone(),
                class_labels: codes(&f["class_labels"]),
                values: probabilities(f).into(),
            };
            let report =
                dag::score_prediction_with_class_probabilities(&block, &probs, &targets, &metrics)
                    .unwrap();
            if probs.class_labels.len() == 1 {
                // A sole class gives no probability for the held-out class.
                expected["log_loss"] = Value::Null;
            }
            let [truth, predicted, classes] = ["truth", "predicted", "class_labels"].map(|key| {
                let codes = codes(&f[key]).into_iter();
                codes.map(Value::from).collect::<Vec<_>>()
            });
            withhold_undefined(&mut expected, &truth, &predicted, &classes);
            distributions.push(probs);
            report
        } else {
            if (0..block.target_names.len()).any(|k| {
                targets
                    .values
                    .iter()
                    .all(|row| row[k] == targets.values[0][k])
            }) {
                expected["r2"] = Value::Null;
                expected["explained_variance"] = Value::Null;
            }
            dag::score_regression_prediction_block(&block, &targets, &metrics).unwrap()
        };
        check(
            &json!(report.metrics),
            &expected,
            &format!("run {i} fold {j}"),
        );
        records.push(dag::RegressionTargetRecord {
            producer_node: block.producer_node.clone(),
            producer_port: None,
            variant_id: None,
            partition: block.partition.clone(),
            fold_id: block.fold_id.clone(),
            block: targets,
        });
        predictions.push(block);
    }
    let cv = dag::cross_fold_validation_reports_with_probabilities(
        &predictions,
        &distributions,
        &records,
        &metrics,
        dag::FoldPartitionMode::Partition,
    )
    .unwrap();
    check(
        &json!(cv.reports[0].metrics),
        &pool["expected"],
        &format!("run {i} pooled"),
    );
}

#[test]
fn a_class_seen_only_in_validation() {
    if !available() {
        return;
    }
    let truth = json!([0, 1, 1, 1]);
    let points = Points {
        classes: vec![json!(1)],
        values: vec![vec![1.]; 4],
        ..Default::default()
    };
    let (_, scores) = read(truth.clone(), points, Value::Null);
    let pooled = diagnostics(&json!({"task":"classification","metric":"specificity",
        "folds":[{"truth":truth,"class_labels":[1],"predicted":[1,1,1,1]}]}))
    .unwrap();
    assert_eq!(
        json!([scores[0]["metrics"]["specificity"], pooled["pooled"]]),
        json!([0., 0.])
    );
}

/// The fixture starts with the user's targets, before any transformation or class encoding.
fn recipe(case: &Value) -> (Value, Value) {
    let mut raw = json!({"targets":case["targets"],"partitions":{"train":9,"test":[9,10,11]}});
    if let Some(names) = case.get("target_names") {
        raw["target_names"] = names.clone();
    } else if case["targets"].as_array().unwrap().len() == 2 {
        raw["target_names"] = json!(["first", "second"]);
    }
    let kind = case["kind"].as_str().unwrap();
    let mut steps = Vec::new();
    let model = if case["model"] == "ridge" {
        if matches!(kind, "log" | "scale") {
            let step = if kind == "scale" {
                "n4m:preprocessing.scaling.standard_scale"
            } else {
                "toy:lib.Log"
            };
            steps.push(json!({"y_processing":step}));
        }
        json!({"class":"n4m:models.regularized.ridge","params":{"alpha":0.3,"scale_x":false}})
    } else {
        let n = case["classes"].as_array().unwrap().len();
        match kind {
            "fixed" => steps.push(
                json!({"y_processing":{"class":"n4m:preprocessing.resampling.range_discretizer",
                "params":{"edges":&[11.,13.][..n-1]}}}),
            ),
            "learned" | "measured" | "cuts" => steps.push(
                json!({"y_processing":{"class":"n4m:preprocessing.resampling.kbins_discretizer",
                "params":{"n_bins":n,"strategy":"uniform"}}}),
            ),
            _ => raw["task_type"] = json!("classification"),
        }
        let mut params = json!({"n_components":1});
        if matches!(kind, "selected" | "cuts") {
            params["fit_inputs"] = json!({"labels":{"target":"second"}});
        }
        let model = case["model"].as_str().unwrap();
        json!({"class":format!("n4m:models.classification.{model}"),"params":params})
    };
    steps.push(json!({"model":model}));
    let read = json!({"rows":raw,"matrices":[case["x"]]});
    let (read, _) = crate::dataset_read::read_dataset(read).unwrap();
    let mut data = read.record();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    for i in 0..9 {
        data["fold_ids"][i] = json!(format!("f{}", i / 3));
    }
    (data, json!({"schema":"dag-ml.pipeline-dsl.v1","dsl":steps}))
}

fn check_run(case: &Value, run: &Run) {
    let name = case["name"].as_str().unwrap();
    let store = run.store();
    let target = store.models[0].outputs[0].targets[0] as usize;
    let classes = store.samples.targets[target].classes.as_ref();
    let number = |class: &Value| {
        let mut names = classes.unwrap().iter();
        names.position(|name| class == name.as_str()).unwrap()
    };
    for (fold, expected) in case["expected"].as_object().unwrap() {
        // The fixture calls `avg` the predictions of all the folds, and `final` the refit.
        let line = run.line(match fold.as_str() {
            "final" => json!({"partition":"test","fold":"refit"}),
            "avg" => json!({"partition":"cv","fold":"folds"}),
            fold => json!({"partition":"cv","fold":fold}),
        });
        let keys: &[&str] = if case["model"] == "ridge" {
            &["rmse", "mse", "mae", "r2"]
        } else {
            &["accuracy", "balanced_accuracy", "f1"]
        };
        let mut wanted = expected.clone();
        wanted
            .as_object_mut()
            .unwrap()
            .retain(|k, _| keys.contains(&k.as_str()));
        let scores = keys.iter().map(|key| (*key, line_score(store, &line, key)));
        let scores = scores.map(|(key, score)| (key, score.ok()));
        let scores = json!(BTreeMap::from_iter(scores));
        check(&scores, &wanted, &format!("{name} run {fold}"));
        let places = line["places"].as_array().unwrap();
        let truth: Value = places
            .iter()
            .map(|i| case["truth"][i.as_u64().unwrap() as usize].clone())
            .collect();
        let mut input = match case["classes"].as_array() {
            Some(axis) => {
                let predicted = line["predicted"].as_array().unwrap().iter();
                let predicted = predicted.map(number).collect::<Vec<_>>();
                let mut input = json!({"task":"classification","truth":truth,"predicted":predicted,
                    "class_labels":(0..axis.len()).collect::<Vec<_>>()});
                if case["model"] == "pls_logistic" {
                    // A class that a fold did not learn has no column.
                    let learned = line["probabilities"]["classes"].as_array().unwrap().iter();
                    let learned = learned.map(number).collect::<Vec<_>>();
                    let rows = line["probabilities"]["values"].as_array().unwrap().iter();
                    let rows = rows.map(|row| {
                        let mut whole = vec![json!(0.); axis.len()];
                        for (class, value) in learned.iter().zip(row.as_array().unwrap()) {
                            whole[*class] = value.clone();
                        }
                        json!(whole)
                    });
                    input["predicted"] = rows.collect();
                    input["prediction_kind"] = json!("probabilities");
                }
                input
            }
            None => json!({"task":"regression","truth":truth,"predicted":line["predicted"]}),
        };
        if case["kind"] == "masked" && fold == "final" {
            for key in ["truth", "predicted"] {
                input[key].as_array_mut().unwrap().remove(0);
            }
        }
        let report = diagnostics(&input);
        if case["kind"] == "missing" && fold == "final" {
            assert!(report.unwrap_err().contains("real numeric"));
        } else {
            check(
                &report.unwrap(),
                expected,
                &format!("{name} diagnostics {fold}"),
            );
        }
    }
}

fn check_calibration(case: &Value, calibration: Value, prediction: &Value) {
    use crate::conformal_rows::ConformalRows;
    if case["classes"].is_array() {
        // The true class ranks first on rows 9 and 11. Only the two-cut case gets row 10 right.
        let scores = &calibration["calibrators"][0]["[]"]["scores"];
        assert_eq!(scores[0], 0.);
        assert_eq!(scores[2], 0.);
        let other = if case["truth"][10] == 1 {
            0.
        } else {
            1. - prediction["y_proba"][1][0].as_f64().unwrap()
        };
        assert!((scores[1].as_f64().unwrap() - other).abs() < 1e-11);
    }
    let read = PredictionCalibration::from_value(calibration).unwrap();
    let mut rows = ConformalRows {
        sample_ids: vec!["a".into(), "b".into()],
        ..Default::default()
    };
    if let Some(axis) = case["classes"].as_array() {
        // At 50% the second of three scores is zero. Only the largest probabilities enter.
        rows.predictions = vec![vec![0.2, 0.8], vec![0.5, 0.5]];
        let mut sets = vec![vec![false, true], vec![true, true]];
        if axis.len() == 3 {
            rows.predictions = vec![vec![0.1, 0.7, 0.2], vec![0.4, 0.4, 0.2]];
            sets = vec![vec![false, true, false], vec![true, true, false]];
        }
        let applied = read.apply(&rows).unwrap();
        assert_eq!(applied["results"][0]["sets"], json!(sets));
    } else {
        let width = case["columns"].as_array().unwrap().len();
        rows.predictions = vec![vec![1.; width], vec![3.; width]];
        let applied = read.apply(&rows).unwrap();
        for col in 0..width {
            let mut errors = [9, 10, 11].map(|i| {
                let p = &prediction["y_pred"][i - 9];
                let p = p.get(col).unwrap_or(p).as_f64().unwrap();
                (case["truth"][i][col].as_f64().unwrap() - p).abs()
            });
            errors.sort_by(f64::total_cmp);
            for (i, p) in [1., 3.].iter().enumerate() {
                check(
                    &applied["results"][col]["cells"][i][0],
                    &json!({"lower":p-errors[1],"upper":p+errors[1]}),
                    "calibrated interval",
                );
            }
        }
    }
}

/// The rows of a written dataset in one partition.
fn part(data: &Value, name: &str) -> Value {
    let rows = selected(&dataset(data), Some(&json!({ "partition": name })));
    rows.unwrap().record()
}

fn check_operations(case: &Value, library: &Path) {
    use crate::n4a_owner_native::{predict_rows, recipe_archive};
    use crate::pipeline_uncertainty::calibrate;
    use crate::run_folder::ModelPlace;
    let (data, pipeline) = recipe(case);
    let name = case["name"].as_str().unwrap();
    let asked = json!({"dataset":data,"pipeline":pipeline});
    let run = crate::test_results::run(&asked, "spectra", library, "scores");
    if case["kind"] == "both" {
        let error = run.unwrap_err().to_string();
        assert!(error.contains("one target"), "{name} run: {error}");
        return;
    }
    let run = run.unwrap();
    check_run(case, &run);
    use crate::pipeline_workflow as workflow;
    let test = part(&data, "test");
    // Repeat the extra fits once per kind of class label and for both regression widths.
    let repeat = case["model"] == "ridge"
        || case["model"] == "pls_logistic" && case["classes"].as_array().unwrap().len() == 2;
    if repeat {
        let asked = request(json!({"dataset":data}));
        let again = workflow::retrain(&run, asked, library, "again").unwrap();
        check_run(case, &Run(again));
        let mut train = part(&data, "train");
        train["fold_ids"] = json!(vec![Value::Null; 9]);
        let (metric, space) = if case["model"] == "ridge" {
            ("rmse", json!({"alpha":[0.3]}))
        } else {
            ("accuracy", json!({"n_components":[1]}))
        };
        let mut search = json!({"dataset":train,"pipeline":pipeline,"score_data":test});
        search["pipeline"]["tuning"] =
            json!({"engine":"n4m","sampler":"grid","metric":metric,"space":space});
        let searched = crate::test_results::run(&search, "spectra", library, "search");
        let searched = searched.unwrap();
        let trials = &searched.outcome.as_ref().unwrap().variant_records;
        check(
            &json!(trials[0]),
            &json!({"score":case["expected"]["final"][metric]}),
            name,
        );
    }
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("model.n4a");
    let archive = recipe_archive(&run, Default::default()).unwrap();
    std::fs::write(&path, archive.archive_bytes()).unwrap();
    let new = request(json!({"dataset":test}));
    let pred = predict_rows(&archive, &new, None, library, "p").unwrap();
    if repeat {
        let why = workflow::explain(&run, &new, library, "why");
        match why {
            Err(err) => assert!(
                case["model"] == "pls_lda" && err.contains("no probability"),
                "{name}: {err}"
            ),
            Ok(why) => {
                assert_eq!(why["rows"]["sample_ids"], pred["sample_ids"]);
                let expected = pred.get("y_proba").unwrap_or(&pred["y_pred"]);
                for (row, want) in why["prediction"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .zip(expected.as_array().unwrap())
                {
                    assert_eq!(row.get(0).filter(|_| !want.is_array()).unwrap_or(row), want);
                }
            }
        }
    }
    let expected = &case["expected"]["final"];
    let mut decisions = expected.clone();
    if case["classes"].is_array() {
        let target = case["targets"]
            .as_array()
            .unwrap()
            .last()
            .unwrap()
            .as_array()
            .unwrap();
        let measured = match case["kind"].as_str() {
            Some("measured") => {
                let text = json!({"prediction":pred,"values":&target[9..]});
                assert!(crate::scoring_targets(&text)
                    .unwrap_err()
                    .contains("write a number"));
                target[9..]
                    .iter()
                    .map(|v| json!(v.as_str().unwrap().parse::<f64>().unwrap()))
                    .collect()
            }
            Some("cuts") => test["dataset"]["y"]["values"].clone(),
            _ => json!(&target[9..]),
        };
        let scoring =
            crate::scoring_targets(&json!({"prediction":pred,"values":measured})).unwrap();
        let mut truth = scoring["scoring"]
            .get("values")
            .cloned()
            .unwrap_or_else(|| json!(measured));
        if case["kind"] == "cuts" {
            truth = truth
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r[1].clone())
                .collect();
        }
        let mut array = json!({"task":"classification","class_labels":case["classes"],"truth":truth,"predicted":pred["y_pred"]});
        if case["kind"] == "masked" {
            for key in ["truth", "predicted"] {
                array[key].as_array_mut().unwrap().remove(0);
            }
        }
        for key in ["roc_auc", "log_loss"] {
            decisions.as_object_mut().unwrap().remove(key);
        }
        check(
            &diagnostics(&array).unwrap(),
            &decisions,
            &format!("{name} exported labels"),
        );
        if case["model"] == "pls_logistic" {
            array["predicted"] = pred["y_proba"].clone();
            if case["kind"] == "masked" {
                array["predicted"].as_array_mut().unwrap().remove(0);
            }
            array["prediction_kind"] = json!("probabilities");
            check(
                &diagnostics(&array).unwrap(),
                expected,
                &format!("{name} exported probabilities"),
            );
        }
    } else {
        for (col, want) in case["columns"].as_array().unwrap().iter().enumerate() {
            let (truth, points): (Vec<_>, Vec<_>) = (0..3)
                .filter_map(|i| {
                    let p = &pred["y_pred"][i];
                    Some((case["truth"][i + 9][col].as_f64()?, p.get(col).unwrap_or(p)))
                })
                .unzip();
            let array = json!({"task":"regression","truth":truth,"predicted":points});
            check(
                &diagnostics(&array).unwrap(),
                want,
                &format!("{name} exported column {col}"),
            );
        }
    }
    let mut queries = vec![test];
    if case["kind"] == "cuts" {
        let mut held = case.clone();
        for columns in [
            json!([case["targets"][1], case["targets"][0]]),
            json!([case["targets"][1]]),
        ] {
            held["targets"] = columns;
            held["target_names"] = if held["targets"].as_array().unwrap().len() == 2 {
                json!(["second", "first"])
            } else {
                json!(["second"])
            };
            let (other, _) = recipe(&held);
            let query = part(&other, "test");
            let measured = &query["dataset"];
            let scored = crate::scoring_targets(&json!({
                "prediction":pred, "values":measured["y"]["values"], "target_names":measured["target_names"]
            })).unwrap();
            for (row, want) in scored["scoring"]["values"]
                .as_array()
                .unwrap()
                .iter()
                .zip(&case["truth"].as_array().unwrap()[9..])
            {
                assert_eq!(row.get(0).unwrap_or(row), want);
            }
            queries.push(query);
        }
    }
    for (i, (test, file)) in queries
        .iter()
        .flat_map(|data| {
            [
                None,
                Some(ModelPlace {
                    path: &path,
                    id: None,
                }),
            ]
            .map(|file| (data, file))
        })
        .enumerate()
    {
        let destination = dir.path().join(format!("calibrated-{i}.n4a"));
        let model = || file.map_or_else(|| ModelAt::from(&*run), ModelAt::Place);
        let report = robustness(
            model(),
            &request(json!({"dataset":test,"scenarios":[]})),
            library,
            "robust",
            Default::default(),
        )
        .unwrap();
        let scores = report["reference"]["metrics"].as_array().unwrap();
        assert_eq!(scores.len(), case["columns"].as_array().map_or(1, Vec::len));
        for (col, score) in scores.iter().enumerate() {
            check(
                &score["metrics"],
                case["columns"].get(col).unwrap_or(&decisions),
                &format!("{name} robustness {file:?}"),
            );
        }
        let calibration = calibrate(
            model(),
            &request(json!({"dataset":test,"options":{"coverages":[0.5]}})),
            file.map(|_| destination.as_path()),
            library,
            "cal",
            Default::default(),
        );
        let refusal = match case["kind"].as_str() {
            Some("masked") => Some("cannot name a group or a class"),
            Some("missing") => Some("not a number"),
            _ => None,
        };
        if let Some(reason) = refusal {
            let error = calibration.unwrap_err();
            assert!(error.contains(reason), "{name} calibration: {error}");
        } else {
            check_calibration(case, calibration.unwrap(), &pred);
        }
    }
}

#[test]
fn operations_match_sklearn() {
    if !available() {
        return;
    }
    let lib = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    use crate::methods::host::with_hosts;
    use crate::pipeline_workflow::dsl_pipeline::tests::host::toy;
    for case in fixture()["recipes"].as_array().unwrap() {
        with_hosts(vec![toy("toy")], || check_operations(case, Path::new(&lib)));
    }
}
