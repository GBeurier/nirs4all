//! Check the same observations through the array and model reports.
use super::*;
use crate::diagnostics::diagnostics;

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

fn read(truth: Value, mut points: Points, copies: Value) -> (Observed, Vec<Value>) {
    points.sample_ids = (0..points.values.len()).map(|i| i.to_string()).collect();
    let names = points
        .target_names
        .clone()
        .unwrap_or_else(|| vec!["y".into()]);
    let record = json!({"dataset":{"sample_ids":points.sample_ids,"y":{"values":truth},
        "target_names":names},"origin_ids":points.sample_ids,"copy_of":copies});
    let mut options = no_intervals();
    let seen = points.rows(&record, None, &mut options, &[]).unwrap();
    let scores = metrics(&seen, &points.targets(&record), &options.classes).unwrap();
    (seen, scores)
}

#[test]
fn a_selector_counts_the_copies_it_leaves_out() {
    let points = Points {
        values: vec![vec![0.]; 4],
        sample_ids: ["a", "b", "c", "d"].map(String::from).to_vec(),
        ..Default::default()
    };
    let record = json!({"dataset":{"sample_ids":points.sample_ids,"y":{"values":[1., 2., 3., 4.]},"target_names":["y"],
        "partitions":{"values":["train","train","test","test"]}},
        "origin_ids":["a","b","c","c"],"copy_of":[null, null, null, "c"]});
    let rows = |selector: Value| points.rows(&record, Some(&selector), &mut no_intervals(), &[]);
    let seen = rows(json!({"partition":"test"})).unwrap();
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
            Some(vec![json!(2); 2]),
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
                        .filter_map(|(a, b)| Some((measured_value(&a[column])?, &b[column])))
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
                points.labels = Some(predicted.clone());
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
            let stored = dag_ml_core::ScoredRows {
                truth: &codes(truth),
                predicted: &codes(predicted),
                class_labels: Some(&labels),
                mask: None,
                width: 1,
                probabilities: &probabilities(case).concat(),
            }
            .further_scores();
            let mut further = expected.clone();
            for key in ["f1", "accuracy", "balanced_accuracy"] {
                further.as_object_mut().unwrap().remove(key);
            }
            check(&json!(stored), &further, &format!("stored {i}"));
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
            values,
        };
        let targets = dag::RegressionTargetBlock {
            level: dag::PredictionLevel::Sample,
            validity_masks: None,
            values: matrix(&f["truth"]),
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
                values: probabilities(f),
            };
            let report =
                dag::score_prediction_with_class_probabilities(&block, &probs, &targets, &metrics)
                    .unwrap();
            if probs.class_labels.len() == 1 {
                // A sole class gives no probability for the held-out class.
                expected["log_loss"] = Value::Null;
            }
            distributions.push(probs);
            report
        } else {
            let mut report =
                dag::score_regression_prediction_block(&block, &targets, &metrics).unwrap();
            report.withhold_undefined_fold_r2(&targets);
            if (0..block.target_names.len()).any(|k| {
                targets
                    .values
                    .iter()
                    .all(|row| row[k] == targets.values[0][k])
            }) {
                expected["r2"] = Value::Null;
            }
            report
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
