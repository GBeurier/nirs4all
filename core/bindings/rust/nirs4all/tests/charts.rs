//! Numbers of the chart descriptions, against values computed by hand or with NumPy 2.4.6.
use nirs4all::charts::{chart_json, describe, Chart, Color, Marks};
use serde_json::{json, Value};

/// Bins, means and quantiles come from Methods.
fn methods() -> nirs4all::MethodsRuntime {
    let library = std::env::var_os("N4M_LIBRARY_PATH").expect("exact Methods library");
    nirs4all::methods::configure_methods_runtime_for_source(std::path::Path::new(&library)).unwrap()
}

fn chart(request: Value) -> Chart {
    describe(&serde_json::from_value(request).unwrap()).unwrap()
}

fn refusal(request: Value) -> String {
    describe(&serde_json::from_value(request).unwrap()).unwrap_err()
}

/// One stored row of the Python SDK, with the scores [train, val, test] of its model.
fn row(
    model: &str,
    partition: &str,
    fold: &str,
    scores: [Option<f64>; 3],
    y: [&[f64]; 2],
) -> Value {
    json!({
        "dataset": "corn", "config_name": "c", "variant_id": format!("v-{model}"), "model_name": model,
        "partition": partition, "fold_id": fold, "refit_context": "",
        "sample_indices": (0..y[0].len()).collect::<Vec<_>>(), "sample_ids": null,
        "y_true": y[0], "y_pred": y[1], "y_proba": [],
        "y_true_shape": [y[0].len()], "y_pred_shape": [y[1].len()], "y_proba_shape": [],
        "weights": [], "arrays_present": true,
        "train_score": scores[0], "val_score": scores[1], "test_score": scores[2],
        "scores": {"val": {"r2": 0.5}}, "metric": "rmse", "task_type": "regression", "target_width": 1,
        "target_names": ["y"],
    })
}

fn experiment(rows: Vec<Value>) -> Value {
    json!({"manifest": {}, "score_set": {"reports": []}, "predictions": rows})
}

fn points(chart: &Chart, panel: usize) -> Vec<(&str, Vec<f64>, Vec<f64>)> {
    let series = chart.panels[panel].series.iter();
    let points = series.filter_map(|series| match (&series.marks, &series.color) {
        (Marks::Points { x, y, .. }, Color::Category(name)) => {
            Some((name.as_str(), x.clone(), y.clone()))
        }
        _ => None,
    });
    points.collect()
}

fn bars(chart: &Chart, panel: usize) -> Vec<(Vec<f64>, Vec<f64>)> {
    let series = chart.panels[panel].series.iter();
    let bars = series.filter_map(|series| match &series.marks {
        Marks::Bars { x, height, .. } => Some((x.clone(), height.clone())),
        _ => None,
    });
    bars.collect()
}

fn cells(chart: &Chart) -> Vec<Option<f64>> {
    match &chart.panels[0].series[0].color {
        Color::Values(values) => values.clone(),
        _ => panic!("cells are coloured by value"),
    }
}

fn close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!(
            (actual - expected).abs() < 1e-12,
            "{actual} is not {expected}"
        );
    }
}

#[test]
fn models_are_ranked_by_validation_and_residuals_are_predicted_minus_true() {
    let truth: &[f64] = &[1.0, 2.0, 4.0];
    let mut rows = Vec::new();
    // `a` is the best on validation, `b` on test. The second fold of `a` is worse than its first.
    for (model, fold, val, test) in [
        ("a", "1", 0.4, 0.8),
        ("b", "0", 0.3, 0.1),
        ("a", "0", 0.2, 0.9),
    ] {
        for (partition, predicted) in [("val", &[1.5, 2.0, 3.0]), ("test", &[2.0, 2.0, 2.0])] {
            let scores = [None, Some(val), Some(test)];
            rows.push(row(model, partition, fold, scores, [truth, predicted]));
        }
    }
    rows.push(row(
        "a",
        "val",
        "avg",
        [None, Some(0.01), None],
        [truth, truth],
    ));
    let top = chart(json!({"chart": "top_models", "result": experiment(rows.clone())}));
    assert_eq!(
        (top.schema.as_str(), top.columns, top.panels.len()),
        ("nirs4all.chart.v1", 2, 4)
    );
    assert_eq!(
        top.panels[0].title,
        "a | rmse 0.2000 [val] | rmse 0.9000 [test]"
    );
    assert_eq!(
        top.panels[2].title,
        "b | rmse 0.3000 [val] | rmse 0.1000 [test]"
    );
    assert_eq!(
        points(&top, 0),
        [
            ("validation", truth.to_vec(), vec![1.5, 2.0, 3.0]),
            ("test", truth.to_vec(), vec![2.0; 3])
        ]
    );
    assert_eq!(points(&top, 1)[0].2, [0.5, 0.0, -1.0]);
    assert_eq!(points(&top, 1)[1].2, [1.0, 0.0, -2.0]);
    let Marks::Lines { x, .. } = &top.panels[0].series[2].marks else {
        panic!("the ideal line")
    };
    assert_eq!(x, &[1.0, 4.0]);

    let residuals = chart(json!({"chart": "residuals", "result": experiment(rows.clone())}));
    assert_eq!(
        (residuals.panels.len(), points(&residuals, 0)),
        (1, points(&top, 1))
    );
    let observed = chart(
        json!({"chart": "observed_predicted", "result": experiment(rows.clone()),
        "options": {"model": "B"}}),
    );
    assert!(observed.panels[0].title.starts_with("b | "));
    let average = chart(
        json!({"chart": "top_models", "result": experiment(rows.clone()),
        "options": {"scope": "average"}}),
    );
    assert_eq!(average.panels[0].title, "a | rmse 0.0100 [val]");

    // A hidden target is no point.
    rows[4]["y_true_mask"] = json!([true, false, true]);
    let hidden = chart(json!({"chart": "residuals", "result": experiment(rows.clone())}));
    assert_eq!(points(&hidden, 0)[0].2, [0.5, -1.0]);
    let request =
        json!({"chart": "residuals", "result": experiment(rows), "options": {"metric": "bias"}});
    assert!(refusal(request).contains("gives no order"));
}

/// Models of the same name: two variants of a sweep, then two branches of one variant.
#[test]
fn every_variant_and_branch_of_a_model_name_is_shown() {
    let truth: &[f64] = &[1.0, 2.0];
    let model = |variant: &str, node: &str, predicted: &[f64], score: f64| {
        let mut row = row(
            "pls",
            "val",
            "avg",
            [None, Some(score), None],
            [truth, predicted],
        );
        let report = json!({"producer_node": node, "producer_port": null, "variant_id": variant,
            "partition": "validation", "fold_id": "avg", "level": "sample"});
        row["variant_id"] = json!(variant);
        row["config_name"] = json!(variant);
        row["score_links"] = json!({"val": {"report": report, "purpose": "model_selection"}});
        row["metric"] = json!("mae");
        row
    };
    let titles = |rows: Vec<Value>| {
        let mut result = experiment(rows);
        result["manifest"] = json!({"score_links": "dag-ml.score-links.v1", "run": {"metric": "mae",
            "models": {"a": {"name": "pls", "steps": [{"name": "SNV"}, {"name": "Detrend"}]},
                       "b": {"name": "pls", "steps": []}}}});
        let options = json!({"x": "steps", "y": "variant"});
        let map = chart(json!({"chart": "score_heatmap", "result": result, "options": options}));
        let top = chart(json!({"chart": "top_models", "result": result}));
        let titles = top.panels.iter().step_by(2).map(|panel| &panel.title);
        (
            titles.cloned().collect::<Vec<_>>(),
            map.panels[0].x.categories.clone().unwrap(),
        )
    };
    let sweep = titles(vec![
        model("v1", "a", &[1.5, 2.5], 0.5),
        model("v2", "a", &[1.25, 2.25], 0.25),
    ]);
    let expected = ["pls [v2] | mae 0.2500 [val]", "pls [v1] | mae 0.5000 [val]"];
    assert_eq!(sweep.0, expected);
    assert_eq!(sweep.1, ["SNV > Detrend"]);
    let branches = titles(vec![
        model("v1", "a", &[1.5, 2.5], 0.5),
        model("v1", "b", &[1.25, 2.25], 0.25),
    ]);
    let expected = [
        "pls [none] | mae 0.2500 [val]",
        "pls [SNV > Detrend] | mae 0.5000 [val]",
    ];
    assert_eq!(branches.0, expected);
    assert_eq!(branches.1, ["none", "SNV > Detrend"]);
}

#[test]
fn confusion_matrix_counts_true_rows_and_predicted_columns() {
    let mut class = row(
        "c",
        "test",
        "final",
        [None; 3],
        [&[0., 0., 0., 2., 2.], &[0., 2., 2., 2., 0.]],
    );
    class["task_type"] = json!("classification");
    let matrix =
        chart(json!({"chart": "confusion_matrix", "result": experiment(vec![class.clone()])}));
    let [x, y] = [&matrix.panels[0].x, &matrix.panels[0].y];
    assert_eq!(
        (x.categories.clone().unwrap(), y.reversed),
        (vec!["0".to_owned(), "2".into()], true)
    );
    assert_eq!(cells(&matrix), [1.0, 2.0, 1.0, 1.0].map(Some));
    let Marks::Cells { texts } = &matrix.panels[0].series[0].marks else {
        panic!("cells")
    };
    assert_eq!(texts, &[["1", "2"], ["1", "1"]]);

    // Probabilities of two classes count as class 1 above one half.
    class["y_true"] = json!([0., 0., 1., 1., 1.]);
    class["y_pred"] = json!([0.2, 0.5, 0.51, 0.9, 0.1]);
    let matrix = chart(json!({"chart": "confusion_matrix", "result": experiment(vec![class])}));
    assert_eq!(cells(&matrix), [2.0, 0.0, 1.0, 2.0].map(Some));
}

#[test]
fn heatmap_joins_the_scores_of_a_cell_and_puts_the_best_last() {
    let _runtime = methods();
    let scores = [
        ("pls 10", "0", 10.0),
        ("pls 10", "1", 20.0),
        ("PLS 10", "2", 100.0),
        ("pls 2", "0", 7.0),
    ];
    let mut rows: Vec<Value> = scores
        .iter()
        .map(|(model, fold, score)| {
            row(
                model,
                "test",
                fold,
                [None, Some(1.0), Some(*score)],
                [&[], &[]],
            )
        })
        .collect();
    let result = experiment(rows.clone());
    for (aggregate, expected) in [
        ("best", 10.0),
        ("worst", 100.0),
        ("mean", 130.0 / 3.0),
        ("median", 20.0),
    ] {
        let options = json!({"x": "dataset", "aggregate": aggregate});
        let map = chart(json!({"chart": "score_heatmap", "result": result, "options": options}));
        assert_eq!(
            map.panels[0].y.categories.as_ref().unwrap(),
            &["pls 2", "pls 10"]
        );
        let values: Vec<f64> = cells(&map).into_iter().flatten().collect();
        close(&values, &[7.0, expected]);
        let scale = map.panels[0].color_scale.as_ref().unwrap();
        assert!(
            scale.low == values[1] && scale.high == 7.0,
            "a small rmse has the best colour"
        );
    }
    let folds = chart(json!({"chart": "score_heatmap", "result": result}));
    assert_eq!(
        cells(&folds),
        [Some(7.0), None, None, Some(10.0), Some(20.0), Some(100.0)]
    );

    // The refit has priority. Averages and aggregated folds stay out of the folds.
    for (fold, score) in [("avg", 1.0), ("final", 3.0), ("final_agg", 4.0)] {
        rows.push(row(
            "pls 2",
            "test",
            fold,
            [None, None, Some(score)],
            [&[], &[]],
        ));
    }
    let shown = |options: Value| {
        let request = json!({"chart": "score_heatmap", "result": experiment(rows.clone()), "options": options});
        cells(&chart(request)).into_iter().flatten().count()
    };
    assert_eq!(
        [
            shown(json!({})),
            shown(json!({"scope": "cv"})),
            shown(json!({"scope": "all"}))
        ],
        [1, 4, 5]
    );
}

#[test]
fn distribution_follows_numpy_and_leaves_outliers_out_of_the_axis() {
    let _runtime = methods();
    let scores = [0.31, 0.35, 0.36, 0.38, 0.40, 0.41, 0.45, 0.52, 3.0];
    // Methods joins edges below 1e-8, so small scores need their own check.
    for unit in [1.0, 2f64.powi(-40)] {
        let rows = scores.iter().enumerate().map(|(fold, score)| {
            row(
                "a",
                "test",
                &fold.to_string(),
                [None, Some(1.0), Some(score * unit)],
                [&[], &[]],
            )
        });
        let histogram = chart(
            json!({"chart": "score_distribution", "result": experiment(rows.collect()),
            "options": {"bins": 4}}),
        );
        assert!(
            histogram.title.ends_with("1 outliers not shown"),
            "{}",
            histogram.title
        );
        let (x, height) = bars(&histogram, 0).remove(0);
        assert_eq!(height, [3.0, 3.0, 1.0, 1.0]);
        close(
            &x.iter().map(|x| x / unit).collect::<Vec<_>>(),
            &[0.33625, 0.38875, 0.44125, 0.49375],
        );
        let limits = histogram.panels[0]
            .x
            .limits
            .unwrap()
            .map(|limit| limit / unit);
        close(&limits, &[0.29625, 0.59875]);
        let lines: Vec<f64> = histogram.panels[0].series[1..]
            .iter()
            .map(|line| match &line.marks {
                Marks::Lines { x, .. } => x[0] / unit,
                _ => panic!("a line"),
            })
            .collect();
        close(&lines, &[0.6866666666666666, 0.4]);
    }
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
fn a_hidden_target_is_not_a_zero() {
    let path = "../../../conformance/scenarios/data/ragged_12.poisoned_masked_labels.json";
    let record: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let spectra = chart(json!({"chart": "spectra", "dataset": record}));
    let names = &spectra.panels[0].series[0].names;
    // The first target of s1, s5 and s8 is unknown.
    assert_eq!(names.len(), 9);
    assert!(["s1", "s5", "s8"]
        .iter()
        .all(|id| !names.contains(&id.to_string())));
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
fn folds_and_targets_count_each_sample_once() {
    let _runtime = methods();
    let folds = chart(json!({"chart": "folds", "dataset": regression()}));
    // Fold 0 validates i % 4 = 2, fold 1 validates i % 4 = 1 and 3.
    let expected = ["T0 (12)", "V0 (6)", "T1 (6)", "V1 (12)", "Test (6)"];
    assert_eq!(folds.panels[0].x.categories.as_ref().unwrap(), &expected);
    let total: usize = bars(&folds, 0).iter().map(|bar| bar.1.len()).sum();
    assert_eq!(total, 12 + 6 + 6 + 12 + 6);

    // A row without the first target has another one: it stays in its bars, after the others.
    let mut data = regression();
    let y = data["dataset"]["y"]["values"].as_array().unwrap().clone();
    let y: Vec<_> = y.iter().map(|value| json!([value, value])).collect();
    data["dataset"]["y"] = json!({"dtype": "float64", "shape": [24, 2], "values": y});
    let mut known = vec![[true, true]; 24];
    known[2][0] = false;
    data["dataset"]["target_mask"] = json!({"dtype": "bool", "shape": [24, 2], "values": known});
    data["dataset"]["target_names"] = json!(["first", "second"]);
    let folds = chart(json!({"chart": "folds", "dataset": data}));
    assert_eq!(folds.panels[0].x.categories.as_ref().unwrap(), &expected);
    let missing = folds.panels[0].series.iter().filter(
        |series| matches!(&series.color, Color::Category(name) if name == "Missing target"),
    );
    let missing: Vec<_> = missing.map(|series| series.names.clone()).collect();
    assert_eq!(missing, [["s2"], ["s2"]]);

    data["dataset"]["target_mask"]["values"] = json!(vec![[false, true]; 24]);
    let folds = chart(json!({"chart": "folds", "dataset": data}));
    let panel = &folds.panels[0];
    assert_eq!(panel.x.categories.as_ref().unwrap(), &expected);
    assert!(panel.color_scale.is_none());
    assert_eq!(panel.series.len(), expected.len());
    assert!(
        refusal(json!({"chart":"targets","dataset":data})).contains("needs a dataset with targets")
    );
    let missing = panel.series.iter().filter(
        |series| matches!(&series.color, Color::Category(name) if name == "Missing target"),
    );
    assert_eq!(
        missing.map(|series| series.names.len()).collect::<Vec<_>>(),
        [12, 6, 6, 12, 6]
    );

    // The folds of a run replace those of the dataset. One fold, then train against test, 12 bins.
    let run = json!({"training_outcome": {"effective_plan": {"fold_set": {"folds": [
        {"fold_id": "f", "train_sample_ids": ["s1", "s2"], "validation_sample_ids": ["s3"]}]}}}});
    let targets = chart(json!({"chart": "targets", "dataset": regression(), "result": run}));
    assert_eq!(targets.panels.len(), 2);
    let fold = bars(&targets, 0);
    let samples = [0, 1].map(|side: usize| fold[side].1.iter().sum::<f64>());
    assert_eq!(samples, [2., 1.]);
    let heights = bars(&targets, 1);
    assert_eq!(
        heights[0].1,
        [5., 2., 2., 1., 1., 1., 1., 1., 1., 0., 2., 1.]
    );
    assert_eq!(
        heights[1].1,
        [2., 1., 0., 1., 0., 1., 0., 0., 0., 1., 0., 0.]
    );
    close(&heights[0].0[..1], &[4.408333333333333 / 2.0]);

    let y: Vec<&str> = (0..24).map(|i| ["low", "high", "medium"][i % 3]).collect();
    let classes = dataset(
        json!({"dtype": "<U6", "shape": [24], "values": y}),
        "classification",
    );
    let targets = chart(json!({"chart": "targets", "dataset": classes}));
    assert_eq!(targets.panels.len(), 3, "two folds and the test partition");
    assert_eq!(
        targets.panels[2].x.categories.as_ref().unwrap(),
        &["high", "low", "medium"]
    );
    assert_eq!(
        bars(&targets, 2)
            .iter()
            .map(|bar| bar.1.clone())
            .collect::<Vec<_>>(),
        [[6.0; 3], [2.0; 3]]
    );
}

#[test]
fn a_description_draws_the_same_svg_after_its_json() {
    let request = json!({"chart": "spectra", "dataset": regression()});
    let mut drawn = chart(request);
    drawn.title = "a < b & c".into();
    let json = serde_json::to_string(&drawn).unwrap();
    let svg = String::from_utf8(chart_json(&json, "svg").unwrap()).unwrap();
    assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
    assert!(svg.contains("a &lt; b &amp; c") && svg.contains("Wavenumber (cm-1)"));

    assert_eq!(chart_json(&json, "description").unwrap(), json.as_bytes());
    let png = chart_json(&json, "png").unwrap();
    assert_eq!(png[..8], *b"\x89PNG\r\n\x1a\n");
    assert!(chart_json(&json, "pdf").is_err());
    assert!(refusal(json!({"chart": "pie"})).contains("unknown chart"));
}

/// The lines, and the low and high sides of the bands, in the order of a panel.
fn drawn_lines(chart: &Chart, panel: usize) -> Vec<(&str, Vec<f64>)> {
    let whole = |line: &[Option<f64>]| line.iter().map(|cell| cell.unwrap()).collect::<Vec<_>>();
    let mut found = Vec::new();
    for series in &chart.panels[panel].series {
        let Color::Category(name) = &series.color else {
            panic!("one colour for each partition")
        };
        match &series.marks {
            Marks::Band { low, high, .. } => {
                found.push((name.as_str(), whole(low)));
                found.push((name.as_str(), whole(high)));
            }
            Marks::Lines { y, .. } => found.extend(y.iter().map(|y| (name.as_str(), whole(y)))),
            _ => panic!("bands and lines"),
        }
    }
    found
}

#[test]
fn spectral_distribution_shows_each_fold_and_the_test_rows() {
    let _runtime = methods();
    let shown = chart(json!({"chart": "spectral_distribution", "dataset": regression()}));
    assert_eq!(shown.panels.len(), 3);
    // The first column of sample i is i. Fold 1 trains on the 12 odd samples and validates on
    // 2, 6, ..., 22. NumPy gives the quartiles 6.5 and 17.5, and 7 and 17.
    let sides = [
        ("train", [1.0, 23.0, 6.5, 17.5, 12.0]),
        ("validation", [2.0, 22.0, 7.0, 17.0, 12.0]),
    ];
    let expected = sides
        .iter()
        .flat_map(|(name, values)| values.map(|value| (*name, value)));
    let found = drawn_lines(&shown, 0);
    assert_eq!(found.len(), 10);
    for ((name, line), (side, value)) in found.into_iter().zip(expected) {
        assert_eq!(name, side);
        close(&line, &[value, 1.0, 2.0]);
    }
    let title = &shown.panels[2].title;
    assert!(title.contains("18 train, 6 test"), "{title}");
    close(&drawn_lines(&shown, 2)[9].1, &[10.0, 1.0, 2.0]);
}

#[test]
fn candlestick_gives_the_range_quartiles_and_mean_of_each_model() {
    let _runtime = methods();
    let mut rows = Vec::new();
    for (model, scores) in [("a", &[1.0, 2.0, 3.0, 4.0, 10.0][..]), ("b", &[5.0])] {
        for (fold, score) in scores.iter().enumerate() {
            let scores = [None, Some(*score), Some(0.0)];
            rows.push(row(model, "val", &fold.to_string(), scores, [&[], &[]]));
        }
    }
    let options = json!({"partition": "val", "scope": "cv"});
    let request = json!({"chart": "candlestick", "result": experiment(rows), "options": options});
    let shown = chart(request.clone());
    let names = shown.panels[0].x.categories.as_ref().unwrap();
    assert_eq!(names, &["a (n=5)", "b (n=1)"]);
    let mut lines = Vec::new();
    for series in &shown.panels[0].series {
        match &series.marks {
            Marks::Lines { y, .. } => lines.push([y[0][0].unwrap(), y[0][1].unwrap()]),
            Marks::Bars { base, height, .. } => {
                close(base, &[2.0, 5.0]);
                close(height, &[2.0, 0.0]);
            }
            _ => panic!("lines and bars"),
        }
    }
    assert_eq!(lines, [[1.0, 10.0], [5.0; 2], [4.0; 2], [5.0; 2]]);
    let mut other = request;
    other["options"]["x"] = "branch".into();
    assert!(refusal(other).contains("no `branch`"));
}

#[test]
fn a_chart_that_needs_a_run_says_so() {
    let ask = |name: &str| refusal(json!({"chart": name, "dataset": regression(), "result": {}}));
    assert!(ask("augment_chart").contains("write the step `augment_chart` in the recipe"));
    assert!(ask("exclusion_chart").contains("needs the `result` of a run"));
}

/// Rows of two waves, with a small wave of their own.
fn waves(rows: usize, shift: f64) -> Vec<Vec<f64>> {
    let cell = |row: usize, col: usize| {
        let (r, c) = (row as f64, col as f64);
        shift
            + (r * 0.7).sin() * (c * 0.4).cos()
            + (r * 1.3).cos() * (c * 0.2).sin()
            + 0.1 * (r * c * 0.9).sin()
    };
    let rows = (0..rows).map(|row| (0..12).map(|col| cell(row, col)).collect());
    rows.collect()
}

#[test]
fn a_preprocessing_is_compared_with_the_raw_spectra_and_between_datasets() {
    use nirs4all::charts::compare_preprocessings;
    let _methods = methods();
    let (a, b) = (waves(20, 0.0), waves(20, 2.0));
    let scaled = |rows: &[Vec<f64>]| -> Vec<Vec<f64>> {
        let row = |row: &Vec<f64>| row.iter().map(|value| 10.0 * value).collect();
        rows.iter().map(row).collect()
    };
    let first =
        |rows: &[Vec<f64>]| -> Vec<Vec<f64>> { rows.iter().map(|row| row[..8].to_vec()).collect() };
    let sets = json!({
        "raw": [["A", a], ["B", b]], "components": 3, "neighbors": 5,
        "preprocessed": [
            ["ten times", [["A", scaled(&a)], ["B", scaled(&b)]]],
            ["eight columns", [["A", first(&a)], ["B", first(&b)]]],
        ],
    });
    let run = |sets: &Value| compare_preprocessings(&serde_json::from_value(sets.clone()).unwrap());
    let found = run(&sets).unwrap();
    // A factor changes no shape.
    let same = &found.measures[0];
    let shape = [
        same.cka,
        same.trustworthiness,
        same.procrustes,
        same.grassmann.unwrap(),
    ];
    for (value, expected) in shape.iter().zip([1.0, 1.0, 0.0, 0.0]) {
        assert!((value - expected).abs() < 1e-6, "{shape:?}");
    }
    assert!((same.explained_raw - same.explained_preprocessed).abs() < 1e-9);
    assert_eq!(found.measures[2].grassmann, None);
    let shorter = &found.measures[2];
    assert!(shorter.cka > 0.5 && shorter.cka < 1.0 && shorter.explained_preprocessed <= 1.0);
    // B is A plus 2 on 12 columns, then 20 on 12 columns, then 2 on 8 columns.
    // Three components hold nearly all of this move.
    let centres: Vec<f64> = found.distances.iter().map(|row| row.centroid).collect();
    for (centre, expected) in
        centres
            .iter()
            .zip([2.0 * 12f64.sqrt(), 20.0 * 12f64.sqrt(), 2.0 * 8f64.sqrt()])
    {
        assert!((centre / expected - 1.0).abs() < 1e-4, "{centres:?}");
    }

    // Added columns add no component: the two kept ones hold 25 + 16 of the 55 parts.
    let sign = |row: usize, column: usize| 1.0 - 2.0 * ((row >> column) % 2) as f64;
    let row_of = |row, count| (0..count).map(move |j| (5 - j) as f64 * sign(row, j));
    let table = |count| -> Vec<Vec<f64>> { (0..32).map(|i| row_of(i, count).collect()).collect() };
    let wider = json!({"raw": [["A", table(2)]], "components": 5, "neighbors": 3,
        "preprocessed": [["more columns", [["A", table(5)]]]]});
    let explained = run(&wider).unwrap().measures[0].explained_preprocessed;
    assert!((explained - 41.0 / 55.0).abs() < 1e-9, "{explained}");

    // The datasets of a preprocessing can come in another order.
    let mut turned = sets.clone();
    let datasets = turned["preprocessed"][0][1].as_array_mut().unwrap();
    datasets.reverse();
    let turned = run(&turned).unwrap();
    assert_eq!(turned.distances, found.distances);
    assert_eq!(turned.pairs, found.pairs);
    // The shape of two components does not move with the third one.
    let sign = |row: usize, step: usize| 1.0 - 2.0 * (row / step % 2) as f64;
    let bands = |third: f64| -> Vec<Vec<f64>> {
        let row = |i| vec![3.0 * sign(i, 1), 2.0 * sign(i, 2), third * sign(i, 4)];
        (0..16).map(row).collect()
    };
    let cka = |components: usize| {
        let sets = json!({"raw": [["A", bands(1.9)]], "preprocessed": [["thin", [["A", bands(0.19)]]]],
            "components": components, "neighbors": 2});
        run(&sets).unwrap().measures[0].cka
    };
    assert!((cka(2) - 1.0).abs() < 1e-9 && cka(3) < 0.95);

    let draw = |name: &str| chart(json!({"chart": name, "result": found}));
    let planes = draw("preprocessing_planes");
    assert_eq!(planes.panels.len(), 3);
    assert_eq!(planes.panels[0].title, "raw");
    let names: Vec<&str> = planes.legend.iter().map(|entry| entry.0.as_str()).collect();
    assert_eq!(names, ["A", "B"]);
    // The datasets are apart in the plane, as they are in the spectra.
    let shown = points(&planes, 0);
    let mean = |values: &[f64]| values.iter().sum::<f64>() / values.len() as f64;
    assert!((mean(&shown[0].1) - mean(&shown[1].1)).abs() > 5.0);
    assert_eq!(draw("preprocessing_measures").panels.len(), 2);
    let raw = cells(&draw("dataset_distances"))[0].unwrap();
    assert!((raw - centres[0]).abs() < 1e-12);
    for name in [
        "preprocessing_planes",
        "preprocessing_measures",
        "dataset_distances",
    ] {
        assert!(
            String::from_utf8(
                chart_json(&json!({"chart": name, "result": found}).to_string(), "svg").unwrap()
            )
            .unwrap()
            .contains("ten times"),
            "{name}"
        );
    }

    // Eight columns hold no more than eight components.
    let mut many = sets.clone();
    many["components"] = json!(10);
    let measures = run(&many).unwrap().measures;
    let used = measures.iter().map(|row| row.components);
    assert_eq!(used.collect::<Vec<_>>(), [10, 10, 8, 8]);

    let mut few = sets.clone();
    few["neighbors"] = json!(10);
    assert!(run(&few)
        .unwrap_err()
        .contains("lower the number of neighbours"));
    let mut other = sets.clone();
    other["raw"][1][1] = json!(first(&b));
    assert!(run(&other).unwrap_err().contains("same axis first"));
}

/// The titles of the panels that show models, once for the panels side by side of one model.
fn titles(chart: &Chart) -> Vec<&str> {
    let titles = chart.panels.iter().map(|panel| panel.title.as_str());
    let mut titles = Vec::from_iter(titles.filter(|title| title.contains('|')));
    titles.dedup();
    titles
}

/// `a` has the best validation scores and `b` the best test scores, in their folds and as final
/// models.
#[test]
fn the_rank_partition_chooses_between_models_and_a_missing_rank_score_excludes_none() {
    let truth: &[f64] = &[1.0, 2.0, 4.0];
    let mut rows = Vec::new();
    for (model, val, test) in [("b", -3.5, 0.9), ("a", 0.8, 0.2)] {
        for (partition, fold) in [("val", "0"), ("test", "0"), ("test", "final")] {
            let mut row = row(
                model,
                partition,
                fold,
                [None, Some(9.0), None],
                [truth, truth],
            );
            row["scores"] = json!({"val": {"r2": val, "mse": 1.5e-6}, "test": {"r2": test}});
            rows.push(row);
        }
    }
    let shown = |options: Value| {
        chart(
            json!({"chart": "top_models", "result": experiment(rows.clone()), "options": options}),
        )
    };
    for scope in ["cv", "refit"] {
        let top = shown(json!({"metric": "r2", "k": 1, "scope": scope}));
        assert_eq!(
            titles(&top),
            ["a | r2 0.8000 [val] | r2 0.2000 [test]"],
            "{scope}"
        );
        let top = shown(json!({"metric": "r2", "k": 1, "scope": scope, "rank_partition": "test"}));
        assert_eq!(
            titles(&top),
            ["b | r2 -3.5000 [val] | r2 0.9000 [test]"],
            "{scope}"
        );
    }
    // The heatmap keeps a negative R² and a small error as they are, beside the metric of the run.
    let _runtime = methods();
    for (metric, expected) in [("r2", [-3.5, 0.8]), ("mse", [1.5e-6; 2])] {
        let options = json!({"metric": metric, "scope": "cv", "partition": "val"});
        let request = json!({"chart": "score_heatmap", "result": experiment(rows.clone()), "options": options});
        let mut values: Vec<f64> = cells(&chart(request)).into_iter().flatten().collect();
        values.sort_by(f64::total_cmp);
        assert_eq!(values, expected);
    }
}

/// Without a metric in the options and in the run, the task of the rows gives it.
#[test]
fn each_chart_shows_the_models_of_its_task_with_the_metric_of_the_task() {
    let mut rows = Vec::new();
    for (model, task) in [
        ("ridge", "regression"),
        ("logistic", "multiclass_classification"),
    ] {
        let mut row = row(model, "val", "0", [None; 3], [&[0.0, 1.0], &[0.0, 1.0]]);
        row["task_type"] = task.into();
        row["metric"] = "".into();
        row["scores"] = json!({"val": {"rmse": 0.25, "balanced_accuracy": 0.75}});
        rows.push(row);
    }
    let shown = |name: &str, rows: &[Value]| {
        titles(&chart(
            json!({"chart": name, "result": experiment(rows.to_vec())}),
        ))
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
    };
    assert_eq!(shown("top_models", &rows), ["ridge | rmse 0.2500 [val]"]);
    assert_eq!(
        shown("confusion_matrix", &rows),
        ["logistic | rmse 0.2500 [val] | 0"]
    );
    let own = &rows[1..];
    assert_eq!(
        shown("confusion_matrix", own),
        ["logistic | balanced_accuracy 0.7500 [val] | 0"]
    );
}

/// The nodes of two runs have the same names, and each run knows the names of its own classes.
#[test]
fn a_chart_of_several_runs_shows_the_models_of_all_of_them() {
    let run = |dataset: &str, score: f64, classes: [&str; 2]| {
        let mut row = row(
            "m",
            "val",
            "avg",
            [None, Some(score), None],
            [&[0.0, 1.0], &[0.0, 1.0]],
        );
        let report = json!({"producer_node": "model:0", "producer_port": null, "variant_id": "v-m",
            "partition": "validation", "fold_id": "avg", "level": "sample"});
        row["dataset"] = dataset.into();
        row["task_type"] = "classification".into();
        row["score_links"] = json!({"val": {"report": report, "purpose": "model_selection"}});
        let mut result = experiment(vec![row]);
        result["manifest"] = json!({"score_links": "dag-ml.score-links.v1",
            "run": {"metric": "rmse", "models": {"model:0": {"name": "m", "steps": [{"name": dataset}]}}},
            "classification_axes": [{"schema_version": 1, "producer_node": "model:0",
                "producer_port": null, "variant_id": "v-m", "label_type": "string",
                "class_labels": [0, 1], "label_names": classes, "ensemble": "mean_probability"}]});
        json!({"results": result})
    };
    let both = json!([
        run("soil", 0.3, ["clay", "sand"]),
        run("corn", 0.2, ["low", "high"])
    ]);
    let shown = chart(json!({"chart": "confusion_matrix", "result": both}));
    assert_eq!(
        titles(&shown),
        [
            "m [corn] | rmse 0.2000 [val]",
            "m [soil] | rmse 0.3000 [val]"
        ]
    );
    let classes = shown
        .panels
        .iter()
        .map(|panel| panel.x.categories.clone().unwrap());
    assert_eq!(
        classes.collect::<Vec<_>>(),
        [["low", "high"], ["clay", "sand"]]
    );

    let _runtime = methods();
    let options = json!({"x": "steps", "y": "dataset"});
    let map = chart(json!({"chart": "score_heatmap", "result": both, "options": options}));
    assert_eq!(cells(&map), [Some(0.2), None, None, Some(0.3)]);
    let options = json!({"dataset": "Soil"});
    let shown = chart(json!({"chart": "confusion_matrix", "result": both, "options": options}));
    assert_eq!(titles(&shown), ["m | rmse 0.3000 [val]"]);
}

/// Three folds score 1, 2 and 3 in one branch: their sample deviation is 1. One final score has
/// no deviation.
#[test]
fn a_branch_has_the_sample_deviation_of_its_folds() {
    let _runtime = methods();
    let row = |branch: &str, fold: &str, score: f64| {
        let mut row = row(
            branch,
            "val",
            fold,
            [None, Some(score), Some(score)],
            [&[], &[]],
        );
        let report = json!({"producer_node": branch, "producer_port": null, "partition": "validation",
            "variant_id": format!("v-{branch}"), "fold_id": fold, "level": "sample"});
        row["partition"] = if fold == "final" { "test" } else { "val" }.into();
        row["score_links"] = json!({"val": {"report": report, "purpose": "model_selection"}});
        row
    };
    let folds = [("0", 1.0), ("1", 2.0), ("2", 3.0)].map(|(fold, score)| row("snv", fold, score));
    let lines = |rows: Vec<Value>, scope: &str| {
        let mut result = experiment(rows);
        result["manifest"] = json!({"score_links": "dag-ml.score-links.v1",
            "run": {"metric": "rmse", "models": {"snv": {"name": "m", "branch": "snv"}}}});
        let options = json!({"scope": scope});
        let shown = chart(json!({"chart": "branch_summary", "result": result, "options": options}));
        let Marks::Cells { texts } = shown.panels[0].series[0].marks.clone() else {
            panic!("a table")
        };
        texts
    };
    let expected = [["3", "2.0000", "1.0000", "1.0000", "3.0000"]];
    assert_eq!(lines(folds.to_vec(), "cv"), expected);
    let last = lines(vec![row("snv", "final", 4.0)], "refit");
    assert_eq!(last, [["1", "4.0000", "", "4.0000", "4.0000"]]);
}
