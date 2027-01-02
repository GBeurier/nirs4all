//! Numbers of the chart descriptions, against values computed by hand or with NumPy 2.4.6.
use std::collections::BTreeMap;
use std::sync::Arc;

use dag_ml_core::{Matrix, MetricObjective};
use dag_ml_results::store::{
    Evaluation, Fit, Fold, Kept, Model, Output, Partition, Predicted, Predictor, RowRole,
    RunHeader, RunStore, Samples, Selection, Target, Task,
};
use nirs4all::ask::{ask_json, Results};
use nirs4all::charts::{chart_json, describe, Chart, ChartRequest, Color, Marks};
use nirs4all::request::{self, Request};
use serde_json::{json, Value};

#[path = "../src/test_fixture.rs"]
#[allow(dead_code)]
mod test_fixture;

/// Bins, means and quantiles come from Methods.
fn methods() -> nirs4all::MethodsRuntime {
    let library = std::env::var_os("N4M_LIBRARY_PATH").expect("exact Methods library");
    nirs4all::methods::configure_methods_runtime_for_source(std::path::Path::new(&library)).unwrap()
}

fn asked_of(request: Value) -> ChartRequest {
    ChartRequest::read(&test_fixture::request(request)).unwrap()
}

fn chart(request: Value) -> Chart {
    describe(&asked_of(request), None).unwrap()
}

fn refusal(request: Value) -> String {
    describe(&asked_of(request), None).unwrap_err()
}

/// A run on `dataset`, with the score that chose its models. Each of the `folds` predicts its rows,
/// and the rows of no fold are the test rows.
fn run(dataset: &str, score: &str, measured: &[f64], folds: &[&[u32]]) -> RunStore {
    let count = measured.len() as u32;
    let held = folds.concat();
    let fold = |(at, rows): (usize, &&[u32])| Fold {
        name: format!("fold{at}"),
        learned: held
            .iter()
            .copied()
            .filter(|row| !rows.contains(row))
            .collect(),
        predicted: rows.iter().copied().collect(),
        ..Fold::default()
    };
    let role = |row| match held.contains(&row) {
        true => RowRole::Train,
        false => RowRole::Test,
    };
    RunStore {
        run: RunHeader {
            id: format!("run-{dataset}"),
            dataset: dataset.into(),
            dataset_id: dataset.into(),
            ..RunHeader::default()
        },
        samples: Samples {
            names: (0..count).map(|row| format!("s{row}")).collect(),
            role: (0..count).map(role).collect(),
            targets: vec![Target {
                name: "protein".into(),
                ..Target::default()
            }],
            measured: Matrix::new(measured.to_vec(), measured.len()).unwrap(),
            ..Samples::default()
        },
        folds: folds.iter().enumerate().map(fold).collect(),
        selection: Some(Selection {
            score: score.into(),
            objective: Some(match score.ends_with("accuracy") {
                true => MetricObjective::Maximize,
                false => MetricObjective::Minimize,
            }),
            ..Selection::default()
        }),
        ..RunStore::default()
    }
}

/// The measured values of this run are the numbers of these classes.
fn classes(mut run: RunStore, names: &[&str]) -> RunStore {
    run.run.task = Task::Classification;
    run.samples.targets[0].classes = Some(names.iter().map(ToString::to_string).collect());
    run
}

/// A model with its prediction of each row. It does not predict a row that is not a number.
fn add<'a>(run: &'a mut RunStore, name: &str, predicted: &[f64]) -> &'a mut Model {
    let model = run.models.len() as u32;
    let role = |row: &u32| run.samples.role[*row as usize];
    let rows = 0..predicted.len() as u32;
    let test = rows.filter(|row| role(row) == RowRole::Test).collect();
    let mut parts = vec![(Partition::Test, None, test)];
    for (at, fold) in (0..).zip(&run.folds) {
        parts.push((Partition::Cv, Some(at), fold.predicted.to_vec()));
    }
    for (partition, fold, mut rows) in parts {
        rows.retain(|row| !predicted[*row as usize].is_nan());
        if rows.is_empty() {
            continue;
        }
        let values = rows.iter().map(|row| predicted[*row as usize]).collect();
        run.fits.push(Fit {
            model,
            fold,
            n_learned: 1,
            ..Fit::default()
        });
        run.evaluations.push(Evaluation {
            model,
            partition,
            predictor: fold.map_or(Predictor::Refit, Predictor::Fold),
            predicted: Kept::Here(Arc::new(Predicted {
                values: Matrix::new(values, rows.len()).unwrap(),
                ..Predicted::default()
            })),
            rows: rows.into(),
            ..Evaluation::default()
        });
    }
    run.models.push(Model {
        id: format!("{}-{model}", run.run.id),
        recipe_id: format!("recipe {model}"),
        name: name.into(),
        outputs: vec![Output {
            name: None,
            targets: vec![0],
        }],
        ..Model::default()
    });
    run.models.last_mut().unwrap()
}

fn results(runs: impl IntoIterator<Item = RunStore>) -> Results {
    let stores = runs.into_iter().map(|mut run| {
        run.seal();
        Arc::new(run)
    });
    Results {
        stores: stores.collect(),
        ..Default::default()
    }
}

fn asked(results: &Results, select: Value, name: &str, options: Value) -> Result<Chart, String> {
    let ask = json!({"what": "chart", "name": name, "options": options});
    let answer = ask_json(results, &json!({"select": select, "ask": ask}).to_string())?;
    Ok(serde_json::from_value(answer.record).unwrap())
}

/// A chart of all the models.
fn drawn(results: &Results, name: &str, options: Value) -> Chart {
    asked(results, json!([]), name, options).unwrap()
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
fn models_are_ranked_by_cross_validation_and_residuals_are_predicted_minus_measured() {
    let measured: &[f64] = &[1.0, 2.0, 4.0];
    let near: &[f64] = &[1.5, 2.0, 3.0];
    let far: &[f64] = &[2.0; 3];
    let two = || {
        let mut run = run("corn", "cv.rmse", &measured.repeat(2), &[&[0, 1, 2]]);
        // `a` is the best in the folds, `b` on the test rows.
        add(&mut run, "b", &[far, near].concat());
        add(&mut run, "a", &[near, far].concat());
        run
    };
    let both = results([two()]);
    let top = drawn(&both, "top_models", json!({"n": 5}));
    assert_eq!(
        (top.schema.as_str(), top.columns, top.panels.len()),
        ("nirs4all.chart.v1", 2, 4)
    );
    // The roots of 1.25 / 3 and of 5 / 3.
    assert_eq!(
        titles(&top),
        [
            "a | cv.rmse 0.6455 | test.rmse 1.2910",
            "b | cv.rmse 1.2910 | test.rmse 0.6455"
        ]
    );
    assert_eq!(
        points(&top, 0),
        [
            ("cv", measured.to_vec(), near.to_vec()),
            ("test", measured.to_vec(), far.to_vec())
        ]
    );
    assert_eq!(points(&top, 1)[0].2, [0.5, 0.0, -1.0]);
    assert_eq!(points(&top, 1)[1].2, [1.0, 0.0, -2.0]);
    let Marks::Lines { x, .. } = &top.panels[0].series[2].marks else {
        panic!("the ideal line")
    };
    assert_eq!(x, &[1.0, 4.0]);

    let residuals = drawn(&both, "residuals", json!({}));
    assert_eq!(
        (residuals.panels.len(), points(&residuals, 0)),
        (1, points(&top, 1))
    );
    let only = json!([{"op": "filter", "where": {"name": "b"}}]);
    let one = asked(&both, only, "measured_predicted", json!({})).unwrap();
    assert!(one.panels[0].title.starts_with("b | "));

    // A hidden target is no point.
    let mut hidden = two();
    hidden.samples.mask = Some([true, false, true, true, true, true].into());
    let hidden = drawn(&results([hidden]), "residuals", json!({}));
    assert_eq!(points(&hidden, 0)[0].2, [0.5, -1.0]);
    let refused = asked(&both, json!([]), "residuals", json!({"by": "cv.bias"}));
    assert!(refused.unwrap_err().contains("has no best value"));
}

/// Models of the same name: two variants of a sweep, then two chains of steps.
#[test]
fn every_variant_and_chain_of_a_model_name_is_shown() {
    let shown = |change: fn(&mut Model, &mut Model)| {
        let mut run = run("corn", "cv.mae", &[1.0, 2.0], &[&[0, 1]]);
        for predicted in [[1.5, 2.5], [1.25, 2.25]] {
            add(&mut run, "pls", &predicted).preprocessings = "SNV > Detrend".into();
        }
        let [first, second] = &mut run.models[..] else {
            panic!("two models")
        };
        change(first, second);
        let results = results([run]);
        let options = json!({"x": "preprocessings", "y": "id"});
        let map = drawn(&results, "score_heatmap", options);
        let top = drawn(&results, "top_models", json!({"n": 5}));
        let titles = titles(&top).into_iter().map(str::to_owned);
        (
            titles.collect::<Vec<_>>(),
            map.panels[0].x.categories.clone().unwrap(),
        )
    };
    let (names, steps) = shown(|first, second| {
        first.choices = BTreeMap::from([("n_components".into(), json!(1))]);
        second.choices = BTreeMap::from([("n_components".into(), json!(2))]);
    });
    let expected = [
        "pls [n_components=2] | cv.mae 0.2500",
        "pls [n_components=1] | cv.mae 0.5000",
    ];
    assert_eq!(names, expected);
    assert_eq!(steps, ["SNV > Detrend"]);
    let (names, steps) = shown(|_, second| second.preprocessings.clear());
    let expected = [
        "pls [none] | cv.mae 0.2500",
        "pls [SNV > Detrend] | cv.mae 0.5000",
    ];
    assert_eq!(names, expected);
    assert_eq!(steps, ["none", "SNV > Detrend"]);
}

#[test]
fn confusion_matrix_counts_measured_rows_and_predicted_columns() {
    let run = run("corn", "test.accuracy", &[0., 0., 0., 2., 2.], &[]);
    let mut run = classes(run, &["low", "medium", "high"]);
    add(&mut run, "c", &[0., 2., 2., 2., 0.]);
    let matrix = drawn(&results([run]), "confusion_matrix", json!({}));
    let [x, y] = [&matrix.panels[0].x, &matrix.panels[0].y];
    // No row is `medium`, and nobody predicts it.
    assert_eq!(
        (x.categories.clone().unwrap(), y.reversed),
        (vec!["low".to_owned(), "high".into()], true)
    );
    assert_eq!(cells(&matrix), [1.0, 2.0, 1.0, 1.0].map(Some));
    let Marks::Cells { texts } = &matrix.panels[0].series[0].marks else {
        panic!("cells")
    };
    assert_eq!(texts, &[["1", "2"], ["1", "1"]]);
}

#[test]
fn heatmap_joins_the_scores_of_a_cell_and_gives_the_best_colour_to_the_best() {
    let _runtime = methods();
    let mut tested = run("corn", "test.rmse", &[0.0], &[]);
    for (model, error) in [
        ("pls 10", 10.0),
        ("pls 10", 20.0),
        ("pls 10", 100.0),
        ("pls 2", 7.0),
    ] {
        add(&mut tested, model, &[error]);
    }
    let tested = results([tested]);
    for (cell, expected) in [
        ("best", 10.0),
        ("worst", 100.0),
        ("mean", 130.0 / 3.0),
        ("median", 20.0),
    ] {
        let map = drawn(
            &tested,
            "score_heatmap",
            json!({"x": "dataset", "cell": cell}),
        );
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

    let mut folds = run("corn", "cv.rmse", &[0.0; 3], &[&[0], &[1], &[2]]);
    add(&mut folds, "pls 10", &[10.0, 20.0, 100.0]);
    add(&mut folds, "pls 2", &[7.0, f64::NAN, f64::NAN]);
    let map = drawn(&results([folds]), "score_heatmap", json!({}));
    assert_eq!(
        map.panels[0].x.categories.as_ref().unwrap(),
        &["fold0", "fold1", "fold2"]
    );
    assert_eq!(
        cells(&map),
        [Some(7.0), None, None, Some(10.0), Some(20.0), Some(100.0)]
    );
}

#[test]
fn distribution_follows_numpy_and_leaves_outliers_out_of_the_axis() {
    let _runtime = methods();
    let scores = [0.31, 0.35, 0.36, 0.38, 0.40, 0.41, 0.45, 0.52, 3.0];
    // Methods joins edges below 1e-8, so small scores need their own check.
    for unit in [1.0, 2f64.powi(-40)] {
        let mut tested = run("corn", "test.rmse", &[0.0], &[]);
        for score in scores {
            add(&mut tested, "a", &[score * unit]);
        }
        let histogram = drawn(&results([tested]), "score_distribution", json!({"bins": 4}));
        let title = &histogram.panels[0].title;
        assert!(title.ends_with("1 far scores not shown"), "{title}");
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
        // The mean, 0.6867, is with the far score outside the axis.
        close(&lines, &[0.4]);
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
    let mut of_run = run("corn", "cv.rmse", &[0.0; 4], &[&[3]]);
    of_run.folds[0].learned = [1, 2].into();
    let request = json!({"chart": "targets", "dataset": regression()});
    let targets = describe(&asked_of(request), Some(&results([of_run]))).unwrap();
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
    let request = Request::of_json(serde_json::from_str(&json).unwrap()).unwrap();
    let svg = String::from_utf8(chart_json(&request, "svg").unwrap()).unwrap();
    assert!(svg.starts_with("<svg") && svg.trim_end().ends_with("</svg>"));
    assert!(svg.contains("a &lt; b &amp; c") && svg.contains("Wavenumber (cm-1)"));

    assert_eq!(
        chart_json(&request, "description").unwrap(),
        json.as_bytes()
    );
    let png = chart_json(&request, "png").unwrap();
    assert_eq!(png[..8], *b"\x89PNG\r\n\x1a\n");
    assert!(chart_json(&request, "pdf").is_err());
    assert!(
        refusal(json!({"chart": "pie"})).contains("no dataset and no recipe has the chart `pie`")
    );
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
    let mut folds = run(
        "corn",
        "cv.rmse",
        &[0.0; 5],
        &[&[0], &[1], &[2], &[3], &[4]],
    );
    add(&mut folds, "a", &[1.0, 2.0, 3.0, 4.0, 10.0]);
    let empty = f64::NAN;
    add(&mut folds, "b", &[5.0, empty, empty, empty, empty]);
    let folds = results([folds]);
    let shown = drawn(&folds, "candlestick", json!({"folds": true}));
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
    // The ranges of the models, then the median and the mean of each one.
    let expected = [
        [1.0, 10.0],
        [5.0; 2],
        [3.0; 2],
        [4.0; 2],
        [5.0; 2],
        [5.0; 2],
    ];
    assert_eq!(lines, expected);
    let other = asked(&folds, json!([]), "candlestick", json!({"x": "size"}));
    assert!(other.unwrap_err().contains("no field `size`"));
}

#[test]
fn a_chart_that_needs_a_run_says_so() {
    let ask = |name: &str| refusal(json!({"chart": name, "dataset": regression()}));
    assert!(ask("augment_chart").contains("write the step `augment_chart` in the recipe"));
    assert!(ask("exclusion_chart").contains("needs the result of a run"));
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
        let request = Request::of_json(json!({"chart": name, "result": found})).unwrap();
        let svg = String::from_utf8(chart_json(&request, "svg").unwrap()).unwrap();
        assert!(svg.contains("ten times"), "{name}");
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

/// `a` is the best in the folds and `b` on the test rows. An error of 1, 2 or 3 on one of the
/// values 1, 2, 3 gives the R² 0.5, -1 and -3.5.
#[test]
fn the_chart_chooses_its_models_by_the_asked_score() {
    let _runtime = methods();
    let measured = [1.0, 2.0, 3.0];
    let folds: &[&[u32]] = &[&[0, 1, 2]];
    let mut two = run("corn", "cv.rmse", &measured.repeat(2), folds);
    add(&mut two, "b", &[4.0, 2.0, 3.0, 2.0, 2.0, 3.0]);
    add(&mut two, "a", &[2.0, 2.0, 3.0, 3.0, 2.0, 3.0]);
    let two = results([two]);
    let scores = ["cv.r2", "test.r2"];
    for (by, expected) in [
        ("cv.r2", "a | cv.r2 0.5000 | test.r2 -1.0000"),
        ("test.r2", "b | cv.r2 -3.5000 | test.r2 0.5000"),
    ] {
        let options = json!({"by": by, "n": 1, "score": scores});
        assert_eq!(titles(&drawn(&two, "top_models", options)), [expected]);
    }

    // The heatmap keeps a negative R² and a small error as they are.
    let values = |results: &Results, score: &str| {
        let options = json!({"score": score, "x": "dataset"});
        let map = drawn(results, "score_heatmap", options);
        cells(&map).into_iter().flatten().collect::<Vec<_>>()
    };
    close(&values(&two, "cv.r2"), &[0.5, -3.5]);
    let small = 2f64.powi(-10);
    let mut near = run("corn", "cv.rmse", &measured, folds);
    add(&mut near, "c", &measured.map(|value| value + small));
    assert_eq!(values(&results([near]), "cv.mse"), [small * small]);
}

/// Without a choice in the run, the task gives the metric.
#[test]
fn each_chart_has_the_metric_of_its_task_and_refuses_the_other_task() {
    let folds: &[&[u32]] = &[&[0, 1, 2, 3]];
    let mut measured = run("corn", "cv.rmse", &[0.0, 1.0, 2.0, 3.0], folds);
    add(&mut measured, "ridge", &[0.25, 1.25, 2.25, 3.25]);
    // One of the two rows of the second class is right.
    let named = run("soil", "cv.accuracy", &[0.0, 0.0, 1.0, 1.0], folds);
    let mut named = classes(named, &["clay", "sand"]);
    add(&mut named, "logistic", &[0.0, 0.0, 1.0, 0.0]);
    (measured.selection, named.selection) = (None, None);
    let [measured, named] = [measured, named].map(|run| results([run]));
    let top = drawn(&measured, "top_models", json!({}));
    assert_eq!(titles(&top), ["ridge | cv.rmse 0.2500"]);
    let matrix = drawn(&named, "confusion_matrix", json!({}));
    let expected = ["logistic | cv.balanced_accuracy 0.7500 [cv]"];
    assert_eq!(titles(&matrix), expected);
    let refused = |results, name| asked(results, json!([]), name, json!({})).unwrap_err();
    assert!(refused(&named, "top_models").contains("use the chart confusion_matrix"));
    assert!(refused(&measured, "confusion_matrix").contains("use the chart measured_predicted"));
}

/// Each run knows the names of its own classes.
#[test]
fn a_chart_of_several_runs_shows_the_models_of_all_of_them() {
    let of = |dataset: &str, names: [&str; 2], predicted: [f64; 5]| {
        let measured = [0.0, 0.0, 0.0, 1.0, 1.0];
        let run = run(dataset, "cv.accuracy", &measured, &[&[0, 1, 2, 3, 4]]);
        let mut run = classes(run, &names);
        add(&mut run, "m", &predicted).preprocessings = format!("steps of {dataset}");
        run
    };
    let both = results([
        of("soil", ["clay", "sand"], [0.0, 1.0, 1.0, 1.0, 1.0]),
        of("corn", ["low", "high"], [0.0, 0.0, 0.0, 1.0, 0.0]),
    ]);
    let shown = drawn(&both, "confusion_matrix", json!({}));
    assert_eq!(
        titles(&shown),
        [
            "m [soil] | cv.accuracy 0.6000 [cv]",
            "m [corn] | cv.accuracy 0.8000 [cv]"
        ]
    );
    let classes = shown
        .panels
        .iter()
        .map(|panel| panel.x.categories.clone().unwrap());
    assert_eq!(
        classes.collect::<Vec<_>>(),
        [["clay", "sand"], ["low", "high"]]
    );

    let options = json!({"x": "preprocessings", "y": "dataset"});
    let map = drawn(&both, "score_heatmap", options);
    assert_eq!(cells(&map), [Some(0.8), None, None, Some(0.6)]);
    let only = json!([{"op": "filter", "where": {"dataset": "soil"}}]);
    let shown = asked(&both, only, "confusion_matrix", json!({})).unwrap();
    assert_eq!(titles(&shown), ["m | cv.accuracy 0.6000 [cv]"]);
}

/// Three folds score 1, 2 and 3 in one branch: their sample deviation is 1. One test score has no
/// deviation.
#[test]
fn a_branch_has_the_sample_deviation_of_its_folds() {
    let _runtime = methods();
    let mut run = run("corn", "cv.rmse", &[0.0; 4], &[&[0], &[1], &[2]]);
    add(&mut run, "m", &[1.0, 2.0, 3.0, 4.0]).branch = vec!["snv".into()];
    let results = results([run]);
    let lines = |options: Value| {
        let shown = drawn(&results, "branch_summary", options);
        assert_eq!(shown.panels[0].y.categories.as_ref().unwrap(), &["snv"]);
        let Marks::Cells { texts } = shown.panels[0].series[0].marks.clone() else {
            panic!("a table")
        };
        texts
    };
    let expected = [["3", "2.0000", "1.0000", "1.0000", "3.0000"]];
    assert_eq!(lines(json!({"folds": true})), expected);
    let expected = [["1", "4.0000", "", "4.0000", "4.0000"]];
    assert_eq!(lines(json!({"score": "test.rmse"})), expected);
}
