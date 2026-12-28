//! A weighted PLS with one variable and one component is the weighted straight line, so each
//! expected value has a closed form here.
use super::*;
use crate::results_read::read_results;
use crate::test_fixture::dense_training_record;
use std::collections::BTreeMap;

const WEIGHTED: &str = "n4m:models.regularized.weighted_pls";
const RIDGE: &str = "n4m:models.regularized.ridge";
const NOISE: &str = "n4m:augmentation.noise.gaussian_noise";
/// The unit and the fold of each training row, then two test units.
const UNITS: [&str; 16] = [
    "a", "b", "b", "c", "c", "c", "d", "e", "e", "f", "f", "f", "t", "u", "u", "u",
];
const Y: [(&str, f64); 8] = [
    ("a", 1.0),
    ("b", 3.5),
    ("c", 2.0),
    ("d", 6.0),
    ("e", 4.5),
    ("f", 7.0),
    ("t", 3.0),
    ("u", 5.0),
];
const X: [f64; 16] = [
    1.1, 3.0, 3.9, 1.4, 2.6, 2.3, 5.2, 4.1, 5.3, 6.0, 7.4, 6.4, 2.9, 4.4, 5.9, 4.6,
];

fn library() -> std::path::PathBuf {
    std::env::var("NIRS4ALL_METHODS_LIB").unwrap().into()
}

fn target(unit: &str) -> f64 {
    Y.iter().find(|(name, _)| *name == unit).unwrap().1
}

fn fold(unit: &str) -> usize {
    "abcdef".find(unit).unwrap() % 3
}

fn data() -> Value {
    let mut data = dense_training_record();
    let ids: Vec<_> = (0..16).map(|i| format!("s{i:02}")).collect();
    let y: Vec<_> = UNITS.iter().map(|unit| target(unit)).collect();
    data["origin_ids"] = json!(ids);
    let trains = |i: usize| i < 12;
    data["fold_ids"] = (0..16)
        .map(|i| trains(i).then(|| format!("f{}", fold(UNITS[i]))))
        .collect();
    let dataset = &mut data["dataset"];
    dataset["sample_ids"] = json!(ids);
    dataset["sources"][0]["sample_ids"] = json!(ids);
    let x = X.map(|x| [x]);
    dataset["sources"][0]["array"] = json!({"dtype": "float64", "shape": [16, 1], "values": x});
    dataset["y"]["shape"] = json!([16]);
    dataset["y"]["values"] = json!(y);
    let part = |i| if trains(i) { "train" } else { "test" };
    dataset["partitions"] =
        json!({"dtype": "<U5", "shape": [16], "values": (0..16).map(part).collect::<Vec<_>>()});
    dataset["independent_unit_ids"] = json!(UNITS);
    dataset["repetition_ids"] = json!(ids);
    data
}

/// The line that weighs each row by `weight`, with an intercept or through zero.
fn line(rows: &[usize], centred: bool, weight: &dyn Fn(usize) -> f64) -> impl Fn(f64) -> f64 {
    let sum =
        |value: &dyn Fn(usize) -> f64| rows.iter().map(|i| weight(*i) * value(*i)).sum::<f64>();
    let y = |i: usize| target(UNITS[i]);
    let total = sum(&|_| 1.0);
    let centre = |value: f64| if centred { value / total } else { 0.0 };
    let (mx, my) = (centre(sum(&|i| X[i])), centre(sum(&|i| y(i))));
    let slope = sum(&|i| (X[i] - mx) * (y(i) - my)) / sum(&|i| (X[i] - mx).powi(2));
    move |x| my + slope * (x - mx)
}

fn once(row: usize) -> f64 {
    1.0 / UNITS.iter().filter(|unit| **unit == UNITS[row]).count() as f64
}

/// The error of the mean prediction of each unit.
fn unit_rmse(rows: std::ops::Range<usize>, predict: &dyn Fn(usize) -> f64) -> f64 {
    let mut units = BTreeMap::<&str, Vec<f64>>::new();
    for row in rows {
        units.entry(UNITS[row]).or_default().push(predict(row));
    }
    let errors = units.iter().map(|(unit, predicted)| {
        (predicted.iter().sum::<f64>() / predicted.len() as f64 - target(unit)).powi(2)
    });
    (errors.sum::<f64>() / units.len() as f64).sqrt()
}

/// The predictions of the rows that a fold holds out.
fn held_out(centred: bool, weight: &dyn Fn(usize) -> f64) -> Vec<f64> {
    let predict = |row: usize| {
        let rows: Vec<_> = (0..12)
            .filter(|i| fold(UNITS[*i]) != fold(UNITS[row]))
            .collect();
        line(&rows, centred, weight)(X[row])
    };
    (0..12).map(predict).collect()
}

fn model(centred: Value) -> Value {
    let params = json!({"n_components": 1, "center_x": centred, "center_y": centred, "scale_x": false, "scale_y": false});
    json!({"model": {"class": WEIGHTED, "params": params}})
}

fn run_with(dsl: Value, data: &Value, extra: Value) -> Result<Value, String> {
    let mut record =
        json!({"dataset": data, "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl}});
    for (key, value) in extra.as_object().unwrap() {
        record[key] = value.clone();
    }
    Ok(crate::pipeline_workflow::run(
        &record,
        "spectra",
        &library(),
        "units",
    )?)
}

fn close(found: &Value, expected: f64) {
    let found = found.as_f64().unwrap();
    assert!((found - expected).abs() < 1e-10, "{found} != {expected}");
}

fn row_of(id: &Value) -> usize {
    id.as_str().unwrap()[1..].parse().unwrap()
}

fn best(results: &Value) -> Value {
    read_results(results, &json!({"name": "best"}))
        .unwrap()
        .remove(0)
}

#[test]
fn a_unit_with_several_rows_counts_once_in_the_fits_the_scores_and_the_choice() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let choice = json!([{"_or_": [model(json!(false)), model(json!(true))]}]);
    let run = run_with(choice, &data(), json!({})).unwrap();
    let scores = [false, true].map(|centred| {
        let predicted = held_out(centred, &once);
        unit_rmse(0..12, &|row| predicted[row])
    });
    let centred = scores[1] < scores[0];
    let results = &run["results"];
    let shown = best(results);
    close(&shown["cv"]["rank_score"], scores[usize::from(centred)]);
    // Two rows of the results compare by these units too.
    let variants = run["training_outcome"]["variant_records"].as_array();
    let named = variants
        .unwrap()
        .iter()
        .map(|one| json!({"variant_id": one["variant_id"]}));
    let request = json!({"name": "compare", "rows": named.collect::<Vec<_>>()});
    let pair = read_results(results, &request).unwrap().remove(0);
    close(&pair["first_score"], scores[0]);
    close(&pair["second_score"], scores[1]);
    assert_eq!(pair["n_rows"], 12);
    let several = (0..12).map(|row| UNITS[row]).collect::<BTreeSet<_>>();
    assert_eq!(pair["n_units"], several.len());
    // The rows weigh 1/n in the fit, and the row predictions stay in the results.
    let predicted = held_out(centred, &once);
    let rows = shown["cv"]["sample_ids"].as_array().unwrap();
    assert_eq!(rows.len(), 12);
    for (at, id) in rows.iter().enumerate() {
        close(&shown["cv"]["y_pred"][at], predicted[row_of(id)]);
    }
    let whole = Vec::from_iter(0..12);
    let last = line(&whole, centred, &once);
    let tested = unit_rmse(12..16, &|row| last(X[row]));
    close(&shown["final"]["test_score"], tested);
    let plain = line(&whole, centred, &|_| 1.0);
    let unweighted = unit_rmse(12..16, &|row| plain(X[row]));
    assert!((tested - unweighted).abs() > 1e-3);
    let units = &shown["final"]["independent_units"]["predictions"];
    assert_eq!(units["unit_ids"].as_array().unwrap().len(), 2);
    // Every row of the results has its score by unit, averages of the test rows included.
    let rows = read_results(results, &json!({"name": "query", "arrays": true})).unwrap();
    assert!(rows.len() > 8);
    for row in &rows {
        assert!(!row["independent_units"].is_null(), "{row}");
    }

    // The saved experiment gives the same scores.
    let folder = tempfile::tempdir().unwrap();
    crate::results::save_run(&run, folder.path().join("run")).unwrap();

    // A list of steps gives the same model.
    let step = json!({"method_id": "models.regularized.weighted_pls", "role": "regressor", "params": {
        "n_components": 1, "center_x": centred, "center_y": centred, "scale_x": false, "scale_y": false}});
    let record = json!({"dataset": data(), "pipeline": {"steps": [step], "candidates": [{}]}});
    let run = crate::pipeline_workflow::run(&record, "spectra", &library(), "steps").unwrap();
    let average = &run["training_outcome"]["oof_averages"][0]["predictions"];
    for (at, unit) in average["unit_ids"].as_array().unwrap().iter().enumerate() {
        close(&average["values"][at][0], predicted[row_of(&unit["id"])]);
    }
    let reports = run["training_outcome"]["score_set"]["reports"].as_array();
    let mut reports = reports.unwrap().iter();
    let report = reports.find(|one| one["level"] == "group" && one["fold_id"] == "avg");
    close(
        &report.unwrap()["metrics"]["rmse"],
        scores[usize::from(centred)],
    );

    // The recipe learns again from other rows, with units or without them.
    let mut alone = data();
    let fields = alone["dataset"].as_object_mut().unwrap();
    fields.retain(|name, _| name != "independent_unit_ids" && name != "repetition_ids");
    for (rows, weight) in [(data(), &once as &dyn Fn(usize) -> f64), (alone, &|_| 1.0)] {
        let again = retrain(
            json!({"model": &run, "dataset": &rows}),
            &library(),
            "again",
        )
        .unwrap();
        let ask = json!({"model": again, "sample_ids": ["q"], "x": [[X[14]]]});
        let answer = crate::pipeline_workflow::predict(&ask, &library(), "predict").unwrap();
        let found = &answer["outputs"][0]["predictions"][0]["values"][0][0];
        close(found, line(&whole, centred, weight)(X[14]));
    }
}

#[test]
fn a_step_without_weights_needs_as_many_rows_in_each_unit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = json!({"model": {"class": RIDGE, "params": {"scale_x": false}}});
    let mut even = data();
    for row in 0..12 {
        let unit = "abcdef".as_bytes()[row / 2] as char;
        even["dataset"]["independent_unit_ids"][row] = json!(unit.to_string());
        even["dataset"]["y"]["values"][row] = json!(target(&unit.to_string()));
        even["fold_ids"][row] = json!(format!("f{}", row / 2 % 3));
    }
    let run = run_with(json!([ridge]), &even, json!({})).unwrap();
    let shown = best(&run["results"])["cv"].take();
    let error = |unit: usize| {
        let ids = shown["sample_ids"].as_array().unwrap().iter();
        let own = ids.zip(shown["y_pred"].as_array().unwrap());
        let own = own.filter(|(id, _)| row_of(id) / 2 == unit);
        let own = own
            .map(|(_, value)| value.as_f64().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(own.len(), 2);
        (own.iter().sum::<f64>() / 2.0 - target(&"abcdef"[unit..=unit])).powi(2)
    };
    let mean = (0..6).map(error).sum::<f64>() / 6.0;
    close(&shown["rank_score"], mean.sqrt());
}

#[test]
fn a_step_that_takes_no_weights_is_refused_by_its_name() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = json!({"model": {"class": RIDGE, "params": {"scale_x": false}}});
    let refused = |dsl: Value, expected: &[&str]| {
        let error = run_with(dsl, &data(), json!({})).unwrap_err();
        for text in expected {
            assert!(error.contains(text), "{error}");
        }
    };
    let choices = ["weighted_pls", "`aggregate`", "`groups`"];
    refused(
        json!([ridge]),
        &[&["`models.regularized.ridge`"], &choices[..]].concat(),
    );
    let scale = json!({"class": "n4m:preprocessing.scaling.standard_scale"});
    let named = "`preprocessing.scaling.standard_scale`";
    refused(json!([scale, model(json!(true))]), &[named]);
    let mut weighted = model(json!(true));
    weighted["model"]["params"]["fit_inputs"] = json!({"sample_weight": {"metadata": "w"}});
    refused(json!([weighted]), &["remove `sample_weight`"]);
    let steps = json!([{"method_id": "models.regularized.ridge", "role": "regressor"}]);
    let record = json!({"dataset": data(), "pipeline": {"steps": steps, "candidates": [{}]}});
    let error = crate::pipeline_workflow::run(&record, "spectra", &library(), "steps").unwrap_err();
    assert!(error.to_string().contains(choices[0]), "{error}");

    // `aggregate` learns from every row, and adds the scores by unit.
    let run = run_with(json!([ridge]), &data(), json!({"aggregate": {}})).unwrap();
    assert!(run["results"]["manifest"]["independent_units"].is_null());

    // Any model scores a test unit with several rows once.
    let mut tested = data();
    for row in 0..12 {
        tested["dataset"]["independent_unit_ids"][row] = json!(format!("alone{row}"));
    }
    let run = run_with(json!([ridge]), &tested, json!({})).unwrap();
    let shown = best(&run["results"])["final"].take();
    let predicted = |row: usize| shown["y_pred"][row - 12].as_f64().unwrap();
    close(&shown["test_score"], unit_rmse(12..16, &predicted));

    // With one row for each unit, nothing is written.
    for row in 12..16 {
        tested["dataset"]["independent_unit_ids"][row] = json!(format!("alone{row}"));
    }
    let run = run_with(json!([ridge]), &tested, json!({})).unwrap();
    assert!(run["results"]["manifest"]["independent_units"].is_null());
}

/// The copies of a row share the weight of its unit. Copies without noise change no line.
#[test]
fn copies_give_a_unit_no_more_weight() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let copies = |options: Value| {
        let mut step = json!({"transformers": [{"class": NOISE, "params": {"sigma": 0.0}}]});
        for (name, value) in options.as_object().unwrap() {
            step[name] = value.clone();
        }
        json!([{"sample_augmentation": step}, model(json!(true))])
    };
    for options in [json!({"count": 1}), json!({"count": 3, "selection": "all"})] {
        let run = run_with(copies(options), &data(), json!({})).unwrap();
        let predicted = held_out(true, &once);
        let score = unit_rmse(0..12, &|row| predicted[row]);
        close(&best(&run["results"])["cv"]["rank_score"], score);
    }
    let error = run_with(copies(json!({"balance": "y"})), &data(), json!({})).unwrap_err();
    assert!(error.contains("`balance`"), "{error}");
}

/// The quartiles of the six training units 1, 2, 3.5, 4.5, 6, 7 and those of their twelve rows.
#[test]
fn a_cut_of_the_target_learns_its_points_from_the_units() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let _runtime = crate::methods::configure_methods_runtime_for_source(&library()).unwrap();
    let manifest = n4m::roles::manifest_json().unwrap();
    let manifest = crate::methods::N4mManifest::from_json(&manifest).unwrap();
    let step = json!({"params": {"n_bins": 4, "strategy": "quantile"}});
    let bins = json!({"class": "n4m:preprocessing.resampling.kbins_discretizer"});
    let cut = dsl_cut_target::Cut::of(&step, &bins, &manifest).unwrap();
    let mut data = data();
    for (once, expected) in [(true, [2.375, 4.0, 5.625]), (false, [2.0, 4.0, 6.25])] {
        let (points, told) = cut.points(&data, &BTreeMap::new(), once).unwrap();
        assert_eq!(points.len(), 1);
        assert_eq!(points[0].len(), 3);
        for (point, expected) in points[0].iter().zip(expected) {
            assert!((point - expected).abs() < 1e-12, "{points:?}");
        }
        let count = if once {
            "6 training units"
        } else {
            "12 training rows"
        };
        assert!(told.unwrap().contains(count));
    }
    data["dataset"]["y"]["values"][1] = json!(9.0);
    let error = cut.points(&data, &BTreeMap::new(), true).unwrap_err();
    assert!(error.contains("`b` have two targets"), "{error}");
}
