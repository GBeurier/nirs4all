//! A weighted PLS with one variable and one component is the weighted straight line, so each
//! expected value has a closed form here.
use super::*;
use crate::test_fixture::{dataset, dense_training_record, request};
use crate::test_results::{numbers, Run};
use dag_ml_results::store::Unit;
use std::collections::{BTreeMap, BTreeSet};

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

fn run_with(dsl: Value, data: &Value, extra: Value) -> Result<Run, String> {
    let mut record =
        json!({"dataset": data, "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl}});
    for (key, value) in extra.as_object().unwrap() {
        record[key] = value.clone();
    }
    Ok(crate::test_results::run(
        &record,
        "spectra",
        &library(),
        "units",
    )?)
}

fn close(found: f64, expected: f64) {
    assert!((found - expected).abs() < 1e-10, "{found} != {expected}");
}

/// A score of the model at a place, or of the chosen one, and the predictions that it counts.
/// Without a name, it is the score that chose the model.
fn score(run: &Run, model: Option<usize>, name: Option<&str>) -> (f64, u64) {
    let select = model.map(|at| json!({"op": "get", "models": [at]}));
    let what = json!({"what": "score", "score": name});
    let found = run.ask(json!(Vec::from_iter(select)), what).unwrap().record;
    let value = found["value"].as_f64();
    let value = value.unwrap_or_else(|| panic!("{found}"));
    (value, found["count"].as_u64().unwrap())
}

/// What the folds of the chosen model give for each training row.
fn by_folds(run: &Run) -> Vec<f64> {
    let store = run.store();
    let chosen = store.selection.as_ref().unwrap().chosen.unwrap();
    let id = &store.models[chosen as usize].id;
    let line = run.line(json!({"model": id, "partition": "cv", "fold": "folds"}));
    assert_eq!(line["places"], json!(Vec::from_iter(0..12)));
    numbers(&line["predicted"])
}

/// Whether the run fits and chooses with each unit once.
fn counts_units(run: &Run) -> bool {
    let campaign = &run.outcome.as_ref().unwrap().effective_plan.campaign;
    campaign.aggregation_policy.selection_metric_level == dag_ml_core::PredictionLevel::Group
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
    assert!(counts_units(&run));
    // The choice, the table and a question on each model give the score of the six units.
    let store = run.store();
    assert_eq!(store.unit(), Unit::Sample);
    let selection = store.selection.as_ref().unwrap();
    assert_eq!(selection.unit, Unit::Sample);
    assert_eq!(selection.chosen, Some(u32::from(centred)));
    assert_eq!(selection.ranked.len(), 2);
    for one in &selection.ranked {
        close(one.value, scores[one.model as usize]);
    }
    for (model, expected) in [
        (None, scores[usize::from(centred)]),
        (Some(0), scores[0]),
        (Some(1), scores[1]),
    ] {
        let (found, count) = score(&run, model, Some("cv.rmse"));
        close(found, expected);
        assert_eq!(count, 6);
    }
    assert_eq!(score(&run, None, None), score(&run, None, Some("cv.rmse")));
    // The rows weigh 1/n in the fit, and the row predictions stay in the results.
    let predicted = held_out(centred, &once);
    for (found, expected) in by_folds(&run).into_iter().zip(predicted) {
        close(found, expected);
    }
    let whole = Vec::from_iter(0..12);
    let last = line(&whole, centred, &once);
    let tested = unit_rmse(12..16, &|row| last(X[row]));
    let (found, count) = score(&run, None, Some("test.rmse"));
    close(found, tested);
    assert_eq!(count, 2);
    let plain = line(&whole, centred, &|_| 1.0);
    let unweighted = unit_rmse(12..16, &|row| plain(X[row]));
    assert!((tested - unweighted).abs() > 1e-3);
    // Every score has its form by unit, those of the averages of the test rows included.
    let keys = |unit: Unit| {
        let own = store
            .scores
            .iter()
            .filter(move |score| score.key.unit == unit);
        let own = own.map(|score| {
            let key = &score.key;
            (key.model, key.partition, key.basis, key.fold)
        });
        own.collect::<BTreeSet<_>>()
    };
    assert!(keys(Unit::Scan).len() > 8);
    assert_eq!(keys(Unit::Sample), keys(Unit::Scan));

    // The saved run gives the same scores.
    let folder = tempfile::tempdir().unwrap();
    let folder = folder.path().join("run");
    crate::run_folder::save(&run.0, &folder).unwrap();
    let saved = crate::run_folder::open(&folder).unwrap();
    assert_eq!(saved.stores[0].scores, store.scores);
    assert_eq!(saved.stores[0].selection, store.selection);

    // A recipe without a choice learns again from other rows, with units or without them.
    let run = run_with(json!([model(json!(centred))]), &data(), json!({})).unwrap();
    let mut alone = data();
    let fields = alone["dataset"].as_object_mut().unwrap();
    fields.retain(|name, _| name != "independent_unit_ids" && name != "repetition_ids");
    for (rows, weight) in [(data(), &once as &dyn Fn(usize) -> f64), (alone, &|_| 1.0)] {
        let rows = request(json!({ "dataset": rows }));
        let again = Run(retrain(&run, rows, &library(), "again").unwrap());
        let ask = request(json!({"sample_ids": ["q"], "x": [[X[14]]]}));
        let answer = crate::pipeline_workflow::predict(&again, &ask, &library(), "predict");
        let answer = answer.unwrap();
        let found = &answer["outputs"][0]["predictions"][0]["values"][0][0];
        close(
            found.as_f64().unwrap(),
            line(&whole, centred, weight)(X[14]),
        );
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
    let found = by_folds(&run);
    let error = |unit: usize| {
        let mean = (found[2 * unit] + found[2 * unit + 1]) / 2.0;
        (mean - target(&"abcdef"[unit..=unit])).powi(2)
    };
    let mean = (0..6).map(error).sum::<f64>() / 6.0;
    close(score(&run, None, None).0, mean.sqrt());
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
    // `aggregate` learns from every row, and adds the scores by unit.
    let run = run_with(json!([ridge]), &data(), json!({"aggregate": {}})).unwrap();
    assert!(!counts_units(&run));
    assert_eq!(run.store().unit(), Unit::Sample);

    // Any model scores a test unit with several rows once.
    let mut tested = data();
    for row in 0..12 {
        tested["dataset"]["independent_unit_ids"][row] = json!(format!("alone{row}"));
    }
    let run = run_with(json!([ridge]), &tested, json!({})).unwrap();
    let refit = run.line(json!({"partition": "test", "fold": "refit"}));
    let found = numbers(&refit["predicted"]);
    let expected = unit_rmse(12..16, &|row| found[row - 12]);
    close(score(&run, None, Some("test.rmse")).0, expected);

    // With one row for each unit, nothing is written.
    for row in 12..16 {
        tested["dataset"]["independent_unit_ids"][row] = json!(format!("alone{row}"));
    }
    let run = run_with(json!([ridge]), &tested, json!({})).unwrap();
    assert!(!counts_units(&run));
    assert_eq!(run.store().unit(), Unit::Scan);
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
        let expected = unit_rmse(0..12, &|row| predicted[row]);
        close(score(&run, None, None).0, expected);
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
        let (points, told) = cut.points(&dataset(&data), &BTreeMap::new(), once).unwrap();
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
    let error = cut
        .points(&dataset(&data), &BTreeMap::new(), true)
        .unwrap_err();
    assert!(error.contains("`b` have two targets"), "{error}");
}
