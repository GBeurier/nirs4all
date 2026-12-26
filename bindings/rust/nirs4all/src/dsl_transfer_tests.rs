//! `auto_transfer_preproc`: the test rows come from another instrument, whose spectra are
//! 1.3 times those of the first one, plus 0.7. SNV gives the same numbers for both.
use super::*;

const FIRST: &str = "n4m:preprocessing.derivatives.first_derivative";

/// The rows 6 to 11 are the rows 0 to 5 seen by the other instrument.
fn two_instruments() -> Value {
    let mut data = data();
    let source = &mut data["dataset"]["sources"][0]["array"]["values"];
    let first: Vec<Vec<f64>> = serde_json::from_value(source.clone()).unwrap();
    for row in 6..12 {
        source[row] = json!(first[row - 6]
            .iter()
            .map(|v| 1.3 * v + 0.7)
            .collect::<Vec<_>>());
    }
    let partition = |row| if row < 6 { "train" } else { "test" };
    data["dataset"]["partitions"]["values"] = json!((0..12).map(partition).collect::<Vec<_>>());
    for row in 6..12 {
        data["fold_ids"][row] = Value::Null;
    }
    data
}

fn search(options: Value) -> Value {
    json!([{"auto_transfer_preproc": options}, {"model": {"class": RIDGE, "params": {"alpha": 0.5}}}])
}

fn listed(more: Value) -> Value {
    let mut options =
        json!({"preprocessing_spec": [{"class": FIRST}, {"class": SNV}], "n_components": 3});
    for (name, value) in more.as_object().unwrap() {
        options[name] = value.clone();
    }
    search(options)
}

fn choice(record: &Value) -> Value {
    record["package"]["template"]["campaign"]["metadata"]["transfer_choice"].clone()
}

#[test]
fn the_steps_that_align_the_instruments_take_the_place_of_the_search() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = two_instruments();
    let record = run(listed(json!({"top_k": 1})), &data).unwrap();
    let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
    let written = run(json!([{"class": SNV}, ridge]), &data).unwrap();
    assert_eq!(oof(&record), oof(&written));
    assert_eq!(
        record["config"]["pipeline"]["dsl"],
        written["config"]["pipeline"]["dsl"]
    );
    assert_eq!(predict(&record), predict(&written));
    let notices = |run: &Value| run["results"]["manifest"]["run"]["notices"].to_string();
    let told = "`auto_transfer_preproc` chose `snv` from the spectra of the training rows and of the 6 test rows, without any target";
    assert!(notices(&record).contains(told));
    // The model of the result shows the chosen step.
    let shown = record["results"]["manifest"].to_string();
    assert!(shown.contains(r#""preprocessings":"snv""#), "{shown}");
    assert!(!notices(&written).contains("auto_transfer_preproc"));
    let choice = choice(&record);
    assert_eq!(
        (&choice["n_train"], &choice["n_test"]),
        (&json!(6), &json!(6))
    );
    let ranking = choice["ranking"].as_array().unwrap();
    // The two candidates, and no step at all.
    assert_eq!(ranking.len(), 3);
    assert_eq!(choice["chosen"], json!([[{"class": SNV}]]));
    assert!(ranking[0]["score"].as_f64() > ranking[1]["score"].as_f64());
    let raw = ranking
        .iter()
        .find(|ranked| ranked["steps"] == json!([]))
        .unwrap();
    assert_eq!(raw["measures"], choice["raw"]);
}

#[test]
fn no_target_has_a_part_in_the_choice() {
    let data = two_instruments();
    let mut other = data.clone();
    for (row, value) in other["dataset"]["y"]["values"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        *value = json!((row * 7 % 5) as f64);
    }
    let options = || listed(json!({"depth": 2}));
    let (one, two) = (
        run(options(), &data).unwrap(),
        run(options(), &other).unwrap(),
    );
    assert_ne!(oof(&one), oof(&two));
    assert_eq!(choice(&one), choice(&two));
    // Two chains of the two candidates.
    assert_eq!(choice(&one)["ranking"].as_array().unwrap().len(), 5);
}

#[test]
fn the_folds_choose_between_the_best_chains_or_the_model_reads_them_together() {
    let data = two_instruments();
    let several = run(listed(json!({"top_k": 2})), &data).unwrap();
    assert_eq!(oof(&several).len(), 2);
    let default = run(listed(json!({})), &data).unwrap();
    assert_eq!(oof(&default).len(), 3);
    let merged = run(listed(json!({"top_k": 2, "merge": true})), &data).unwrap();
    let chosen = choice(&merged)["chosen"].clone();
    let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
    let written = run(
        json!([{"branch": chosen}, {"merge": "features"}, ridge]),
        &data,
    )
    .unwrap();
    assert_eq!(oof(&merged), oof(&written));
}

/// The steps before the search come before its candidates.
#[test]
fn the_candidates_follow_the_steps_before_them() {
    let data = two_instruments();
    let mut steps = listed(json!({}));
    steps
        .as_array_mut()
        .unwrap()
        .insert(0, json!({"class": SNV}));
    let after = choice(&run(steps, &data).unwrap());
    // After SNV the instruments are the same, so the raw rows have no distance.
    assert!(after["raw"]["centroid_distance"].as_f64().unwrap() < 1e-9);
}

#[test]
fn a_default_candidate_that_needs_more_columns_is_left_out() {
    let record = run(search(json!({"n_components": 3})), &two_instruments()).unwrap();
    let warnings = warnings(&record);
    assert!(
        warnings
            .iter()
            .any(|text| text.contains("\"window_length\":15")),
        "{warnings:?}"
    );
    assert!(choice(&record)["ranking"].as_array().unwrap().len() > 8);
}

#[test]
fn a_search_that_cannot_run_says_what_to_change() {
    let data = two_instruments();
    let wide = json!({"class": SAVGOL, "params": {"window_length": 15, "polyorder": 3}});
    let scaled = "n4m:models.regularized.ridge";
    let step = listed(json!({}))[0].clone();
    let model = listed(json!({}))[1].clone();
    for (steps, data, words) in [
        (
            search(json!({"preprocessing_spec": [wide]})),
            &data,
            "take it out of `preprocessing_spec`",
        ),
        (
            search(json!({"preprocessing_spec": [{"class": scaled}]})),
            &data,
            "not a transformer",
        ),
        (search(json!({"preset": "fast"})), &data, "preset"),
        (search(json!({"top_k": 0})), &data, "`top_k` starts at 1"),
        (
            json!([{"_or_": [step, {"class": SNV}]}, model]),
            &data,
            "of a generator",
        ),
        (listed(json!({})), &super::data(), "other instrument"),
    ] {
        let error = run(steps.clone(), data).unwrap_err();
        assert!(error.contains(words), "{steps}: {error}");
    }
}

/// The comparison alone gives the choice of the run, and its steps.
#[test]
fn the_comparison_alone_is_the_one_of_the_run() {
    let data = two_instruments();
    let options = listed(json!({"top_k": 2, "merge": true}))[0]["auto_transfer_preproc"].clone();
    let request = json!({"dataset": data, "options": options});
    let mut alone = crate::pipeline_workflow::transfer_choice(&request, &library()).unwrap();
    let alone = alone.as_object_mut().unwrap();
    assert_eq!(alone.remove("warnings").unwrap(), json!([]));
    let mut steps = alone
        .remove("pipeline")
        .unwrap()
        .as_array()
        .unwrap()
        .clone();
    steps.push(json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}}));
    let record = run(
        json!([{"auto_transfer_preproc": options}, steps.last()]),
        &data,
    )
    .unwrap();
    assert_eq!(json!(alone), choice(&record));
    assert_eq!(
        record["results"]["manifest"]["run"]["transfer_choice"],
        choice(&record)
    );
    assert_eq!(oof(&run(json!(steps), &data).unwrap()), oof(&record));
}
