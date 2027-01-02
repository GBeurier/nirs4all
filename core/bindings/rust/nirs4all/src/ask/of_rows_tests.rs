//! Questions on some rows: what the run knows of them stays.
use super::*;

/// One question on rows of all the models.
fn of_rows(results: &Results, rows: Value, ask: Value) -> Result<Answer, String> {
    let question = json!({"select": [], "predictions": rows, "ask": ask});
    ask_json(results, &question.to_string())
}

fn rmse(results: &Results, rows: Value) -> f64 {
    let answer = of_rows(results, rows, json!({"what": "score", "score": "rmse"})).unwrap();
    assert!(answer.record["value"].is_f64(), "{:?}", answer.record);
    answer.record["value"].as_f64().unwrap()
}

fn close(value: f64, expected: f64) {
    assert!((value - expected).abs() < 1e-12, "{value} is not {expected}");
}

/// Two cross-validations of two folds on four rows. The errors are 0 in the first one, and 4 in
/// the second one.
fn repeated() -> RunStore {
    let mut store = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    for at in 0..2 {
        let again = Fold {
            name: format!("again{at}"),
            cv_repetition: 1,
            ..store.folds[at].clone()
        };
        store.folds.push(again);
    }
    let model = add(&mut store, "pls");
    for fold in 0..4 {
        let rows = store.folds[fold].predicted.to_vec();
        let error = if fold < 2 { 0.0 } else { 4.0 };
        let values = rows.iter().map(|row| store.samples.measured[*row as usize][0] + error);
        let values = values.collect::<Vec<_>>();
        predict(&mut store, model, Partition::Cv, Predictor::Fold(fold as u32), &rows, &values);
    }
    choose(&mut store, model, None);
    store
}

#[test]
fn a_filter_keeps_the_repetitions_of_the_run() {
    let results = results([repeated()]);
    // The mean of the scores 0 and 4 of the two cross-validations. The eight errors together
    // would give the root of 64 / 8, which is 2.83.
    close(rmse(&results, json!({})), 2.0);
    let all = json!({"filter": {"sample_ids": ["r0", "r1", "r2", "r3"]}});
    close(rmse(&results, all.clone()), 2.0);
    close(rmse(&results, json!({"filter": {"sample_ids": "r0"}})), 2.0);
    close(rmse(&results, json!({"filter": {"fold": ["fold0", "fold1"]}})), 0.0);
    close(rmse(&results, json!({"filter": {"fold": "again0"}})), 4.0);
    // The mean prediction of a row has the error 2.
    let average = json!({"predictor": "average", "filter": {"sample_ids": ["r0", "r3"]}});
    close(rmse(&results, average), 2.0);
    close(rmse(&results, json!({"predictor": "again1", "filter": {"sample_ids": "r3"}})), 4.0);
    let scores = of_rows(&results, all, json!({"what": "scores", "each": "fold"})).unwrap();
    let table = &scores.tables[0];
    let lines = cells_of(table, "metric").into_iter().zip(cells_of(table, "fold"));
    let lines = lines.zip(cells_of(table, "value"));
    let lines = lines.filter(|((metric, _), _)| metric == "rmse");
    let (folds, values): (Vec<_>, Vec<_>) = lines.map(|((_, fold), value)| (fold, value)).unzip();
    assert_eq!(folds, [Value::Null, json!("fold0"), json!("fold1"), json!("again0"), json!("again1")]);
    assert_numbers(values, &[2.0, 0.0, 0.0, 4.0, 4.0]);
}

#[test]
fn a_filter_without_a_row_says_so() {
    let results = results([repeated()]);
    let score = json!({"what": "score", "score": "rmse"});
    let error = of_rows(&results, json!({"filter": {"sample_ids": "r9"}}), score.clone()).unwrap_err();
    assert!(error.contains("no prediction") && error.contains("sample_ids"), "{error}");
    let error = of_rows(&results, json!({"partition": "test", "filter": {"sample_ids": "r0"}}), score).unwrap_err();
    assert!(error.contains("did not refit"), "{error}");
}

#[test]
fn a_failed_fold_counts_for_its_own_rows() {
    let mut store = four();
    let failed = FitState::Failed("out of memory".into());
    store.evaluations.retain(|one| one.model != 0 || one.predictor != Predictor::Fold(1));
    let mut fits = store.fits.iter_mut();
    fits.find(|fit| fit.model == 0 && fit.fold == Some(1)).unwrap().state = failed;
    store.models.truncate(1);
    store.evaluations.retain(|one| one.model == 0);
    store.fits.retain(|fit| fit.model == 0);
    store.selection.as_mut().unwrap().chosen = Some(0);
    let results = results([store]);
    close(rmse(&results, json!({"filter": {"sample_ids": ["r0", "r1"]}})), 0.3);
    close(rmse(&results, json!({"filter": {"fold": "fold0"}})), 0.3);
    let score = json!({"what": "score", "score": "rmse"});
    let answer = of_rows(&results, json!({"filter": {"sample_ids": ["r0", "r2"]}}), score).unwrap();
    let reason = answer.record["reason"].as_str().unwrap();
    assert!(reason.contains("`fold1` failed"), "{reason}");
}

/// Two scans of each sample: a filter on samples keeps the scans of each one together.
#[test]
fn a_filter_of_joined_scans_keeps_whole_samples() {
    let mut store = run("corn", &[1.0, 1.0, 5.0, 5.0]);
    store.samples.sample = Some(Labels {
        values: ["a".to_string(), "b".into()].into(),
        codes: [0, 0, 1, 1].into(),
    });
    store.run.joins_scans = Some(Default::default());
    // The errors of the samples are 0 and 2, and those of the scans are 1, 1, 1 and 3.
    with_errors(&mut store, "pls", &[-1.0, 1.0, 1.0, 3.0]);
    let results = results([store]);
    close(rmse(&results, json!({"filter": {"sample_ids": "a"}})), 0.0);
    close(rmse(&results, json!({"filter": {"sample_ids": "b"}})), 2.0);
    close(rmse(&results, json!({"filter": {"sample_ids": ["a", "b"]}})), 2f64.sqrt());
}

#[test]
fn zz_time() {
    let mut store = run("corn", &(0..10_000).map(f64::from).collect::<Vec<_>>());
    for model in 0..1000 {
        with_error(&mut store, &format!("m{model}"), 1.0);
    }
    let results = results([store]);
    let all = (0..10_000).map(|row| format!("r{row}")).collect::<Vec<_>>();
    let few = json!(["r0", "r9999"]);
    for ids in [few, json!(all)] {
        let started = std::time::Instant::now();
        let chart = json!({"what": "chart", "name": "residuals", "options": {"n": 1}});
        let n = ids.as_array().unwrap().len();
        let answer = of_rows(&results, json!({"filter": {"sample_ids": ids}}), chart);
        eprintln!("TIME {n} {:?} {}", started.elapsed(), answer.is_ok());
    }
}
