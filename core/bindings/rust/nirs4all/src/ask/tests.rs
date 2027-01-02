//! Questions on small results whose scores are known by hand.
use std::collections::BTreeMap;
use std::sync::Arc;

use dag_ml_core::{Matrix, MetricObjective};
use dag_ml_results::store::{
    Column, Evaluation, Failure, Fit, FitState, Fold, Kept, Labels, Model, ModelRole, Output,
    Partition, Places, Predicted, Predictor, Refit, RowRole, RunHeader, Samples, Selection, Target,
};
use dag_ml_results::table::Table;
use serde_json::{json, Value};

use super::*;

#[path = "of_rows_tests.rs"]
mod of_rows_tests;

/// A run on the rows `r0`, `r1`… with a target `protein` and two folds of its training rows.
fn run(dataset: &str, measured: &[f64]) -> RunStore {
    let rows = measured.len();
    let fold = |name: &str, predicted: std::ops::Range<usize>| Fold {
        name: name.into(),
        learned: places((0..rows).filter(|row| !predicted.contains(row))),
        predicted: places(predicted.clone()),
        ..Fold::default()
    };
    RunStore {
        run: RunHeader {
            id: format!("run-{dataset}"),
            dataset: dataset.into(),
            dataset_id: dataset.into(),
            ..RunHeader::default()
        },
        samples: Samples {
            names: (0..rows).map(|row| format!("r{row}")).collect(),
            role: vec![RowRole::Train; rows],
            targets: vec![target("protein")],
            measured: Matrix::new(measured.to_vec(), rows).unwrap(),
            ..Samples::default()
        },
        folds: vec![fold("fold0", 0..rows / 2), fold("fold1", rows / 2..rows)],
        selection: Some(Selection {
            score: "cv.rmse".into(),
            objective: Some(MetricObjective::Minimize),
            ..Selection::default()
        }),
        ..RunStore::default()
    }
}

fn target(name: &str) -> Target {
    Target {
        name: name.into(),
        ..Target::default()
    }
}

fn places(rows: impl Iterator<Item = usize>) -> Places {
    rows.map(|row| row as u32).collect()
}

fn add(store: &mut RunStore, name: &str) -> u32 {
    store.models.push(Model {
        id: format!("{}-{name}", store.run.id),
        recipe_id: name.into(),
        name: name.into(),
        outputs: vec![Output {
            name: None,
            targets: (0..store.samples.targets.len() as u32).collect(),
        }],
        ..Model::default()
    });
    store.models.len() as u32 - 1
}

fn predict(
    store: &mut RunStore,
    model: u32,
    partition: Partition,
    predictor: Predictor,
    rows: &[u32],
    values: &[f64],
) {
    store.evaluations.push(Evaluation {
        model,
        partition,
        predictor,
        rows: rows.into(),
        predicted: Kept::Here(Arc::new(Predicted {
            values: Matrix::new(values.to_vec(), rows.len()).unwrap(),
            ..Predicted::default()
        })),
        ..Evaluation::default()
    });
    let fold = match predictor {
        Predictor::Fold(fold) => Some(fold),
        _ => None,
    };
    let found = |fit: &Fit| fit.model == model && fit.fold == fold;
    if !store.fits.iter().any(found) {
        store.fits.push(Fit {
            model,
            fold,
            n_learned: 2,
            ..Fit::default()
        });
    }
}

/// A model whose folds make these errors on the rows. Not a number is a row that it does not
/// predict.
fn with_errors(store: &mut RunStore, name: &str, errors: &[f64]) -> u32 {
    let model = add(store, name);
    for fold in 0..2 {
        let rows = store.folds[fold].predicted.iter().copied();
        let rows = rows
            .filter(|row| !errors[*row as usize].is_nan())
            .collect::<Vec<_>>();
        let values = rows.iter().map(|row| {
            let row = *row as usize;
            store.samples.measured[row][0] + errors[row]
        });
        let values = values.collect::<Vec<_>>();
        predict(
            store,
            model,
            Partition::Cv,
            Predictor::Fold(fold as u32),
            &rows,
            &values,
        );
    }
    model
}

/// The error is the same on each row: it is the RMSE, and the mean of those of the folds.
fn with_error(store: &mut RunStore, name: &str, error: f64) -> u32 {
    let rows = store.samples.names.len();
    with_errors(store, name, &vec![error; rows])
}

fn choose(store: &mut RunStore, model: u32, effective: Option<u32>) {
    let selection = store.selection.as_mut().unwrap();
    (selection.chosen, selection.effective) = (Some(model), effective);
    selection.refits = vec![Refit {
        model,
        selected_by: "cv.rmse".into(),
    }];
}

fn results(stores: impl IntoIterator<Item = RunStore>) -> Results {
    let stores = stores.into_iter().map(|mut store| {
        store.seal();
        Arc::new(store)
    });
    Results {
        stores: stores.collect(),
        ..Results::default()
    }
}

fn answer_to(results: &Results, select: Value, ask: Value) -> Result<Answer, String> {
    ask_json(results, &json!({"select": select, "ask": ask}).to_string())
}

fn table_of(results: &Results, select: Value, ask: Value) -> Table {
    answer_to(results, select, ask)
        .unwrap()
        .tables
        .swap_remove(0)
}

fn cells_of(table: &Table, name: &str) -> Vec<Value> {
    let found = table.columns.iter().find(|(own, _)| own == name);
    let names = table
        .columns
        .iter()
        .map(|(name, _)| name)
        .collect::<Vec<_>>();
    let (_, column) = found.unwrap_or_else(|| panic!("no column {name} in {names:?}"));
    let cells = |row: usize| match column {
        Column::Number(cells) => json!(cells[row]),
        Column::Integer(cells) => json!(cells[row]),
        Column::Bool(cells) => json!(cells[row]),
        Column::Text(labels) => json!(labels.values.get(labels.codes[row] as usize)),
    };
    (0..table.rows).map(cells).collect()
}

/// The names of the selected models, in order.
fn names(results: &Results, select: Value) -> Vec<String> {
    let table = table_of(
        results,
        select,
        json!({"what": "table", "columns": ["name"]}),
    );
    let names = cells_of(&table, "name").into_iter();
    names
        .map(|name| name.as_str().unwrap().to_owned())
        .collect()
}

fn refused(results: &Results, select: Value, ask: Value) -> String {
    answer_to(results, select, ask).unwrap_err()
}

fn assert_numbers(cells: Vec<Value>, expected: &[f64]) {
    assert_eq!(cells.len(), expected.len(), "{cells:?}");
    for (cell, expected) in cells.iter().zip(expected) {
        let value = cell.as_f64().unwrap_or(f64::NAN);
        let same = value.is_nan() && expected.is_nan() || (value - expected).abs() < 1e-12;
        assert!(same, "{cells:?} {expected}");
    }
}

fn usual_table() -> Value {
    json!({"what": "table"})
}

/// Four models with the errors 0.3, 0.1, 0.4 and 0.2, in two branches.
fn four() -> RunStore {
    let mut store = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    for (name, error, branch, n) in [
        ("a", 0.3, "snv", 3),
        ("b", 0.1, "msc", 5),
        ("c", 0.4, "snv", 8),
        ("d", 0.2, "SNV", 9),
    ] {
        let model = with_error(&mut store, name, error) as usize;
        store.models[model].branch = vec![branch.into()];
        store.models[model].params = BTreeMap::from([("n_components".into(), json!(n))]);
        store.models[model].operator = Some("models.pls.pls_regression".into());
    }
    choose(&mut store, 1, Some(1));
    store
}

#[test]
fn operations_apply_in_their_order() {
    let results = results([four()]);
    assert_eq!(names(&results, json!([])), ["a", "b", "c", "d"]);
    let (top, filter) = (
        json!({"op": "top", "n": 2}),
        json!({"op": "filter", "where": {"branch": "snv"}}),
    );
    assert_eq!(names(&results, json!([top])), ["b", "d"]);
    assert_eq!(names(&results, json!([top, filter])), ["d"]);
    assert_eq!(names(&results, json!([filter, top])), ["d", "a"]);
}

#[test]
fn a_filter_keeps_the_order_and_its_evidence() {
    let results = results([four()]);
    let select = json!([
        {"op": "top", "n": 4}, {"op": "filter", "where": {"branch": "snv"}}
    ]);
    assert_eq!(names(&results, select.clone()), ["d", "a", "c"]);
    let answer = answer_to(&results, select, usual_table()).unwrap();
    let ranking = &answer.record["ranking"][0];
    assert_eq!(ranking["score"], "cv.rmse");
    // The evidence is that of the order: the model that the filter left out is there.
    assert_eq!(ranking["ranked"].as_array().unwrap().len(), 4);
    assert_eq!(ranking["ranked"][0]["id"], "run-corn-b");
    let columns = json!({"what": "table", "columns": ["rank", "cv.rmse"]});
    let select = json!([{"op": "top", "n": 4}, {"op": "filter", "where": {"branch": "snv"}}]);
    let table = table_of(&results, select, columns);
    assert_eq!(cells_of(&table, "rank"), [2, 3, 4]);
    assert_numbers(cells_of(&table, "cv.rmse"), &[0.2, 0.3, 0.4]);
}

#[test]
fn the_metric_gives_the_direction() {
    let results = results([four()]);
    let sort =
        |by: &str, descending: Value| json!([{"op": "sort", "by": by, "descending": descending}]);
    assert_eq!(
        names(&results, sort("rmse", Value::Null)),
        ["b", "d", "a", "c"]
    );
    assert_eq!(
        names(&results, sort("cv.r2", Value::Null)),
        ["b", "d", "a", "c"]
    );
    assert_eq!(
        names(&results, sort("rmse", json!(true))),
        ["c", "a", "d", "b"]
    );
    let error = refused(&results, sort("bias", Value::Null), usual_table());
    assert!(
        error.contains("no best value") && error.contains("descending"),
        "{error}"
    );
    assert_eq!(names(&results, sort("bias", json!(false))).len(), 4);
}

#[test]
fn the_score_of_the_choice_ranks_by_default() {
    let mut store = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    // All rows together: sqrt(8 / 4) = 1.41 and 1.2. Mean of the two folds: 1 and 1.2.
    with_errors(&mut store, "one_bad_fold", &[0.0, 0.0, 2.0, 2.0]);
    with_error(&mut store, "even", 1.2);
    let mut by_folds = store.clone();
    by_folds.selection.as_mut().unwrap().score = "cv_mean.rmse".into();
    let top = json!([{"op": "top", "n": 1}]);
    assert_eq!(names(&results([store]), top.clone()), ["even"]);
    let results = results([by_folds]);
    assert_eq!(names(&results, top), ["one_bad_fold"]);
    let table = table_of(&results, json!([]), usual_table());
    assert_numbers(cells_of(&table, "cv_mean.rmse"), &[1.0, 1.2]);
}

#[test]
fn cv_and_validation_make_two_rankings() {
    let mut held = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    held.run.id = "held".into();
    held.folds.remove(0);
    held.folds[0].held_out = true;
    held.selection.as_mut().unwrap().score = "validation.rmse".into();
    let model = add(&mut held, "best_of_all");
    let fold = Predictor::Fold(0);
    predict(
        &mut held,
        model,
        Partition::Validation,
        fold,
        &[2, 3],
        &[3.01, 5.01],
    );
    let results = results([held, four()]);
    let select = json!([{"op": "top", "n": 1}]);
    assert_eq!(names(&results, select.clone()), ["b", "best_of_all"]);
    let answer = answer_to(&results, select, usual_table()).unwrap();
    assert_eq!(answer.record["ranking"].as_array().unwrap().len(), 2);
    let notes = &answer.tables[0].notes;
    assert!(
        notes.iter().any(|note| note.contains("two rankings")),
        "{notes:?}"
    );
}

#[test]
fn models_rank_on_the_rows_that_all_of_them_predict() {
    let mut store = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    with_errors(&mut store, "misses_a_row", &[1.2, 1.2, 1.2, f64::NAN]);
    with_errors(&mut store, "complete", &[1.0, 1.0, 1.0, 3.0]);
    let results = results([store]);
    // Alone, the complete model has the larger error: sqrt(12 / 4).
    let select = json!([{"op": "sort"}]);
    assert_eq!(
        names(&results, select.clone()),
        ["complete", "misses_a_row"]
    );
    let answer = answer_to(&results, select, usual_table()).unwrap();
    assert_numbers(cells_of(&answer.tables[0], "cv.rmse"), &[1.0, 1.2]);
    let ranking = &answer.record["ranking"][0];
    assert_eq!(ranking["common_rows"], json!([3]));
    assert_eq!(ranking["ranked"][0]["count"], 3);
    assert_eq!(ranking["ranked"][0]["own_count"], 4);
    let own = ranking["ranked"][0]["own_value"].as_f64().unwrap();
    assert!((own - 3.0_f64.sqrt()).abs() < 1e-12);
    let notes = &answer.tables[0].notes;
    assert!(
        notes.iter().any(|note| note.contains("the 3 scans")),
        "{notes:?}"
    );
}

#[test]
fn each_target_has_its_own_rows_in_common() {
    let mut store = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    store.samples.targets.push(target("fat"));
    store.samples.measured = Matrix::new(vec![0.0; 8], 4).unwrap();
    // The last row has no measured fat, so only its protein is lost with the second model.
    store.samples.mask = Some(vec![true, true, true, true, true, true, true, false].into());
    let first = add(&mut store, "complete");
    let second = add(&mut store, "misses_a_row");
    for (model, last) in [(first, &[2u32, 3][..]), (second, &[2][..])] {
        let error = if model == first { 1.0 } else { 2.0 };
        let (fold, other) = (Predictor::Fold(0), Predictor::Fold(1));
        predict(&mut store, model, Partition::Cv, fold, &[0, 1], &[error; 4]);
        predict(
            &mut store,
            model,
            Partition::Cv,
            other,
            last,
            &vec![error; last.len() * 2],
        );
    }
    let results = results([store]);
    let ranking =
        |select| answer_to(&results, select, usual_table()).unwrap().record["ranking"].clone();
    let both = ranking(json!([{"op": "sort"}]));
    assert_eq!(both[0]["common_rows"], json!([3, 3]));
    let fat = ranking(json!([{"op": "score_on", "target": "FAT"}, {"op": "sort"}]));
    assert_eq!(fat[0]["ranked"][0]["count"], 3);
    let error = refused(
        &results,
        json!([{"op": "score_on", "target": "water"}]),
        usual_table(),
    );
    assert!(
        error.contains("water") && error.contains("protein, fat"),
        "{error}"
    );
}

/// The scans `r0` and `r1` are of the sample S, `r2` is T. The run chose by scan, and its scores
/// are by sample.
#[test]
fn the_order_of_the_choice_has_its_unit() {
    let mut store = run("corn", &[1.0, 1.0, 3.0]);
    store.samples.sample = Some(Labels {
        values: ["S", "T"].map(String::from).into(),
        codes: vec![0, 0, 1].into(),
    });
    store.run.joins_scans = Some(Default::default());
    with_errors(&mut store, "a", &[0.0, 0.0, 3.0]);
    with_errors(&mut store, "b", &[2.0; 3]);
    choose(&mut store, 0, Some(0));
    let results = results([store]);
    let shown = json!({"what": "table", "columns": ["name", "rank", "rank_score", "cv.rmse"]});
    let ask = |select| table_of(&results, select, shown.clone());
    let told = |table: &Table, text: &str| table.notes.iter().any(|note| note.contains(text));

    let table = ask(json!([{"op": "sort"}]));
    assert_eq!(cells_of(&table, "name"), ["a", "b"]);
    assert_numbers(cells_of(&table, "rank_score"), &[3.0_f64.sqrt(), 2.0]);
    assert_numbers(cells_of(&table, "cv.rmse"), &[3.0_f64.sqrt(), 2.0]);
    assert!(
        told(&table, "by scan, as the run chose"),
        "{:?}",
        table.notes
    );

    // By sample, the errors of `a` are 0 and 3: another order, which says so.
    let table = ask(json!([{"op": "score_on", "unit": "sample"}, {"op": "sort"}]));
    assert_eq!(cells_of(&table, "name"), ["b", "a"]);
    assert_numbers(cells_of(&table, "rank_score"), &[2.0, 4.5_f64.sqrt()]);
    assert!(
        told(&table, "the run chose its models by scan"),
        "{:?}",
        table.notes
    );
}

/// The errors of `a` are (0, 10) on a fold and (10, 0) on the other one: its worst fold is 5.
#[test]
fn targets_on_their_own_rows_are_reduced_as_in_the_usual_score() {
    let mut store = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    store.samples.targets.push(target("fat"));
    store.samples.measured = Matrix::new(vec![0.0; 8], 4).unwrap();
    store.selection.as_mut().unwrap().score = "cv_max.rmse".into();
    for (name, errors, last) in [
        ("a", [[0.0, 10.0], [10.0, 0.0]], &[2u32, 3][..]),
        ("misses_a_row", [[6.0, 6.0], [6.0, 6.0]], &[2][..]),
    ] {
        let model = add(&mut store, name);
        for (fold, rows) in [&[0, 1][..], last].into_iter().enumerate() {
            let values = errors[fold].repeat(rows.len());
            let fold = Predictor::Fold(fold as u32);
            predict(&mut store, model, Partition::Cv, fold, rows, &values);
        }
    }
    let results = results([store]);
    let table = table_of(&results, json!([{"op": "sort"}]), usual_table());
    assert_eq!(cells_of(&table, "name"), ["a", "misses_a_row"]);
    assert_numbers(cells_of(&table, "cv_max.rmse"), &[5.0, 6.0]);
}

/// The run compared the models on the two rows that both predict.
#[test]
fn the_score_of_a_model_is_the_one_that_chose_it() {
    use dag_ml_results::store::Ranked;
    let mut store = run("corn", &[1.0, 2.0, 3.0]);
    with_errors(&mut store, "a", &[0.0, 0.0, 6.0]);
    with_errors(&mut store, "b", &[1.0, 1.0, f64::NAN]);
    choose(&mut store, 0, Some(0));
    let selection = store.selection.as_mut().unwrap();
    let ranked = |(model, value)| Ranked { model, value };
    selection.ranked = [(0, 0.0), (1, 1.0)].map(ranked).into();
    selection.common_rows = Some(2);
    let results = results([store]);
    let score = |ask: Value| {
        let record = answer_to(&results, json!([]), ask).unwrap().record;
        (record["value"].as_f64().unwrap(), record["count"].clone())
    };
    assert_eq!(score(json!({"what": "score"})), (0.0, json!(2)));
    let (own, count) = score(json!({"what": "score", "score": "cv.rmse"}));
    assert!((own - 12.0_f64.sqrt()).abs() < 1e-12 && count == 3);
    let columns = ["metric", "rank", "ranked_by", "rank_score", "rank_count"];
    let ask = json!({"what": "table", "columns": columns});
    let table = table_of(&results, json!([{"op": "sort"}]), ask.clone());
    assert_eq!(cells_of(&table, "metric"), ["rmse", "rmse"]);
    assert_eq!(cells_of(&table, "ranked_by"), ["cv.rmse", "cv.rmse"]);
    assert_numbers(cells_of(&table, "rank_score"), &[0.0, 1.0]);
    assert_eq!(cells_of(&table, "rank_count"), [2, 2]);
    // Without an order there is nothing to say of it.
    let table = table_of(&results, json!([]), ask);
    assert_eq!(cells_of(&table, "rank_score"), [Value::Null, Value::Null]);
}

/// The plot P has scans in the training rows and in the test ones.
#[test]
fn a_group_of_the_question_on_both_sides_is_told() {
    let mut store = run("corn", &[0.0, 0.0, 10.0]);
    store.folds.truncate(1);
    store.folds[0].predicted = vec![0].into();
    store.folds[0].learned = vec![1].into();
    store.samples.role[2] = RowRole::Test;
    let plots = Labels {
        values: ["P", "Q"].map(String::from).into(),
        codes: vec![0, 1, 0].into(),
    };
    store.samples.metadata = vec![("plot".into(), Column::Text(plots))];
    let model = add(&mut store, "a");
    predict(
        &mut store,
        model,
        Partition::Cv,
        Predictor::Fold(0),
        &[0],
        &[5.0],
    );
    predict(
        &mut store,
        model,
        Partition::Test,
        Predictor::Refit,
        &[2],
        &[5.0],
    );
    let results = results([store]);
    let ask = json!({"what": "table", "columns": ["cv.rmse", "test.rmse"]});
    let table = table_of(
        &results,
        json!([{"op": "average_scans", "by": "plot"}]),
        ask,
    );
    // The measured value is 0 in the cross-validation and 10 in the test.
    assert_numbers(cells_of(&table, "cv.rmse"), &[5.0]);
    assert_numbers(cells_of(&table, "test.rmse"), &[5.0]);
    let told = |note: &String| note.contains("1 of 1 samples") && note.contains("test rows");
    assert!(table.notes.iter().any(told), "{:?}", table.notes);
}

#[test]
fn a_model_without_the_score_is_left_out_with_its_reason() {
    let mut store = four();
    let model = add(&mut store, "broken");
    predict(
        &mut store,
        model,
        Partition::Cv,
        Predictor::Fold(0),
        &[0, 1],
        &[1.0, 2.0],
    );
    store.fits.push(Fit {
        model,
        fold: Some(1),
        state: FitState::Failed("no convergence".into()),
        ..Fit::default()
    });
    let results = results([store]);
    let answer = answer_to(&results, json!([{"op": "sort"}]), usual_table()).unwrap();
    assert_eq!(answer.tables[0].rows, 4);
    let excluded = &answer.record["ranking"][0]["excluded"][0];
    assert_eq!(excluded["name"], "broken");
    assert!(excluded["reason"]
        .as_str()
        .unwrap()
        .contains("no convergence"));
    let notes = &answer.tables[0].notes;
    assert!(
        notes.iter().any(|note| note.contains("`broken`")),
        "{notes:?}"
    );
    let states = table_of(
        &results,
        json!([]),
        json!({"what": "table", "columns": ["state"]}),
    );
    assert_eq!(cells_of(&states, "state")[3..], ["complete", "incomplete"]);
}

#[test]
fn equal_scores_keep_the_order_of_the_recipe() {
    let mut store = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    for name in ["z", "m", "a"] {
        with_error(&mut store, name, 0.5);
    }
    let results = results([store]);
    for descending in [false, true] {
        let select = json!([{"op": "sort", "by": "cv.rmse", "descending": descending}]);
        assert_eq!(names(&results, select), ["z", "m", "a"]);
    }
}

#[test]
fn the_inputs_of_a_stack_are_ranked_when_they_are_named() {
    let mut store = four();
    let stack = with_error(&mut store, "stack", 0.15);
    store.models[0].role = ModelRole::Input;
    store.models[1].role = ModelRole::Input;
    store.models[stack as usize].inputs = vec![0, 1];
    let results = results([store]);
    let sort = json!({"op": "sort"});
    assert_eq!(names(&results, json!([sort])), ["stack", "d", "c"]);
    let of = |conditions: Value| json!([{"op": "filter", "where": conditions}, sort]);
    assert_eq!(names(&results, of(json!({"role": "input"}))), ["b", "a"]);
    assert_eq!(
        names(&results, of(json!({"input_of": "run-corn-stack"}))),
        ["b", "a"]
    );
    assert_eq!(
        names(&results, of(json!({"input_of": null}))),
        ["stack", "d", "c"]
    );
}

#[test]
fn runs_that_do_not_compare_are_refused_with_the_reason() {
    let mut other = four();
    (other.run.id, other.run.dataset_id) = ("second".into(), "other rows".into());
    let results = results([four(), other]);
    let error = refused(&results, json!([{"op": "top", "n": 1}]), usual_table());
    assert!(error.contains("does not have the same content"), "{error}");
    assert!(error.contains("each=\"run\""), "{error}");
    let each = json!([{"op": "top", "n": 1, "each": "run"}]);
    assert_eq!(names(&results, each), ["b", "b"]);
}

#[test]
fn each_dataset_has_its_best_models() {
    let mut milk = run("milk", &[10.0, 20.0, 30.0, 50.0]);
    with_error(&mut milk, "e", 7.0);
    with_error(&mut milk, "f", 6.0);
    let results = results([four(), milk]);
    let error = refused(&results, json!([{"op": "top", "n": 2}]), usual_table());
    assert!(error.contains("2 datasets (corn, milk)"), "{error}");
    assert!(error.contains("each=\"dataset\""), "{error}");
    let top = json!([{"op": "top", "n": 1, "each": "dataset"}]);
    assert_eq!(names(&results, top.clone()), ["b", "f"]);
    let table = table_of(&results, top, usual_table());
    assert_eq!(cells_of(&table, "dataset"), ["corn", "milk"]);
}

#[test]
fn best_is_the_choice_of_the_run_and_not_of_a_selection() {
    let results = results([four()]);
    let best = json!({"what": "best"});
    let record = answer_to(&results, json!([]), best.clone()).unwrap().record;
    assert_eq!(record["models"][0]["name"], "b");
    let score = record["models"][0]["scores"]["cv.rmse"].as_f64().unwrap();
    assert!((score - 0.1).abs() < 1e-12);
    assert_eq!(record["effective"], "run-corn-b");
    let error = refused(&results, json!([{"op": "top", "n": 3}]), best);
    assert!(error.contains("top(1)"), "{error}");
}

#[test]
fn the_best_of_one_call_is_that_of_its_choice() {
    let mut other = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    other.run.id = "second".into();
    let model = with_error(&mut other, "better", 0.05);
    choose(&mut other, model, Some(model));
    let joined = results([four(), other]);
    let best = json!({"what": "best"});
    let error = refused(&joined, json!([]), best.clone());
    assert!(error.contains("models.top(1)"), "{error}");
    let call = Results::of_call(joined.stores);
    let choice = call.call.as_ref().unwrap();
    assert_eq!((choice.score.as_str(), choice.ranked.len()), ("cv.rmse", 2));
    assert_eq!(choice.ranked[1].model, "run-corn-b");
    let record = answer_to(&call, json!([]), best).unwrap().record;
    assert_eq!(record["models"][0]["name"], "better");
    assert_eq!(record["effective"], "second-better");
}

/// The refit of each model predicts the row 3, kept for the test, with this error.
fn tested() -> RunStore {
    let mut store = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    store.samples.role[3] = RowRole::Test;
    store.folds[0].predicted = places(0..1);
    store.folds[0].learned = places(1..3);
    store.folds[1].predicted = places(1..3);
    store.folds[1].learned = places(0..1);
    for (name, error, on_test) in [("first", 0.1, 0.9), ("second", 0.2, 0.3)] {
        let model = with_errors(&mut store, name, &[error, error, error, f64::NAN]);
        predict(
            &mut store,
            model,
            Partition::Test,
            Predictor::Refit,
            &[3],
            &[5.0 + on_test],
        );
    }
    choose(&mut store, 0, Some(0));
    store
}

#[test]
fn an_order_by_the_test_score_says_what_it_costs() {
    let results = results([tested()]);
    let select = json!([{"op": "sort", "by": "test.rmse"}]);
    assert_eq!(names(&results, select.clone()), ["second", "first"]);
    let table = table_of(&results, select, usual_table());
    assert!(
        table.notes[0].contains("no longer an independent estimate"),
        "{:?}",
        table.notes
    );
    assert_numbers(cells_of(&table, "test.rmse"), &[0.3, 0.9]);
    let usual = table_of(&results, json!([{"op": "sort"}]), usual_table());
    assert!(usual.notes.is_empty(), "{:?}", usual.notes);
    let columns = usual
        .columns
        .iter()
        .map(|(name, _)| name.as_str())
        .collect::<Vec<_>>();
    let expected = [
        "id",
        "name",
        "preprocessings",
        "cv.rmse",
        "cv_mean.rmse",
        "test.rmse",
        "refitted",
    ];
    assert_eq!(columns, expected);
}

#[test]
fn filters_take_names_patterns_lists_limits_and_nothing() {
    let mut store = four();
    store.models[3].source = Some("nir".into());
    let results = results([store]);
    let kept = |conditions: Value| names(&results, json!([{"op": "filter", "where": conditions}]));
    assert_eq!(kept(json!({"branch": "MSC"})), ["b"]);
    assert_eq!(kept(json!({"branch": "s*"})), ["a", "c", "d"]);
    assert_eq!(kept(json!({"name": ["a", "B"]})), ["a", "b"]);
    assert_eq!(kept(json!({"source": null})), ["a", "b", "c"]);
    assert_eq!(kept(json!({"operator": "PLSRegression"})).len(), 4);
    assert_eq!(
        kept(json!({"params": {"n_components": {"min": 5, "max": 8}}})),
        ["b", "c"]
    );
    assert_eq!(kept(json!({"params.n_components": 9})), ["d"]);
    // A list of two numbers is a list, and not limits.
    assert_eq!(kept(json!({"params.n_components": [3, 9]})), ["a", "d"]);
    assert_eq!(
        kept(json!({"scores": {"cv.rmse": {"max": 0.25}}})),
        ["b", "d"]
    );
    assert_eq!(
        kept(json!({"cv.rmse": {"max": 0.25}, "branch": "snv"})),
        ["d"]
    );
    let error = |conditions| {
        refused(
            &results,
            json!([{"op": "filter", "where": conditions}]),
            usual_table(),
        )
    };
    let unknown = error(json!({"modle": "a"}));
    assert!(
        unknown.contains("`modle`") && unknown.contains("preprocessings"),
        "{unknown}"
    );
    let unknown = error(json!({"params": {"alpha": 1}}));
    assert!(unknown.contains("`n_components`"), "{unknown}");
}

#[test]
fn patterns_find_any_part_of_a_text() {
    use super::select::like;
    for (pattern, text, expected) in [
        ("SNV*", "snv>sg", true),
        ("*sg", "SNV>SG", true),
        ("*n*s*", "snv>sg", true),
        ("snv", "snv>sg", false),
        ("a*a", "a", false),
        ("*", "", true),
    ] {
        assert_eq!(like(pattern, text), expected, "{pattern} {text}");
    }
}

#[test]
fn a_score_without_a_refit_names_the_one_that_there_is() {
    let mut store = tested();
    let model = with_errors(&mut store, "folds_only", &[0.3, 0.3, 0.3, f64::NAN]);
    for (fold, value) in [(0, 5.2), (1, 5.6)] {
        predict(
            &mut store,
            model,
            Partition::Test,
            Predictor::Fold(fold),
            &[3],
            &[value],
        );
    }
    let results = results([store]);
    let score = |name: &str| {
        let select = json!([{"op": "get", "models": ["run-corn-folds_only"]}]);
        answer_to(&results, select, json!({"what": "score", "score": name}))
            .unwrap()
            .record
    };
    let record = score("test.rmse");
    assert_eq!(record["value"], Value::Null);
    let reason = record["reason"].as_str().unwrap();
    assert!(
        reason.contains("did not refit") && reason.contains("test_average.rmse"),
        "{reason}"
    );
    // The mean prediction is 5.4, and the measured value 5.
    assert!((score("test_average.rmse")["value"].as_f64().unwrap() - 0.4).abs() < 1e-12);
}

#[test]
fn a_failed_refit_of_the_best_model_leaves_it_the_best() {
    let mut store = tested();
    store
        .evaluations
        .retain(|one| one.model != 0 || one.partition == Partition::Cv);
    store
        .fits
        .retain(|fit| fit.model != 0 || fit.fold.is_some());
    store.fits.push(Fit {
        model: 0,
        state: FitState::Failed("singular matrix".into()),
        ..Fit::default()
    });
    store.failures.push(Failure {
        model: Some(0),
        stage: "refit".into(),
        fold: None,
        message: "singular matrix".into(),
    });
    choose(&mut store, 0, Some(1));
    let results = results([store]);
    let record = answer_to(&results, json!([]), json!({"what": "best"}))
        .unwrap()
        .record;
    assert_eq!(record["models"][0]["name"], "first");
    assert_eq!(record["models"][0]["refitted"], false);
    assert_eq!(record["effective"], "run-corn-second");
    let text = answer_to(&results, json!([]), json!({"what": "text"}))
        .unwrap()
        .text
        .unwrap();
    assert!(text.contains("Its refit failed: singular matrix"), "{text}");
    assert!(text.contains("second (run-corn-second) predicts"), "{text}");
    let failures = table_of(&results, json!([]), json!({"what": "failures"}));
    assert_eq!(cells_of(&failures, "stage"), ["refit"]);
}

#[test]
fn an_undefined_score_has_its_reason() {
    let mut store = run("flat", &[2.0, 2.0, 2.0, 2.0]);
    with_error(&mut store, "a", 0.5);
    let results = results([store]);
    let record = answer_to(
        &results,
        json!([]),
        json!({"what": "score", "score": "cv.r2"}),
    );
    let record = record.unwrap().record;
    assert_eq!(record["value"], Value::Null);
    assert!(!record["reason"].as_str().unwrap().is_empty());
    let scores = table_of(&results, json!([]), json!({"what": "scores"}));
    let metrics = cells_of(&scores, "metric");
    let at = metrics.iter().position(|metric| metric == "r2").unwrap();
    assert!(!cells_of(&scores, "reason")[at].is_null());
    assert_eq!(cells_of(&scores, "count")[at], 4);
}

#[test]
fn a_run_without_a_model_or_without_a_score_answers() {
    let mut empty = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    empty.failures.push(Failure {
        stage: "recipe".into(),
        message: "no such column".into(),
        ..Failure::default()
    });
    let empty = results([empty]);
    assert_eq!(table_of(&empty, json!([]), usual_table()).rows, 0);
    assert_eq!(
        table_of(&empty, json!([{"op": "top", "n": 3}]), usual_table()).rows,
        0
    );
    let text = answer_to(&empty, json!([]), json!({"what": "text"}))
        .unwrap()
        .text
        .unwrap();
    assert!(text.contains("no such column"), "{text}");
    let error = refused(&empty, json!([]), json!({"what": "best"}));
    assert!(error.contains("no model"), "{error}");
    let runs = table_of(&empty, json!([]), json!({"what": "runs"}));
    assert_eq!(cells_of(&runs, "status"), ["failed"]);

    // A model without folds: nothing chose it, and it is the best one all the same.
    let mut alone = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    alone.folds.clear();
    let model = add(&mut alone, "alone");
    let values = [1.5, 2.5, 3.5, 5.5];
    predict(
        &mut alone,
        model,
        Partition::Train,
        Predictor::Refit,
        &[0, 1, 2, 3],
        &values,
    );
    let alone = results([alone]);
    let best = answer_to(&alone, json!([]), json!({"what": "best"}))
        .unwrap()
        .record;
    assert_eq!(best["models"][0]["name"], "alone");
    assert_eq!(best["effective"], "run-corn-alone");
    let table = table_of(&alone, json!([{"op": "sort"}]), usual_table());
    assert_eq!(table.rows, 0);
    assert!(table.notes[0].contains("not ranked"), "{:?}", table.notes);
}

#[test]
fn the_text_says_first_what_a_person_looks_for() {
    let mut store = tested();
    store.run.warnings = vec!["the wavelengths are not in order".into()];
    let results = results([store]);
    let text = answer_to(&results, json!([]), json!({"what": "text"}))
        .unwrap()
        .text
        .unwrap();
    for part in [
        "corn: 2 models",
        "Best model: first (run-corn-first)",
        "cv.rmse = 0.1",
        "test.rmse = 0.9",
        "Warning: the wavelengths are not in order",
    ] {
        assert!(text.contains(part), "{part} is not in\n{text}");
    }
    assert!(text.lines().count() < 10, "{text}");
    let select = json!([{"op": "top", "n": 2}]);
    let text = answer_to(&results, select, json!({"what": "text"}))
        .unwrap()
        .text
        .unwrap();
    assert!(
        text.starts_with("1. first (run-corn-first): cv.rmse = 0.1"),
        "{text}"
    );
    assert_eq!(text.lines().count(), 2, "{text}");
}

#[test]
fn the_report_has_the_words_of_the_laboratory() {
    let results = results([tested()]);
    let answer = answer_to(&results, json!([]), json!({"what": "report"})).unwrap();
    assert_numbers(cells_of(&answer.tables[0], "RMSECV"), &[0.1, 0.2]);
    assert_numbers(cells_of(&answer.tables[0], "RMSEP"), &[0.9, 0.3]);
    assert_eq!(answer.record["columns"]["RMSEP"]["score"], "test.rmse");
    assert_eq!(
        cells_of(&answer.tables[0], "selected_by"),
        [json!("cv.rmse"), Value::Null]
    );
    let ml = json!({"what": "report", "vocabulary": "ml"});
    let table = table_of(&results, json!([]), ml);
    assert_numbers(cells_of(&table, "Test score"), &[0.9, 0.3]);
    let error = refused(
        &results,
        json!([]),
        json!({"what": "report", "vocabulary": "auto"}),
    );
    assert!(
        error.contains("`nirs`") && error.contains("`ml`"),
        "{error}"
    );
}

#[test]
fn predictions_are_lines_or_a_column_for_each_model() {
    let mut store = tested();
    store.samples.metadata = vec![(
        "site".into(),
        Column::Text(Labels {
            values: ["north", "south"].map(String::from).into(),
            codes: vec![0, 1, 0, Labels::NONE].into(),
        }),
    )];
    let results = results([store]);
    let long = table_of(&results, json!([]), json!({"what": "predictions"}));
    assert_eq!(long.rows, 6);
    assert_eq!(
        cells_of(&long, "sample_ids"),
        ["r0", "r1", "r2", "r0", "r1", "r2"]
    );
    assert_eq!(
        cells_of(&long, "fold"),
        ["fold0", "fold1", "fold1", "fold0", "fold1", "fold1"]
    );
    assert_numbers(cells_of(&long, "measured"), &[1.0, 2.0, 3.0, 1.0, 2.0, 3.0]);
    assert_numbers(cells_of(&long, "residual"), &[0.1, 0.1, 0.1, 0.2, 0.2, 0.2]);
    assert_eq!(
        cells_of(&long, "metadata.site")[..3],
        ["north", "south", "north"]
    );

    let wide = json!({"what": "predictions", "layout": "wide", "filter": {
        "metadata": {"site": "North"}
    }});
    let wide = table_of(&results, json!([]), wide);
    assert_eq!(cells_of(&wide, "sample_ids"), ["r0", "r2"]);
    assert_numbers(cells_of(&wide, "predicted.run-corn-second"), &[1.2, 3.2]);

    let of_fold = json!({"what": "predictions", "filter": {"fold": "fold1", "sample_ids": "r1"}});
    assert_eq!(table_of(&results, json!([]), of_fold).rows, 2);
    let answer = answer_to(
        &results,
        json!([{"op": "top", "n": 1}]),
        json!({
            "what": "predictions", "partition": ["cv", "test"]
        }),
    );
    let answer = answer.unwrap();
    assert_eq!(
        cells_of(&answer.tables[0], "partition"),
        ["cv", "cv", "cv", "test"]
    );
    assert_eq!(answer.record["model"], "run-corn-first");
    let error = refused(
        &results,
        json!([]),
        json!({"what": "predictions", "partition": "val"}),
    );
    assert!(error.contains("`validation`"), "{error}");
}

#[test]
fn classes_are_shown_by_their_names() {
    let mut store = run("leaves", &[0.0, 1.0, 1.0, 0.0]);
    store.run.task = dag_ml_results::store::Task::Classification;
    store.samples.targets[0].classes = Some(vec!["healthy".into(), "sick".into()]);
    store.selection.as_mut().unwrap().score = "cv.accuracy".into();
    store.selection.as_mut().unwrap().objective = Some(MetricObjective::Maximize);
    with_errors(&mut store, "a", &[0.0, -1.0, 0.0, 0.0]);
    let results = results([store]);
    let table = table_of(&results, json!([]), json!({"what": "predictions"}));
    assert_eq!(
        cells_of(&table, "measured"),
        ["healthy", "sick", "sick", "healthy"]
    );
    assert_eq!(
        cells_of(&table, "predicted"),
        ["healthy", "healthy", "sick", "healthy"]
    );
    assert!(table.columns.iter().all(|(name, _)| name != "residual"));
    // Healthy: 2 of the 3 predicted ones are right, and both measured ones are found.
    let each = json!({"what": "scores", "each": "class"});
    let scores = table_of(&results, json!([]), each);
    assert_eq!(
        cells_of(&scores, "class")[..3],
        ["healthy", "healthy", "healthy"]
    );
    assert_eq!(
        cells_of(&scores, "metric")[..3],
        ["precision", "recall", "f1"]
    );
    let values = cells_of(&scores, "value");
    assert_numbers(values, &[2.0 / 3.0, 1.0, 0.8, 1.0, 0.5, 2.0 / 3.0]);
    let wrong = table_of(&results, json!([]), json!({"what": "sample_errors"}));
    assert_eq!(cells_of(&wrong, "n_wrong"), [0, 1, 0, 0]);
}

#[test]
fn the_errors_of_each_sample_over_the_models() {
    let mut store = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    with_errors(&mut store, "a", &[1.0, 0.0, 0.0, 0.0]);
    with_errors(&mut store, "b", &[-3.0, 0.0, 2.0, 0.0]);
    let table = table_of(
        &results([store]),
        json!([]),
        json!({"what": "sample_errors"}),
    );
    assert_eq!(cells_of(&table, "n_models"), [2, 2, 2, 2]);
    assert_numbers(cells_of(&table, "mean"), &[-1.0, 0.0, 1.0, 0.0]);
    // The squares from the mean -1 are 4 and 4, and the divisor is 1.
    assert_numbers(
        cells_of(&table, "sd"),
        &[8.0_f64.sqrt(), 0.0, 2.0_f64.sqrt(), 0.0],
    );
    assert_numbers(cells_of(&table, "min"), &[-3.0, 0.0, 0.0, 0.0]);
    assert_numbers(cells_of(&table, "mean_absolute"), &[2.0, 0.0, 1.0, 0.0]);
}

#[test]
fn scans_are_joined_for_the_scores_and_for_the_lines() {
    let mut store = run("corn", &[1.0, 1.0, 3.0, 3.0]);
    store.samples.sample = Some(Labels {
        values: ["s1", "s2"].map(String::from).into(),
        codes: vec![0, 0, 1, 1].into(),
    });
    // The errors of the scans of a sample cancel out.
    with_errors(&mut store, "opposite", &[1.0, -1.0, 1.0, -1.0]);
    with_errors(&mut store, "constant", &[0.5; 4]);
    let results = results([store]);
    let (join, top) = (json!({"op": "average_scans"}), json!({"op": "top", "n": 1}));
    assert_eq!(names(&results, json!([top])), ["constant"]);
    assert_eq!(names(&results, json!([join, top])), ["opposite"]);
    let predictions = json!({"what": "predictions"});
    let scans = table_of(&results, json!([top]), predictions.clone());
    assert_eq!(cells_of(&scans, "sample_ids"), ["s1", "s1", "s2", "s2"]);
    assert_eq!(cells_of(&scans, "scan_ids"), ["r0", "r1", "r2", "r3"]);
    assert_eq!(cells_of(&scans, "repetition"), [1, 2, 1, 2]);
    let samples = table_of(&results, json!([join, top]), predictions);
    assert_eq!(cells_of(&samples, "sample_ids"), ["s1", "s2"]);
    assert_eq!(cells_of(&samples, "n_scans"), [2, 2]);
    assert_numbers(cells_of(&samples, "residual"), &[0.0, 0.0]);
}

#[test]
fn top_preprocessings_are_different_steps() {
    use dag_ml_results::store::Step;
    let mut store = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    let chains: [(&str, f64, &[&str]); 4] = [
        ("a", 0.1, &["signal.snv", "scalers.standard_scaler"]),
        ("b", 0.2, &["signal.snv"]),
        ("c", 0.3, &[]),
        ("d", 0.4, &["signal.msc"]),
    ];
    for (name, error, steps) in chains {
        let model = with_error(&mut store, name, error) as usize;
        store.models[model].steps = Vec::from_iter(steps.iter().map(|operator| Step {
            name: (*operator).into(),
            operator: (*operator).into(),
            ..Step::default()
        }));
    }
    let results = results([store]);
    let ask = json!({"what": "top_preprocessings", "n": 2, "exclude": "*Scaler"});
    let record = answer_to(&results, json!([]), ask).unwrap().record;
    let step = |name: &str| json!([{"class": name, "params": {}}]);
    assert_eq!(
        record["steps"],
        json!([step("signal.snv"), step("signal.msc")])
    );
}

#[test]
fn the_folds_and_the_checks_of_a_run() {
    let results = results([tested()]);
    let folds = table_of(
        &results,
        json!([{"op": "top", "n": 1}]),
        json!({"what": "folds"}),
    );
    assert_eq!(cells_of(&folds, "fold"), ["fold0", "fold1"]);
    assert_eq!(cells_of(&folds, "n_predicted"), [1, 2]);
    assert_numbers(cells_of(&folds, "cv.rmse"), &[0.1, 0.1]);
    let samples = table_of(&results, json!([]), json!({"what": "fold_samples"}));
    assert_eq!(samples.rows, 6);
    let record = answer_to(&results, json!([]), json!({"what": "validate"}))
        .unwrap()
        .record;
    assert_eq!(record["valid"], true, "{record}");
    let facts = answer_to(&results, json!([]), json!({"what": "facts"}))
        .unwrap()
        .record;
    assert_eq!(facts["runs"][0]["selection"]["chosen"], "run-corn-first");
    for what in [
        "datasets",
        "searches",
        "choices",
        "timings",
        "provenance",
        "models",
    ] {
        answer_to(&results, json!([]), json!({"what": what})).unwrap();
    }
}

#[test]
fn a_thousand_models_rank_on_their_stored_scores() {
    let mut store = run("corn", &[1.0, 2.0, 3.0, 5.0]);
    for model in 0..1000 {
        // In an order that is not the one of the scores.
        with_error(
            &mut store,
            &format!("m{model}"),
            f64::from(model * 7 % 1000 + 1),
        );
    }
    store.seal();
    // Without its predictions, a run has only the scores that it stores.
    for one in &mut store.evaluations {
        one.predicted = Kept::Dropped;
    }
    let results = Results {
        stores: vec![Arc::new(store)],
        ..Results::default()
    };
    let select = json!([
        {"op": "filter", "where": {"cv.rmse": {"max": 500.5}}}, {"op": "top", "n": 3}
    ]);
    assert_eq!(names(&results, select), ["m0", "m143", "m286"]);
}

/// One number has one text, and a list is read as it is written in a sentence.
#[test]
fn a_cell_of_a_table_is_a_number_or_a_readable_text() {
    use super::table::column;
    use dag_ml_results::store::Column;
    let Column::Number(numbers) = column(&[json!(1), json!(1.0), json!(null)]) else {
        panic!("numbers")
    };
    assert_eq!(numbers[0], numbers[1]);
    let cells = [
        (json!(1.0), "1"),
        (json!(1), "1"),
        (json!("snv"), "snv"),
        (json!(["snv", "detrend"]), "[snv, detrend]"),
        (json!([[1, 2.5], [3.0, null]]), "[[1, 2.5], [3, null]]"),
        (json!({"low": 1.0, "high": 2}), "{low=1, high=2}"),
    ];
    let Column::Text(labels) = column(&cells.clone().map(|(value, _)| value)) else {
        panic!("texts")
    };
    for (code, (_, text)) in labels.codes.iter().zip(cells) {
        assert_eq!(labels.values[*code as usize], text);
    }
}
