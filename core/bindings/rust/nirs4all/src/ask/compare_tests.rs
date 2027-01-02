//! Small stores with predictions chosen by hand, and the comparison of their models.
use std::sync::Arc;

use dag_ml_core::Matrix;
use dag_ml_results::store::{
    Evaluation, Fit, Fold, Kept, Model, Output, Predicted, RowRole, RunHeader, Samples, Selection,
    Target, Unit,
};
use dag_ml_results::table::Table;

use super::*;
use crate::ask::question::{Operation, ScoreOn};
use crate::ask::summary::tests::methods_library;
use crate::ask::Results;

/// One run whose refitted models predict the test rows `s0`, `s1`...
pub(in crate::ask) fn store(
    dataset: &str,
    measured: &[f64],
    models: &[(&str, &[f64])],
) -> RunStore {
    let rows = (0..measured.len() as u32).collect::<Arc<[u32]>>();
    let mut store = RunStore {
        run: RunHeader {
            id: format!("run-{dataset}"),
            dataset: dataset.into(),
            dataset_id: dataset.into(),
            ..RunHeader::default()
        },
        samples: Samples {
            names: rows.iter().map(|row| format!("s{row}")).collect(),
            role: vec![RowRole::Test; measured.len()],
            targets: vec![Target {
                name: "protein".into(),
                ..Target::default()
            }],
            measured: column(measured),
            ..Samples::default()
        },
        ..RunStore::default()
    };
    for (at, (name, predicted)) in (0..).zip(models) {
        store.models.push(Model {
            id: format!("{dataset}-{name}"),
            recipe_id: format!("recipe-{name}"),
            name: (*name).into(),
            outputs: vec![Output {
                name: None,
                targets: vec![0],
            }],
            ..Model::default()
        });
        store.fits.push(Fit {
            model: at,
            ..Fit::default()
        });
        store.evaluations.push(Evaluation {
            model: at,
            partition: Partition::Test,
            rows: rows.clone(),
            predicted: kept(predicted),
            ..Evaluation::default()
        });
    }
    store.seal();
    store
}

fn column(values: &[f64]) -> Matrix {
    Matrix::new(values.to_vec(), values.len()).unwrap()
}

fn kept(values: &[f64]) -> Kept {
    Kept::Here(Arc::new(Predicted {
        values: column(values),
        ..Predicted::default()
    }))
}

/// A cross-validation that chose the first model, with one fold for each list of rows. The
/// predictions are those of the test.
fn cross_validated(mut store: RunStore, folds: &[&[u32]]) -> RunStore {
    store.samples.role.fill(RowRole::Train);
    let all = store.samples.names.len() as u32;
    let mut evaluations = Vec::new();
    for (at, rows) in (0..).zip(folds) {
        store.folds.push(Fold {
            name: format!("fold{at}"),
            learned: (0..all).filter(|row| !rows.contains(row)).collect(),
            predicted: rows.iter().copied().collect(),
            ..Fold::default()
        });
        for one in &store.evaluations {
            let Kept::Here(own) = &one.predicted else {
                continue;
            };
            let values = rows.iter().map(|row| own.values[*row as usize][0]);
            evaluations.push(Evaluation {
                model: one.model,
                partition: Partition::Cv,
                predictor: Predictor::Fold(at),
                rows: rows.iter().copied().collect(),
                predicted: kept(&values.collect::<Vec<_>>()),
                ..Evaluation::default()
            });
            store.fits.push(Fit {
                model: one.model,
                fold: Some(at),
                ..Fit::default()
            });
        }
    }
    store.evaluations = evaluations;
    store.selection = Some(Selection {
        score: "cv.rmse".into(),
        objective: Some(MetricObjective::Minimize),
        chosen: Some(0),
        ..Selection::default()
    });
    store.seal();
    store
}

pub(in crate::ask) fn results(stores: Vec<RunStore>) -> Results {
    Results {
        stores: stores.into_iter().map(Arc::new).collect(),
        ..Results::default()
    }
}

/// A number of a table. An empty cell is not a number.
pub(in crate::ask) fn number(table: &Table, name: &str, row: usize) -> f64 {
    let column = table.columns.iter().find(|(own, _)| own == name);
    match &column.unwrap_or_else(|| panic!("no column {name}")).1 {
        Column::Number(cells) => cells[row],
        Column::Integer(cells) => cells[row].map_or(f64::NAN, |cell| cell as f64),
        Column::Bool(cells) => cells[row].map_or(f64::NAN, |cell| f64::from(u8::from(cell))),
        Column::Text(_) => f64::NAN,
    }
}

#[track_caller]
fn near(table: &Table, name: &str, expected: f64) {
    let found = number(table, name, 0);
    assert!(
        (found - expected).abs() < 1e-7,
        "{name}: {found} is not {expected}"
    );
}

fn asked(score: &str, test: Option<&str>, reference: &str) -> Compare {
    Compare {
        score: Some(score.into()),
        test: test.map(str::to_owned),
        reference: Some(reference.into()),
        ..Compare::default()
    }
}

fn compared(store: RunStore, asked: &Compare) -> Result<Answer, String> {
    let results = results(vec![store]);
    compare(&Selected::of(&results, &[]).unwrap(), asked)
}

/// The hours of sleep that two drugs add for ten patients (Student 1908), as two models of zero.
fn sleep() -> RunStore {
    let first = [0.7, -1.6, -0.2, -1.2, -0.1, 3.4, 3.7, 0.8, 0.0, 2.0];
    let second = [1.9, 0.8, 1.1, 0.1, -0.1, 4.4, 5.5, 1.6, 4.6, 3.4];
    store("sleep", &[0.0; 10], &[("one", &first), ("two", &second)])
}

#[test]
fn a_comparison_describes_by_default() {
    let store = store(
        "corn",
        &[0.0; 4],
        &[("A", &[1.0; 4]), ("B", &[2.0, 0.0, 2.0, 0.0])],
    );
    let answer = compared(store, &asked("test.rmse", None, "corn-A")).unwrap();
    let table = &answer.tables[0];
    assert_eq!(table.rows, 1);
    near(table, "score_model", 2_f64.sqrt());
    near(table, "score_reference", 1.0);
    near(table, "difference", 2_f64.sqrt() - 1.0);
    near(table, "better", 0.0);
    near(table, "n", 4.0);
    near(table, "n_groups", 4.0);
    assert!(table.columns.iter().all(|(name, _)| name != "p_value"));
}

#[test]
fn all_the_pairs_only_when_asked() {
    let models: [(&str, &[f64]); 3] = [("A", &[1.0, 2.0]), ("B", &[2.0, 1.0]), ("C", &[3.0, 1.0])];
    let store = store("corn", &[0.0; 2], &models);
    let pairs = |reference: &str| {
        let answer = compared(store.clone(), &asked("test.rmse", None, reference));
        answer.unwrap().tables[0].rows
    };
    assert_eq!((pairs("corn-B"), pairs("all")), (2, 3));
    let none = Compare::default();
    assert!(compared(store.clone(), &none)
        .unwrap_err()
        .contains("`reference`"));
    let unknown = asked("test.rmse", None, "corn-Z");
    assert!(compared(store, &unknown).unwrap_err().contains("corn-Z"));
}

#[test]
fn the_t_test_of_the_sleep_data() {
    if !methods_library() {
        return;
    }
    let answer = compared(sleep(), &asked("test.bias", Some("t"), "sleep-two")).unwrap();
    let table = &answer.tables[0];
    near(table, "difference", -1.58);
    near(table, "statistic", -4.062127683382037);
    near(table, "p_value", 0.002832890197384273);
    near(table, "p_adjusted", 0.002832890197384273);
    near(table, "lower", -2.459885763276983);
    near(table, "upper", -0.7001142367230175);
    near(table, "effect_size", -1.2845575625910546);
    // The bias has no best value: no model is the better one.
    assert!(number(table, "better", 0).is_nan());
    assert_eq!(answer.record["tested"], "the bias");
}

#[test]
fn the_ranks_of_wilcoxon() {
    if !methods_library() {
        return;
    }
    // The absolute errors differ by 1, -2, 3, 4 and 5: the ranks add up to 13 and 2.
    let models: [(&str, &[f64]); 2] = [
        ("A", &[1.0, 3.0, 1.0, 1.0, 1.0]),
        ("B", &[2.0, -1.0, -4.0, 5.0, 6.0]),
    ];
    let store = store("corn", &[0.0; 5], &models);
    let answer = compared(store, &asked("test.mae", Some("wilcoxon"), "corn-A")).unwrap();
    let table = &answer.tables[0];
    near(table, "statistic", 2.0);
    near(table, "p_value", 0.1875);
    near(table, "effect_size", 11.0 / 15.0);
    assert_eq!(answer.record["tested"], "the mean absolute error (MAE)");
}

#[test]
fn the_exact_test_of_mcnemar() {
    if !methods_library() {
        return;
    }
    // A alone is right on ten samples and B alone on three.
    let first = [[0.0; 10].as_slice(), &[1.0; 3], &[0.0; 2]].concat();
    let second = [[1.0; 10].as_slice(), &[0.0; 3], &[0.0; 2]].concat();
    let mut store = store("seeds", &[0.0; 15], &[("A", &first), ("B", &second)]);
    store.run.task = Task::Classification;
    store.samples.targets[0].classes = Some(vec!["good".into(), "bad".into()]);
    store.seal();
    let asked = asked("test.accuracy", Some("mcnemar"), "seeds-B");
    let answer = compared(store, &asked).unwrap();
    let table = &answer.tables[0];
    // 2 (1 + 13 + 78 + 286) / 2^13
    near(table, "p_value", 756.0 / 8192.0);
    near(table, "effect_size", 10.0 / 13.0 - 0.5);
    near(table, "better", 1.0);
}

#[test]
fn a_group_is_one_independent_unit() {
    let mut store = sleep();
    store.samples.group = Some(Labels {
        values: ["a", "b", "c", "d", "e"].map(str::to_owned).into(),
        codes: (0..10).map(|row| row / 2).collect(),
    });
    let answer = compared(store.clone(), &asked("test.rmse", None, "sleep-two")).unwrap();
    near(&answer.tables[0], "n_groups", 5.0);
    let refused = compared(store.clone(), &asked("test.rmse", Some("t"), "sleep-two"));
    assert!(refused.unwrap_err().contains("whole groups"));
    if methods_library() {
        let asked = asked("test.rmse", Some("bootstrap"), "sleep-two");
        let answer = compared(store, &asked).unwrap();
        let table = &answer.tables[0];
        let difference = number(table, "difference", 0);
        assert!(number(table, "lower", 0) < difference && difference < number(table, "upper", 0));
        assert_eq!(answer.record["random_state"], 0);
    }
}

#[test]
fn a_test_without_its_conditions_is_refused() {
    let refused = |score: &str, test: &str, classes: bool, text: &str| {
        let name = ScoreName::read(score, Partition::Test).unwrap();
        let error = admit(Test::read(test).unwrap(), &name, classes).unwrap_err();
        assert!(error.contains(text), "{error}");
    };
    refused("train.rmse", "t", false, "learned these rows");
    refused("cv.rmse", "bootstrap", false, "share their training rows");
    refused("cv.rmse", "corrected_t", false, "cv_mean.rmse");
    refused("test.rmse", "corrected_t", false, "cross-validation");
    refused("test_mean.rmse", "t", false, "score=\"test.rmse\"");
    refused("test.rmse", "mcnemar", false, "two classifiers");
    refused("test.accuracy", "wilcoxon", true, "mcnemar");
    refused("test.spearman_r", "t", false, "no mean over the samples");
    refused("test.f1", "bootstrap", true, "accuracy");
    assert!(Test::read("mann_whitney").is_err());
}

#[test]
fn a_sample_on_both_sides_of_the_split_has_no_test() {
    let mut store = sleep();
    store.samples.sample = Some(Labels {
        values: (0..9).map(|at| format!("sample{at}")).collect(),
        codes: (0..10).map(|row: u32| row.saturating_sub(1)).collect(),
    });
    store.samples.role = vec![RowRole::Test; 10];
    store.samples.role[0] = RowRole::Train;
    store.seal();
    let refused = compared(store, &asked("test.rmse", Some("bootstrap"), "sleep-two"));
    assert!(refused.unwrap_err().contains("not independent"));
}

#[test]
fn the_corrected_test_on_folds() {
    // Each fold has one row, so its root mean squared error is the absolute error.
    let first = [3.0, 2.0, 1.0, 5.0, 1.0, 8.0, 8.0, 11.0];
    let second = [5.0, 1.0, 4.0, 1.0, 6.0, 2.0, 1.0, 3.0];
    let store = store("corn", &[0.0; 8], &[("B", &second), ("A", &first)]);
    let folds: [&[u32]; 8] = [&[0], &[1], &[2], &[3], &[4], &[5], &[6], &[7]];
    let uneven = cross_validated(store.clone(), &[&[0, 1, 2], &[3], &[4, 5], &[6, 7]]);
    assert!(test_train_ratio(&uneven).unwrap_err().contains("same size"));
    let store = cross_validated(store, &folds);
    assert_eq!(test_train_ratio(&store), Ok(1.0 / 7.0));
    if !methods_library() {
        return;
    }
    let asked = Compare {
        test: Some("corrected_t".into()),
        ..Compare::default()
    };
    let answer = compared(store, &asked).unwrap();
    let table = &answer.tables[0];
    assert_eq!(answer.record["score"], "cv_mean.rmse");
    near(table, "difference", 2.0);
    near(table, "effect_size", 0.4034732923929645);
    // The folds chose the model of the reference.
    near(table, "exploratory", 1.0);

    // SciPy 1.15.3, with the ratio 1/4 in the variance.
    let pairs = first
        .iter()
        .zip(&second)
        .flat_map(|(one, two)| [*one, *two]);
    let found = student(&pairs.collect::<Vec<_>>(), 0.25, 0.95).unwrap();
    assert!((found.statistic - 0.6588691274690164).abs() < 1e-10);
    assert!((found.p_value - 0.5310473234733969).abs() < 1e-10);
    assert!((found.limits[0] + 5.177826833915455).abs() < 1e-7);
}

#[test]
fn the_p_values_are_one_family() {
    if !methods_library() {
        return;
    }
    let p_values = [0.01, 0.04, f64::NAN, 0.03];
    for (adjust, expected) in [
        (Adjust::Holm, [0.03, 0.06, 0.06]),
        (Adjust::BenjaminiHochberg, [0.03, 0.04, 0.04]),
    ] {
        let found = adjust.apply(&p_values).unwrap();
        assert!(found[2].is_nan());
        for (found, expected) in [found[0], found[1], found[3]].iter().zip(expected) {
            assert!((found - expected).abs() < 1e-12);
        }
    }
}

/// Three recipes with the errors 1, 2 and 3 on each dataset.
pub(in crate::ask) fn datasets(names: &[&str]) -> Results {
    let models: [(&str, &[f64]); 3] = [("A", &[1.0; 2]), ("B", &[2.0; 2]), ("C", &[3.0; 2])];
    results(
        names
            .iter()
            .map(|name| store(name, &[0.0; 2], &models))
            .collect(),
    )
}

#[test]
fn friedman_over_datasets_in_full_agreement() {
    let asked = Compare {
        test: Some("friedman".into()),
        ..Compare::default()
    };
    let one = datasets(&["corn"]);
    let refused = compare(&Selected::of(&one, &[]).unwrap(), &asked);
    assert!(refused.unwrap_err().contains("two datasets"));
    if !methods_library() {
        return;
    }
    let results = datasets(&["corn", "milk", "rice", "wood"]);
    let answer = compare(&Selected::of(&results, &[]).unwrap(), &asked).unwrap();
    // The ranks are 1, 2 and 3 everywhere: the statistic has its largest value, n (k - 1).
    let of = |name: &str| answer.record[name].as_f64().unwrap();
    assert!((of("statistic") - 8.0).abs() < 1e-12);
    assert!((of("p_value") - (-4_f64).exp()).abs() < 1e-12);
    assert!((of("effect_size") - 1.0).abs() < 1e-12);
    let table = &answer.tables[0];
    assert_eq!(table.rows, 3);
    near(table, "rank_reference", 1.0);
    near(table, "rank_model", 2.0);
    near(table, "better", 0.0);
}

#[test]
fn two_runs_are_matched_by_the_names_of_their_rows() {
    let side = |names: &[&str], measured: &[f64]| Side {
        keys: (0..names.len() as u32).map(|row| (row, 0)).collect(),
        draws: vec![0; names.len()],
        names: names.iter().map(|name| (*name).into()).collect(),
        measured: measured.to_vec(),
        predicted: vec![0.0; names.len()],
    };
    let one = side(&["a", "b", "c"], &[1.0, 2.0, f64::NAN]);
    let other = side(&["c", "b", "a", "d"], &[3.0, 2.0, 1.0, 4.0]);
    assert_eq!(matched(&one, &other, false).lines, [[0, 2], [1, 1]]);
    assert_eq!(matched(&one, &one, true).lines, [[0, 0], [1, 1]]);
}

/// A run whose folds predict these rows of `measured` zeros with these errors.
fn drawn(dataset: &str, rows: usize, folds: &[(&[u32], &[f64])]) -> RunStore {
    let mut store = store(dataset, &vec![0.0; rows], &[("A", &vec![0.0; rows])]);
    store.evaluations.clear();
    store.samples.role.fill(RowRole::Train);
    for (at, (rows, errors)) in (0..).zip(folds) {
        store.folds.push(Fold {
            name: format!("fold{at}"),
            predicted: rows.iter().copied().collect(),
            ..Fold::default()
        });
        store.evaluations.push(Evaluation {
            model: 0,
            partition: Partition::Cv,
            predictor: Predictor::Fold(at),
            rows: rows.iter().copied().collect(),
            predicted: kept(errors),
            ..Evaluation::default()
        });
    }
    store.seal();
    store
}

/// The comparison of the only models of two runs on the folds.
fn of_two_runs(one: RunStore, other: RunStore) -> Table {
    let reference = other.models[0].id.clone();
    let results = results(vec![one, other]);
    let selected = Selected::of(&results, &[]).unwrap();
    let answer = compare(&selected, &asked("cv.rmse", None, &reference));
    answer.unwrap().tables.remove(0)
}

#[test]
fn repeated_predictions_are_matched_by_their_fold() {
    if !methods_library() {
        return;
    }
    // Two folds predict the row 0, with the errors 1 and 2, and one the row 1, with the error 3.
    let mut one = drawn("corn", 2, &[(&[0], &[1.0]), (&[0, 1], &[2.0, 3.0])]);
    let mut other = drawn("corn", 2, &[(&[0, 1], &[2.0, 3.0]), (&[0], &[1.0])]);
    (one.run.id, one.models[0].id) = ("first".into(), "one".into());
    (other.run.id, other.models[0].id) = ("second".into(), "other".into());
    let table = of_two_runs(one.clone(), other);
    near(&table, "residual_correlation", 1.0);
    near(&table, "n_groups", 2.0);

    // Without a common fold, no error of the row 0 goes with one of the other run.
    let apart = drawn(
        "corn",
        3,
        &[(&[0, 2], &[5.0, 1.0]), (&[0, 1, 2], &[7.0, 3.0, 1.0])],
    );
    let table = of_two_runs(one, apart);
    near(&table, "n_groups", 2.0);
    assert!(table
        .columns
        .iter()
        .all(|(name, _)| name != "residual_correlation"));
}

#[test]
fn the_groups_of_a_question_keep_the_declared_links() {
    // Two scans of one sample and one of another, each scan in a field of its own.
    let models: [(&str, &[f64]); 2] = [("A", &[1.0, 2.0, 3.0]), ("B", &[2.0, 1.0, 1.0])];
    let mut store = store("corn", &[0.0; 3], &models);
    store.samples.sample = Some(Labels {
        values: vec!["S".into(), "T".into()].into(),
        codes: [0, 0, 1].into(),
    });
    let fields = Column::Integer([Some(1), Some(2), Some(3)].into());
    store.samples.metadata = vec![("field".into(), fields)];
    store.seal();
    let by_field = |test: Option<&str>| Compare {
        group: Some("field".into()),
        ..asked("test.rmse", test, "corn-A")
    };
    let results = results(vec![store]);
    let by_scan = [Operation::ScoreOn(ScoreOn {
        unit: Some(Unit::Scan),
        ..ScoreOn::default()
    })];
    let selected = Selected::of(&results, &by_scan).unwrap();
    let answer = compare(&selected, &by_field(None)).unwrap();
    near(&answer.tables[0], "n", 3.0);
    near(&answer.tables[0], "n_groups", 2.0);
    let refused = compare(&selected, &by_field(Some("t")));
    assert!(refused.unwrap_err().contains("from 2 groups"));
}

#[test]
fn scans_without_a_sample_count_one_by_one() {
    // Each of two folds predicts two scans that name no sample, and learns the two others.
    let store = store("corn", &[0.0; 4], &[("A", &[1.0; 4])]);
    let mut store = cross_validated(store, &[&[0, 1], &[2, 3]]);
    store.samples.sample = Some(Labels {
        values: vec!["S".into()].into(),
        codes: [Labels::NONE, Labels::NONE, Labels::NONE, 0].into(),
    });
    store.seal();
    assert_eq!(test_train_ratio(&store), Ok(1.0));
    // The folds of 1 and 3 scans have not the same size.
    let uneven = drawn("corn", 4, &[]);
    let mut uneven = cross_validated(uneven, &[&[0], &[1, 2, 3]]);
    uneven.samples.sample.clone_from(&store.samples.sample);
    assert!(test_train_ratio(&uneven)
        .unwrap_err()
        .contains("1 to 3 samples"));
}

/// Keep the models whose score is at most `max`.
fn at_most(score: &str, max: f64) -> Operation {
    let filter = json!({"op": "filter", "where": {score: {"max": max}}});
    serde_json::from_value(filter).unwrap()
}

#[test]
fn a_filter_by_a_score_is_a_choice_on_its_partition() {
    let models: [(&str, &[f64]); 3] = [("A", &[1.0; 2]), ("B", &[2.0; 2]), ("C", &[9.0; 2])];
    let mut store = store("corn", &[0.0; 2], &models);
    store.selection = Some(Selection {
        score: "cv.rmse".into(),
        objective: Some(MetricObjective::Minimize),
        chosen: Some(0),
        ..Selection::default()
    });
    let results = results(vec![store]);
    let chosen_on = |operations: &[Operation], partition| {
        let selected = Selected::of(&results, operations).unwrap();
        (selected.models.len(), chose(&selected, &[0], partition))
    };
    assert_eq!(chosen_on(&[], Partition::Test), (3, false));
    assert_eq!(chosen_on(&[], Partition::Cv), (3, true));
    assert_eq!(
        chosen_on(&[at_most("test.rmse", 2.0)], Partition::Test),
        (2, true)
    );
    // A later order does not undo the first choice.
    let top = json!({"op": "top", "n": 2, "by": "test.rmse"});
    let sort = json!({"op": "sort", "by": "test.mae"});
    let operations = [top, sort].map(|one| serde_json::from_value(one).unwrap());
    assert_eq!(chosen_on(&operations, Partition::Test), (2, true));
}

#[test]
fn friedman_refuses_rows_that_are_not_independent() {
    let mut results = datasets(&["corn", "milk", "rice", "wood"]);
    let asked = Compare {
        test: Some("friedman".into()),
        ..Compare::default()
    };
    if methods_library() {
        // No error is above 9, and the filter still is a choice on the test.
        let selected = Selected::of(&results, &[at_most("test.rmse", 9.0)]).unwrap();
        let answer = compare(&selected, &asked).unwrap();
        near(&answer.tables[0], "exploratory", 1.0);
    }
    // One sample has a scan on each side of the split of a dataset.
    let wood = Arc::make_mut(&mut results.stores[3]);
    wood.samples.sample = Some(Labels {
        values: vec!["S".into()].into(),
        codes: [0, 0].into(),
    });
    wood.samples.role[0] = RowRole::Train;
    wood.seal();
    let refused = compare(&Selected::of(&results, &[]).unwrap(), &asked);
    let refused = refused.unwrap_err();
    assert!(
        refused.contains("wood") && refused.contains("not independent"),
        "{refused}"
    );
}
