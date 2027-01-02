//! Small stores with predictions chosen by hand, and the comparison of their models.
use std::sync::Arc;

use dag_ml_core::Matrix;
use dag_ml_results::store::{
    Evaluation, Fit, Fold, Kept, Model, Output, Predicted, RowRole, RunHeader, Samples, Selection,
    Target,
};
use dag_ml_results::table::Table;

use super::*;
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
        call: None,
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
        names: names.iter().map(|name| (*name).into()).collect(),
        measured: measured.to_vec(),
        predicted: vec![0.0; names.len()],
    };
    let one = side(&["a", "b", "c"], &[1.0, 2.0, f64::NAN]);
    let other = side(&["c", "b", "a", "d"], &[3.0, 2.0, 1.0, 4.0]);
    assert_eq!(matched(&one, &other, false), [[0, 2], [1, 1]]);
    assert_eq!(matched(&one, &one, true), [[0, 0], [1, 1]]);
}
