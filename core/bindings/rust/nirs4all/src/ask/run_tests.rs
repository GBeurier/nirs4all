//! Questions on trained runs, whose scores are computed again here from their rows, and on several
//! runs whose errors are known by hand.
use std::collections::BTreeSet;

use dag_ml_core::{Matrix, MetricObjective};
use dag_ml_results::store::{
    Column, Evaluation, Fit, FitState, Fold, Kept, Labels, Model, Output, Partition, Predicted,
    Predictor, RowRole, RunHeader, Samples, Target, Task,
};
use serde_json::{json, Value};

use super::summary::tests::methods_library;
use super::*;
use crate::native_workspace::runs::tests::cells;
use crate::run_output::RunOutput;
use crate::run_store::tests::{data, folds, ridges, rmse, run, run_with, RIDGE, SCALE, TEST};
use crate::test_results::{line_score, numbers, score_of, Run};
use crate::trained::Trained;

/// The run with this id of a complete record.
fn trained(id: &str, record: Value) -> Run {
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    crate::test_results::run(&record, "spectra", library.as_ref(), id).unwrap()
}

/// The record of a recipe on these rows, in the folds `f0`, `f1` and `f2`.
fn record(dsl: Value, data: &Value) -> Value {
    json!({"dataset": data, "folds": folds(),
        "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl}})
}

fn asked(results: &Results, select: Value, ask: Value) -> Result<Answer, String> {
    ask_json(results, &json!({"select": select, "ask": ask}).to_string())
}

/// The numbers of a column of the first table.
fn column(answer: &Answer, name: &str) -> Vec<f64> {
    numbers(&cells(answer, name).into())
}

#[track_caller]
fn near(found: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(found.len(), expected.len(), "{found:?}");
    for (one, other) in found.iter().zip(expected) {
        assert!((one - other).abs() < tolerance, "{found:?} {expected:?}");
    }
}

fn kept(values: Vec<f64>, rows: usize) -> Kept {
    Kept::Here(Arc::new(Predicted {
        values: Matrix::new(values, rows).unwrap(),
        ..Predicted::default()
    }))
}

/// A run of one model, which makes these errors in cross-validation: a line for each sample, with a
/// number for each target. Not a number is a sample that it does not predict.
fn with_errors(id: &str, targets: &[&str], errors: &[f64]) -> RunStore {
    let width = targets.len();
    let rows = errors.len() / width;
    let known = (0..rows).filter(|row| !errors[row * width].is_nan());
    let known = known.collect::<Vec<_>>();
    let predicted = known.iter().flat_map(|row| &errors[row * width..][..width]);
    let predicted = predicted.copied().collect::<Vec<_>>();
    let fit = |fold| Fit {
        fold,
        n_learned: 1,
        ..Fit::default()
    };
    RunStore {
        run: RunHeader {
            id: id.into(),
            dataset: "corn".into(),
            dataset_id: "corn".into(),
            ..RunHeader::default()
        },
        samples: Samples {
            names: (0..rows).map(|row| format!("s{row}")).collect(),
            role: vec![RowRole::Train; rows],
            targets: Vec::from_iter(targets.iter().map(|name| Target {
                name: (*name).into(),
                ..Target::default()
            })),
            measured: Matrix::new(vec![0.0; errors.len()], rows).unwrap(),
            ..Samples::default()
        },
        folds: vec![Fold {
            name: "fold0".into(),
            predicted: (0..rows as u32).collect(),
            ..Fold::default()
        }],
        models: vec![Model {
            id: format!("{id}-model"),
            recipe_id: id.into(),
            name: id.into(),
            outputs: vec![Output {
                name: None,
                targets: (0..width as u32).collect(),
            }],
            ..Model::default()
        }],
        fits: vec![fit(Some(0)), fit(None)],
        evaluations: vec![Evaluation {
            partition: Partition::Cv,
            predictor: Predictor::Fold(0),
            rows: known.iter().map(|row| *row as u32).collect(),
            predicted: kept(predicted, known.len()),
            ..Evaluation::default()
        }],
        selection: Some(Selection {
            score: "cv.rmse".into(),
            objective: Some(MetricObjective::Minimize),
            chosen: Some(0),
            effective: Some(0),
            ..Selection::default()
        }),
        ..RunStore::default()
    }
}

/// The same errors on rows that were kept out of every training.
fn held_out(mut store: RunStore) -> RunStore {
    store.folds[0].held_out = true;
    store.evaluations[0].partition = Partition::Validation;
    store.selection.as_mut().unwrap().score = "validation.rmse".into();
    store
}

fn joined(stores: impl IntoIterator<Item = RunStore>) -> Results {
    let stores = stores.into_iter().map(|mut store| {
        store.seal();
        Arc::new(store)
    });
    Results {
        stores: stores.collect(),
        ..Results::default()
    }
}

fn sorted() -> Value {
    json!([{"op": "sort"}])
}

fn scored_names() -> Value {
    json!({"what": "table", "columns": ["name", "cv.rmse"]})
}

#[test]
fn the_test_rows_take_no_part_in_the_choice() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut extreme = data();
    for row in TEST {
        extreme["dataset"]["y"]["values"][row] = json!(1e6);
    }
    let (usual, extreme) = (run(ridges(), &data()), run(ridges(), &extreme));
    let order = |run: &Run| {
        let columns = json!({"what": "table", "columns": ["variant", "cv.rmse"]});
        let answer = run.ask(sorted(), columns).unwrap();
        (cells(&answer, "variant"), cells(&answer, "cv.rmse"))
    };
    assert_eq!(order(&usual).0.len(), 2);
    assert_eq!(order(&usual), order(&extreme));
    for model in 0..2 {
        let tested = |run: &Run| score_of(run.store(), model, "test_average.rmse").unwrap();
        assert!(tested(&extreme) > 1e5 && tested(&usual) < 1e3);
    }
    let by_accuracy = json!([{"op": "sort", "by": "cv.accuracy"}]);
    let error = usual.ask(by_accuracy, scored_names()).unwrap_err();
    assert!(error.contains("`cv.accuracy`"), "{error}");
}

/// The PCA gives three columns to the PLS, and the ridge reads the seven of the dataset.
#[test]
fn a_model_has_the_number_of_columns_that_it_reads() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let pca = json!({"class": "n4m:preprocessing.feature_selection.flexible_pca",
        "params": {"n_components": 3}});
    let pls =
        json!({"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 2}}});
    let ridge = json!({"model": {"class": RIDGE}});
    let run = run(json!([{"branch": [[pca, pls], [ridge]]}]), &data());
    let store = run.store();
    let fits = store.fits.iter().map(|fit| {
        let model = &store.models[fit.model as usize];
        (model.name.as_str(), fit.n_features)
    });
    let expected = BTreeSet::from([("pls_regression", Some(3)), ("ridge", Some(7))]);
    assert_eq!(fits.collect::<BTreeSet<_>>(), expected);
    let table = json!({"what": "table", "columns": ["name", "n_features"]});
    let table = run.ask(json!([]), table).unwrap();
    assert_eq!(cells(&table, "name"), ["pls_regression", "ridge"]);
    assert_eq!(cells(&table, "n_features"), [3, 7]);
}

#[test]
fn two_runs_of_one_recipe_have_other_models_of_the_same_recipes() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let runs = ["run:a", "run:b"].map(|id| trained(id, record(ridges(), &data())));
    let models = runs.iter().flat_map(|run| &run.store().models);
    let ids = models.clone().map(|model| &model.id);
    assert_eq!(ids.collect::<BTreeSet<_>>().len(), 4);
    let recipes = models.map(|model| &model.recipe_id);
    assert_eq!(recipes.collect::<BTreeSet<_>>().len(), 2);
}

#[test]
fn two_scores_of_the_same_held_out_rows_compare() {
    let runs = [("first", 0.3), ("second", 0.2)];
    let runs = runs.map(|(id, error)| held_out(with_errors(id, &["y"], &[error; 4])));
    let table = json!({"what": "table", "columns": ["name", "validation.rmse"]});
    let answer = asked(&joined(runs), sorted(), table).unwrap();
    assert_eq!(cells(&answer, "name"), ["second", "first"]);
    near(&column(&answer, "validation.rmse"), &[0.2, 0.3], 1e-12);
    assert_eq!(answer.record["ranking"].as_array().unwrap().len(), 1);
    assert!(
        answer.tables[0].notes.is_empty(),
        "{:?}",
        answer.tables[0].notes
    );
}

/// The two last rows are hard, and the model of the groups does not predict them. On the six others
/// the plain model has an error of 0.1, and the one of the groups 0.2.
#[test]
fn runs_rank_on_the_rows_that_all_of_them_predict() {
    let none = f64::NAN;
    let groups = [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, none, none];
    let groups = with_errors("groups", &["y"], &groups);
    let plain = with_errors("plain", &["y"], &[0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 4.0, 4.0]);
    for stores in [
        [groups.clone(), plain.clone()],
        [plain.clone(), groups.clone()],
    ] {
        let both = joined(stores);
        let answer = asked(&both, sorted(), scored_names()).unwrap();
        assert_eq!(cells(&answer, "name"), ["plain", "groups"]);
        near(&column(&answer, "cv.rmse"), &[0.1, 0.2], 1e-12);
        // Alone, each model is scored on all its rows.
        let ranked = &answer.record["ranking"][0]["ranked"];
        let own = [0, 1].map(|at| ranked[at]["own_value"].as_f64().unwrap());
        let all_rows = ((6.0 * 0.01 + 2.0 * 16.0) / 8.0_f64).sqrt();
        near(&own, &[all_rows, 0.2], 1e-12);
        let notes = answer.tables[0].notes.join("\n");
        assert!(notes.contains("the 6 scans"), "{notes}");
        // The choice between the runs of one call is the same.
        let call = CallSelection::of(&both).unwrap();
        assert_eq!(call.chosen, "plain-model");
        assert_eq!(call.effective.as_deref(), Some("plain-model"));
        let values = call.ranked.iter().map(|run| run.value);
        near(&values.collect::<Vec<_>>(), &[0.1, 0.2], 1e-12);
    }
    // Beside a run that misses the same rows, nothing changes.
    let others = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, none, none];
    let alike = joined([groups, with_errors("others", &["y"], &others)]);
    let answer = asked(&alike, sorted(), scored_names()).unwrap();
    assert_eq!(cells(&answer, "name"), ["others", "groups"]);
    let notes = answer.tables[0].notes.join("\n");
    assert!(!notes.contains("the same rows"), "{notes}");
}

/// `a` misses the row 0 and `b` the row 5. `b` has the smaller error on its own rows, and `a` on the
/// four that both predict.
#[test]
fn every_question_gives_one_order() {
    let none = f64::NAN;
    let a = with_errors("a", &["y"], &[none, 0.6, 0.6, 0.6, 0.6, 1.0]);
    let b = with_errors("b", &["y"], &[0.0, 0.7, 0.7, 0.7, 0.7, none]);
    for stores in [[a.clone(), b.clone()], [b.clone(), a.clone()]] {
        let both = joined(stores);
        let report = json!({"what": "report"});
        for (select, ask) in [(sorted(), scored_names()), (json!([]), report)] {
            let answer = asked(&both, select, ask).unwrap();
            assert_eq!(cells(&answer, "name"), ["a", "b"]);
        }
        let compared = json!({"what": "compare", "reference": "b-model"});
        let compared = asked(&both, json!([]), compared).unwrap();
        assert_eq!(cells(&compared, "better"), [true]);
        assert_eq!(cells(&compared, "n"), [4]);
        near(&column(&compared, "score_model"), &[0.6], 1e-12);
        near(&column(&compared, "score_reference"), &[0.7], 1e-12);
        if methods_library() {
            let summary = json!({"what": "summary", "each": "name"});
            let summary = asked(&both, sorted(), summary).unwrap();
            assert_eq!(cells(&summary, "name"), ["a", "b"]);
            near(&column(&summary, "cv.rmse.mean"), &[0.6, 0.7], 1e-12);
        }
        let call = Results::of_call(both.stores);
        let best = asked(&call, json!([]), json!({"what": "best"})).unwrap();
        assert_eq!(best.record["models"][0]["name"], "a");
    }
    // The stored scores count other rows: without the predictions there is no common order.
    let bare = [a, b].map(|mut store| {
        store.seal();
        store.evaluations[0].predicted = Kept::Dropped;
        Arc::new(store)
    });
    let bare = Results {
        stores: bare.into(),
        ..Results::default()
    };
    let answer = asked(&bare, sorted(), scored_names()).unwrap();
    assert_eq!(answer.tables[0].rows, 0);
    let notes = answer.tables[0].notes.join("\n");
    assert!(notes.contains("keep_predictions"), "{notes}");
}

/// Some measured values are hidden: `fat` has those of the rows 0 to 3 and `dry` those of the rows 2
/// to 5. The two last rows, which `plain` alone predicts, are hard.
#[test]
fn several_targets_rank_on_the_known_values_of_the_common_rows() {
    let none = f64::NAN;
    let targets = ["fat", "dry"];
    let groups = [
        [0.2, 0.0],
        [0.2, 0.0],
        [0.2, 0.3],
        [0.2, 0.3],
        [0.0, 0.3],
        [0.0, 0.3],
        [none, none],
        [none, none],
    ];
    let plain = [
        [0.1, 50.0],
        [0.1, 50.0],
        [0.1, 0.2],
        [0.1, 0.2],
        [50.0, 0.2],
        [50.0, 0.2],
        [4.0, 4.0],
        [4.0, 4.0],
    ];
    let both = [("groups", groups), ("plain", plain)].map(|(id, errors)| {
        let mut store = with_errors(id, &targets, &errors.concat());
        let known = (0..8).flat_map(|row| [!(4..6).contains(&row), row > 1]);
        store.samples.mask = Some(known.collect());
        store
    });
    let both = joined(both);
    let answer = asked(&both, sorted(), scored_names()).unwrap();
    assert_eq!(cells(&answer, "name"), ["plain", "groups"]);
    // The means of 0.1 and 0.2, and of 0.2 and 0.3.
    near(&column(&answer, "cv.rmse"), &[0.15, 0.25], 1e-12);
    assert_eq!(answer.record["ranking"][0]["common_rows"], json!([4, 4]));
    for (target, expected) in [("fat", [0.1, 0.2]), ("dry", [0.2, 0.3])] {
        let select = json!([{"op": "score_on", "target": target}, {"op": "sort"}]);
        let answer = asked(&both, select, scored_names()).unwrap();
        near(&column(&answer, "cv.rmse"), &expected, 1e-12);
    }
}

#[test]
fn a_summary_has_one_score_for_all_its_models() {
    if !methods_library() {
        return;
    }
    let usual = with_errors("a", &["y"], &[0.2; 4]);
    let mut by_mae = with_errors("b", &["y"], &[0.3; 4]);
    by_mae.selection.as_mut().unwrap().score = "cv.mae".into();
    let kept_out = held_out(with_errors("c", &["y"], &[0.9; 4]));
    let summary = |other: &RunStore, name: Option<&str>| {
        let select = match name {
            Some(name) => json!([{"op": "filter", "where": {"name": name}}]),
            None => json!([]),
        };
        let both = joined([usual.clone(), other.clone()]);
        asked(&both, select, json!({"what": "summary"}))
    };
    for other in [&by_mae, &kept_out] {
        let error = summary(other, None).unwrap_err();
        assert!(error.contains("different scores chose"), "{error}");
        let alone = summary(other, Some("a")).unwrap();
        near(&column(&alone, "cv.rmse.mean"), &[0.2], 1e-12);
        let empty = summary(other, Some("none")).unwrap_err();
        assert!(empty.contains("the selection is empty"), "{empty}");
    }
    // A model without rows in the partition does not count.
    let tested = json!({"what": "summary", "scores": "test.rmse"});
    let tested = asked(&joined([usual.clone()]), json!([]), tested).unwrap();
    assert_eq!(cells(&tested, "n"), [1]);
    assert_eq!(cells(&tested, "test.rmse.n"), [0]);
}

#[test]
fn each_output_of_a_model_has_its_scores() {
    let mut store = with_errors("two", &["small", "large"], &[1.0; 6]);
    let outputs = (0..).zip(["small", "large"]);
    store.models[0].outputs = Vec::from_iter(outputs.map(|(at, name)| Output {
        name: Some(name.into()),
        targets: vec![at],
    }));
    let one = store.evaluations.remove(0);
    let errors = (0..).zip([1.0, 9.0]);
    store.evaluations = Vec::from_iter(errors.map(|(output, error)| Evaluation {
        output,
        predicted: kept(vec![error; 3], 3),
        ..one.clone()
    }));
    let results = joined([store]);
    for (output, expected) in [("small", 1.0), ("large", 9.0)] {
        let select = json!([{"op": "score_on", "output": output}]);
        let score = json!({"what": "score", "score": "cv.rmse"});
        let found = asked(&results, select, score).unwrap().record;
        near(&[found["value"].as_f64().unwrap()], &[expected], 1e-12);
    }
}

#[test]
fn the_checks_of_a_run_find_what_failed() {
    let check = |store: RunStore, threshold: f64| {
        let results = Results {
            stores: vec![Arc::new(store)],
            ..Results::default()
        };
        let ask = json!({"what": "validate", "threshold": threshold});
        asked(&results, json!([]), ask).unwrap().record
    };
    // A run without any model.
    assert_eq!(check(RunStore::default(), 0.0)["valid"], false);
    if !crate::methods::test_runtime::available() {
        return;
    }
    let run = run(ridges(), &data());
    let found = check(run.store().clone(), 0.0);
    assert_eq!(found["valid"], true, "{found}");
    let mut broken = run.store().clone();
    broken.fits[0].state = FitState::Failed("no convergence".into());
    let trainings = |threshold| {
        let found = check(broken.clone(), threshold);
        let mut checks = found["checks"].as_array().unwrap().iter();
        let own = checks.find(|check| check["name"] == "trainings");
        (found["valid"].clone(), own.unwrap().clone())
    };
    let (valid, own) = trainings(0.0);
    assert_eq!((valid, &own["valid"]), (json!(false), &json!(false)));
    assert_eq!(own["count"], 1);
    assert_eq!(own["total"], broken.fits.len());
    // The caller accepts that half of the trainings fail.
    assert_eq!(trainings(0.5).1["valid"], true);
}

#[test]
fn two_trained_models_compare_on_their_samples() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let run = run(ridges(), &data());
    let models = &run.store().models;
    let errors = [0, 1].map(|at: usize| {
        let model = &models[at].id;
        rmse(&run.line(json!({"model": model, "fold": "folds"})))
    });
    let compare = json!({"what": "compare", "reference": models[0].id});
    let found = run.ask(json!([]), compare).unwrap();
    assert_eq!(cells(&found, "model"), [json!(models[1].id)]);
    near(&column(&found, "score_model"), &[errors[1]], 1e-12);
    near(&column(&found, "score_reference"), &[errors[0]], 1e-12);
    near(
        &column(&found, "difference"),
        &[errors[1] - errors[0]],
        1e-12,
    );
    assert_eq!(cells(&found, "better"), [errors[1] < errors[0]]);
    assert_eq!(cells(&found, "n"), [9]);
    assert_eq!(cells(&found, "n_groups"), [9]);

    // The mean and the spread over the folds.
    let summary =
        json!({"what": "summary", "each": "id", "scores": ["cv.rmse", "cv.r2"], "folds": true});
    let summary = run.ask(json!([]), summary).unwrap();
    assert_eq!(cells(&summary, "n"), [1, 1]);
    assert_eq!(cells(&summary, "cv.rmse.n"), [3, 3]);
    // The last fold predicts one row, which has no R2.
    assert_eq!(cells(&summary, "cv.r2.n"), [2, 2]);
    for (line, model) in cells(&summary, "id").into_iter().enumerate() {
        let folds = ["f0", "f1", "f2"]
            .map(|fold| rmse(&run.line(json!({"model": model, "partition": "cv", "fold": fold}))));
        let mean = folds.iter().sum::<f64>() / 3.0;
        let squares = folds.iter().map(|one| (one - mean).powi(2));
        let sd = (squares.sum::<f64>() / 2.0).sqrt();
        let (low, high) = (
            folds.iter().copied().fold(f64::MAX, f64::min),
            folds.iter().copied().fold(0.0, f64::max),
        );
        let shown = ["mean", "sd", "min", "max"]
            .map(|name| column(&summary, &format!("cv.rmse.{name}"))[line]);
        near(&shown, &[mean, sd, low, high], 1e-12);
        assert!(cells(&summary, "cv.r2.mean")[line].is_number());
    }
}

/// Two rows of one group and a third one that is another scan of the second are one independent
/// sample.
#[test]
fn a_group_and_the_scans_of_a_sample_are_linked() {
    let mut store = with_errors("a", &["y"], &[0.1; 6]);
    let linked = |rows: [usize; 2]| {
        let mut codes = vec![Labels::NONE; 6];
        rows.into_iter().for_each(|row| codes[row] = 0);
        Labels {
            values: ["leaf".to_owned()].into(),
            codes: codes.into(),
        }
    };
    store.samples.group = Some(linked([0, 1]));
    store.samples.sample = Some(linked([1, 2]));
    let mut other = with_errors("b", &["y"], &[0.2; 6]);
    other.samples = store.samples.clone();
    let compare = json!({"what": "compare", "reference": "a-model"});
    let found = asked(&joined([store, other]), json!([]), compare).unwrap();
    assert_eq!(cells(&found, "n"), [6]);
    assert_eq!(cells(&found, "n_groups"), [4]);
}

/// Each variant and each branch has its own weights: the inverse of the validation error of each
/// fold, with the sum 1.
#[test]
fn a_weighted_mean_has_the_weight_of_each_fold() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 1.0, "scale_x": false}}});
    let flat = json!(["n4m:preprocessing.scatter.snv", ridge]);
    let branches = json!([{"branch": {"raw": [SCALE, ridge], "flat": flat}}]);
    for recipe in [ridges(), branches] {
        let run = run_with(recipe, &data(), json!({"keep_predictions": "all"}));
        let store = run.store();
        assert_eq!(store.models.len(), 2);
        for (at, model) in (0..).zip(&store.models) {
            let line = |partition: &str, fold: &str| {
                run.line(json!({"model": model.id, "partition": partition, "fold": fold}))
            };
            let inverse = ["f0", "f1", "f2"].map(|fold| 1.0 / rmse(&line("cv", fold)));
            let total = inverse.iter().sum::<f64>();
            let weights = inverse.map(|inverse| inverse / total);
            for (fold, weight) in (0..).zip(weights) {
                let mut fits = store.fits.iter();
                let fit = fits.find(|fit| fit.model == at && fit.fold == Some(fold));
                let fit = fit.unwrap();
                let own = [fit.weight_test, fit.weight_train].map(Option::unwrap);
                near(&own, &[weight; 2], 1e-12);
            }
            let single = ["f0", "f1", "f2"].map(|fold| numbers(&line("test", fold)["predicted"]));
            let expected = (0..TEST.len()).map(|row| {
                let parts = single.iter().zip(weights);
                parts.map(|(fold, weight)| fold[row] * weight).sum::<f64>()
            });
            let weighted = line("test", "weighted_average");
            let expected = expected.collect::<Vec<_>>();
            near(&numbers(&weighted["predicted"]), &expected, 1e-12);
            let score = score_of(store, at, "test_weighted_average.rmse").unwrap();
            near(&[score], &[rmse(&weighted)], 1e-12);
        }
    }
}

/// Two classes are in training, and a third one in a test row only.
#[test]
fn a_classifier_gives_its_classes_and_their_probabilities() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let model = json!([{"class": SCALE}, {"model":
        {"class": "n4m:models.classification.pls_logistic", "params": {"n_components": 1}}}]);
    for (labels, dtype, names) in [
        (json!([3, 7, 9]), "int64", ["3", "7", "9"]),
        (
            json!(["dry", "wet", "frozen"]),
            "<U9",
            ["dry", "wet", "frozen"],
        ),
    ] {
        let mut data = data();
        let y = numbers(&data["dataset"]["y"]["values"]);
        let label = |(row, y): (usize, &f64)| match row {
            11 => labels[2].clone(),
            _ => labels[usize::from(*y > 1.0)].clone(),
        };
        data["dataset"]["y"]["values"] = y.iter().enumerate().map(label).collect();
        data["dataset"]["y"]["dtype"] = json!(dtype);
        data["dataset"]["task_type"] = json!("classification");
        let run = run(model.clone(), &data);
        for (task, count) in [("classification", 1), ("regression", 0)] {
            let select = json!([{"op": "filter", "where": {"task": task}}]);
            let found = run.ask(select, json!({"what": "table", "columns": ["name"]}));
            assert_eq!(found.unwrap().tables[0].rows, count);
        }
        let lines = run.lines(json!({}));
        assert!(!lines.is_empty());
        for line in lines {
            let text = |cells: &Value| serde_json::from_value::<Vec<String>>(cells.clone());
            let measured = text(&line["measured"]).unwrap();
            let predicted = text(&line["predicted"]).unwrap();
            let right = measured.iter().zip(&predicted);
            let right = right.filter(|(one, other)| one == other).count();
            let accuracy = line_score(run.store(), &line, "accuracy").unwrap();
            near(&[accuracy], &[right as f64 / measured.len() as f64], 1e-12);
            assert!(measured.iter().all(|name| names.contains(&name.as_str())));
            // The model knows the two classes that it learned.
            let third = measured.iter().any(|name| name == names[2]);
            assert_eq!(third, line["partition"] == "test");
            let soft = &line["probabilities"];
            assert_eq!(soft["classes"], json!(names[..2]));
            let values = soft["values"].as_array().unwrap();
            assert_eq!(values.len(), measured.len());
            for (row, name) in values.iter().zip(&predicted) {
                let [first, second] = numbers(row)[..] else {
                    panic!("{row}")
                };
                assert!((first + second - 1.0).abs() < 1e-9);
                assert_eq!(name, names[usize::from(second > first)]);
            }
        }
    }
}

#[test]
fn the_report_has_the_scores_and_the_statistics_of_the_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let run = run(ridges(), &data);
    let report = json!({"what": "report"});
    let all = run.ask(json!([]), report.clone()).unwrap();
    assert_eq!(cells(&all, "refitted"), [true, false]);
    assert!(cells(&all, "RMSEP")[1].is_null());
    let best = cells(&all, "id").swap_remove(0);
    let error = |partition: &str, fold: &str| {
        rmse(&run.line(json!({"model": best, "partition": partition, "fold": fold})))
    };
    let mean = ["f0", "f1", "f2"].map(|fold| error("cv", fold));
    for (title, expected) in [
        ("RMSECV", error("cv", "folds")),
        ("RMSECV, mean of the folds", mean.iter().sum::<f64>() / 3.0),
        ("RMSEP", error("test", "refit")),
        ("RMSEP, mean prediction", error("test", "average")),
        (
            "RMSEP, weighted mean prediction",
            error("test", "weighted_average"),
        ),
    ] {
        let found = cells(&all, title)[0].as_f64().unwrap();
        assert!((found - expected).abs() < 1e-12, "{title}");
    }

    let one = run.ask(json!([{"op": "top", "n": 1}]), report).unwrap();
    let partitions = Answer {
        tables: vec![one.tables[1].clone()],
        ..Answer::default()
    };
    let names = cells(&partitions, "partition");
    assert_eq!(names.len(), 3);
    let test = names.iter().position(|name| name == "Test").unwrap();
    let y = numbers(&data["dataset"]["y"]["values"]);
    let mut measured = TEST.map(|row| y[row]);
    measured.sort_by(f64::total_cmp);
    let [low, middle, high] = measured;
    let mean = (low + middle + high) / 3.0;
    let squares = measured.iter().map(|value| (value - mean).powi(2));
    let sd = (squares.sum::<f64>() / 2.0).sqrt();
    for (title, expected) in [
        ("n", 3.0),
        ("measured.mean", mean),
        ("measured.median", middle),
        ("measured.min", low),
        ("measured.max", high),
        ("measured.sd", sd),
        ("measured.cv", sd / mean),
    ] {
        let found = cells(&partitions, title)[test].as_f64().unwrap();
        assert!((found - expected).abs() < 1e-12, "{title}");
    }
}

/// The sums of the squares and the means of the folds choose two models here. The expected numbers
/// are those of `Ridge` and `KFold(3)` of scikit-learn on the same rows.
#[test]
fn the_folds_of_two_runs_are_summed_up_apart_and_do_not_choose_the_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let experiment = |first: f64, run_id: &str| {
        let mut data = crate::test_fixture::dense_training_record();
        let x = (0..12).map(|row| [f64::from(row) - 6.0]);
        data["dataset"]["sources"][0]["array"] =
            json!({"dtype": "float64", "shape": [12, 1], "values": x.collect::<Vec<_>>()});
        data["dataset"]["y"]["values"] =
            json!([first, -11.5, -13.5, -3.5, -10.5, -5.5, 3.5, 10.5, 2.5, 3.5, 11.5, 7.5]);
        // `KFold(3)`: each third of the rows is held out once.
        let folds = [0, 1, 2].map(|fold| {
            let rows = |held: bool| (0..12).filter(move |row| (row / 4 == fold) == held);
            json!({"train": rows(false).collect::<Vec<_>>(), "val": rows(true).collect::<Vec<_>>()})
        });
        let model = |alpha: f64| {
            let params = json!({"alpha": alpha, "scale_x": false});
            json!([{"model": {"class": RIDGE, "params": params}}])
        };
        let steps = json!([{"split": {"folds": folds}},
            {"branch": {"light": model(0.2), "strong": model(45.0)}}]);
        let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps});
        trained(run_id, json!({"dataset": data, "pipeline": recipe}))
    };
    let first = experiment(6.5, "run:first");
    let table = json!({"what": "table", "columns": ["branch", "cv.rmse"]});
    let pooled = first.ask(sorted(), table).unwrap();
    assert_eq!(cells(&pooled, "branch"), ["strong", "light"]);
    let expected = [7.299506695997571, 7.687155396793591];
    near(&column(&pooled, "cv.rmse"), &expected, 1e-9);

    // The second run has the same names, and another target in its first row.
    let second = experiment(11.5, "run:second");
    let both = Results {
        stores: [first.0.stores, second.0.stores].concat(),
        ..Results::default()
    };
    let summary = json!({"what": "summary", "each": ["run", "branch"], "folds": true});
    let folds = asked(&both, json!([]), summary).unwrap();
    assert_eq!(
        cells(&folds, "run"),
        ["run:first", "run:first", "run:second", "run:second"]
    );
    assert_eq!(
        cells(&folds, "branch"),
        ["light", "strong", "strong", "light"]
    );
    assert_eq!(cells(&folds, "n"), [1, 1, 1, 1]);
    assert_eq!(cells(&folds, "cv.rmse.n"), [3, 3, 3, 3]);
    let expected = [
        6.870668263731427,
        7.214545991818306,
        8.138903375437696,
        8.15840185018352,
    ];
    near(&column(&folds, "cv.rmse.mean"), &expected, 1e-9);
}

#[test]
fn no_results_have_no_best_models() {
    let select = json!([{"op": "top", "n": 5}]);
    let answer = asked(&Results::default(), select, scored_names()).unwrap();
    assert_eq!(answer.tables[0].rows, 0);
}

#[test]
fn the_scans_of_a_leaf_join_by_their_mean_their_median_or_their_vote() {
    let leaves = Labels {
        values: ["a", "b"].map(String::from).into(),
        codes: vec![0, 0, 0, 1, 1, 1].into(),
    };
    let scans = |errors: [f64; 6]| {
        let mut store = with_errors("ridge", &["y"], &errors);
        store.samples.metadata = vec![("leaf".into(), Column::Text(leaves.clone()))];
        store
    };
    // The scans of each leaf have a different mean and median.
    let named = scans([1.0, 6.0, 2.0, 4.0, 9.0, 5.0]);
    let mut declared = named.clone();
    declared.samples.sample = Some(leaves.clone());
    let (named, declared) = (joined([named]), joined([declared]));
    for (results, by) in [
        (&named, json!("leaf")),
        (&declared, json!("leaf")),
        (&declared, Value::Null),
    ] {
        for (method, expected) in [("mean", [3.0, 6.0]), ("median", [2.0, 5.0])] {
            let join = json!([{"op": "average_scans", "by": by, "method": method}]);
            let lines = asked(results, join.clone(), json!({"what": "predictions"})).unwrap();
            assert_eq!(cells(&lines, "sample_ids"), ["a", "b"]);
            near(&column(&lines, "predicted"), &expected, 1e-12);
            let score = asked(results, join.clone(), json!({"what": "score"})).unwrap();
            let [a, b] = expected;
            let error = ((a * a + b * b) / 2.0).sqrt();
            near(&[score.record["value"].as_f64().unwrap()], &[error], 1e-12);
            let chart = json!({"what": "chart", "name": "measured_predicted"});
            let chart = asked(results, join, chart).unwrap().record;
            let points = &chart["panels"][0]["series"][0];
            assert_eq!(points["names"], json!(["a", "b"]));
            near(&numbers(&points["y"]), &expected, 1e-12);
        }
    }
    for (join, expected) in [
        (
            json!({"op": "average_scans", "method": "median"}),
            "name their column with `by`",
        ),
        (
            json!({"op": "average_scans", "by": "tree"}),
            "no metadata column `tree`",
        ),
        (
            json!({"op": "average_scans", "aggregate": {}}),
            "unknown field `aggregate`",
        ),
    ] {
        let error = asked(&named, json!([join]), json!({"what": "best"})).unwrap_err();
        assert!(error.contains(expected), "{error}");
    }

    // Two of the three scans vote for `yes` on a and for `no` on b. Both leaves are `no`.
    let mut votes = scans([0.0, 1.0, 1.0, 0.0, 1.0, 0.0]);
    votes.run.task = Task::Classification;
    votes.samples.targets[0].classes = Some(vec!["no".into(), "yes".into()]);
    let selection = votes.selection.as_mut().unwrap();
    selection.score = "cv.accuracy".into();
    selection.objective = Some(MetricObjective::Maximize);
    let votes = joined([votes]);
    let join = json!([{"op": "average_scans", "by": "leaf", "method": "vote"}]);
    let lines = asked(&votes, join.clone(), json!({"what": "predictions"})).unwrap();
    assert_eq!(cells(&lines, "predicted"), ["yes", "no"]);
    for (vocabulary, title) in [("nirs", "CV accuracy"), ("ml", "CV score")] {
        let report = json!({"what": "report", "vocabulary": vocabulary});
        let report = asked(&votes, join.clone(), report).unwrap();
        near(&column(&report, title), &[0.5], 1e-12);
    }
}

/// The results say the folds of a run. A file with these folds gives the same run.
#[test]
fn a_fold_file_made_from_the_folds_of_a_run_gives_the_same_run() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    let fit = |split: Value| {
        let model = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
        let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [split, model]});
        let record = json!({"dataset": data, "pipeline": recipe, "random_state": 3});
        trained("run:folds", record)
    };
    let first = fit(json!({"split": "kfold", "n_splits": 3, "shuffle": true}));
    let folds = first.store().folds.iter();
    let folds = folds.map(|fold| json!({"train": *fold.learned, "val": *fold.predicted}));
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("folds.json");
    std::fs::write(&file, Value::from_iter(folds).to_string()).unwrap();
    let again = fit(json!({"split": file}));
    let read = |run: &Run| {
        let lines = run.lines(json!({})).into_iter();
        let lines = lines.map(|line| {
            let fields = ["partition", "fold", "places", "predicted"];
            fields.map(|name| line[name].clone())
        });
        (lines.collect::<Vec<_>>(), run.score("cv.rmse"))
    };
    assert_eq!(first.store().folds.len(), 3);
    assert_eq!(read(&again), read(&first));
}

#[test]
fn each_refitted_model_predicts_by_its_id() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ridge = |alpha: f64| json!({"model": {"class": RIDGE, "params": {"alpha": alpha}}});
    let models = [0.1, 9.0, 1e6].map(ridge);
    let recipe = json!({
        "schema": "dag-ml.pipeline-dsl.v1", "refit": {"top_k": 2},
        "dsl": [{"class": SCALE}, {"_or_": models}],
    });
    let run = trained("run:refits", json!({"dataset": data(), "pipeline": recipe}));
    let store = run.store();
    let selection = store.selection.as_ref().unwrap();
    assert_eq!(selection.refits.len(), 2);
    let variant = |model: &Trained| model.place().unwrap().0.as_str().to_owned();
    for (at, model) in (0..).zip(&store.models) {
        let found = run.0.model(Some(&model.id));
        if selection.refits.iter().any(|refit| refit.model == at) {
            let found = found.unwrap();
            assert_eq!(variant(&found), *model.variant);
        } else {
            assert!(found.unwrap_err().contains("has no refit"));
        }
    }
    let best = &store.models[selection.chosen.unwrap() as usize];
    assert_eq!(variant(&run.0.model(None).unwrap()), *best.variant);
    let absent = run.0.model(Some("absent")).unwrap_err();
    assert!(absent.contains("no model of this result"), "{absent}");
}

#[test]
fn a_model_named_by_its_id_needs_no_ranking_between_runs() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut other = data();
    other["dataset"]["y"]["values"][0] = json!(1000.0);
    let first = trained("run:first", record(ridges(), &data())).0;
    let second = trained("run:second", record(ridges(), &other)).0;
    let both = RunOutput {
        runs: [first.runs.clone(), second.runs.clone()].concat(),
        stores: [first.stores.clone(), second.stores.clone()].concat(),
        ..RunOutput::default()
    };
    let error = both.model(None).unwrap_err();
    assert!(error.contains("do not compare"), "{error}");
    for one in [first, second] {
        let chosen = one.stores[0].selection.as_ref().unwrap().chosen.unwrap();
        let id = &one.stores[0].models[chosen as usize].id;
        // The same fitted model, and not a copy.
        let (found, own) = (both.model(Some(id)).unwrap(), one.model(None).unwrap());
        assert!(Arc::ptr_eq(
            found.package().unwrap(),
            own.package().unwrap()
        ));
    }
}
