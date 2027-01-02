//! Numbers by hand: every score is computed again here from the rows beside it.
use super::*;
use crate::test_fixture::dense_training_record;
use crate::test_results::{numbers, score_of, Run};

pub(crate) const RIDGE: &str = "n4m:models.regularized.ridge";
pub(crate) const SCALE: &str = "n4m:preprocessing.scaling.standard_scale";
pub(crate) const TEST: [usize; 3] = [2, 5, 11];

/// Twelve rows, nine for training in three folds and three for the test.
pub(crate) fn data() -> Value {
    let mut data = dense_training_record();
    for row in TEST {
        data["dataset"]["partitions"]["values"][row] = json!("test");
    }
    data
}

pub(crate) fn ridges() -> Value {
    json!([{"class": SCALE}, {"model": {"class": RIDGE, "params": {"alpha": {"_or_": [0.1, 100.0]}}}}])
}

/// The fold of each training row is the rest of its place by three.
pub(crate) fn folds() -> Value {
    let row = |i: usize| (!TEST.contains(&i)).then_some(i % 3);
    let fold = |fold: usize| {
        let ids = |own: bool| (0..12).filter(move |i| row(*i).is_some_and(|f| (f == fold) == own));
        let name = |i| format!("s{i}");
        json!({"fold_id": format!("f{fold}"), "train_sample_ids": ids(false).map(name).collect::<Vec<_>>(),
            "validation_sample_ids": ids(true).map(name).collect::<Vec<_>>()})
    };
    json!([fold(0), fold(1), fold(2)])
}

pub(crate) fn run(dsl: Value, data: &Value) -> Run {
    run_with(dsl, data, json!({}))
}

/// A run with more fields beside its recipe.
pub(crate) fn run_with(dsl: Value, data: &Value, extra: Value) -> Run {
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
    let mut record = json!({"dataset": data, "pipeline": recipe, "folds": folds()});
    for (name, value) in extra.as_object().unwrap() {
        record[name] = value.clone();
    }
    crate::test_results::run(&record, "spectra", library.as_ref(), "run:result-test").unwrap()
}

pub(crate) fn rmse(line: &Value) -> f64 {
    let (measured, predicted) = (numbers(&line["measured"]), numbers(&line["predicted"]));
    let squares = measured
        .iter()
        .zip(&predicted)
        .map(|(t, p)| (t - p).powi(2));
    (squares.sum::<f64>() / measured.len() as f64).sqrt()
}

fn places(line: &Value) -> Vec<usize> {
    serde_json::from_value(line["places"].clone()).unwrap()
}

/// The place of the model that the run chose.
fn chosen(run: &Run) -> usize {
    run.store().selection.as_ref().unwrap().chosen.unwrap() as usize
}

#[test]
fn every_fit_predicts_the_samples_of_its_fold_and_partition() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let y = numbers(&data["dataset"]["y"]["values"]);
    let ridge = |alpha: f64| json!({"model": {"class": RIDGE, "params": {"alpha": alpha}}});
    // Two values of a parameter, then two recipes.
    for dsl in [ridges(), json!([{"_or_": [ridge(0.1), ridge(100.0)]}])] {
        let run = run_with(dsl, &data, json!({"keep_predictions": "all"}));
        let fits = run.lines(json!({})).into_iter();
        let fits = fits.filter(|line| {
            let fold = line["fold"].as_str().unwrap();
            fold == "refit" || fold.starts_with('f') && fold != "folds"
        });
        let fits = fits.collect::<Vec<_>>();
        for line in &fits {
            let partition = line["partition"].as_str().unwrap();
            let fold = line["fold"].as_str().unwrap();
            let expected = (0..12).filter(|row| match partition {
                "test" => TEST.contains(row),
                _ if TEST.contains(row) => false,
                "cv" => fold == format!("f{}", row % 3),
                "train" => fold != format!("f{}", row % 3),
                other => panic!("{other}"),
            });
            // The samples are in the order of the dataset.
            let found = places(line);
            assert_eq!(found, expected.collect::<Vec<_>>(), "{partition} {fold}");
            let ids = found.iter().map(|row| json!(format!("s{row}")));
            assert_eq!(line["sample_ids"], ids.collect::<Value>());
            for (row, measured) in found.iter().zip(numbers(&line["measured"])) {
                assert_eq!(measured, y[*row]);
            }
        }
        // Each variant: three folds on three partitions. The selected one also has a refit, which
        // predicts the training and the test rows.
        assert_eq!(fits.len(), 9 + 9 + 2);
    }
}

/// The scores of each name, from the predictions of the folds.
#[test]
fn every_score_is_the_one_of_its_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let run = run_with(ridges(), &data(), json!({"keep_predictions": "all"}));
    let store = run.store();
    assert_eq!(store.models.len(), 2);
    let close = |model: u32, name: &str, expected: f64| {
        let found = score_of(store, model, name).unwrap();
        assert!(
            (found - expected).abs() < 1e-12,
            "{model} {name}: {found} != {expected}"
        );
    };
    let mut pooled = Vec::new();
    for (at, model) in store.models.iter().enumerate() {
        let at = at as u32;
        for partition in ["cv", "test", "train"] {
            let own = |fold: &str| {
                run.line(json!({"model": model.id, "partition": partition, "fold": fold}))
            };
            let folds = ["f0", "f1", "f2"].map(|fold| rmse(&own(fold)));
            close(
                at,
                &format!("{partition}_mean.rmse"),
                folds.iter().sum::<f64>() / 3.0,
            );
            close(
                at,
                &format!("{partition}_min.rmse"),
                folds.iter().copied().fold(f64::MAX, f64::min),
            );
            close(
                at,
                &format!("{partition}_max.rmse"),
                folds.iter().copied().fold(0.0, f64::max),
            );
        }
        // All the validation rows together are not the mean of the scores of the folds.
        let together = rmse(&run.line(json!({"model": model.id, "fold": "folds"})));
        close(at, "cv.rmse", together);
        pooled.push(together);
        // The mean of the predictions of the three folds on the test rows.
        let folds = ["f0", "f1", "f2"].map(|fold| {
            numbers(
                &run.line(json!({"model": model.id, "partition": "test", "fold": fold}))
                    ["predicted"],
            )
        });
        let mean = (0..3).map(|row| folds.iter().map(|fold| fold[row]).sum::<f64>() / 3.0);
        let average = run.line(json!({"model": model.id, "partition": "test", "fold": "average"}));
        for (found, expected) in numbers(&average["predicted"]).iter().zip(mean) {
            assert!((found - expected).abs() < 1e-12);
        }
        close(at, "test_average.rmse", rmse(&average));
    }
    // The smallest error of the validation rows chooses, and only that model has a refit.
    let chosen = chosen(&run);
    assert!(pooled[chosen] < pooled[1 - chosen]);
    let selection = store.selection.as_ref().unwrap();
    assert_eq!(selection.score, "cv.rmse");
    let ranked = selection.ranked.iter().map(|one| one.model as usize);
    assert_eq!(ranked.collect::<Vec<_>>(), [chosen, 1 - chosen]);
    let refit = run.line(json!({"fold": "refit", "partition": "test"}));
    assert_eq!(refit["model"], *store.models[chosen].id);
    close(chosen as u32, "test.rmse", rmse(&refit));
    let other = score_of(store, 1 - chosen as u32, "test.rmse").unwrap_err();
    assert!(other.contains("refit"), "{other}");
}

/// The run keeps the scores of what it does not keep.
#[test]
fn the_option_says_which_predictions_stay() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let of = |kept: &str| run_with(ridges(), &data(), json!({"keep_predictions": kept}));
    let (all, usual, scores) = (of("all"), of("default"), of("scores"));
    let count = |run: &Run, partition: &str, fold: &str| {
        run.lines(json!({"partition": partition, "fold": fold}))
            .len()
    };
    assert_eq!(count(&all, "train", "f0"), 2);
    assert_eq!(count(&usual, "train", "f0"), 0);
    assert_eq!(count(&usual, "train", "refit"), 1);
    for partition in ["cv", "test"] {
        assert_eq!(count(&usual, partition, "f0"), 2);
    }
    assert!(scores
        .lines(json!({"fold": "f0"}))
        .iter()
        .all(|line| { line["model"] == *scores.store().models[chosen(&scores)].id }));
    for name in ["cv.rmse", "cv_mean.rmse", "train_mean.rmse", "test.rmse"] {
        for model in 0..2 {
            let expected = score_of(all.store(), model, name);
            assert_eq!(
                score_of(usual.store(), model, name).ok(),
                expected.clone().ok()
            );
            assert_eq!(score_of(scores.store(), model, name).ok(), expected.ok());
        }
    }
}

/// The average of one fold is that fold.
#[test]
fn a_run_of_one_fold_without_a_refit_has_the_test_score_of_its_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    let ids = |rows: &[usize]| rows.iter().map(|row| format!("s{row}")).collect::<Vec<_>>();
    let fold = json!({"fold_id": "f0", "train_sample_ids": ids(&[0, 1, 3, 4, 6]),
        "validation_sample_ids": ids(&[7, 8, 9, 10])});
    let dsl = json!([{"model": {"class": RIDGE, "params": {"alpha": 0.1}}}]);
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl, "refit": false});
    let record = json!({"dataset": data(), "pipeline": recipe, "folds": [fold]});
    let run = crate::test_results::run(&record, "spectra", library.as_ref(), "run:one-fold");
    let run = run.unwrap();
    let tested = rmse(&run.line(json!({"fold": "f0", "partition": "test"})));
    for name in ["test_mean.rmse", "test_average.rmse"] {
        let found = score_of(run.store(), 0, name).unwrap();
        assert!((found - tested).abs() < 1e-12, "{name}");
    }
    assert!(score_of(run.store(), 0, "test.rmse")
        .unwrap_err()
        .contains("refit"));
}

#[test]
fn a_run_says_its_random_state_who_set_it_and_the_seed_of_each_step() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let noise =
        json!({"class": "n4m:augmentation.noise.gaussian_noise", "params": {"sigma": 0.01}});
    let steps = json!([{"sample_augmentation": {"transformers": [noise], "count": 1}},
        {"model": {"class": RIDGE, "params": {"alpha": 0.1}}}]);
    let given = json!({"root_seed": 17, "pipeline": steps});
    // One notice counts the copies, and one gives the random state that Core has set.
    for (dsl, seed, set_by, notices) in [(steps, 91, "core", 2), (given, 17, "user", 1)] {
        let run = run(dsl, &data());
        let store = run.store();
        let state = &store.run.random_state;
        assert_eq!(state["seed"], seed);
        assert_eq!(state["set_by"], set_by);
        assert_eq!(store.run.notices.len(), notices, "{:?}", store.run.notices);
        assert_eq!(store.models[0].steps[0].seed, seed);
        // The stored model has the same entry.
        let campaign = &run.package().unwrap().effective_plan.campaign;
        for (name, value) in campaign.metadata["random_state"].as_object().unwrap() {
            assert_eq!(state[name], *value);
        }
        assert_eq!(campaign.root_seed, Some(seed));
    }
}

#[test]
fn a_generated_fold_has_the_same_name_from_every_splitter() {
    for (name, shown) in [
        ("fold:split:campaign:0", "fold0"),
        ("fold:split:campaign:0.inner.fold1", "fold0.inner.fold1"),
        ("fold0.inner.fold1", "fold0.inner.fold1"),
        ("fold:declared:site A", "site A"),
        ("site A", "site A"),
    ] {
        assert_eq!(fold_name(name), shown);
    }
}

/// Parallel steps stand in brackets, and a step that is copied for each view comes once.
#[test]
fn the_steps_of_a_model_show_what_is_parallel() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let snv = json!({"class": "n4m:preprocessing.scatter.snv"});
    let msc = json!({"class": "n4m:preprocessing.scatter.msc"});
    let detrend = json!({"class": "n4m:preprocessing.baselines.detrend"});
    let scale = json!({"class": SCALE});
    let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
    let views =
        |views: Value, action: &str| json!({"feature_augmentation": views, "action": action});
    let sides = |one: Value, other: Value| json!({"branch": {"a": one, "b": other}});
    let joined = json!({"merge": "features"});
    for (dsl, expected) in [
        (json!([snv, scale, ridge]), "snv>standard_scale"),
        (json!([ridge]), ""),
        (
            json!([{"y_processing": scale}, snv, ridge]),
            "y:standard_scale>snv",
        ),
        (
            json!([detrend, views(json!([snv, msc]), "add"), scale, ridge]),
            "detrend>[passthrough | snv | msc]>standard_scale",
        ),
        (
            json!([views(json!([snv, [msc, detrend]]), "replace"), scale, ridge]),
            "[snv | msc>detrend]>standard_scale",
        ),
        (
            json!([{"concat_transform": [snv, [msc, detrend]]}, scale, ridge]),
            "[snv | msc>detrend]>standard_scale",
        ),
        (
            json!([
                detrend,
                sides(
                    json!([snv, scale]),
                    json!([msc, views(json!([snv]), "add"), scale])
                ),
                joined,
                scale,
                ridge
            ]),
            "detrend>[snv>standard_scale | msc>[passthrough | snv]>standard_scale]>standard_scale",
        ),
        // Two steps that the recipe writes stay two.
        (
            json!([
                sides(json!([snv, scale]), json!([msc, scale])),
                joined,
                ridge
            ]),
            "[snv>standard_scale | msc>standard_scale]",
        ),
        (
            json!([sides(json!([snv, ridge]), json!([msc, ridge])), {"merge": "predictions"}, ridge]),
            "[snv>ridge | msc>ridge]",
        ),
        (
            json!([sides(json!([snv, ridge]), json!([msc, ridge])), {"merge": "predictions", "include_original": true}, ridge]),
            "[snv>ridge | msc>ridge | passthrough]",
        ),
    ] {
        let record = run(dsl.clone(), &data());
        let models = record.store().models.iter();
        let found = models.map(|model| model.preprocessings.as_str());
        let found = found.collect::<BTreeSet<_>>();
        assert!(found.contains(expected), "{dsl}: {found:?}");
    }
}

/// The dataset has the samples a to d, the predictions come as d, b, a, c, and the probabilities
/// in the order c, a, d, b with the class 7 first.
#[test]
fn the_probabilities_follow_their_sample_and_their_class() {
    let ids = |names: &[&str]| -> Vec<SampleId> {
        names
            .iter()
            .map(|name| SampleId::new(*name).unwrap())
            .collect()
    };
    let block = json!({"producer_node": "model", "partition": "test", "fold_id": null,
        "sample_ids": ["c", "a", "d", "b"], "class_labels": [7.0, 3.0],
        "values": [[0.9, 0.1], [0.1, 0.9], [0.4, 0.6], [0.2, 0.8]], "point_is_class_label": true});
    let block: ClassificationProbabilityBlock = serde_json::from_value(block).unwrap();
    let mut rows = RowPlaces {
        known: [("a", 0), ("b", 1), ("c", 2), ("d", 3)].into(),
        lists: HashMap::new(),
    };
    let classes = Classes(vec![vec![3.0, 7.0]]);
    let predicted = ids(&["d", "b", "a", "c"]);
    let order = rows.of((Partition::Test, None), &predicted).unwrap();
    assert_eq!(
        order.places.iter().copied().collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    let found = classes
        .probabilities(0, &block, &order, &predicted)
        .unwrap();
    assert_eq!(found.classes.iter().copied().collect::<Vec<_>>(), [1, 0]);
    let expected = Matrix::from(vec![
        vec![0.1, 0.9],
        vec![0.2, 0.8],
        vec![0.9, 0.1],
        vec![0.4, 0.6],
    ]);
    assert_eq!(found.values, expected);
    assert_eq!(
        most_probable(&found)
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>(),
        [0.0, 0.0, 1.0, 0.0]
    );
    let other = ids(&["d", "b", "a", "e"]);
    let error = classes
        .probabilities(0, &block, &order, &other)
        .unwrap_err();
    assert!(error.contains("`e`"), "{error}");
}

/// Six listed folds hold out each row twice. They are draws, unless the list numbers its two
/// cross-validations.
#[test]
fn listed_folds_are_repetitions_when_the_list_says_so() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    for repetition in [None, Some(1)] {
        let (mut listed, second) = (folds(), folds());
        for (at, fold) in second.as_array().unwrap().iter().enumerate() {
            let mut fold = fold.clone();
            fold["fold_id"] = json!(format!("g{at}"));
            if let Some(repetition) = repetition {
                fold["metadata"] = json!({"repetition": repetition});
            }
            listed.as_array_mut().unwrap().push(fold);
        }
        let run = run_with(ridges(), &data(), json!({"folds": listed}));
        let found = run.store().folds.iter().map(|fold| fold.cv_repetition);
        let second = repetition.unwrap_or_default();
        assert_eq!(Vec::from_iter(found), [0, 0, 0, second, second, second]);
    }
}

/// A dataset of the shared scenarios, with a recipe.
fn run_scenario(data: &str, dsl: Value) -> Run {
    let path = format!("../../../conformance/scenarios/data/{data}.json");
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    let data: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
    let record = json!({"dataset": data, "pipeline": recipe});
    crate::test_results::run(&record, "spectra", library.as_ref(), "run:scenario").unwrap()
}

/// These fields of the only model.
fn fields(run: &Run, names: &[&str]) -> Vec<Value> {
    let model = run.ask(
        json!([{"op": "get", "models": [0]}]),
        json!({"what": "models"}),
    );
    let model = &model.unwrap().record["models"][0];
    names.iter().map(|name| model[name].clone()).collect()
}

fn pls() -> Value {
    json!({"model": {"class": "n4m:models.pls.pls_regression", "params": {"n_components": 2, "solver": "nipals", "scale_x": true, "scale_y": true}}})
}

/// The dataset has 36 training rows, and its folds learn 27, 26 and 19 of them. The rows that the two filters flag are in
/// `anchors/native.exclude.any.json` and `anchors/native.exclude.all.json`.
#[test]
fn a_fit_counts_the_rows_that_it_read_and_those_that_exclude_took_out() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let filters = json!([
        {"class": "n4m:filters.y_outlier", "params": {"method": "zscore", "threshold": 1.5}},
        {"class": "n4m:filters.high_leverage", "params": {"method": "pca", "n_components": 3, "threshold_multiplier": 1.1}}]);
    for (mode, folds, refit) in [("any", [9, 10, 6], 12), ("all", [3, 2, 1], 3)] {
        let step = json!({"exclude": filters, "mode": mode});
        let run = run_scenario("native_spectra_40x28", json!([step, pls()]));
        let found = fields(&run, &["n_train", "n_excluded"]);
        assert_eq!(found, [json!(36 - refit), json!(refit)], "{mode}");
        let fits = run.store().fits.iter().filter(|fit| fit.fold.is_some());
        let found = Vec::from_iter(fits.map(|fit| (fit.n_learned, fit.n_excluded)));
        let learned = [27, 26, 19].into_iter().zip(folds);
        let expected = learned.map(|(rows, taken)| (rows - taken, taken));
        assert_eq!(found, Vec::from_iter(expected), "{mode}");
    }
}

/// Three of the twelve training rows are in the partition `val`, and decide alone.
#[test]
fn the_rows_of_the_validation_partition_name_the_score_that_chooses() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let run = run_scenario("native_dense_14x3.validation", json!([pls()]));
    let found = fields(&run, &["n_train", "n_excluded", "selected_by"]);
    assert_eq!(found, [json!(9), json!(0), json!("validation.rmse")]);
    let selection = run.store().selection.as_ref().unwrap();
    assert_eq!(selection.score, "validation.rmse");
    assert_eq!(selection.ranked[0].value, run.score("validation.rmse"));
}
