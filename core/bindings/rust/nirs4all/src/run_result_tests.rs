//! Numbers by hand: every score is computed again here from the rows beside it.
use super::*;
use crate::test_fixture::dense_training_record;

const RIDGE: &str = "n4m:models.regularized.ridge";
pub(crate) const SCALE: &str = "n4m:preprocessing.scaling.standard_scale";
pub(crate) const TEST: [usize; 3] = [2, 5, 11];

/// Twelve rows, nine for training in three folds and three for the test.
pub(crate) fn data() -> Value {
    let mut data = dense_training_record();
    for row in 0..12 {
        if TEST.contains(&row) {
            data["dataset"]["partitions"]["values"][row] = json!("test");
        }
    }
    data
}

pub(crate) fn ridges() -> Value {
    json!([{"class": SCALE}, {"model": {"class": RIDGE, "params": {"alpha": {"_or_": [0.1, 100.0]}}}}])
}

pub(crate) fn run(dsl: Value, data: &Value) -> Value {
    run_as("run:result-test", dsl, data)
}

pub(crate) fn run_as(run_id: &str, dsl: Value, data: &Value) -> Value {
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
    let row = |i: usize| (!TEST.contains(&i)).then_some(i % 3);
    let fold = |fold: usize| {
        let ids = |own: bool| (0..12).filter(move |i| row(*i).is_some_and(|f| (f == fold) == own));
        let name = |i| format!("s{i}");
        json!({"fold_id": format!("f{fold}"), "train_sample_ids": ids(false).map(name).collect::<Vec<_>>(),
            "validation_sample_ids": ids(true).map(name).collect::<Vec<_>>()})
    };
    let record = json!({"dataset": data, "pipeline": recipe, "folds": [fold(0), fold(1), fold(2)]});
    crate::pipeline_workflow::run(&record, "spectra", library.as_ref(), run_id).unwrap()
}

/// The stored rows with these values.
fn rows(results: &Value, wanted: Value) -> Vec<Value> {
    let rows = results["predictions"].as_array().unwrap().iter();
    let wanted = wanted.as_object().unwrap();
    let found = rows.filter(|row| wanted.iter().all(|(name, value)| row[name] == *value));
    found.cloned().collect()
}

pub(crate) fn numbers(value: &Value) -> Vec<f64> {
    serde_json::from_value(value.clone()).unwrap()
}

pub(crate) fn rmse(row: &Value) -> f64 {
    let (truth, predicted) = (numbers(&row["y_true"]), numbers(&row["y_pred"]));
    let squares = truth.iter().zip(&predicted).map(|(t, p)| (t - p).powi(2));
    (squares.sum::<f64>() / truth.len() as f64).sqrt()
}

/// Write the three files of the owner's format, which checks every row, and read them.
pub(crate) fn stored(results: &Value) -> Value {
    let view = NativeResultsView {
        manifest: results["manifest"].clone(),
        score_set: results["score_set"].clone(),
        predictions: serde_json::from_value(results["predictions"].clone()).unwrap(),
    };
    let folder = tempfile::tempdir().unwrap();
    dag_ml_results::write_native_results(
        folder.path(),
        view.manifest.clone(),
        view.score_set.clone(),
        view.predictions.clone(),
    )
    .unwrap();
    let read = dag_ml_results::read_native_results(folder.path()).unwrap();
    assert_eq!(read, view);
    serde_json::to_value(read).unwrap()
}

#[test]
fn every_row_holds_the_samples_of_its_fold_and_partition_and_their_score() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let y = numbers(&data["dataset"]["y"]["values"]);
    let record = run(ridges(), &data);
    let results = stored(&record["results"]);
    let all = rows(&results, json!({}));
    let mut seen = BTreeSet::new();
    for row in &all {
        let partition = row["partition"].as_str().unwrap();
        let fold = row["fold_id"].as_str().unwrap();
        let samples = numbers(&row["sample_indices"]);
        let expected = (0..12).filter(|row| match partition {
            "test" => TEST.contains(row),
            _ if TEST.contains(row) => false,
            "val" => !fold.starts_with('f') || fold == format!("f{}", row % 3),
            _ => fold == "final" || !fold.starts_with('f') || fold != format!("f{}", row % 3),
        });
        // The samples are in the order of the dataset.
        let found = samples.iter().map(|s| *s as usize).collect::<Vec<_>>();
        assert_eq!(found, expected.collect::<Vec<_>>(), "{partition} {fold}");
        let ids = found.iter().map(|row| json!(format!("s{row}")));
        assert_eq!(row["sample_ids"], ids.collect::<Value>());
        for (sample, truth) in samples.iter().zip(numbers(&row["y_true"])) {
            assert_eq!(truth, y[*sample as usize]);
        }
        let score = row["scores"][partition]["rmse"].as_f64().unwrap();
        assert!((score - rmse(row)).abs() < 1e-12, "{partition} {fold}");
        assert_eq!(row[format!("{partition}_score")], json!(score));
        seen.insert((
            row["variant_id"].to_string(),
            partition.to_owned(),
            fold.to_owned(),
        ));
    }
    // The selected variant: 3 folds, 2 averages and the refit, on 3 partitions without a
    // validation of the refit. The other one has no refit.
    assert_eq!((all.len(), seen.len()), (17 + 15, 17 + 15));
    for row in all.iter().filter(|row| row["fold_id"] != "final") {
        for partition in ["train", "val"] {
            let score = &row["scores"][partition]["rmse"];
            assert!(score.is_number(), "{partition}: {row}");
        }
    }
    // The average on the validation rows is the rows of the folds.
    let selected =
        json!({"variant_id": results["manifest"]["selected_variant_id"], "partition": "val"});
    let joined = |folds: fn(&str) -> bool| {
        let rows = rows(&results, selected.clone()).into_iter();
        let rows = rows.filter(|row| folds(row["fold_id"].as_str().unwrap()));
        rows.flat_map(|row| {
            let samples = numbers(&row["sample_indices"])
                .into_iter()
                .map(|v| v as usize);
            samples.zip(numbers(&row["y_pred"])).collect::<Vec<_>>()
        })
        .collect::<BTreeMap<_, _>>()
    };
    assert_eq!(joined(|fold| fold == "avg"), joined(|fold| fold.len() == 2));
    // The refitted model shows the CV score that selected it, and no validation row.
    let refit = rows(&results, json!({"fold_id": "final"}));
    let average = &rows(
        &results,
        json!({"fold_id": "avg", "partition": "val",
        "variant_id": results["manifest"]["selected_variant_id"]}),
    )[0];
    assert_eq!(refit.len(), 2);
    assert!(refit
        .iter()
        .all(|row| row["val_score"] == average["val_score"]));
    assert_eq!(refit[0]["model_name"], "ridge");
    let models = results["manifest"]["run"]["models"].as_object().unwrap();
    assert!(models
        .values()
        .all(|model| model["steps"][0]["operator"] == SCALE));
}

/// The average of one fold is that fold, so its test score is the one of the rows beside it.
/// The best model of a run without a refit reads this score.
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
    let record =
        crate::pipeline_workflow::run(&record, "spectra", library.as_ref(), "run:one-fold")
            .unwrap();
    let results = stored(&record["results"]);
    let tested = rmse(&rows(&results, json!({"fold_id": "f0", "partition": "test"}))[0]);
    let held = rows(&results, json!({"partition": "val"}));
    assert!(!held.is_empty());
    for row in held {
        assert_eq!(row["test_score"], json!(tested), "{}", row["fold_id"]);
        assert_eq!(row["scores"]["test"]["rmse"], json!(tested));
    }
}

/// The labels are in the order a to d, and the probabilities in the order d to a with the class 7
/// first.
#[test]
fn the_probabilities_follow_their_sample_and_their_class() {
    let block = |order: [&str; 4]| -> PredictionBlock {
        let block = json!({"producer_node": "model", "partition": "test", "fold_id": null,
            "sample_ids": order, "values": [[3.0], [3.0], [7.0], [3.0]], "target_names": ["y"]});
        serde_json::from_value(block).unwrap()
    };
    let probabilities = json!({"producer_node": "model", "partition": "test", "fold_id": null,
        "sample_ids": ["d", "c", "b", "a"], "class_labels": [7.0, 3.0],
        "values": [[0.4, 0.6], [0.9, 0.1], [0.2, 0.8], [0.1, 0.9]], "point_is_class_label": true});
    let probabilities = serde_json::from_value(probabilities).unwrap();
    assert!(same_samples(&probabilities, &block(["a", "b", "c", "d"])));
    assert!(!same_samples(&probabilities, &block(["a", "b", "c", "e"])));
    let classes = Classes {
        values: vec![3.0, 7.0],
        trained: 2,
        soft: BTreeSet::new(),
    };
    let columns = |samples: &[&str]| {
        let samples = samples.iter().map(|id| id.to_string());
        classes.columns(&probabilities, &samples.collect::<Vec<_>>())
    };
    let expected = [0.9, 0.1, 0.8, 0.2, 0.1, 0.9, 0.6, 0.4];
    assert_eq!(columns(&["a", "b", "c", "d"]), expected);
    assert_eq!(columns(&["b", "d"]), [0.8, 0.2, 0.6, 0.4]);
}

/// Two outputs of one node, on the same samples and the same fold.
#[test]
fn the_probabilities_are_those_of_their_output() {
    let block = |port: &str| -> PredictionBlock {
        let block = json!({"producer_node": "model", "producer_port": port, "partition": "test",
            "fold_id": "f0", "sample_ids": ["a"], "values": [[1.0]], "target_names": ["y"]});
        serde_json::from_value(block).unwrap()
    };
    let probabilities = |(port, first): (&str, f64)| -> ClassificationProbabilityBlock {
        let block = json!({"producer_node": "model", "producer_port": port, "partition": "test",
            "fold_id": "f0", "sample_ids": ["a"], "class_labels": [0.0, 1.0],
            "values": [[first, 1.0 - first]], "point_is_class_label": true});
        serde_json::from_value(block).unwrap()
    };
    let variant = VariantValidationPredictions {
        variant_id: VariantId::new("v").unwrap(),
        variant_label: None,
        predictions: Vec::new(),
        regression_targets: Vec::new(),
        unscored: vec![block("one"), block("two")],
        classification_probabilities: [("one", 0.1), ("two", 0.9)].map(probabilities).to_vec(),
        oof_average: None,
        oof_averages: Vec::new(),
    };
    let found = variant.unscored.iter();
    let found = found.map(|block| probabilities_of(&variant, block).unwrap().values[0][0]);
    assert_eq!(found.collect::<Vec<_>>(), [0.1, 0.9]);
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
        let record = run(dsl, &data());
        let state = &record["results"]["manifest"]["run"];
        assert_eq!(state["random_state"]["seed"], seed);
        assert_eq!(state["random_state"]["set_by"], set_by);
        assert_eq!(state["notices"].as_array().unwrap().len(), notices);
        let row = &rows(&record["results"], json!({"fold_id": "final"}))[0];
        let model = row["score_links"]["train"]["report"]["producer_node"].as_str();
        let model = &state["models"][model.unwrap()];
        assert_eq!(model["steps"][0]["seed"], seed);
        // The stored model has the same entry.
        let campaign = &record["package"]["effective_plan"]["campaign"];
        assert_eq!(campaign["metadata"]["random_state"], state["random_state"]);
        assert_eq!(campaign["root_seed"], seed);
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
        assert_eq!(shown_name(name), shown);
    }
}

/// Parallel steps stand in brackets, and a step that is copied for each view comes once.
#[test]
fn the_steps_of_a_row_show_what_is_parallel() {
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
        let query = json!({"name": "query"});
        let rows = crate::results_read::read_results(&record["results"], &query).unwrap();
        let found = rows
            .iter()
            .map(|row| row["preprocessings"].as_str().unwrap());
        let found = found.collect::<BTreeSet<_>>();
        assert!(found.contains(expected), "{dsl}: {found:?}");
    }
}
