//! A retrain in mode transfer keeps the fitted transformers and selectors of a saved
//! model and fits only the model. The expected values of the scenario data come from
//! scikit-learn (`conformance/tools/derive_composition_scenarios.py`).
use nirs4all::n4a::*;
use nirs4all::n4a_owner_native::*;
use nirs4all::request;
use serde_json::{json, Value};
use std::collections::BTreeMap;

#[path = "../src/test_fixture.rs"]
#[allow(dead_code)]
mod test_fixture;

fn library() -> std::path::PathBuf {
    std::env::var_os("N4M_LIBRARY_PATH")
        .expect("exact Methods library")
        .into()
}

fn members(container: &OwnedN4a) -> BTreeMap<String, Vec<u8>> {
    let members = container.manifest().members.iter();
    let bytes = |path: &str| container.member(path).unwrap().bytes.to_vec();
    members.map(|m| (m.path.clone(), bytes(&m.path))).collect()
}

macro_rules! scenario {
    ($path:literal) => {
        serde_json::from_str::<Value>(include_str!(concat!(
            "../../../../conformance/scenarios/",
            $path
        )))
        .unwrap()
    };
}

fn numbers(value: &Value) -> Vec<f64> {
    serde_json::from_value(value.clone()).unwrap()
}

/// Rows of `partition`; three declared folds serve a training with folds.
fn record(data: &Value, partition: &str) -> Value {
    let ids = data["sample_ids"].as_array().unwrap();
    let (rows, train) = (ids.len(), partition == "train");
    let y = data["y"].as_array();
    let folds = (0..rows).map(|row| train.then(|| format!("fold:{}", row % 3)));
    json!({
        "schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids,
        "fold_ids": folds.collect::<Vec<_>>(),
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "transfer",
            "sample_ids": ids, "task_type": "regression", "groups": null,
            "sources": [{"name": "spectra", "sample_ids": ids, "representation_id": "signal_1d",
                "axes": ["sample", "wavelength"], "feature_names": null,
                "axis_units": {}, "axis_coordinates": {},
                "array": {"dtype": "float64", "values": data["x"],
                    "shape": [rows, data["x"][0].as_array().unwrap().len()]}}],
            "target_names": if y.is_some() { json!(["y"]) } else { json!([]) },
            "y": y.map(|y| json!({"dtype": "float64", "shape": [rows, 1],
                "values": y.iter().map(|y| [y]).collect::<Vec<_>>()})),
            "partitions": {"dtype": "<U7", "shape": [rows], "values": vec![partition; rows]}
        }
    })
}

fn first_rows(data: &Value, rows: usize) -> Value {
    let cut = |key: &str| json!(data[key].as_array().unwrap()[..rows]);
    json!({"sample_ids": cut("sample_ids"), "x": cut("x"), "y": cut("y")})
}

fn labels(mut record: Value, labels: &[i64]) -> Value {
    record["dataset"]["task_type"] = json!("classification");
    let values: Vec<_> = labels.iter().map(|label| [label]).collect();
    record["dataset"]["y"] =
        json!({"dtype": "int64", "shape": [labels.len(), 1], "values": values});
    record
}

fn old() -> Value {
    record(&scenario!("data/composition_plain_12x3.json"), "train")
}
fn new() -> Value {
    record(&scenario!("data/composition_transfer_8x3.json"), "train")
}

fn scale() -> Value {
    json!({"class": "n4m:preprocessing.scaling.standard_scale"})
}
fn ridge(alpha: f64) -> Value {
    let params = json!({"alpha": alpha, "scale_x": false});
    json!({"model": {"class": "n4m:models.regularized.ridge", "params": params}})
}
fn logistic() -> Value {
    json!({"model": {"class": "n4m:models.classification.pls_logistic", "params": {"n_components": 1}}})
}

fn runtime<T>(run: impl FnOnce(NativeRuntime<'_>) -> T) -> T {
    let (library, sha) = (
        library(),
        std::env::var("N4M_EXPECTED_LIBRARY_SHA256").unwrap(),
    );
    run(NativeRuntime {
        library: &library,
        expected_sha256: &sha,
    })
}

struct Trained {
    container: OwnedN4a,
    outcome: std::sync::Arc<dag_ml_core::TrainingOutcome>,
}

fn train(steps: Value, record: &Value) -> Trained {
    let request = test_fixture::request(json!({"dataset": record, "pipeline": steps}));
    let run = nirs4all::pipeline_workflow::run(&request, "spectra", &library(), "run:first");
    let model = run.unwrap().model(None).unwrap();
    Trained {
        container: recipe_archive(&model, N4aMemoryBudget::default()).unwrap(),
        outcome: model.outcome.unwrap(),
    }
}

/// The first model of the scenarios: a scaler and a ridge on 12 rows.
fn first() -> OwnedN4a {
    train(json!([scale(), ridge(1.0)]), &old()).container
}

fn retrain(
    source: &OwnedN4a,
    record: &Value,
    mode: &str,
    new_model: Option<Value>,
) -> Result<Again, String> {
    let budget = N4aMemoryBudget::default();
    let new_model = new_model.map(|step| step.to_string());
    let mode = RetrainMode::parse(mode, new_model.as_deref(), budget).map_err(|e| e.to_string())?;
    runtime(|runtime| {
        let request = NativeRetrainRequest {
            random_state: None,
            mode,
            record: &test_fixture::dataset(record),
            runtime,
            run_id: "run:again",
            container_id: "again",
            memory_budget: budget,
        };
        let made = retrain_n4a_native(source, request).map_err(|e| e.to_string())?;
        Ok(Again {
            warnings: made.warnings.clone(),
            has_folds: made.run.is_some(),
            container: made.file().map_err(|e| e.to_string())?,
        })
    })
}

/// A model trained again, with its file.
struct Again {
    container: OwnedN4a,
    warnings: Vec<String>,
    has_folds: bool,
}

fn transfer(source: &OwnedN4a, record: &Value) -> Again {
    retrain(source, record, "transfer", None).unwrap()
}

fn refusal(source: &OwnedN4a, record: &Value, new_model: Option<Value>) -> String {
    let made = retrain(source, record, "transfer", new_model);
    made.err().expect("this transfer must be refused")
}

/// The replay of the three query rows.
fn predict(container: &OwnedN4a, dtype: &str) -> Value {
    let mut query = record(&scenario!("data/composition.query.json"), "predict");
    query["dataset"]["sources"][0]["array"]["dtype"] = json!(dtype);
    let query = test_fixture::dataset(&query);
    runtime(|runtime| {
        let action = NativeActionRequest {
            entrypoint: "predict-external",
            record: &query,
            source_id: "spectra",
            partition: "predict",
            request_id: "request:transfer",
            run_id: "run:predict",
            memory_budget: N4aMemoryBudget::default(),
            runtime,
        };
        let predicted = predict_n4a_model(container, action).unwrap();
        predicted.replay_json().unwrap()
    })
}

/// Predictions of q0, q1 and q2.
fn values(container: &OwnedN4a) -> Vec<f64> {
    values_of(&predict(container, "float64"))
}

fn values_of(replay: &Value) -> Vec<f64> {
    let output = &replay["outputs"][0];
    // A fit without folds answers with one block, not with a list.
    let block = output
        .get("prediction")
        .unwrap_or(&output["predictions"][0]);
    let ids: Vec<String> = serde_json::from_value(block["sample_ids"].clone()).unwrap();
    let mut rows: Vec<_> = ids.into_iter().zip(0..).collect();
    rows.sort();
    let value = |row: usize| block["values"][row][0].as_f64().unwrap();
    rows.into_iter().map(|(_, row)| value(row)).collect()
}

fn assert_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len());
    let same = actual
        .iter()
        .zip(expected)
        .all(|(a, b)| (a - b).abs() <= 1e-9);
    assert!(same, "{actual:?} != {expected:?}");
}

fn anchor(anchor: &Value) -> Vec<f64> {
    ["q0", "q1", "q2"]
        .map(|id| anchor[id].as_f64().unwrap())
        .to_vec()
}

#[test]
fn a_transfer_keeps_the_scaler_and_fits_the_ridge() {
    let expected = scenario!("anchors/host.transfer.frozen.json");
    let (frozen, again) = (
        &expected["replay"],
        &expected["other_replays"]["scaler_fitted_again"],
    );
    let source = train(json!([scale(), ridge(1.0)]), &old());
    let states = |container: &OwnedN4a| {
        let members = members(container).into_iter();
        let states = members.filter(|(path, _)| path.ends_with(".bin"));
        states.map(|(_, bytes)| bytes).collect::<Vec<_>>()
    };
    let given = states(&source.container);
    let holds = |container: &OwnedN4a| {
        let held = states(container);
        given.iter().filter(|state| held.contains(state)).count()
    };
    let source_bytes = copy_n4a_bytes(&source.container);
    assert_eq!(holds(&source.container), 2);

    let moved = transfer(&source.container, &new());
    assert_close(&values(&moved.container), &anchor(frozen));
    // The bytes of the scaler are kept, those of the ridge are not.
    assert_eq!(holds(&moved.container), 1);
    assert_eq!(copy_n4a_bytes(&source.container), source_bytes);
    // One fit without folds: no score, nothing to calibrate from.
    assert!(!moved.has_folds && moved.warnings.is_empty());
    let entrypoints = &moved.container.manifest().entrypoints;
    assert_eq!(entrypoints.len(), 1);
    assert_eq!(entrypoints[0].id, "predict-external");

    // A full retrain fits the scaler again, on the first file and on the new one.
    for file in [&source.container, &moved.container] {
        let full = retrain(file, &new(), "full", None).unwrap();
        assert_close(&values(&full.container), &anchor(again));
        assert_eq!(holds(&full.container), 0);
        assert_eq!(full.has_folds, std::ptr::eq(file, &source.container));
    }
    // A transfer of the new file still keeps the first scaler.
    let back = transfer(&moved.container, &old());
    assert_close(&values(&back.container), &values(&source.container));
    assert_eq!(holds(&back.container), 2);
}

#[test]
fn a_new_model_replaces_the_stored_one() {
    let expected = scenario!("anchors/host.transfer.new_model.json");
    let made = retrain(&first(), &new(), "transfer", Some(ridge(9.0))).unwrap();
    assert_close(&values(&made.container), &anchor(&expected["replay"]));
}

#[test]
fn a_transfer_fits_the_selected_configuration_on_the_training_rows() {
    let expected = anchor(&scenario!("anchors/host.transfer.frozen.json")["replay"]);
    let mut choice = ridge(7.0);
    choice["model"]["params"]["alpha"] = json!({"_or_": [900.0, 1.0, 50.0]});
    let source = train(json!([scale(), choice]), &old());
    assert_ne!(
        source.outcome.selected_variant_id,
        source.outcome.effective_plan.variants[0].variant_id
    );
    let moved = transfer(&source.container, &new());
    assert_close(&values(&moved.container), &expected);

    // Repetitions of one plant do not change a fit without folds.
    let mut plants = new();
    plants["origin_ids"] = json!(["a", "a", "b", "b", "c", "c", "d", "d"]);
    plants["fold_ids"] = json!(vec![Value::Null; 8]);
    assert_close(&values(&transfer(&first(), &plants).container), &expected);
    // The numbers count, not their type.
    let mut single = new();
    single["dataset"]["sources"][0]["array"]["dtype"] = json!("float32");
    let made = predict(&transfer(&first(), &single).container, "float32");
    assert_close(&values_of(&made), &expected);

    let data = scenario!("data/composition_transfer_8x3.json");
    let mut with_test = new();
    let part = |row| if row < 5 { "train" } else { "test" };
    with_test["fold_ids"] = plants["fold_ids"].clone();
    with_test["dataset"]["partitions"]["values"] = (0..8).map(part).collect();
    let partial = transfer(&first(), &with_test);
    let only = transfer(&first(), &record(&first_rows(&data, 5), "train"));
    assert_eq!(values(&partial.container), values(&only.container));
    assert!(partial.warnings.is_empty(), "{:?}", partial.warnings);
    assert!(only.warnings.is_empty());

    let one = refusal(&first(), &record(&first_rows(&data, 1), "train"), None);
    assert!(one.contains("training needs two samples"), "{one}");
}

/// The splitter of a recipe cuts folds for the scores. The final model of the run and a
/// transfer learn from every training row.
#[test]
fn a_transfer_learns_from_the_rows_of_the_final_model() {
    let mut data = old();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    let split =
        json!({"split": {"class": "n4m:splitters.kennard_stone", "params": {"test_size": 0.25}}});
    let source = train(json!([split, scale(), ridge(1.0)]), &data).container;
    let made = transfer(&source, &data);
    assert_close(&values(&made.container), &values(&source));
    let plain = train(json!([scale(), ridge(1.0)]), &old()).container;
    assert_close(&values(&made.container), &values(&plain));
    assert!(made.warnings.is_empty(), "{:?}", made.warnings);
}

/// On the rows of the training, a transfer must give the first model again: the
/// filters and the augmenters run as they did, on the rows they are given.
#[test]
fn filters_augmenters_and_selectors_give_the_same_model_on_the_same_rows() {
    let noise = json!({"class": "n4m:augmentation.noise.gaussian_noise", "params": {"sigma": 0.1}});
    let noise = json!({"sample_augmentation": {"transformers": [noise], "random_state": 3}});
    let params = json!({"method": "zscore", "threshold": 2.0});
    let outlier = json!({"exclude": {"class": "n4m:filters.y_outlier", "params": params}});
    let params = json!({"top_k": 2, "n_components": 2});
    let select = json!({"class": "n4m:selection.variable_select", "params": params});

    let mut rows = old();
    rows["dataset"]["y"]["values"][4][0] = json!(400.0);
    let plain = train(json!([scale(), ridge(1.0)]), &rows);
    let plain = values(&plain.container);
    for steps in [
        json!([outlier, scale(), ridge(1.0)]),
        json!([scale(), outlier, ridge(1.0)]),
        json!([noise, scale(), ridge(1.0)]),
        json!([scale(), noise, select, ridge(1.0)]),
    ] {
        let source = train(steps, &rows).container;
        let expected = values(&source);
        assert_ne!(expected, plain);
        assert_close(&values(&transfer(&source, &rows).container), &expected);
        // On other rows, the same steps run again without a refusal.
        assert_ne!(values(&transfer(&source, &new()).container), expected);
    }
}

#[test]
fn a_classifier_keeps_its_probabilities() {
    let source = train(
        json!([scale(), logistic()]),
        &labels(old(), &[0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1]),
    );
    let probabilities = |container: &OwnedN4a| {
        predict(container, "float64")["classification_probabilities"].clone()
    };
    let same = labels(old(), &[0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1]);
    let expected = probabilities(&source.container);
    let actual = probabilities(&transfer(&source.container, &same).container);
    assert_eq!(expected[0]["values"], actual[0]["values"]);
    // The new rows give the classes, here three, also after a regressor.
    let three = labels(new(), &[0, 1, 2, 0, 1, 2, 0, 1]);
    let after_classes = transfer(&source.container, &three).container;
    let made = retrain(&first(), &three, "transfer", Some(logistic())).unwrap();
    for container in [&after_classes, &made.container] {
        let block = &probabilities(container)[0];
        assert_eq!(block["class_labels"], json!([0.0, 1.0, 2.0]));
        for row in block["values"].as_array().unwrap() {
            assert_close(&[numbers(row).iter().sum()], &[1.0]);
        }
    }
}

/// The file alone gives the names back: after a training with folds, after a transfer
/// and after a training without folds, which has no output binding.
#[test]
fn a_model_of_text_classes_gives_the_names_back() {
    let text = |mut record: Value, codes: &[usize], names: &[&str]| {
        let values: Vec<_> = codes.iter().map(|code| [names[*code]]).collect();
        record["dataset"]["task_type"] = json!("classification");
        record["dataset"]["y"] =
            json!({"dtype": "<U8", "shape": [codes.len(), 1], "values": values});
        record
    };
    let answer = |container: &OwnedN4a| {
        let mut query = record(&scenario!("data/composition.query.json"), "predict");
        query["dataset"]["task_type"] = json!("classification");
        let query = test_fixture::dataset(&query);
        let predicted = runtime(|runtime| {
            let action = NativeActionRequest {
                entrypoint: "predict-external",
                record: &query,
                source_id: "spectra",
                partition: "predict",
                request_id: "request:text",
                run_id: "run:predict",
                memory_budget: N4aMemoryBudget::default(),
                runtime,
            };
            predict_n4a_model(container, action).unwrap()
        });
        (
            predicted.class_labels.clone(),
            predicted.replay_json().unwrap(),
        )
    };
    let steps = || json!([scale(), logistic()]);
    let codes = [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1];
    let names = ["Avoine", "bl\u{e9}"];
    let numbers = train(steps(), &labels(old(), &codes.map(|code| code as i64)));
    let (none, expected) = answer(&numbers.container);
    assert!(none.concat().is_empty());
    let source = train(steps(), &text(old(), &codes, &names));
    let (found, replay) = answer(&source.container);
    assert_eq!(found, [names]);
    assert_eq!(values_of(&replay), values_of(&expected));
    let probabilities =
        |replay: &Value| replay["classification_probabilities"][0]["values"].clone();
    assert_eq!(probabilities(&replay), probabilities(&expected));

    // The new rows give the classes and their names.
    let three = text(
        new(),
        &[0, 1, 2, 0, 1, 2, 0, 1],
        &["orge", "riz", "\u{e9}peautre"],
    );
    let moved = transfer(&source.container, &three).container;
    let (found, _) = answer(&moved);
    assert_eq!(found, [["orge", "riz", "\u{e9}peautre"]]);
    // The moved model has no folds: a full retrain reads its recipe and new names.
    let again = retrain(&moved, &text(old(), &codes, &names), "full", None).unwrap();
    assert!(!again.has_folds);
    let (found, replay) = answer(&again.container);
    assert_eq!(found, [names]);
    assert_eq!(values_of(&replay), values_of(&expected));
    // Integer classes after a model of names: the numbers are the classes again.
    let made = retrain(
        &moved,
        &labels(old(), &codes.map(|c| c as i64)),
        "full",
        None,
    )
    .unwrap();
    assert!(answer(&made.container).0.concat().is_empty());
}

#[test]
fn what_a_transfer_cannot_do_is_refused() {
    let source = first();
    let narrow = record(&scenario!("data/composition_transfer_8x2.json"), "train");
    const BANDS: &str = "the source `spectra` has 2 columns and the training data has 3";
    assert!(refusal(&source, &narrow, None).contains(BANDS));
    let bands = |mut record: Value, bands: [f64; 3]| {
        record["dataset"]["sources"][0]["axis_units"] = json!({"wavelength": "nm"});
        record["dataset"]["sources"][0]["axis_coordinates"] = json!({"wavelength": bands});
        record
    };
    let steps = json!([scale(), ridge(1.0)]);
    let named = train(steps, &bands(old(), [1100.0, 1200.0, 1300.0])).container;
    transfer(&named, &bands(new(), [1100.0, 1200.0, 1300.0]));
    let other = refusal(&named, &bands(new(), [1500.0, 1600.0, 1700.0]), None);
    assert!(
        other.contains("the new data does not match the fitted estimator")
            && other.contains("lacks 3 band(s) of the training data: 1100, 1200, 1300"),
        "{other}"
    );

    let classes = labels(new(), &[0, 1, 0, 1, 0, 1, 1, 0]);
    let found = refusal(&source, &classes, None);
    assert!(
        found.contains("learns numbers, and the dataset declares a classification"),
        "{found}"
    );
    const STEP: &str = "new_model must be one model with fixed parameters";
    let mut choice = ridge(1.0);
    choice["model"]["params"]["alpha"] = json!({"_or_": [1.0, 9.0]});
    for (step, reason) in [
        (scale(), "cannot be used as a Model step"),
        (json!([ridge(1.0)]), STEP),
        (json!({"_or_": [ridge(1.0), ridge(9.0)]}), STEP),
        (choice, STEP),
    ] {
        let found = refusal(&source, &new(), Some(step));
        assert!(found.contains(reason), "{found}");
    }
    for (mode, step, reason) in [
        ("finetune", None, "mode must be full, model or transfer"),
        ("full", Some(ridge(9.0)), "new_model needs mode transfer"),
    ] {
        let message = retrain(&source, &new(), mode, step).err().unwrap();
        assert!(message.contains(reason), "{message}");
    }
}
