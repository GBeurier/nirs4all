//! The fitted models of the folds: they predict the test rows of the run as its results do.
use crate::model_contents::{parts, Contents};
use crate::n4a::OwnedN4a;
use crate::open_model::OpenModel;
use crate::open_results::OpenResults;
use crate::run_store::tests::{data, folds, ridges, RIDGE, SCALE, TEST};
use crate::test_fixture::request;
use crate::test_results::Run;
use serde_json::{json, Value};
use std::sync::Arc;

const SNV: &str = "n4m:preprocessing.scatter.snv";
const PLS: &str = "n4m:models.pls.pls_regression";
const LDA: &str = "n4m:models.classification.pls_lda";

fn ridge(alpha: f64) -> Value {
    json!({"model": {"class": RIDGE, "params": {"alpha": alpha}}})
}

fn pls(n_components: u32) -> Value {
    json!({"model": {"class": PLS, "params": {"n_components": n_components}}})
}

fn library() -> std::path::PathBuf {
    std::env::var("NIRS4ALL_METHODS_LIB").unwrap().into()
}

/// A run that keeps the models of its folds. `extra` has more fields beside the recipe.
fn kept(dsl: Value, data: &Value, extra: Value) -> Result<(Run, OpenResults), String> {
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
    let mut record =
        json!({"dataset": data, "pipeline": recipe, "folds": folds(), "keep_models": "all"});
    for (name, value) in extra.as_object().unwrap() {
        match value.is_null() {
            true => record.as_object_mut().unwrap().shift_remove(name),
            false => record
                .as_object_mut()
                .unwrap()
                .insert(name.clone(), value.clone()),
        };
    }
    let run = crate::test_results::run(&record, "spectra", &library(), "run:kept");
    let run = run.map_err(|error| error.to_string())?;
    let results = OpenResults::of_run(run.0.clone());
    Ok((run, results))
}

/// The test rows of `data` alone, without their measured values.
pub(crate) fn test_rows(data: &Value) -> Value {
    let take = |list: &mut Value| {
        let own = TEST.iter().map(|row| list[*row].clone());
        *list = own.collect();
    };
    let mut rows = data.clone();
    take(&mut rows["origin_ids"]);
    take(&mut rows["fold_ids"]);
    let dataset = &mut rows["dataset"];
    take(&mut dataset["sample_ids"]);
    for source in dataset["sources"].as_array_mut().unwrap() {
        take(&mut source["sample_ids"]);
        take(&mut source["array"]["values"]);
        source["array"]["shape"][0] = json!(TEST.len());
    }
    let metadata = dataset.get_mut("metadata").and_then(Value::as_object_mut);
    metadata
        .into_iter()
        .flatten()
        .for_each(|(_, cells)| take(cells));
    dataset["y"] = Value::Null;
    dataset["partitions"] =
        json!({"dtype": "<U7", "shape": [3], "values": ["predict", "predict", "predict"]});
    rows
}

fn answer(model: &OpenModel, rows: &Value, predictor: Option<&str>) -> Result<Value, String> {
    let request = request(json!({"dataset": rows, "predictor": predictor}));
    let answer = model.predict(request, &library(), "run:new");
    answer.map_err(|error| error.to_string())
}

/// `model` predicts the test rows of `run` as the results say of its candidate, for each fold and
/// for their means.
fn same_as_the_results(run: &Run, id: &str, model: &OpenModel, rows: &Value) {
    let lines = run.lines(json!({"partition": "test", "model": id}));
    // The folds, the refit, their mean, and the weighted one: one fold has no weight.
    let folds = run.store().folds.len();
    let refits = run.store().fits.iter().any(|fit| fit.fold.is_none());
    let count = folds + usize::from(refits) + 1 + usize::from(folds > 1);
    assert_eq!(lines.len(), count, "{lines:#?}");
    for line in lines {
        let fold = line["fold"].as_str().unwrap();
        let found = answer(model, rows, Some(fold)).unwrap_or_else(|why| panic!("{fold}: {why}"));
        assert_eq!(found["sample_ids"], line["sample_ids"]);
        let as_text = |cells: &Value| {
            let cells = cells.as_array().unwrap().iter();
            // A class is a name in the results, and can be a number in the answer.
            let text = |cell: &Value| cell.as_str().map_or_else(|| cell.to_string(), String::from);
            cells.map(text).collect::<Vec<_>>()
        };
        match line["probabilities"].is_null() {
            true => assert_eq!(found["y_pred"], line["predicted"], "{fold}"),
            false => {
                assert_eq!(
                    as_text(&found["y_pred"]),
                    as_text(&line["predicted"]),
                    "{fold}"
                );
                let names = as_text(&found["class_names"]);
                let own = as_text(&line["probabilities"]["classes"]);
                for (given, wanted) in found["y_proba"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .zip(line["probabilities"]["values"].as_array().unwrap())
                {
                    for (at, name) in names.iter().enumerate() {
                        // The results have no column for a class that no fold learned.
                        let place = own.iter().position(|one| one == name);
                        let wanted = place.map_or(0.0, |place| wanted[place].as_f64().unwrap());
                        assert_eq!(given[at].as_f64().unwrap(), wanted, "{fold}: {name}");
                    }
                }
            }
        }
    }
}

fn two_targets() -> Value {
    let mut data = data();
    let y = data["dataset"]["y"]["values"].as_array().unwrap().iter();
    let y = y.enumerate().map(|(row, y)| {
        let y = y.as_f64().unwrap();
        json!([y, (row * row) as f64 - y])
    });
    data["dataset"]["y"] =
        json!({"dtype": "float64", "shape": [12, 2], "values": y.collect::<Vec<_>>()});
    data["dataset"]["target_names"] = json!(["a", "b"]);
    data
}

fn two_sources() -> Value {
    let mut data = data();
    let mut second = data["dataset"]["sources"][0].clone();
    second["name"] = json!("other");
    for (row, cells) in second["array"]["values"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        cells[0] = json!((row * row) as f64 * 0.1);
    }
    let sources = data["dataset"]["sources"].as_array_mut().unwrap();
    sources.push(second);
    data
}

/// Every fold learns the three classes, except `high`, which is in the rows of one fold only.
fn text_classes() -> Value {
    let mut data = data();
    let class = |row: usize| match row {
        0 | 3 => "high",
        row if row < 7 => "low",
        _ => "middle",
    };
    data["dataset"]["task_type"] = json!("classification");
    data["dataset"]["target_names"] = json!(["class"]);
    data["dataset"]["y"] = json!({"dtype": "<U6", "shape": [12],
        "values": (0..12).map(class).collect::<Vec<_>>()});
    data
}

fn stack(merge: Value, last: Value) -> Value {
    json!([
        {"branch": {"snv": [{"class": SNV}, pls(2)], "scale": [{"class": SCALE}, ridge(0.5)]}},
        {"merge": merge},
        last,
    ])
}

#[test]
fn the_models_of_the_folds_predict_as_the_results_say() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let scaled = json!([{"y_processing": {"class": SCALE}}, {"class": SCALE}, pls(2)]);
    let features = json!([
        {"branch": {"snv": [{"class": SNV}], "scale": [{"class": SCALE}]}},
        {"merge": "features"},
        ridge(0.5),
    ]);
    let by_fold = json!({"predictions": "all", "test_aggregation": "weighted_mean"});
    let split = json!({"split": "kfold", "n_splits": 3, "shuffle": true, "n_repeats": 2});
    let steps = json!([{"class": SCALE}, ridge(0.5)]);
    let sources = json!([
        {"branch": {"by_source": true, "steps": steps}},
        {"merge": "predictions"},
        ridge(0.5),
    ]);
    let listed = json!({});
    let split_alone = json!({"folds": null, "random_state": 5});
    let one_fold = json!({"folds": [folds()[0]], "refit_scope": "holdout_train"});
    let lda = json!({"model": {"class": LDA, "params": {"n_components": 2}}});
    for (name, dsl, data, extra) in [
        ("scaled", scaled.clone(), data(), &listed),
        ("branch", features, data(), &listed),
        (
            "classes",
            json!([{"class": SNV}, lda]),
            text_classes(),
            &listed,
        ),
        (
            "repeated",
            json!([split, {"class": SCALE}, ridge(0.5)]),
            data(),
            &split_alone,
        ),
        ("two targets", scaled, two_targets(), &listed),
        (
            "stack",
            stack(json!("predictions"), ridge(0.5)),
            data(),
            &listed,
        ),
        (
            "stack of folds",
            stack(by_fold, ridge(0.5)),
            data(),
            &listed,
        ),
        ("sources", sources, two_sources(), &listed),
        ("choice", ridges(), data(), &listed),
        (
            "one fold",
            json!([{"class": SCALE}, ridge(0.5)]),
            data(),
            &one_fold,
        ),
    ] {
        let (run, results) =
            kept(dsl, &data, extra.clone()).unwrap_or_else(|why| panic!("{name}: {why}"));
        println!("{name}");
        let model = results.model(None).unwrap();
        let chosen = &run.store().models
            [run.store().selection.as_ref().unwrap().effective.unwrap() as usize];
        same_as_the_results(&run, &chosen.id, &model, &test_rows(&data));
        // The final model answers by default, and the run says what it keeps.
        let rows = test_rows(&data);
        let (usual, refit) = (
            answer(&model, &rows, None),
            answer(&model, &rows, Some("refit")),
        );
        assert_eq!(usual.unwrap()["y_pred"], refit.unwrap()["y_pred"]);
        assert_eq!(run.store().run.extra["keep_models"], "all");
    }
}

/// A model for each site, and a base of a stack alone.
#[test]
fn the_parts_of_a_run_answer_with_their_folds() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut sites = data();
    let site = |row: usize| ["north", "south"][usize::from(row / 3 % 2 == 1)];
    sites["dataset"]["metadata"] = json!({"site": (0..12).map(site).collect::<Vec<_>>()});
    let steps = json!([{"class": SCALE}, ridge(0.5)]);
    let dsl = json!([{"branch": {"by_metadata": "site", "steps": steps}}, {"merge": "concat"}]);
    let (_, results) = kept(dsl, &sites, json!({})).unwrap();
    let (model, rows) = (results.model(None).unwrap(), test_rows(&sites));
    let folds = ["f0", "f1", "f2"].map(|fold| answer(&model, &rows, Some(fold)).unwrap());
    let mean = answer(&model, &rows, Some("average")).unwrap();
    for row in 0..3 {
        let values = folds.iter().map(|one| one["y_pred"][row].as_f64().unwrap());
        assert!((values.sum::<f64>() / 3.0 - mean["y_pred"][row].as_f64().unwrap()).abs() < 1e-12);
    }

    let (run, results) = kept(stack(json!("predictions"), ridge(0.5)), &data(), json!({})).unwrap();
    let rows = test_rows(&data());
    let models = &run.store().models;
    let bases = models
        .iter()
        .filter(|model| model.role == dag_ml_results::store::ModelRole::Input);
    let bases = bases.collect::<Vec<_>>();
    assert_eq!(bases.len(), 2);
    for base in &bases {
        let model = results.model(Some(&base.id)).unwrap();
        same_as_the_results(&run, &base.id, &model, &rows);
    }

    // The mean of the two branches, in each fold.
    let mut dsl = stack(json!("mean"), Value::Null);
    dsl.as_array_mut().unwrap().pop();
    let (_, results) = kept(dsl, &data(), json!({})).unwrap();
    let model = results.model(None).unwrap();
    for fold in ["f0", "f1", "f2", "average"] {
        let found = answer(&model, &rows, Some(fold)).unwrap();
        let of = |base: &dag_ml_results::store::Model| {
            let wanted = json!({"partition": "test", "fold": fold, "model": base.id});
            crate::test_results::numbers(&run.line(wanted)["predicted"])
        };
        let (first, second) = (of(bases[0]), of(bases[1]));
        for (row, value) in crate::test_results::numbers(&found["y_pred"])
            .iter()
            .enumerate()
        {
            assert!(
                (value - (first[row] + second[row]) / 2.0).abs() < 1e-12,
                "{fold}"
            );
        }
    }
}

/// Without a refit, the models of the folds are all that the run has.
#[test]
fn a_run_without_a_refit_predicts_with_its_folds() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": ridges(), "refit": false});
    let (run, results) = kept(ridges(), &data, json!({"pipeline": recipe})).unwrap();
    let (model, rows) = (results.model(None).unwrap(), test_rows(&data));
    let chosen = run.store().selection.as_ref().unwrap().effective.unwrap();
    same_as_the_results(&run, &run.store().models[chosen as usize].id, &model, &rows);
    let (usual, mean) = (
        answer(&model, &rows, None).unwrap(),
        answer(&model, &rows, Some("average")).unwrap(),
    );
    assert_eq!(usual["y_pred"], mean["y_pred"]);
    assert_eq!(usual["predictor"], "average");
    assert!(
        usual["warnings"]
            .to_string()
            .contains("this run has no refit"),
        "{usual}"
    );
    assert!(!mean["warnings"].to_string().contains("no refit"));
    let asked = request(json!({"dataset": rows, "predictor": "weighted_average"}));
    let table = model.predictions(asked, &library(), "run:new").unwrap();
    assert_eq!(
        table.results().stores[0].run.extra["predictor"],
        "weighted_average"
    );
    // The table of these rows names it, and so does a question on the rows of the run.
    let question = json!({"ask": {"what": "predictions"}});
    let of_rows = table.ask(&serde_json::from_value(question).unwrap());
    let question = json!({"ask": {"what": "predictions", "predictor": "weighted_average", "partition": "test"}});
    let of_run = results.ask(&serde_json::from_value(question).unwrap());
    for found in [of_rows.unwrap(), of_run.unwrap()] {
        assert_eq!(found.record["predictor"], "weighted_average");
        let cells = crate::native_workspace::runs::tests::cells(&found, "predictor");
        assert!(!cells.is_empty() && cells.iter().all(|cell| cell == "weighted_average"));
    }
    let refused = |answer: Result<Value, String>, text: &str| {
        let error = answer.unwrap_err();
        assert!(error.contains(text), "{error}");
    };
    refused(
        answer(&model, &rows, Some("refit")),
        "run the recipe with `refit: true`",
    );
    let transform = model.transform(request(json!({"dataset": rows})), &library(), "run:steps");
    refused(
        transform.map_err(|error| error.to_string()),
        "`transform` needs the model fitted on all the training rows",
    );
    let archive =
        |contents: Value| model.archive(&serde_json::from_value(contents).unwrap(), Vec::new());
    refused(
        archive(json!("model")).map(|_| Value::Null),
        "add the part `folds` to `contents`",
    );

    // Its folder and its file predict too.
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("run");
    results.save(&path).unwrap();
    let read = OpenResults::open(&path).unwrap();
    let whole = archive(json!("all")).unwrap();
    for other in [read.model(None).unwrap(), opened(whole)] {
        assert_eq!(
            answer(&other, &rows, None).unwrap()["y_pred"],
            usual["y_pred"]
        );
    }
}

fn opened(file: OwnedN4a) -> OpenModel {
    OpenModel::of_file(Arc::new(file), None, "model.n4a").unwrap()
}

/// The states of the folds in a file.
fn fold_states(file: &OwnedN4a) -> usize {
    let model = crate::n4a_owner_native::recipe_record(file).unwrap();
    let states = &model.package().unwrap().execution_bundle.refit_artifacts;
    states
        .iter()
        .filter(|state| state.fold_id.is_some())
        .count()
}

#[test]
fn a_file_has_the_models_of_the_folds_when_the_user_asks_for_them() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (data, dsl) = (data(), json!([{"class": SCALE}, pls(2)]));
    let (run, results) = kept(dsl.clone(), &data, json!({})).unwrap();
    let (model, rows) = (results.model(None).unwrap(), test_rows(&data));
    let archive = |model: &OpenModel, contents: Value| {
        let contents = serde_json::from_value::<Contents>(contents).unwrap();
        model.archive(&contents, Vec::new()).unwrap()
    };
    let small = archive(&model, json!("model"));
    assert_eq!(fold_states(&small), 0);
    let error = answer(&opened(small), &rows, Some("average")).unwrap_err();
    assert!(
        error.contains("write `keep_models=\"all\"` in `run`"),
        "{error}"
    );

    let whole = archive(&model, json!(["model", "folds"]));
    assert!(parts(&whole).unwrap().contains_key("folds"));
    // The scaler and the model of three folds.
    assert_eq!(fold_states(&whole), 6);
    for name in data["dataset"]["sample_ids"].as_array().unwrap() {
        let name = format!("\"{}\"", name.as_str().unwrap());
        for member in &whole.manifest().members {
            let bytes = whole.member(&member.path).unwrap().bytes;
            let found = bytes
                .windows(name.len())
                .any(|part| part == name.as_bytes());
            assert!(!found, "{} names {name}", member.path);
        }
    }
    let whole = opened(whole);
    let chosen = run.store().selection.as_ref().unwrap().effective.unwrap();
    same_as_the_results(&run, &run.store().models[chosen as usize].id, &whole, &rows);
    // A file that is written again leaves them out by default too.
    assert_eq!(fold_states(&archive(&whole, json!("model"))), 0);

    // A run that does not keep them says what to write.
    let (_, results) = kept(dsl, &data, json!({"keep_models": "refits"})).unwrap();
    for asked in ["average", "weighted_average", "f0"] {
        let error = answer(&results.model(None).unwrap(), &rows, Some(asked)).unwrap_err();
        assert!(error.contains("`keep_models=\"all\"`"), "{error}");
    }
    let error = answer(&model, &rows, Some("f7")).unwrap_err();
    assert!(error.contains("Its folds are `f0`, `f1`, `f2`"), "{error}");
}

#[test]
fn each_refit_has_the_models_of_its_folds() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let recipe =
        json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": ridges(), "refit": {"top_k": 2}});
    let (run, results) = kept(ridges(), &data, json!({"pipeline": recipe})).unwrap();
    let refits = &run.store().selection.as_ref().unwrap().refits;
    assert_eq!(refits.len(), 2);
    for refit in refits {
        let id = &run.store().models[refit.model as usize].id;
        same_as_the_results(
            &run,
            id,
            &results.model(Some(id)).unwrap(),
            &test_rows(&data),
        );
    }
}

#[test]
fn a_run_that_has_no_fold_model_to_keep_is_refused() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let refused = |dsl: Value, extra: Value, text: &str| {
        let made = kept(dsl, &data(), extra).map(|(run, _)| run.store().folds.len());
        let error = made.expect_err(text);
        assert!(error.contains(text), "{error}");
    };
    refused(
        json!([{"class": SCALE}]),
        json!({"folds": null}),
        "the recipe has no model",
    );
    let names = json!({"prediction_names": ["risk"]});
    refused(json!([ridge(0.5)]), names, "leave `keep_models` out");
    refused(
        json!([ridge(0.5)]),
        json!({"keep_models": "some"}),
        "refits",
    );
}
