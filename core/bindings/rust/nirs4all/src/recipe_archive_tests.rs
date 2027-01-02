//! The `.n4a` of a recipe run: the same predictions as the run, with the models of Methods
//! and of a host.
use super::*;
use crate::methods::FacetMethodsReplayOutcome;
use crate::model_contents::Contents;
use crate::n4a::{N4aMemoryBudget, OwnedN4a};
use crate::n4a_owner_native::*;
use crate::native_workspace::runs::tests::cells;
use crate::open_model::{OpenModel, Retrained};
use crate::open_results::OpenResults;
use crate::run_output::RunOutput;
use crate::test_fixture::{dataset, request};
use crate::test_results::{numbers, Run};
use crate::trained::Trained;
use dag_ml_core::{ExecutionPlan, TrainingOutcome};
use dag_ml_results::store::ModelRole;
use dag_ml_results::table::Answer;

#[path = "recipe_archive_bands_tests.rs"]
mod bands;
#[path = "recipe_archive_series_tests.rs"]
mod series;
#[path = "recipe_archive_sources_tests.rs"]
mod sources;

type Rows = BTreeMap<String, Vec<f64>>;

fn sealed(model: &Trained) -> OwnedN4a {
    recipe_archive(model, N4aMemoryBudget::default()).unwrap()
}

fn outcome(model: &Trained) -> &TrainingOutcome {
    model.outcome.as_ref().unwrap()
}

/// The warnings of a full training, as one text.
fn told(output: &RunOutput) -> String {
    outcome(&output.runs[0].models[0]).warnings.join(" ")
}

fn runtime<T>(call: impl FnOnce(NativeRuntime<'_>) -> T) -> T {
    let sha = std::env::var("N4M_EXPECTED_LIBRARY_SHA256").unwrap();
    let library = library();
    call(NativeRuntime {
        library: &library,
        expected_sha256: &sha,
    })
}

/// The values of the training rows by sample, and the warnings.
fn replayed(archive: &OwnedN4a, data: &Value) -> Result<(Rows, Vec<String>), String> {
    let prediction = predicted(archive, data)?;
    let (block, warnings) = match prediction.replay {
        FacetMethodsReplayOutcome::Predictor(mut replay) => {
            (replay.outputs[0].predictions.remove(0), replay.warnings)
        }
        FacetMethodsReplayOutcome::InitialRefit(mut replay, _, warnings) => {
            (replay.outputs.remove(0).prediction, warnings)
        }
    };
    let ids = block.sample_ids.iter().map(ToString::to_string);
    Ok((ids.zip(block.values.to_rows()).collect(), warnings))
}

fn predicted(archive: &OwnedN4a, data: &Value) -> Result<ModelPrediction, String> {
    let stored = crate::n4a_owner_portable::read_stored_training(archive, Default::default());
    let stored = stored.map_err(|error| error.to_string())?;
    let prediction = runtime(|runtime| {
        let request = NativeActionRequest {
            entrypoint: "predict-external",
            record: &dataset(data),
            source_id: &stored.source_id,
            partition: "train",
            request_id: "request:recipe",
            run_id: "run:recipe",
            memory_budget: N4aMemoryBudget::default(),
            runtime,
        };
        predict_n4a_model(archive, request)
    });
    prediction.map_err(|error| error.to_string())
}

/// The training rows as new rows of the model in the session of the run.
fn in_memory(model: &Trained, data: &Value) -> Rows {
    let rows = request(json!({"sample_ids": data["dataset"]["sample_ids"],
        "x": data["dataset"]["sources"][0]["array"]["values"],
        "metadata": data["dataset"]["metadata"]}));
    let answer = crate::pipeline_workflow::predict(model, &rows, &library(), "dsl-replay");
    let answer = answer.unwrap();
    let block = &answer["outputs"][0]["predictions"][0];
    let ids: Vec<String> = serde_json::from_value(block["sample_ids"].clone()).unwrap();
    let values: Vec<Vec<f64>> = serde_json::from_value(block["values"].clone()).unwrap();
    ids.into_iter().zip(values).collect()
}

/// The predictions of the refitted model for its training rows, as the run gives them. A
/// stack and a residual model take there the out-of-fold predictions of their first models.
fn in_the_run(run: &Run) -> Rows {
    let store = run.store();
    let chosen = store.selection.as_ref().and_then(|own| own.effective);
    let model = &store.models[chosen.unwrap_or_default() as usize];
    let line = run.line(json!({"model": model.id, "partition": "train", "fold": "refit"}));
    let ids: Vec<String> = serde_json::from_value(line["sample_ids"].clone()).unwrap();
    let values = line["predicted"].as_array().unwrap().iter();
    let values = values.map(|value| match value {
        Value::Array(_) => numbers(value),
        value => vec![value.as_f64().unwrap()],
    });
    ids.into_iter().zip(values).collect()
}

/// A model trained again, with its file.
struct Again {
    container: OwnedN4a,
    source_id: String,
    warnings: Vec<String>,
    /// The results of a full training.
    run: Option<RunOutput>,
}

impl Again {
    fn of(made: NativeRetrained) -> Result<Self, NativeActionError> {
        Ok(Self {
            source_id: made.source_id.clone(),
            warnings: made.warnings.clone(),
            run: made.run.clone(),
            container: made.file()?,
        })
    }
}

fn again(archive: &OwnedN4a, data: &Value, mode: RetrainMode) -> Result<Again, String> {
    runtime(|runtime| {
        let request = NativeRetrainRequest {
            random_state: None,
            mode,
            record: &dataset(data),
            runtime,
            run_id: "run:again",
            container_id: "again",
            memory_budget: N4aMemoryBudget::default(),
        };
        let made = retrain_n4a_native(archive, request).and_then(Again::of);
        made.map_err(|error| error.to_string())
    })
}

/// Recipes of Methods alone, that every language reads.
#[test]
fn an_archive_predicts_and_retrains_as_the_run() {
    let mut data = data();
    let sites = (0..12).map(|i| ["A", "B"][i % 2]).collect::<Vec<_>>();
    data["dataset"]["metadata"] = json!({"site": sites});
    let model = json!({"model": ridge()});
    let recipes = [
        json!([SNV, {"model": {"class": PLS, "params": {"n_components": {"_or_": [1, 2]}}}}]),
        json!([{"branch": {"a": [SNV], "b": [SCALE]}}, {"merge": "features"}, model]),
        json!([{"branch": {"by_metadata": "site", "steps": [SCALE]}}, {"merge": "features"}, model]),
        json!([{"y_processing": SCALE}, model]),
        json!([{"branch": [[SNV, model], [SCALE, model]]}, {"merge": "predictions"}, model]),
        json!([{"residual": {"base": ridge(), "learner": ridge(), "gate": false}}]),
    ];
    for (index, steps) in recipes.into_iter().enumerate() {
        let record = run(steps.clone(), &data).unwrap_or_else(|e| panic!("{steps}: {e}"));
        let archive = sealed(&record);
        let (values, warnings) =
            replayed(&archive, &data).unwrap_or_else(|e| panic!("{steps}: {e}"));
        assert_eq!(values, in_memory(&record, &data), "{steps}");
        let first_models =
            steps[0].get("residual").is_some() || steps[1] == json!({"merge": "predictions"});
        if !first_models {
            assert_eq!(values, in_the_run(&record), "{steps}");
        }
        assert!(warnings.is_empty());

        if index % 2 == 1 {
            continue;
        }
        let made = again(&archive, &data, RetrainMode::Full);
        let made = made.unwrap_or_else(|e| panic!("{steps}: {e}"));
        assert_eq!(
            replayed(&made.container, &data).unwrap().0,
            values,
            "{steps}"
        );
    }
}

/// A full training on the same record gives the model of the run when the training changed the
/// record: rows left out, a target cut into classes, a task that the models decided.
#[test]
fn an_archive_reads_its_record_as_the_training_did() {
    let mut whole = data();
    let sites = (0..12).map(|i| ["A", "B"][i % 2]).collect::<Vec<_>>();
    whole["dataset"]["metadata"] = json!({"site": sites});
    let parts = (0..12).map(|i| ["train", "test"][usize::from(i % 5 == 0)]);
    whole["dataset"]["partitions"] =
        json!({"dtype": "<U5", "shape": [12], "values": parts.collect::<Vec<_>>()});
    for i in [0, 5, 10] {
        whole["fold_ids"][i] = Value::Null;
    }
    let model = json!({"model": ridge()});
    let by_site = json!([{"branch": {"by_metadata": "site", "steps": [SCALE]}}, {"merge": "features"}, model]);
    let mut no_site = whole.clone();
    no_site["dataset"]["metadata"]["site"][1] = Value::Null;
    no_site["dataset"]["metadata"]["site"][5] = json!("C");

    let split = json!({"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 3}}});
    let shape = &whole["dataset"]["y"]["shape"];
    let column = shape.as_array().unwrap().len() > 1;
    let cell = |value: Value| if column { json!([value]) } else { value };
    let mut no_target = whole.clone();
    no_target["fold_ids"] = json!(vec![Value::Null; 12]);
    let known = (0..12).map(|i| cell(json!(i != 2))).collect::<Vec<_>>();
    no_target["dataset"]["target_mask"] = json!({"dtype": "bool", "shape": shape, "values": known});

    let cut = json!({"y_processing": {"class": "n4m:preprocessing.resampling.range_discretizer", "params": {"edges": [5.5]}}});
    let classes = json!({"model": {"class": "n4m:models.classification.pls_lda", "params": {"n_components": 1}}});
    let bins = json!({"y_processing": {"class": "n4m:preprocessing.resampling.kbins_discretizer", "params": {"n_bins": 2}}});
    let halves = json!({"y_processing": "toy:lib.Cut"});
    let not_b = json!({"exclude": {"class": "toy:lib.Site", "params": {"drop": "B"}}});
    let mut counted = whole.clone();
    let numbers = (0..12)
        .map(|i| cell(json!((i * 7) % 12)))
        .collect::<Vec<_>>();
    counted["dataset"]["y"] = json!({"dtype": "int64", "shape": shape, "values": numbers});
    let mut undeclared = counted.clone();
    undeclared["dataset"]["task_type"] = Value::Null;

    let toy = toy("toy");
    for (steps, record, rows) in [
        (by_site, &no_site, &whole),
        (json!([not_b, model]), &whole, &whole),
        (json!([bins, classes]), &counted, &counted),
        (json!([halves, classes]), &counted, &counted),
        (json!([split, model]), &no_target, &whole),
        (json!([cut, classes]), &counted, &counted),
        (json!([SNV, model]), &undeclared, &undeclared),
    ] {
        let trained = with_toys(&[&toy], || run(steps.clone(), record));
        let archive = sealed(&trained.unwrap_or_else(|e| panic!("{steps}: {e}")));
        let made = with_toys(&[&toy], || again(&archive, record, RetrainMode::Full)).unwrap();
        // Without the host: the file has the points that it learned and the rows that it left out.
        let read = |file| {
            let answer = replayed(file, rows);
            answer.unwrap_or_else(|e| panic!("{steps}: {e}")).0
        };
        let values = read(&made.container);
        assert_eq!(values.len(), 9);
        assert_eq!(values, read(&archive), "{steps}");
        // One fit of the last model on the same rows.
        let transfer = RetrainMode::Transfer { new_model: None };
        let moved = with_toys(&[&toy], || again(&archive, record, transfer));
        assert_eq!(read(&moved.unwrap().container), values, "{steps}");
    }
}

#[test]
fn the_models_of_a_host_are_members_with_their_library() {
    let data = data();
    for steps in [
        json!([CENTER, {"model": {"class": LINE, "params": {"slope": {"_or_": [0.5, 1.0]}}}}]),
        json!([{"branch": {"a": [SNV], "b": [CENTER]}}, {"merge": "features"}, {"model": LINE}]),
        json!([{"y_processing": CENTER}, ridge()]),
    ] {
        let first = toy("toy");
        let record = hosted(&first, steps.clone(), &data, json!({})).unwrap();
        let archive = sealed(&record);
        let states = json!(record.package().unwrap().execution_bundle.refit_artifacts);
        let states = states.as_array().unwrap();
        let states = states
            .iter()
            .map(|state| &state["artifact"])
            .filter(|artifact| artifact["kind"] == "host_estimator")
            .collect::<Vec<_>>();
        assert!(!states.is_empty());
        for state in states {
            assert!(state["plugin"].as_str().unwrap().starts_with("toy:lib."));
            assert_eq!(state["plugin_version"], "toy-lib 1.4.0, own code a1");
            let members = &archive.manifest().members;
            assert!(members
                .iter()
                .any(|member| state["content_fingerprint"] == member.sha256));
        }
        // A new session of the language.
        let second = toy("toy");
        let (values, warnings) = with_toys(&[&second], || replayed(&archive, &data)).unwrap();
        assert_eq!(values, in_the_run(&record), "{steps}");
        assert!(warnings.is_empty() && calls(&second, "fit").is_empty());

        let made = with_toys(&[&second], || again(&archive, &data, RetrainMode::Full));
        let made = made.unwrap_or_else(|error| panic!("{steps}: {error}"));
        let retrained = with_toys(&[&second], || replayed(&made.container, &data));
        assert_eq!(retrained.unwrap().0, values, "{steps}");
        // The host sees the types of the recipe: `1.0` did not become `1`.
        assert!(!calls(&second, "fit").is_empty());
        let settings = |toy: &Toy| {
            let fits = calls(toy, "fit").into_iter();
            fits.map(|fit| fit["params"].to_string())
                .collect::<Vec<_>>()
        };
        assert_eq!(settings(&second), settings(&first), "{steps}");
    }
}

/// Each state of an archive, and whether a transfer keeps it.
type States = Vec<(bool, dag_ml_core::StateBytes)>;

/// The states of the transforms and of the steps on the target, then those of the model.
fn states(archive: &OwnedN4a) -> (States, States) {
    let stored = crate::n4a_owner_portable::read_stored_training(archive, Default::default());
    let stored = stored.unwrap_or_else(|error| panic!("{error}"));
    let states = stored.fit.states().into_iter();
    let states = states.map(|(record, state)| {
        let target = crate::methods::target_state_index(&record.artifact).is_some();
        let transform = record.node_id.as_str().contains("transform");
        (target || transform, state.clone())
    });
    states.partition(|(kept, _)| *kept)
}

#[test]
fn a_transfer_keeps_the_states_before_the_model() {
    let old = data();
    let mut new = old.clone();
    let rows = new["dataset"]["sources"][0]["array"]["values"].as_array_mut();
    for (index, row) in rows.unwrap().iter_mut().enumerate() {
        for value in row.as_array_mut().unwrap() {
            *value = json!(value.as_f64().unwrap() * 2. + index as f64);
        }
    }
    let ridges =
        json!({"model": {"_or_": [ridge(), {"class": PLS, "params": {"n_components": 1}}]}});
    for (steps, new_model) in [
        (
            json!([SCALE, {"y_processing": SCALE}, {"model": ridge()}]),
            None,
        ),
        (json!([SCALE, CENTER, ridges]), None),
        (
            json!([{"branch": {"a": [SCALE], "b": [CENTER]}}, {"merge": "features"}, ridges]),
            None,
        ),
        (
            json!([CENTER, {"model": ridge()}]),
            Some(json!({"model": LINE})),
        ),
    ] {
        let host = toy("toy");
        let archive = sealed(&hosted(&host, steps.clone(), &old, json!({})).unwrap());
        let mode = RetrainMode::Transfer { new_model };
        let made = with_toys(&[&host], || again(&archive, &new, mode));
        let made = made.unwrap_or_else(|error| panic!("{steps}: {error}"));
        assert!(made.run.is_none());
        let ((before, model), (after, fitted)) = (states(&archive), states(&made.container));
        assert!(!before.is_empty() && before == after, "{steps}");
        assert_ne!(model, fitted, "{steps}");
        // A second transfer starts from the first one, and a full retrain keeps no state.
        let transfer = RetrainMode::Transfer { new_model: None };
        let second = with_toys(&[&host], || again(&made.container, &new, transfer)).unwrap();
        assert_eq!(
            states(&second.container),
            (after.clone(), fitted),
            "{steps}"
        );
        let full = with_toys(&[&host], || again(&made.container, &new, RetrainMode::Full));
        assert_ne!(states(&full.unwrap().container).0, after, "{steps}");
    }
}

/// The folds of a list or of a file name the rows of the first data.
#[test]
fn a_model_with_listed_folds_is_trained_again_on_other_rows() {
    let mut old = data();
    old["fold_ids"] = json!(vec![Value::Null; 12]);
    let count = old["dataset"]["sample_ids"].as_array().unwrap().len();
    let part = |keep: fn(usize) -> bool| (0..count).filter(|row| keep(*row)).collect::<Vec<_>>();
    let (even, odd) = (part(|row| row % 2 == 0), part(|row| row % 2 == 1));
    let folds = json!([{"train": even, "val": odd}, {"train": odd, "val": even}]);
    let mut new = old.clone();
    new["dataset"]["partitions"]["values"] = json!((0..count)
        .map(|row| if row + 3 < count { "train" } else { "test" })
        .collect::<Vec<_>>());
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("folds.json");
    std::fs::write(&file, folds.to_string()).unwrap();
    for split in [json!({"folds": folds}), json!(file)] {
        let host = toy("toy");
        let steps = json!([{"split": split}, SCALE, {"model": ridge()}]);
        let archive = sealed(&hosted(&host, steps, &old, json!({})).unwrap());
        let retrain = |archive: &OwnedN4a, data: &Value, mode| {
            with_toys(&[&host], || again(archive, data, mode)).unwrap()
        };
        let transfer = retrain(&archive, &new, RetrainMode::Transfer { new_model: None });
        assert!(transfer.run.is_none());
        retrain(&transfer.container, &new, RetrainMode::Full);
        let other = retrain(&archive, &new, RetrainMode::Full)
            .warnings
            .join(" ");
        assert!(
            other.contains("These folds belong to the first data"),
            "{other}"
        );
        // Other samples in the same number, by their names or by their groups.
        let mut named = old.clone();
        let names = Vec::from_iter((0..count).map(|row| format!("leaf {row}")));
        named["origin_ids"] = json!(names);
        named["dataset"]["sample_ids"] = json!(names);
        named["dataset"]["sources"][0]["sample_ids"] = json!(names);
        let mut others = named.clone();
        let names = Vec::from_iter((0..count).map(|row| format!("root {row}")));
        others["origin_ids"] = json!(names);
        others["dataset"]["sample_ids"] = json!(names);
        others["dataset"]["sources"][0]["sample_ids"] = json!(names);
        let grouped = |name: &str| {
            let mut rows = old.clone();
            let groups = Vec::from_iter((0..count).map(|row| format!("{name}{}", row % 4)));
            rows["dataset"]["groups"] = json!({"dtype": "<U3", "shape": [count], "values": groups});
            rows["numbered_rows"] = json!(true);
            rows
        };
        let steps =
            json!([{"split": split}, SCALE, {"model": {"class": "n4m:models.regularized.ridge"}}]);
        for (first, second) in [(&named, &others), (&grouped("a"), &grouped("b"))] {
            let run = run(steps.clone(), first).unwrap();
            let again = |rows: &Value| {
                let rows = request(json!({"dataset": rows, "mode": "full"}));
                told(&crate::retrain(&run, rows, &library(), "folds-again").unwrap())
            };
            let other = again(second);
            assert!(other.contains("the dataset has other samples"), "{other}");
            let other = retrain(&sealed(&run), second, RetrainMode::Full).warnings;
            assert!(
                other.join(" ").contains("does not name the samples"),
                "{other:?}"
            );
            assert!(!again(first).contains("These folds belong"));
        }
        // The same samples in another order of the rows, and one known name among others.
        let first = run(steps, &named).unwrap();
        let mut one = others.clone();
        let mut turned = named.clone();
        for (rows, last) in [(&mut one, 0), (&mut turned, count - 1)] {
            let mut names = rows["dataset"]["sample_ids"].as_array().unwrap().clone();
            names[0] = json!("leaf 0");
            if last > 0 {
                names.rotate_left(1);
            }
            for place in [
                "/origin_ids",
                "/dataset/sample_ids",
                "/dataset/sources/0/sample_ids",
            ] {
                *rows.pointer_mut(place).unwrap() = json!(names);
            }
        }
        for (rows, reason) in [(&one, "other samples than"), (&turned, "in another order")] {
            let rows = request(json!({"dataset": rows, "mode": "full"}));
            let told = told(&crate::retrain(&first, rows, &library(), "folds-again").unwrap());
            assert!(told.contains(reason), "{told}");
        }
        let same = retrain(&archive, &old, RetrainMode::Full)
            .warnings
            .join(" ");
        assert!(same.contains("does not name the samples"), "{same}");
    }
}

/// `random_state` of a full training replaces the seed of the first run: here, of its folds.
#[test]
fn a_training_again_takes_another_seed() {
    let data = data();
    let split = json!({"split": "kfold", "n_splits": 3, "shuffle": true});
    let seeded = |seed: Option<u64>| {
        let record = json!({"dataset": data, "random_state": seed,
            "pipeline": [split, {"model": ridge()}]});
        crate::test_results::run(&record, "", &library(), "archive-seed").unwrap()
    };
    let (first, other) = (seeded(None), seeded(Some(3)));
    let scores = |run: &Trained| json!(outcome(run).score_set.reports);
    assert_ne!(scores(&first), scores(&other));
    let seed = json!(3);
    let again = |seed: Option<&Value>| {
        let rows = json!({"dataset": data, "mode": "full", "random_state": seed});
        let made =
            crate::pipeline_workflow::retrain(&first, request(rows), &library(), "seed-again");
        scores(&made.unwrap().runs[0].models[0])
    };
    assert_eq!(again(None), scores(&first));
    assert_eq!(again(Some(&seed)), scores(&other));

    let archive = sealed(&first);
    let rows = dataset(&data);
    let trained = |archive: &OwnedN4a, mode| {
        let source = ModelSource::Archive(archive);
        let made = retrain_model(source, &rows, mode, Some(3), &library(), "run:seed");
        made.and_then(Again::of).map_err(|error| error.to_string())
    };
    let made = trained(&archive, RetrainMode::Full).unwrap();
    assert_eq!(scores(&made.run.unwrap().runs[0].models[0]), scores(&other));
    let file = recipe_record(&made.container).unwrap();
    let kept = &file.package().unwrap().execution_bundle.scores;
    assert_eq!(json!(kept.as_ref().unwrap().reports), scores(&other));
    let transfer = RetrainMode::Transfer { new_model: None };
    let refused = trained(&archive, transfer).err().unwrap();
    assert!(
        refused.contains("the seed of a training with mode full or model"),
        "{refused}"
    );
}

/// A fold lists numbers of rows, so it counts for the same samples only. The file of a model names
/// no sample: the rows of another dataset get folds of their own, and a warning says it.
#[test]
fn listed_folds_are_kept_for_the_same_samples_only() {
    let old = data();
    let count = old["dataset"]["sample_ids"].as_array().unwrap().len();
    let called = |rows: &Value, name: &dyn Fn(usize) -> String| {
        let (mut rows, names) = (rows.clone(), Vec::from_iter((0..count).map(name)));
        for place in [
            "/origin_ids",
            "/dataset/sample_ids",
            "/dataset/sources/0/sample_ids",
        ] {
            *rows.pointer_mut(place).unwrap() = json!(names);
        }
        rows
    };
    let last = count - 3;
    let split = json!({"folds": [{
        "train": Vec::from_iter(0..last), "val": Vec::from_iter(last..count)
    }]});
    let steps = json!([{"split": split}, SCALE, {"model": ridge()}]);
    let told = |first: &Value, second: &Value| {
        let run = run(steps.clone(), first).unwrap();
        let rows = request(json!({"dataset": second, "mode": "full"}));
        let made =
            crate::pipeline_workflow::retrain(&run, rows, &library(), "folds-again").unwrap();
        let file = again(&sealed(&run), second, RetrainMode::Full)
            .unwrap()
            .warnings
            .join(" ");
        assert!(file.contains("does not name the samples"), "{file}");
        // With the identity of its dataset, a file keeps the folds of the same one.
        let results = crate::open_results::OpenResults::of_run(run.0.clone());
        let model = results.model(None).unwrap();
        for (contents, known) in [(json!("model"), false), (json!("results"), true)] {
            let contents = Contents::try_from(contents).unwrap();
            let file = model.archive(&contents, Vec::new()).unwrap();
            let file = OpenResults::of_file(file.archive_bytes().to_vec(), "m.n4a");
            let asked = request(json!({"dataset": second, "mode": "full"}));
            let file = file.unwrap().model(None).unwrap();
            let made = file.retrain(asked, &library(), "folds-of-file").unwrap();
            let Retrained::Run(made) = made else {
                panic!("a run");
            };
            let told = made.results().stores[0].run.warnings.join(" ");
            let same = known && first == second;
            assert_eq!(told.contains("These folds belong"), !same, "{told}");
        }
        told(&made)
    };
    let named = called(&old, &|row| format!("lot {row}"));
    assert!(!told(&named, &named).contains("These folds belong"));
    // A training sample and a test sample that change places, and one new training sample.
    let swapped = called(&old, &|row| match row {
        row if row == last - 1 => format!("lot {last}"),
        row if row == last => format!("lot {}", last - 1),
        row => format!("lot {row}"),
    });
    assert!(told(&named, &swapped).contains("in another order"));
    // The group of a place says nothing about a sample that is known by its own name.
    let zoned = |rows: &Value| {
        let mut rows = rows.clone();
        let zone = |row| if row < last { row / 2 } else { count };
        let zones = Vec::from_iter((0..count).map(|row| format!("zone {}", zone(row))));
        rows["fold_ids"] = json!(vec![Value::Null; count]);
        rows["dataset"]["groups"] = json!({"dtype": "<U7", "shape": [count], "values": zones});
        rows
    };
    assert!(!told(&zoned(&named), &zoned(&named)).contains("These folds belong"));
    assert!(told(&zoned(&named), &zoned(&swapped)).contains("in another order"));
    let one = called(&old, &|row| {
        if row == 0 {
            "new".into()
        } else {
            format!("lot {row}")
        }
    });
    assert!(told(&named, &one).contains("other samples than"));
    // Rows without names are the same samples when the dataset is the same.
    let written = called(&old, &|row| format!("s{row}"));
    let mut bare = written.clone();
    bare["numbered_rows"] = json!(true);
    assert!(!told(&bare, &bare).contains("These folds belong"));
    let mut other = bare.clone();
    other["dataset"]["y"]["values"]
        .as_array_mut()
        .unwrap()
        .reverse();
    assert!(told(&bare, &other).contains("have no names"));
    // The same names that the user wrote are the same samples.
    other["numbered_rows"].take();
    assert!(!told(&written, &other).contains("These folds belong"));
    assert!(told(&bare, &other).contains("other samples than"));
}

/// A host gives the model of a run or the bytes of a file, and the rows. Core says what the
/// file holds and answers as `predict` does.
#[test]
fn a_model_outside_its_run_is_trained_again_and_predicts_as_the_run() {
    let data = data();
    let host = toy("toy");
    let record = hosted(&host, json!([SCALE, LINE]), &data, json!({})).unwrap();
    let first = dataset(&data);
    let transfer = |source: ModelSource<'_>, new_model: Option<Value>| {
        let mode = RetrainMode::Transfer { new_model };
        with_toys(&[&host], || {
            retrain_model(source, &first, mode, None, &library(), "run:transfer")
        })
        .and_then(NativeRetrained::file)
        .unwrap_or_else(|error| panic!("{error}"))
    };
    let archive = sealed(&record);
    assert_eq!(ModelFile::of(archive.manifest()), Some(ModelFile::Run));
    let made = transfer(ModelSource::Run(&record), None);
    assert_eq!(ModelFile::of(made.manifest()), Some(ModelFile::Fit));
    let again = transfer(ModelSource::Archive(&archive), None);
    let rows = |archive: &OwnedN4a| replayed_with(&host, archive, &data);
    assert_eq!(rows(&again), rows(&made));
    // An operator alone is the new model, as at the end of a recipe.
    let other = transfer(ModelSource::Run(&record), Some(json!(ridge())));
    let step = transfer(ModelSource::Run(&record), Some(json!({"model": ridge()})));
    assert_eq!(rows(&other), rows(&step));
    assert_ne!(rows(&other), rows(&made));

    // New rows, in the order of their record.
    let mut new = data.clone();
    new["fold_ids"] = json!(vec![Value::Null; 12]);
    new["dataset"]["partitions"] =
        json!({"dtype": "<U7", "shape": [12], "values": vec!["predict"; 12]});
    new["dataset"]["sample_ids"]
        .as_array_mut()
        .unwrap()
        .reverse();
    new["dataset"]["sources"][0]["sample_ids"]
        .as_array_mut()
        .unwrap()
        .reverse();
    let answer = with_toys(&[&host], || {
        predict_model(&made, &dataset(&new), "predict", &library(), "run:predict")
    });
    let answer = answer
        .unwrap_or_else(|error| panic!("{error}"))
        .answer_json()
        .unwrap();
    let block = &answer["outputs"][0]["predictions"][0];
    assert_eq!(block["sample_ids"], new["dataset"]["sample_ids"]);
    assert_eq!(block["values"].as_array().unwrap().len(), 12);

    // The object of the host leaves alone; a model of Methods has none.
    let state = host_model(&record, None).unwrap();
    assert!(!state.is_empty());
    let native = run(json!([SCALE, {"model": ridge()}]), &data).unwrap();
    let error = host_model(&native, None).unwrap_err();
    assert!(
        error.contains("is a model of Methods") && error.contains("`export` writes it"),
        "{error}"
    );
}

fn replayed_with(host: &std::sync::Arc<Toy>, archive: &OwnedN4a, data: &Value) -> Rows {
    with_toys(&[host], || replayed(archive, data)).unwrap().0
}

/// On the rows of the run, a transfer gives the final model of the run. With `holdout_train`,
/// it learns only from the training rows of the one fold too.
#[test]
fn a_transfer_learns_from_the_rows_of_the_final_model() {
    let mut data = data();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    let holdout = json!({"class": "n4m:splitters.kennard_stone", "test_size": 0.25});
    for scope in ["holdout_train", "full_train"] {
        let split = json!({"id": "split:rows", "params": holdout, "refit_scope": scope});
        let recipe = json!({"split_invocation": split, "pipeline": [SCALE, {"model": ridge()}]});
        let archive = sealed(&run(recipe, &data).unwrap());
        let mode = RetrainMode::Transfer { new_model: None };
        let made = again(&archive, &data, mode).unwrap();
        let values = |archive: &OwnedN4a| replayed(archive, &data).unwrap().0;
        for (made, own) in values(&made.container).iter().zip(&values(&archive)) {
            assert!(
                made.0 == own.0 && (made.1[0] - own.1[0]).abs() < 1e-12,
                "{scope}: {made:?} {own:?}"
            );
        }
        let said = made.warnings.join(" ");
        let part = said.contains("learns from 9 of 12 training rows");
        assert_eq!(part, scope == "holdout_train", "{said}");
    }
}

#[test]
fn without_the_host_the_archive_can_be_read_and_names_what_it_needs() {
    let data = data();
    let record = hosted(&toy("toy"), json!([SNV, LINE]), &data, json!({})).unwrap();
    let archive = sealed(&record);
    for hosts in [vec![], vec![toy("beta")]] {
        let hosts = hosts.iter().collect::<Vec<_>>();
        let error = with_toys(&hosts, || replayed(&archive, &data)).unwrap_err();
        let expected = "`toy:lib.Line` of toy-lib 1.4.0 at step `";
        assert!(error.contains(expected), "{error}");
        assert!(error.contains("needs a `toy` host"), "{error}");
        let error = with_toys(&hosts, || again(&archive, &data, RetrainMode::Full));
        assert!(error.err().unwrap().contains("toy:lib.Line"));
    }
    // A feature required for execution does not prevent inspection.
    let budget = N4aMemoryBudget::default();
    let mut manifest = archive.manifest().clone();
    manifest
        .required_features
        .push("nirs4all-web-host@1".into());
    let (_, bytes) = crate::n4a::write_n4a_update(&archive, manifest, vec![], budget).unwrap();
    let web = crate::n4a::open_n4a_bytes(&bytes, budget).unwrap();
    let stored = crate::n4a_owner_portable::read_stored_training(&web, budget).unwrap();
    let scores = json!(stored.fit.scored().unwrap().execution_bundle.scores);
    let of_run = json!(outcome(&record).score_set);
    assert_eq!(scores["reports"], of_run["reports"]);
    // The model comes back with the recipe, and without the outcome of the training.
    let opened = recipe_record(&archive).unwrap();
    assert_eq!(opened.config, record.config);
    assert_eq!(states(&sealed(&opened)), states(&archive));
    assert!(opened.outcome.is_none());
    assert_eq!(
        later(&[&toy("toy")], &opened),
        later(&[&toy("toy")], &record)
    );
}

#[test]
fn other_code_or_another_major_version_warns_and_a_state_that_does_not_load_refuses() {
    let data = data();
    let record = hosted(&toy("toy"), json!([SNV, LINE]), &data, json!({})).unwrap();
    let archive = sealed(&record);
    let expected = in_the_run(&record);
    for (version, warned) in [("1.9.3", false), ("2.0.0", true)] {
        let host = Arc::new(Toy {
            version,
            ..Arc::into_inner(toy("toy")).unwrap()
        });
        let (values, warnings) = with_toys(&[&host], || replayed(&archive, &data)).unwrap();
        assert_eq!(values, expected);
        assert_eq!(warnings.len(), usize::from(warned), "{warnings:?}");
        if warned {
            let text = &warnings[0];
            assert!(text.contains("fitted with toy-lib 1.4.0 and runs here with toy-lib 2.0.0"));
        }
    }
    let host = Arc::new(Toy {
        code: "b2",
        ..Arc::into_inner(toy("toy")).unwrap()
    });
    let (values, warnings) = with_toys(&[&host], || replayed(&archive, &data)).unwrap();
    assert_eq!(values, expected);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    let text = "`toy:lib.Line` has other code here (`b2`) than when the model was trained";
    assert!(warnings[0].starts_with(text), "{warnings:?}");
    let host = Arc::new(Toy {
        version: "3.0.0",
        ..Arc::into_inner(toy("toy")).unwrap()
    });
    let error = with_toys(&[&host], || replayed(&archive, &data)).unwrap_err();
    assert!(
        error.contains("written with toy-lib 1.4.0, own code a1, does not load"),
        "{error}"
    );
    assert!(
        error.contains("this library cannot read the state"),
        "{error}"
    );
}

#[test]
fn another_schema_or_a_changed_member_is_refused() {
    let data = data();
    let record = run(json!([SNV, ridge()]), &data).unwrap();
    let archive = sealed(&record);
    let mut other = data.clone();
    other["dataset"]["sources"][0]["feature_names"][0] = json!("g0");
    let error = replayed(&archive, &other).unwrap_err();
    let text = "the source `spectra` lacks 1 band(s) of the training data: f0";
    assert!(error.contains(text), "{error}");
}

/// A base model of a stack answers alone from its file, as its steps do in a recipe of their own.
/// The file keeps the complete recipe, and new rows train the complete recipe again.
#[test]
fn a_base_model_of_a_stack_answers_from_its_file() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let scale_y = json!({"y_processing": SCALE});
    let pls = json!({"model": {"class": PLS, "params": {"n_components": 2}}});
    let last = json!({"model": ridge()});
    let steps =
        json!([scale_y, {"branch": [[SNV, pls], [SCALE, last]]}, {"merge": "predictions"}, last]);
    let run_of = run(steps, &data).unwrap();
    let results = OpenResults::of_run(run_of.0.clone());
    let models = run_of.store().models.iter();
    let bases = Vec::from_iter(models.filter(|model| model.role == ModelRole::Input));
    assert_eq!(bases.len(), 2);
    for (base, alone) in bases
        .iter()
        .zip([json!([scale_y, SNV, pls]), json!([scale_y, SCALE, last])])
    {
        let expected = in_the_run(&run(alone, &data).unwrap());
        let record = run_of.0.model(Some(&base.id)).unwrap();
        series::close(&in_memory(&record, &data), &expected);
        assert_eq!(record.config, run_of.config);
        let archive = results.model(Some(&base.id)).unwrap().file().unwrap();
        series::close(&replayed(&archive, &data).unwrap().0, &expected);
        let again_all = again(&archive, &data, RetrainMode::Full).unwrap();
        series::close(&replayed(&again_all.container, &data).unwrap().0, &expected);
        let transfer = RetrainMode::Transfer { new_model: None };
        let refused = again(&archive, &data, transfer).err().unwrap();
        assert!(refused.contains("use mode full"), "{refused}");
    }
}

/// The mode `model` trains the steps and the parameters of the model that the user holds, from its
/// run and from its file. No other variant takes part, and nothing is searched.
#[test]
fn a_model_alone_trains_again_with_its_own_steps() {
    let data = data();
    let mut new = data.clone();
    let targets = new["dataset"]["y"]["values"].as_array_mut().unwrap();
    targets.reverse();
    let pls = |count: Value| json!({"model": {"class": PLS, "params": {"n_components": count}}});
    let last = json!({"model": ridge()});
    let tuning = json!({"sampler": "grid", "space": {"alpha": [0.125, 800.0]}});
    let stack =
        json!([{"branch": [[SNV, pls(json!(2))], [SCALE, last]]}, {"merge": "predictions"}, last]);
    let mut finetuned = json!([SCALE, pls(json!(1))]);
    finetuned[1]["finetune_params"] =
        json!({"n_trials": 2, "sampler": "grid", "model_params": {"n_components": [1, 2]}});
    let asked = |data: &Value, steps: &Value, tuning: &Value| {
        let mut pipeline = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps});
        if !tuning.is_null() {
            pipeline["tuning"] = tuning.clone();
        }
        let request = json!({"dataset": data, "pipeline": pipeline});
        crate::test_results::run(&request, "spectra", &library(), "dsl-test").unwrap()
    };
    let models = |plan: &ExecutionPlan| {
        let nodes = plan.graph_plan.graph.nodes.iter();
        let models = nodes.filter(|node| node.kind == NodeKind::Model);
        Vec::from_iter(models.map(|node| json!([node.operator, plan.node_plans[&node.id].params])))
    };
    for (steps, tuning) in [
        (
            json!([{"_or_": [SNV, SCALE]}, pls(json!({"_or_": [1, 2]}))]),
            &Value::Null,
        ),
        (json!([SCALE, ridge()]), &tuning),
        (finetuned, &Value::Null),
        (stack, &Value::Null),
    ] {
        let first = asked(&data, &steps, tuning);
        let store = first.store();
        let bases = store
            .models
            .iter()
            .filter(|one| one.role == ModelRole::Input);
        // The winner, or each base model of the stack.
        let mut held = Vec::from_iter(bases.map(|base| first.0.model(Some(&base.id)).unwrap()));
        let is_stack = !held.is_empty();
        held.push(first.0.model(None).unwrap());
        for (at, model) in held.iter().enumerate() {
            let fields = json!({"dataset": &new, "mode": "model"});
            let request = request(fields);
            let made = crate::pipeline_workflow::retrain(model, request, &library(), "run:alone");
            let made = made.unwrap_or_else(|error| panic!("{steps}: {error}"));
            let alone = &made.runs[0].models[0];
            let recipe = &alone.config["pipeline"];
            assert!(!recipe.to_string().contains("_or_"), "{recipe}");
            assert!(recipe["tuning"].is_null(), "{recipe}");
            assert!(!recipe.to_string().contains("finetune_params"), "{recipe}");
            let one = if at + 1 == held.len() && is_stack {
                3
            } else {
                1
            };
            assert_eq!(made.stores[0].models.len(), one, "{steps}");
            let (own, was) = (alone.package().unwrap(), model.package().unwrap());
            let (own, was) = (models(&own.effective_plan), models(&was.effective_plan));
            assert!(
                own.iter().all(|model| was.contains(model)),
                "{own:?} {was:?}"
            );
            let values = in_memory(alone, &new);
            let fresh = asked(&new, &recipe["dsl"], &Value::Null);
            series::close(&values, &in_memory(&fresh, &new));
            let file = again(&sealed(model), &new, RetrainMode::Model).unwrap();
            assert!(file.run.is_some());
            series::close(&replayed(&file.container, &new).unwrap().0, &values);
        }
    }
}

/// The rows that scored the trials of a run are not among new rows. The folds of the new
/// rows score the trials then, and a warning says it.
#[test]
fn a_search_with_score_rows_trains_again_on_the_folds_of_new_rows() {
    let folded = data();
    let mut whole = folded.clone();
    whole["fold_ids"] = json!(vec![Value::Null; 12]);
    let scored = whole["dataset"]["sample_ids"].as_array().unwrap()[..4].to_vec();
    let run = |data: &Value, rows: Value| {
        let tuning = json!({"sampler": "grid", "space": {"alpha": [0.125, 800.0]},
            "score_sample_ids": rows});
        let request = json!({"dataset": data, "pipeline": {"schema": "dag-ml.pipeline-dsl.v1",
            "dsl": [SCALE, ridge()], "tuning": tuning}});
        crate::test_results::run(&request, "spectra", &library(), "dsl-test").unwrap()
    };
    let archive = sealed(&run(&whole, json!(scored)));
    let made = again(&archive, &folded, RetrainMode::Full).unwrap();
    assert!(
        made.warnings
            .iter()
            .any(|warning| warning.contains("the 4 samples that scored the trials")),
        "{:?}",
        made.warnings
    );
    let expected = sealed(&run(&folded, json!([])));
    assert_eq!(
        replayed(&made.container, &folded).unwrap().0,
        replayed(&expected, &folded).unwrap().0
    );

    let ids = whole["dataset"]["sample_ids"].as_array().unwrap();
    let tuning = json!({"sampler": "grid", "space": {"alpha": [0.125, 800.0]}, "coverage": 0.6,
        "metric": "conformal_mean_width", "score_sample_ids": ids[..3],
        "calibration_sample_ids": ids[3..6]});
    let request = json!({"dataset": whole, "pipeline": {"schema": "dag-ml.pipeline-dsl.v1",
        "dsl": [SCALE, ridge()], "tuning": tuning}});
    let run = crate::test_results::run(&request, "spectra", &library(), "dsl-test").unwrap();
    let error = again(&sealed(&run), &folded, RetrainMode::Full).err();
    let error = format!("{error:?}");
    assert!(error.contains("with the mode `transfer`"), "{error}");
}

/// A prediction reads the rows of one partition of a record, and every row without its name.
#[test]
fn a_prediction_reads_one_partition() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let archive = sealed(&run(json!([RIDGE]), &data()).unwrap());
    let mut new = data();
    for row in [3, 7] {
        new["dataset"]["partitions"]["values"][row] = json!("test");
        new["fold_ids"][row] = Value::Null;
    }
    let ask = |rows: Value| predict_rows(&archive, &request(rows), &library(), "run:rows");
    let cells = |answer: &Value| {
        let block = &answer["outputs"][0]["predictions"][0];
        let ids = block["sample_ids"].as_array().unwrap().iter().cloned();
        Vec::from_iter(ids.zip(block["values"].as_array().unwrap().iter().cloned()))
    };
    let every = cells(&ask(json!({"dataset": new})).unwrap());
    let partitions = &new["dataset"]["partitions"]["values"];
    for name in ["train", "test"] {
        let asked = cells(&ask(json!({"dataset": new, "partition": name})).unwrap());
        let given = every.iter().zip(partitions.as_array().unwrap());
        let given = given.filter(|(_, partition)| *partition == name);
        assert_eq!(asked, Vec::from_iter(given.map(|(row, _)| row.clone())));
        assert!(!asked.is_empty());
    }
    assert!(ask(json!({"dataset": new, "partition": "other"})).is_err());
}

/// The rows of a matrix have the names of `sample_ids`, else those of the column `sample_id`, else
/// their numbers from 1, in the answer of a run and of its file.
#[test]
fn the_rows_of_a_matrix_have_the_names_that_io_reads() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let record = run(json!([RIDGE]), &data()).unwrap();
    let archive = sealed(&record);
    let x = &data()["dataset"]["sources"][0]["array"]["values"];
    let numbers = json!(["predict:1", "predict:2"]);
    let column = |cells: Value| json!({"sample_id": cells});
    for (given, metadata, names) in [
        (Value::Null, Value::Null, &numbers),
        (Value::Null, column(json!(["a", 7])), &json!(["a", "7"])),
        // Scans of one sample do not name their rows.
        (Value::Null, column(json!(["a", "a"])), &numbers),
        (
            json!(["b", "c"]),
            column(json!(["a", 7])),
            &json!(["b", "c"]),
        ),
    ] {
        let mut rows = json!({"x": [x[0], x[1]], "sample_ids": given});
        if !metadata.is_null() {
            rows["metadata"] = metadata;
        }
        let rows = request(rows);
        let shown = transform_rows(&archive, rows.clone(), &library(), "run:rows").unwrap();
        assert_eq!(shown["tables"][0]["sample_ids"], *names);
        let unnamed = if names == &numbers {
            numbers.clone()
        } else {
            json!([])
        };
        for answer in [
            crate::pipeline_workflow::predict(&record, &rows, &library(), "rows").unwrap(),
            predict_rows(&archive, &rows, &library(), "run:rows").unwrap(),
        ] {
            let ids = &answer["outputs"][0]["predictions"][0]["sample_ids"];
            assert_eq!(ids, names);
            assert_eq!(answer["row_identity"]["numbered_rows"], unnamed);
        }
    }
}

/// Each model that the run refitted predicts the same from memory, from the folder of the run and
/// from its own file: a stack, its bases, the models of groups, a single model.
#[test]
fn a_model_predicts_the_same_in_every_copy_of_the_run() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    data["dataset"]["metadata"] = json!({"site": (["A", "B"].repeat(6))});
    let one = |alpha| json!({"model": {"class": RIDGE, "params": {"alpha": alpha}}});
    let stack = json!([{"branch": [[one(0.1)], [one(10.)]]}, {"merge":"predictions"}, one(0.2)]);
    let groups = json!([{"branch":{"by_metadata":"site","steps":[one(0.5)]}}, {"merge":"concat"}]);
    let recipe = json!({"schema":"dag-ml.pipeline-dsl.v1", "refit":{"top_k":3},
        "dsl":[{"_or_":[stack,groups,[one(1.)],[one(1e8)]]}]});
    let run = run_with(Value::Null, &data, json!({"pipeline":recipe})).unwrap();
    let folder = tempfile::tempdir().unwrap();
    let place = folder.path().join("run");
    crate::run_folder::save(&run.0, &place).unwrap();
    let results = OpenResults::of_run(run.0.clone());
    let in_folder = OpenResults::open(&place).unwrap();
    let rows = request(json!({"sample_ids": data["dataset"]["sample_ids"],
        "x": data["dataset"]["sources"][0]["array"]["values"],
        "metadata": data["dataset"]["metadata"]}));
    let predicted = |model: &OpenModel| {
        let answer = model.predict(rows.clone(), &library(), "run:copy");
        answer.unwrap()["outputs"][0]["predictions"][0]["values"].take()
    };
    let mut refitted = 0;
    for model in &run.store().models {
        let id = Some(model.id.as_str());
        let Ok(first) = results.model(id) else {
            // The run refits its three best recipes, and the heavy ridge is the last one.
            assert_eq!(model.params["alpha"], 1e8);
            let refused = in_folder.model(id).err().unwrap();
            assert!(refused.contains("top_k"), "{refused}");
            continue;
        };
        refitted += 1;
        let expected = predicted(&first);
        assert_eq!(predicted(&in_folder.model(id).unwrap()), expected);
        let file = folder.path().join(format!("{}.n4a", model.id));
        first.export(&file, &Contents::default()).unwrap();
        assert_eq!(predicted(&OpenModel::open(&file, None).unwrap()), expected);
    }
    assert!(refitted >= 5, "{refitted}");
}

/// The method, the entry and the value of each line of the choices.
fn entries_of(answer: &Answer) -> Vec<(String, String, Value)> {
    let [methods, entries, values] = ["method", "entry", "value"].map(|name| cells(answer, name));
    let text = |cell: &Value| cell.as_str().unwrap().to_owned();
    let lines = methods.iter().zip(&entries).zip(values);
    let lines = lines.map(|((method, entry), value)| {
        // A list of numbers stands in its cell as text.
        let read = value
            .as_str()
            .and_then(|text| serde_json::from_str(text).ok());
        (text(method), text(entry), read.unwrap_or(value))
    });
    lines.collect()
}

/// The number of components, or the operators, that a fitted method chose by itself: the results
/// of the run, of its folder and of the file of its model have them.
#[test]
fn the_choices_of_a_fitted_method_are_in_the_results() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let what = json!({"what": "choices"});
    let choices = |steps: Value| {
        let run = run(steps, &data()).unwrap();
        let found = run.ask(json!([]), what.clone()).unwrap();
        let folder = tempfile::tempdir().unwrap();
        let place = folder.path().join("run");
        crate::run_folder::save(&run.0, &place).unwrap();
        let question = serde_json::from_value(json!({"ask": what})).unwrap();
        let in_folder = OpenResults::open(&place).unwrap().ask(&question).unwrap();
        assert_eq!(in_folder.tables, found.tables);
        let model = OpenResults::of_run(run.0.clone());
        let file = folder.path().join("model.n4a");
        let contents = Contents::try_from(json!("results")).unwrap();
        model.model(None).unwrap().export(&file, &contents).unwrap();
        let file = OpenResults::of_file(std::fs::read(&file).unwrap(), "model.n4a");
        let in_file = file.unwrap().ask(&question).unwrap();
        assert_eq!(in_file.tables, found.tables);
        found
    };
    for none in [
        json!([SNV, {"model": ridge()}]),
        json!(["n4m:aom_pop.aom_preprocessing", ridge()]),
    ] {
        assert_eq!(choices(none).tables[0].rows, 0);
    }
    let vsn = entries_of(&choices(json!(["n4m:preprocessing.scatter.vsn", ridge()])));
    let entries = vsn.iter().map(|(method, entry, _)| {
        assert_eq!(method, "preprocessing.scatter.vsn");
        entry.as_str()
    });
    assert_eq!(
        entries.collect::<BTreeSet<_>>(),
        BTreeSet::from(["n_parameters", "tolerance", "correction"])
    );
    let pls = json!({"class": "n4m:aom_pop.aom_pls", "params": {"max_components": 1, "cv": 3,
        "op_kinds": [0, 9], "param_offsets": [0, 0, 3], "op_params": [5.0, 2.0, 1.0]}});
    let pls = choices(json!([{"model": pls}]));
    // All of them are of the only model.
    assert!(cells(&pls, "model").iter().all(Value::is_string));
    let pls = entries_of(&pls);
    assert!(pls.iter().all(|(method, ..)| method == "aom_pop.aom_pls"));
    let entry = |name: &str| {
        let mut all = pls.iter();
        all.find(|(_, entry, _)| entry == name)
            .map(|(.., value)| value)
    };
    let names = json!("[identity, SG d1 w5 p2]");
    assert_eq!(entry("operator_names"), Some(&names));
    assert_eq!((entry("coefficients"), entry("predictions")), (None, None));
}

/// Each refitted model has its own choices, and those of the steps before it.
#[test]
fn each_refit_and_the_model_of_a_holdout_have_their_choices() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let what = json!({"what": "choices"});
    let selector = json!({"class": "n4m:selection.variable_select", "params": {"top_k": 4}});
    let chained = |cv: Value| {
        let params = json!({"cv": cv, "op_kinds": [0, 7], "param_offsets": [0, 0, 1],
            "op_params": [1.0]});
        json!([selector, {"model": {"class": "n4m:aom_pop.ridge_global", "params": params}}])
    };
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "refit": {"top_k": 2},
        "dsl": chained(json!({"_or_": [2, 3]}))});
    let ranked = run_with(Value::Null, &data(), json!({"pipeline": recipe})).unwrap();
    let refits = &ranked.store().selection.as_ref().unwrap().refits;
    assert_eq!(refits.len(), 2);
    for refit in refits {
        let id = &ranked.store().models[refit.model as usize].id;
        let select = json!([{"op": "get", "models": [id]}]);
        let own = entries_of(&ranked.ask(select, what.clone()).unwrap());
        let length = |name: &str| {
            let mut all = own.iter();
            let found = all.find(|(_, entry, _)| entry == name);
            found.and_then(|(.., value)| value.as_array().map(Vec::len))
        };
        assert_eq!(length("selected_indices"), Some(4), "{own:?}");
        assert!(length("candidate_scores").is_some());
        assert!(own.iter().any(|(_, entry, _)| entry == "chain_names"));
        assert!(own.iter().all(|(_, entry, _)| entry != "fold_ids"));
    }

    let mut data = data();
    data["fold_ids"] = json!(vec![Value::Null; 12]);
    let ids = data["dataset"]["sample_ids"].as_array().unwrap();
    let fold = json!({"fold_id": "fold0", "train_sample_ids": ids[4..],
        "validation_sample_ids": ids[..4]});
    let held = json!({"folds": [fold], "refit_scope": "holdout_train"});
    let held = run_with(chained(json!(3)), &data, held).unwrap();
    let diagnostics = &outcome(&held).diagnostics;
    assert_eq!(diagnostics["final_model_of_fold"]["fold_id"], "fold0");
    let found = entries_of(&held.ask(json!([]), what).unwrap());
    let methods = found.iter().map(|(method, ..)| method.as_str());
    assert_eq!(
        methods.collect::<BTreeSet<_>>(),
        BTreeSet::from(["selection.variable_select", "aom_pop.ridge_global"])
    );
    let mut chains = found
        .iter()
        .filter(|(_, entry, _)| entry == "selected_chain_id");
    assert!(chains.next().unwrap().2.is_number());
}

#[test]
fn a_second_save_replaces_the_run_and_no_other_folder() {
    let asked = request(json!({"dataset": data(), "pipeline":
        {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [SNV, LINE]}}));
    let run = |run_id: &str| {
        let run = || crate::pipeline_workflow::run(&asked, "spectra", &library(), run_id);
        with_toys(&[&toy("toy")], run).unwrap()
    };
    let folder = tempfile::tempdir().unwrap();
    let place = folder.path().join("run");
    let (first, second) = (run("first"), run("second"));
    for made in [&first, &second] {
        crate::run_folder::save(made, &place).unwrap();
        let saved = crate::run_folder::open(&place).unwrap();
        let (saved, made) = (&saved.stores[0], &made.stores[0]);
        assert_eq!((&saved.run, &saved.scores), (&made.run, &made.scores));
        let files = std::fs::read_dir(place.join("models")).unwrap();
        let files = files.map(|file| file.unwrap().path());
        let model = crate::run_folder::model_file(&made.models[0].id);
        assert_eq!(files.collect::<Vec<_>>(), [place.join(model)]);
    }
    let other = folder.path().join("photos");
    std::fs::create_dir(&other).unwrap();
    std::fs::write(other.join("a.txt"), "a").unwrap();
    assert!(crate::run_folder::save(&second, &other).is_err());
    assert!(other.join("a.txt").is_file());
}
