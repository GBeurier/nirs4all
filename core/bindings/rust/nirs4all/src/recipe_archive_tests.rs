//! The `.n4a` of a recipe run: the same predictions as the run, with the models of Methods
//! and of a host.
use super::*;
use crate::methods::FacetMethodsReplayOutcome;
use crate::n4a::{N4aMemoryBudget, OwnedN4a};
use crate::n4a_owner_native::*;

#[path = "recipe_archive_bands_tests.rs"]
mod bands;
#[path = "recipe_archive_series_tests.rs"]
mod series;
#[path = "recipe_archive_sources_tests.rs"]
mod sources;

type Rows = BTreeMap<String, Vec<f64>>;

fn sealed(record: &Value) -> OwnedN4a {
    recipe_archive(record, N4aMemoryBudget::default()).unwrap()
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
    let bytes = serde_json::to_vec(data).unwrap();
    values(predicted(
        archive,
        "predict-external",
        NativeInput::External(&bytes),
    )?)
}

/// The same for the rows that the archive holds.
fn stored_rows(archive: &OwnedN4a) -> Result<(Rows, Vec<String>), String> {
    values(predicted(archive, "predict", NativeInput::Stored)?)
}

fn values(prediction: ModelPrediction) -> Result<(Rows, Vec<String>), String> {
    let (block, warnings) = match prediction.replay {
        FacetMethodsReplayOutcome::Predictor(mut replay) => {
            (replay.outputs[0].predictions.remove(0), replay.warnings)
        }
        FacetMethodsReplayOutcome::InitialRefit(mut replay, _, warnings) => {
            (replay.outputs.remove(0).prediction, warnings)
        }
        _ => panic!("a model of a run or of a transfer"),
    };
    let ids = block.sample_ids.iter().map(ToString::to_string);
    Ok((ids.zip(block.values).collect(), warnings))
}

fn predicted(
    archive: &OwnedN4a,
    entrypoint: &str,
    input: NativeInput<'_>,
) -> Result<ModelPrediction, String> {
    let stored = crate::n4a_owner_portable::read_stored_training(archive, Default::default());
    let stored = stored.map_err(|error| error.to_string())?;
    let prediction = runtime(|runtime| {
        let request = NativeActionRequest {
            entrypoint,
            input,
            source_id: &stored.source_id,
            partition: "train",
            schema_policy: NativeSchemaPolicy::RequireTrainingSchema,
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
fn by_the_record(record: &Value, data: &Value) -> Rows {
    let request = json!({"model": record, "sample_ids": data["dataset"]["sample_ids"],
        "x": data["dataset"]["sources"][0]["array"]["values"],
        "metadata": data["dataset"]["metadata"]});
    let answer = crate::pipeline_workflow::predict(&request, &library(), "dsl-replay").unwrap();
    let block = &answer["outputs"][0]["predictions"][0];
    let ids: Vec<String> = serde_json::from_value(block["sample_ids"].clone()).unwrap();
    let values: Vec<Vec<f64>> = serde_json::from_value(block["values"].clone()).unwrap();
    ids.into_iter().zip(values).collect()
}

/// The predictions of the refitted model for its training rows, as the run gives them. A
/// stack and a residual model take there the out-of-fold predictions of their first models.
fn in_the_run(record: &Value) -> Rows {
    let rows = record["results"]["predictions"].as_array().unwrap();
    let row = rows
        .iter()
        .find(|row| row["fold_id"] == "final" && row["partition"] == "train")
        .unwrap();
    let ids: Vec<String> = serde_json::from_value(row["sample_ids"].clone()).unwrap();
    let values: Vec<f64> = serde_json::from_value(row["y_pred"].clone()).unwrap();
    let width = values.len() / ids.len();
    ids.into_iter()
        .zip(values.chunks(width).map(<[f64]>::to_vec))
        .collect()
}

fn again(archive: &OwnedN4a, data: &Value, mode: RetrainMode) -> Result<NativeRetrained, String> {
    runtime(|runtime| {
        let request = NativeRetrainRequest {
            random_state: None,
            mode,
            record: &serde_json::to_vec(data).unwrap(),
            runtime,
            run_id: "run:again",
            container_id: "again",
            embed_training_record: true,
            memory_budget: N4aMemoryBudget::default(),
        };
        retrain_n4a_native(archive, request).map_err(|error| error.to_string())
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
        assert_eq!(values, by_the_record(&record, &data), "{steps}");
        let first_models =
            steps[0].get("residual").is_some() || steps[1] == json!({"merge": "predictions"});
        if !first_models {
            assert_eq!(values, in_the_run(&record), "{steps}");
        }
        assert!(warnings.is_empty());
        // No row of the dataset is in the file.
        assert!(archive.member("io/training.json").is_none());

        if index % 2 == 1 {
            continue;
        }
        let made = again(&archive, &data, RetrainMode::Full);
        let made = made.unwrap_or_else(|e| panic!("{steps}: {e}"));
        assert!(made.container.member("io/training.json").is_some());
        assert_eq!(
            replayed(&made.container, &data).unwrap().0,
            values,
            "{steps}"
        );
        // The stored rows predict without an input.
        let stored = stored_rows(&made.container);
        let stored = stored.unwrap_or_else(|e| panic!("{steps}: {e}"));
        assert_eq!(stored.0, values, "{steps}");
    }
}

/// The file with its training record is the file of the run also when the training changed the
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
        assert!(made.container.member("io/training.json").is_some());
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
        let states = record["package"]["execution_bundle"]["refit_artifacts"]
            .as_array()
            .unwrap();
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
        assert!(made.outcome.is_none());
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
        assert!(transfer.outcome.is_none());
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
                let made = crate::retrain(
                    json!({"model": &run, "dataset": rows}),
                    &library(),
                    "folds-again",
                )
                .unwrap();
                made["training_outcome"]["warnings"].to_string()
            };
            let told = [
                again(second),
                retrain(&sealed(&run), second, RetrainMode::Full)
                    .warnings
                    .join(" "),
            ];
            for told in told {
                assert!(told.contains("the dataset has other samples"), "{told}");
            }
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
            let made = crate::retrain(
                json!({"model": &first, "dataset": rows}),
                &library(),
                "folds-again",
            )
            .unwrap();
            let told = made["training_outcome"]["warnings"].to_string();
            assert!(told.contains(reason), "{told}");
        }
        let same = retrain(&archive, &old, RetrainMode::Full)
            .warnings
            .join(" ");
        assert!(!same.contains("These folds belong"), "{same}");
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
        crate::pipeline_workflow::run(&record, "", &library(), "archive-seed").unwrap()
    };
    let (first, other) = (seeded(None), seeded(Some(3)));
    let scores = |run: &Value| run["training_outcome"]["score_set"]["reports"].clone();
    assert_ne!(scores(&first), scores(&other));
    let seed = json!(3);
    let again = |seed: Option<&Value>| {
        let made = retrain(
            json!({"model": first, "dataset": data, "random_state": seed}),
            &library(),
            "seed-again",
        );
        scores(&made.unwrap())
    };
    assert_eq!(again(None), scores(&first));
    assert_eq!(again(Some(&seed)), scores(&other));

    let archive = sealed(&first);
    let bytes = serde_json::to_vec(&data).unwrap();
    let trained = |archive: &OwnedN4a, mode| {
        let source = ModelSource::Archive(archive);
        let made = retrain_model(source, &bytes, mode, Some(3), &library(), "run:seed");
        made.map_err(|error| error.to_string())
    };
    let made = trained(&archive, RetrainMode::Full).unwrap();
    let outcome = serde_json::to_value(made.outcome.unwrap()).unwrap();
    assert_eq!(outcome["score_set"]["reports"], scores(&other));
    assert_eq!(
        scores(&recipe_record(&made.container).unwrap()),
        scores(&other)
    );
    let transfer = RetrainMode::Transfer { new_model: None };
    let refused = trained(&archive, transfer).err().unwrap();
    assert!(refused.contains("the seed of a full training"), "{refused}");
}

/// A fold lists numbers of rows, so it counts for the same samples only, in the run and in its file.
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
        let made = retrain(
            json!({"model": &run, "dataset": second}),
            &library(),
            "folds-again",
        )
        .unwrap();
        let file = again(&sealed(&run), second, RetrainMode::Full)
            .unwrap()
            .warnings
            .join(" ");
        let run = made["training_outcome"]["warnings"].to_string();
        assert_eq!(
            run.contains("These folds belong"),
            file.contains("These folds belong")
        );
        run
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

/// A host gives the record of a run or the bytes of a file, and the rows. Core says what the
/// file holds and answers as `predict` does.
#[test]
fn a_model_outside_its_run_is_trained_again_and_predicts_as_the_run() {
    let data = data();
    let host = toy("toy");
    let record = hosted(&host, json!([SCALE, LINE]), &data, json!({})).unwrap();
    let bytes = serde_json::to_vec(&data).unwrap();
    let transfer = |source: ModelSource<'_>, new_model: Option<Value>| {
        let mode = RetrainMode::Transfer { new_model };
        with_toys(&[&host], || {
            retrain_model(source, &bytes, mode, None, &library(), "run:transfer")
        })
        .unwrap_or_else(|error| panic!("{error}"))
        .container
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
    let new_bytes = serde_json::to_vec(&new).unwrap();
    let answer = with_toys(&[&host], || {
        predict_model(&made, &new_bytes, "predict", &library(), "run:predict")
    });
    let answer = answer
        .unwrap_or_else(|error| panic!("{error}"))
        .answer_json()
        .unwrap();
    let block = &answer["outputs"][0]["predictions"][0];
    assert_eq!(block["sample_ids"], new["dataset"]["sample_ids"]);
    assert_eq!(block["values"].as_array().unwrap().len(), 12);

    // The object of the host leaves alone; a model of Methods has none.
    let state = host_model(&record).unwrap();
    assert!(!state.is_empty());
    let native = run(json!([SCALE, {"model": ridge()}]), &data).unwrap();
    let error = host_model(&native).unwrap_err();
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
    let view = read_n4a_training_view(&web).unwrap();
    assert_eq!(
        serde_json::to_value(&view.outcome.score_set).unwrap(),
        record["results"]["score_set"]
    );
    // The record comes back, with the recipe.
    let opened = recipe_record(&archive).unwrap();
    for part in ["schema", "config", "package", "training_outcome"] {
        assert_eq!(opened[part], record[part]);
    }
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
    let linear = run_steps(
        json!([{"method_id": "models.regularized.ridge", "role": "regressor"}]),
        json!([{}]),
        &data,
    );
    let error = recipe_archive(&linear, N4aMemoryBudget::default());
    assert!(error.err().unwrap().to_string().contains("n4a-produce"));
}

#[test]
fn a_second_save_replaces_the_experiment_and_no_other_folder() {
    let run = |run_id: &str| {
        let request = json!({"dataset": data(), "pipeline":
            {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [SNV, LINE]}});
        with_toys(&[&toy("toy")], || {
            crate::pipeline_workflow::run(&request, "spectra", &library(), run_id)
        })
        .unwrap()
    };
    let folder = tempfile::tempdir().unwrap();
    let place = folder.path().join("experiment");
    let save = |record: &Value, place: &std::path::Path| crate::results::save_run(record, place);
    let first = run("first");
    crate::n4a::WRITES.set(0);
    save(&first, &place).unwrap();
    assert_eq!(crate::n4a::WRITES.get(), 1);
    let record = run("second");
    let saved = save(&record, &place).unwrap();
    assert!(saved.model_archive.unwrap().is_file());
    let index = std::fs::read_to_string(place.join("experiment.json")).unwrap();
    assert!(index.contains("second"), "{index}");
    let other = folder.path().join("photos");
    std::fs::create_dir(&other).unwrap();
    std::fs::write(other.join("a.txt"), "a").unwrap();
    assert!(save(&record, &other).is_err());
    assert!(other.join("a.txt").is_file());
}

/// A workspace in `folder` with this run.
fn saved(record: &Value, folder: &Path) -> impl Fn(Value) -> Result<Value, String> {
    let artifact = folder.join("experiment");
    crate::results::save_run(record, &artifact).unwrap();
    let root = folder.join("workspace");
    let library = library();
    let call = move |operation: Value| {
        let request = json!({"schema": "nirs4all.native-workspace.v1", "operation": operation});
        crate::native_workspace::execute(&root, &request.to_string(), Some(&library))
            .map(|receipt| receipt["result"].clone())
            .map_err(|error| error.to_string())
    };
    call(json!({"name": "create", "project_id": "runs"})).unwrap();
    call(json!({"name": "import_experiment", "artifact": artifact})).unwrap();
    call
}

#[test]
fn a_saved_run_predicts_from_the_workspace() {
    let data = data();
    let record = hosted(&toy("toy"), json!([SNV, LINE]), &data, json!({})).unwrap();
    let folder = tempfile::tempdir().unwrap();
    let call = saved(&record, folder.path());
    let values = &data["dataset"]["sources"][0]["array"]["values"];
    let ask = json!({"name": "predict_matrix", "run_id": "dsl-test", "x": values,
        "sample_ids": data["dataset"]["sample_ids"]});
    let conflict = json!({"name": "predict_matrix", "run_id": "dsl-test", "dataset": data,
        "sample_ids": data["dataset"]["sample_ids"]});
    assert!(call(conflict)
        .unwrap_err()
        .contains("give `dataset`, or `x`"));
    // The scores need no host.
    let view = call(json!({"name": "query", "run_id": "dsl-test", "arrays": false})).unwrap();
    assert_eq!(view["score_set"], record["results"]["score_set"]);
    let error = call(ask.clone()).unwrap_err();
    assert!(error.contains("needs a `toy` host"), "{error}");
    let host = toy("toy");
    let answer = with_toys(&[&host], || call(ask.clone())).unwrap();
    let mut without_names = ask;
    without_names["sample_ids"].take();
    let unnamed = with_toys(&[&host], || call(without_names)).unwrap();
    assert_eq!(unnamed["y_pred"], answer["y_pred"]);
    assert_eq!(unnamed["sample_ids"][1], "predict:2");
    assert_eq!(unnamed["row_identity"]["numbered_rows"][0], "predict:1");
    assert_eq!(answer["row_identity"]["numbered_rows"], json!([]));
    let expected = in_the_run(&record);
    for (id, row) in answer["sample_ids"]
        .as_array()
        .unwrap()
        .iter()
        .zip(answer["y_pred"].as_array().unwrap())
    {
        assert_eq!(json!(expected[id.as_str().unwrap()]), *row);
    }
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
    let record = run(steps, &data).unwrap();
    let results = &record["results"]["manifest"];
    let models = results["run"]["models"].as_object().unwrap();
    let bases = models
        .iter()
        .filter(|(_, model)| model["feeds_model"] == true);
    let bases = Vec::from_iter(bases.map(|(id, _)| id));
    assert_eq!(bases.len(), 2, "{bases:?}");
    let folder = tempfile::tempdir().unwrap();
    let call = saved(&record, folder.path());
    for (i, (id, alone)) in bases
        .iter()
        .zip([json!([scale_y, SNV, pls]), json!([scale_y, SCALE, last])])
        .enumerate()
    {
        let row = json!({"run_id": results["run_id"], "model_id": id,
            "variant_id": record["training_outcome"]["selected_variant_id"]});
        let base = crate::read_run::final_model(&record, Some(&row)).unwrap();
        let expected = in_the_run(&run(alone, &data).unwrap());
        series::close(&by_the_record(&base, &data), &expected);
        let path = folder.path().join(format!("{i}.n4a"));
        call(
            json!({"name":"export_model","run_id":results["run_id"],"row":row,"destination":path}),
        )
        .unwrap();
        let bytes = std::fs::read(path).unwrap();
        let archive = crate::n4a::open_owned_n4a_bytes(bytes.into(), Default::default()).unwrap();
        series::close(&replayed(&archive, &data).unwrap().0, &expected);
        assert_eq!(base["config"], record["config"]);
        let again_all = again(&archive, &data, RetrainMode::Full).unwrap();
        series::close(&replayed(&again_all.container, &data).unwrap().0, &expected);
        let transfer = RetrainMode::Transfer { new_model: None };
        let refused = again(&archive, &data, transfer).err().unwrap();
        assert!(refused.contains("use mode full"), "{refused}");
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
        crate::pipeline_workflow::run(&request, "spectra", &library(), "dsl-test").unwrap()
    };
    let archive = sealed(&run(&whole, json!(scored)));
    let made = again(&archive, &folded, RetrainMode::Full).unwrap();
    assert!(
        made.warnings
            .iter()
            .any(|warning| warning.contains("4 rows that scored the trials")),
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
    let run = crate::pipeline_workflow::run(&request, "spectra", &library(), "dsl-test").unwrap();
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
    let ask = |rows: Value| predict_rows(&archive, &rows, &library(), "run:rows");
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
        let mut asked = rows.clone();
        asked["model"] = record.clone();
        let shown = transform_rows(&archive, rows.clone(), &library(), "run:rows").unwrap();
        assert_eq!(shown["tables"][0]["sample_ids"], *names);
        let unnamed = if names == &numbers {
            numbers.clone()
        } else {
            json!([])
        };
        for answer in [
            crate::pipeline_workflow::predict(&asked, &library(), "rows").unwrap(),
            predict_rows(&archive, &rows, &library(), "run:rows").unwrap(),
        ] {
            let ids = &answer["outputs"][0]["predictions"][0]["sample_ids"];
            assert_eq!(ids, names);
            assert_eq!(answer["row_identity"]["numbered_rows"], unnamed);
        }
    }
}

#[test]
fn a_workspace_row_exports_its_own_refit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let steps = |alpha: Value| {
        let mut model = ridge();
        model["params"]["alpha"] = alpha;
        json!([{"model": model}])
    };
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "refit": {"top_k": 2},
        "dsl": steps(json!({"_or_": [0.1, 1000., 10.]}))});
    let record = run_with(Value::Null, &data, json!({"pipeline": recipe})).unwrap();
    let folder = tempfile::tempdir().unwrap();
    let call = saved(&record, folder.path());
    let view = call(json!({"name":"query","run_id":"dsl-test"})).unwrap();
    let rows = crate::results(&view, &json!({"name":"top"})).unwrap();
    assert_eq!(rows.len(), 3);
    for (i, row) in rows.iter().enumerate() {
        let path = folder.path().join("models").join(format!("{i}.n4a"));
        if i == 1 {
            // An export takes the place of an older file.
            std::fs::write(&path, "older").unwrap();
        }
        let answer =
            call(json!({"name":"export_model","run_id":"dsl-test","row":row,"destination":path}));
        if i == 2 {
            assert!(answer.unwrap_err().contains("top_k"));
            assert!(!path.exists());
            continue;
        }
        answer.unwrap();
        let bytes = std::fs::read(&path).unwrap();
        let archive = crate::n4a::open_owned_n4a_bytes(bytes.into(), Default::default()).unwrap();
        let direct = run(steps(row["params"]["alpha"].clone()), &data).unwrap();
        series::close(&replayed(&archive, &data).unwrap().0, &in_the_run(&direct));
        if i == 0 {
            // Without a row the winner is written, here in the place of its own file.
            call(json!({"name":"export_model","run_id":"dsl-test","destination":path})).unwrap();
            let bytes = std::fs::read(&path).unwrap();
            let archive =
                crate::n4a::open_owned_n4a_bytes(bytes.into(), Default::default()).unwrap();
            series::close(&replayed(&archive, &data).unwrap().0, &in_the_run(&direct));
        }
    }
}

#[test]
fn a_result_row_selects_the_same_refit_in_every_copy_of_the_run() {
    use crate::archive_command::models::load;
    use crate::read_run::{final_model, read_run};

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
    assert_eq!(run["other_refits"].as_array().unwrap().len(), 2);
    let folder = tempfile::tempdir().unwrap();
    let call = saved(&run, folder.path());
    let place = folder.path().join("experiment");
    let experiment = load(&place, false).unwrap().unwrap();
    let file = load(&place.join("model.n4a"), false).unwrap().unwrap();
    assert!(file.get("results").is_none());
    assert_eq!(by_the_record(&file, &data), by_the_record(&run, &data));
    let workspace = |row: &Value, name: &str| {
        let path = folder.path().join(name);
        call(json!({"name":"export_model","run_id":"dsl-test","row":row,"destination":path}))?;
        Ok::<_, String>(load(&path, false).unwrap().unwrap())
    };
    let mut rows = read_run(
        &run,
        &json!({"name":"query", "filters":{"partition":"val","fold_id":"avg"}}),
    )
    .unwrap();
    let missing = rows.remove(
        rows.iter()
            .position(|row| row["params"]["alpha"] == 1e8)
            .unwrap(),
    );
    assert_eq!(rows.len(), 7); // Two bases and a stack, two groups and their join, one ridge.
    let bits = |model: &Value| {
        by_the_record(model, &data)
            .into_values()
            .flatten()
            .map(f64::to_bits)
            .collect::<Vec<_>>()
    };
    for (i, row) in rows.iter().enumerate() {
        let expected = final_model(&run, Some(row)).unwrap();
        let values = bits(&expected);
        for selected in [
            final_model(&experiment, Some(row)).unwrap(),
            final_model(&file, Some(row)).unwrap(),
            workspace(row, &format!("{i}.n4a")).unwrap(),
        ] {
            assert_eq!(bits(&selected), values);
            assert_eq!(
                crate::read_run::model_name(&selected),
                crate::read_run::model_name(&expected)
            );
        }
    }
    let mut foreign = rows[0].clone();
    foreign["run_id"] = json!("another");
    let folds = read_run(&run, &json!({"name":"top","scope":"folds"})).unwrap();
    for (row, reason) in [
        (&foreign, "no final model"),
        (&missing, "top_k"),
        (&folds[0], "single fold"),
    ] {
        let refusal = final_model(&run, Some(row)).unwrap_err();
        assert!(refusal.contains(reason), "{refusal}");
        for other in [&experiment, &file] {
            assert_eq!(final_model(other, Some(row)).unwrap_err(), refusal);
        }
        assert_eq!(workspace(row, "refused.n4a").unwrap_err(), refusal);
    }
}

#[test]
fn final_choices_of_vsn() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let record = run(json!(["n4m:preprocessing.scatter.vsn", ridge()]), &data()).unwrap();
    let rows = crate::read_run::read_run(&record, &json!({"name":"choices"})).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["method_id"], "preprocessing.scatter.vsn");
    let entries = rows[0]["entries"].as_object().unwrap();
    assert_eq!(entries.len(), 3);
    for key in ["n_parameters", "tolerance", "correction"] {
        assert!(entries.contains_key(key));
    }
}

#[test]
fn no_final_choices_for_aom_preprocessing() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let record = run(json!(["n4m:aom_pop.aom_preprocessing", ridge()]), &data()).unwrap();
    let rows = crate::read_run::read_run(&record, &json!({"name":"choices"})).unwrap();
    assert!(rows.is_empty());
}

#[test]
fn final_choices_survive_the_file_experiment_and_workspace() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    use crate::archive_command::models::load;
    use crate::read_run::read_run;

    let model = json!({"class":"n4m:aom_pop.aom_pls", "params":{
        "max_components":1,"cv":3,"op_kinds":[0,9],"param_offsets":[0,0,3],"op_params":[5.,2.,1.]
    }});
    let record = run(json!([{"model":model}]), &data()).unwrap();
    let request = json!({"name":"choices"});
    let rows = read_run(&record, &request).unwrap();
    assert_eq!(rows.len(), 1);
    let row = &rows[0];
    assert_eq!(row["run_id"], "dsl-test");
    assert_eq!(row["method_id"], "aom_pop.aom_pls");
    assert_eq!(
        row["node_id"],
        record["package"]["output_bindings"][0]["node_id"]
    );
    assert_eq!(
        row["variant_id"],
        record["training_outcome"]["selected_variant_id"]
    );
    assert_eq!(
        row["entries"]["operator_names"],
        json!(["identity", "SG d1 w5 p2"])
    );
    assert!(row["entries"].get("coefficients").is_none());
    assert!(row["entries"].get("predictions").is_none());
    let step = json!({"method_id":"aom_pop.aom_pls","role":"regressor","params":model["params"]});
    let pipeline = json!({"steps":[step],"candidates":[{}]});
    let native = run_with(Value::Null, &data(), json!({"pipeline":pipeline})).unwrap();
    let native_rows = read_run(&native, &request).unwrap();
    assert_eq!(native_rows.len(), 1);
    assert_eq!(native_rows[0]["entries"], row["entries"]);
    let folder = tempfile::tempdir().unwrap();
    let call = saved(&record, folder.path());
    let place = folder.path().join("experiment");
    for path in [place.join("model.n4a"), place] {
        let opened = load(&path, false).unwrap().unwrap();
        assert_eq!(read_run(&opened, &request).unwrap(), rows);
    }
    let view = call(json!({"name": "query", "run_id": "dsl-test", "arrays": false})).unwrap();
    assert_eq!(crate::results(&view, &request).unwrap(), rows);
}

#[test]
fn final_choices_of_each_rank_and_the_only_holdout() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    use crate::read_run::read_run;

    let mut data = data();
    let request = json!({"name":"choices"});
    let ordinary = run(json!([SNV, {"model":ridge()}]), &data).unwrap();
    assert!(read_run(&ordinary, &request).unwrap().is_empty());
    assert!(ordinary["training_outcome"]["diagnostics"]
        .get("choices")
        .is_none());
    assert!(ordinary["results"]["manifest"]["run"]
        .get("choices")
        .is_none());

    let selector = json!({"class":"n4m:selection.variable_select","params":{"top_k":4}});
    let mut model = json!({"class":"n4m:aom_pop.ridge_global", "params":{
        "cv":3, "op_kinds":[0,7], "param_offsets":[0,0,1], "op_params":[1.]
    }});
    let steps = json!([selector, {"model":model}]);
    model["params"]["cv"] = json!({"_or_":[2,3]});
    let pipeline = json!({"schema":"dag-ml.pipeline-dsl.v1", "refit":{"top_k":2},
        "dsl":[selector, {"model":model}]});
    let ranked = run_with(Value::Null, &data, json!({"pipeline":pipeline})).unwrap();
    let rows = read_run(&ranked, &request).unwrap();
    assert_eq!(rows.len(), 4, "{rows:?}");
    assert_eq!(rows, crate::results(&ranked["results"], &request).unwrap());
    for model in [&ranked, &ranked["other_refits"][0]] {
        let variant = &model["training_outcome"]["selected_variant_id"];
        let own = rows.iter().filter(|row| row["variant_id"] == *variant);
        assert!(own.clone().any(|r| r["entries"]["selected_indices"]
            .as_array()
            .is_some_and(|indices| indices.len() == 4)));
        assert!(own.clone().any(|r| r["entries"]["chain_names"].is_array()
            && r["entries"]["candidate_scores"].is_array()));
        assert!(own.clone().all(|r| r["entries"].get("fold_ids").is_none()));
    }

    data["fold_ids"] = json!(vec![Value::Null; 12]);
    let ids = data["dataset"]["sample_ids"].as_array().unwrap();
    let fold = json!({"fold_id": "fold0", "train_sample_ids": &ids[4..], "validation_sample_ids": &ids[..4]});
    let held = run_with(
        steps,
        &data,
        json!({"folds":[fold], "refit_scope":"holdout_train"}),
    )
    .unwrap();
    assert_eq!(
        held["training_outcome"]["diagnostics"]["final_model_of_fold"]["fold_id"],
        "fold0"
    );
    let rows = read_run(&held, &request).unwrap();
    assert_eq!(rows.len(), 2);
    assert!(rows
        .iter()
        .any(|r| r["entries"]["selected_chain_id"].is_number()));
}
