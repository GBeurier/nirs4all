use super::*;
use crate::run_result::tests::{data, SCALE};
use std::ffi::OsString;
use std::sync::Arc;

fn recipe(id: &str, components: u32) -> Value {
    let class = "n4m:models.pls.pls_regression";
    let model = json!({"class": class, "params": {"n_components": components}});
    json!({"schema": "dag-ml.pipeline-dsl.v1",
        "dsl": {"id": id, "pipeline": [{"class": SCALE}, {"model": model}]}})
}

fn run(record: &Value, run_id: &str) -> Result<Value, RunError> {
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    crate::pipeline_workflow::run(record, "spectra", library.as_ref(), run_id)
}

fn command(root: &Path, name: &str, options: &[(&str, &str)]) -> Result<Value, String> {
    let folder = tempfile::tempdir().unwrap();
    let output = folder.path().join("output.json");
    let mut args: Vec<OsString> = vec![name.into(), "--workspace".into(), root.into()];
    args.extend(["--output".into(), output.clone().into()]);
    for (option, value) in options {
        args.extend([format!("--{option}").into(), OsString::from(value)]);
    }
    crate::archive_command::execute_archive_command(args).map_err(|error| error.to_string())?;
    Ok(serde_json::from_slice(&std::fs::read(output).unwrap()).unwrap())
}

fn stored_model(model: &std::path::Path) -> crate::n4a_owner_portable::StoredTraining {
    let budget = crate::n4a::N4aMemoryBudget::host_allocator();
    let file = crate::n4a_file::open_n4a_file(model, budget).unwrap();
    crate::n4a_owner_portable::read_stored_training(&file, budget).unwrap()
}

#[test]
fn the_workspace_of_a_run_keeps_its_success_and_its_failure() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("new").join("project");
    let mut request = json!({"datasets": [{"dataset": data()}],
        "pipelines": [recipe("good", 2), recipe("bad", 500)], "workspace": root});
    let answer = run(&request, "run:pair").unwrap();
    assert_eq!(answer["runs"].as_array().unwrap().len(), 1);
    let message = answer["failed"][0]["message"].as_str().unwrap();

    let runs = command(&root, "workspace-runs", &[]).unwrap();
    let shown = |field: &str| {
        let runs = runs.as_array().unwrap().iter();
        runs.map(|run| run[field].clone()).collect::<Vec<_>>()
    };
    assert_eq!(shown("run_id"), ["run:pair.1", "run:pair.2"]);
    assert_eq!(shown("name"), ["good", "bad"]);
    assert_eq!(shown("status"), ["finished", "failed"]);
    for run in runs.as_array().unwrap() {
        let date = |field: &str| run[field].as_str().unwrap().to_owned();
        assert!(date("started_at") <= date("completed_at"));
        assert!(date("completed_at").ends_with('Z'));
        assert_eq!(run["datasets"], runs[0]["datasets"]);
    }
    assert!(message.ends_with(runs[1]["error"].as_str().unwrap()));
    // A failed run is in no ranking.
    let best = command(&root, "workspace-best", &[]).unwrap();
    assert_eq!(best.as_array().unwrap().len(), 1);
    let counted = command(&root, "workspace-inspect", &[]).unwrap()["result"].take();
    assert_eq!(
        (&counted["runs"], &counted["failed_runs"]),
        (&json!(1), &json!(1))
    );

    // The recipe of the run, under a name, gives the same scores again.
    let label = [
        ("recipe-id", "best"),
        ("from-run", "run:pair.1"),
        ("tags", "pls, kept"),
    ];
    command(&root, "workspace-recipe-save", &label).unwrap();
    let found = command(&root, "workspace-recipes", &[("tag", "kept")]).unwrap();
    assert_eq!(
        found,
        json!([{"recipe_id": "best", "from_run": "run:pair.1",
        "tags": ["pls", "kept"]}])
    );
    let saved = command(&root, "workspace-recipe", &[("recipe-id", "best")]).unwrap();
    let again = json!({"dataset": data(), "pipeline": saved["pipeline"]});
    let again = run(&again, "run:again").unwrap();
    let query = json!({"name": "query", "run_id": "run:pair.1", "arrays": false});
    let stored = call(&root, query).unwrap()["result"].take();
    let reports = |results: &Value| results["score_set"]["reports"].clone();
    assert_eq!(reports(&stored), reports(&again["results"]));

    let model = temp.path().join("model.n4a");
    let named = |id| [("run-id", id), ("destination", model.to_str().unwrap())];
    assert!(command(&root, "workspace-export-model", &named("run:pair.2")).is_err());
    command(&root, "workspace-export-model", &named("run:pair.1")).unwrap();
    let trained = stored_model(&model);
    assert_eq!(
        trained.fit.scored().unwrap().0.run_id.as_str(),
        "run:pair.1"
    );

    // The run fails again, then it finishes: the catalog shows the last state only.
    request = json!({"dataset": data(), "pipeline": recipe("bad", 500), "workspace": root});
    run(&request, "run:pair.2").unwrap_err();
    let count = |command: &Value| command.as_array().unwrap().len();
    assert_eq!(count(&command(&root, "workspace-runs", &[]).unwrap()), 2);
    request["pipeline"] = recipe("bad", 1);
    run(&request, "run:pair.2").unwrap();
    let runs = command(&root, "workspace-runs", &[]).unwrap();
    assert_eq!(count(&runs), 2);
    assert_eq!(runs[1]["status"], "finished");
    for left in [1, 0] {
        let id = format!("run:pair.{}", 2 - left);
        command(&root, "workspace-remove-run", &[("run-id", &id)]).unwrap();
        assert_eq!(count(&command(&root, "workspace-runs", &[]).unwrap()), left);
    }
    assert!(command(&root, "workspace-remove-run", &[("run-id", "other")]).is_err());
}

/// The list of runs tells which run left a model out, and why.
#[test]
fn a_run_without_one_of_its_models_says_so_in_the_list() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let class = "n4m:models.pls.pls_regression";
    let model =
        |components| json!({"model": {"class": class, "params": {"n_components": components}}});
    let steps = json!([{"class": SCALE}, model(2), model(500)]);
    let recipe =
        json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": {"id": "two", "pipeline": steps}});
    let request = json!({"dataset": data(), "pipeline": recipe, "workspace": temp.path()});
    run(&request, "run:two").unwrap();
    let runs = command(temp.path(), "workspace-runs", &[]).unwrap();
    assert_eq!(
        (&runs[0]["status"], &runs[0]["failed_variants"]),
        (&json!("finished"), &json!(1))
    );
    let warnings = runs[0]["warnings"].to_string();
    assert!(
        warnings.contains("1 of 2 variants failed") && warnings.contains("500"),
        "{warnings}"
    );
}

/// Hours of trials are not lost when every one of them fails.
#[test]
fn a_failed_run_keeps_the_trials_of_its_search() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let model = json!({"class": "n4m:models.pls.pls_regression"});
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"model": model}],
        "tuning": {"sampler": "grid", "space": {"model__n_components": [500, 600]}}});
    let request = json!({"dataset": data(), "pipeline": recipe, "workspace": temp.path()});
    run(&request, "run:search").unwrap_err();
    let runs = command(temp.path(), "workspace-runs", &[]).unwrap();
    assert_eq!(runs[0]["status"], "failed");
    let trials = runs[0]["trials"].as_array().unwrap();
    assert_eq!(trials.len(), 2);
    for (trial, count) in trials.iter().zip([500, 600]) {
        assert_eq!(trial["params"], json!({"model__n_components": count}));
        assert_eq!(trial["status"], "failed");
        assert!(trial["error"]
            .as_str()
            .unwrap()
            .contains(&count.to_string()));
    }
}

/// A stored run has the choices, the predictions and the recipe of the run in memory.
#[test]
fn a_stored_run_keeps_its_choices_its_predictions_and_every_variant_of_its_recipe() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let pls = |params: Value| json!({"class": "n4m:models.pls.pls_regression", "params": params});
    let temp = tempfile::tempdir().unwrap();
    let rows = |id: &str| {
        let query = json!({"name": "query", "run_id": id, "arrays": true});
        let stored = call(temp.path(), query).unwrap()["result"].take();
        crate::results_read::read_results(&stored, &json!({"name": "query", "arrays": true}))
            .unwrap()
    };
    let recipe = |steps: Value| json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps});
    let search = json!({"sampler": "grid", "model_params": {"n_components": [1, 2, 3]}});
    let searched = json!([{"model": pls(json!({})), "finetune_params": search}]);
    let request =
        json!({"dataset": data(), "pipeline": recipe(searched), "workspace": temp.path()});
    let live = run(&request, "run:searched").unwrap();
    let read = json!({"name": "query", "arrays": true});
    let live = crate::results_read::read_results(&live["results"], &read).unwrap();
    assert_eq!(live, rows("run:searched"));
    let last = |rows: &[Value]| {
        let mut rows = rows.iter();
        let found = rows.find(|row| row["fold_id"] == "final" && row["partition"] == "test");
        found.unwrap().clone()
    };
    let (chosen, averaged) = (
        last(&live),
        live.iter().find(|row| row["fold_id"] == "avg").unwrap(),
    );
    assert_eq!(chosen["refit_context"], "standalone");
    assert_eq!(averaged["refit_context"], Value::Null);
    // The same number of components, written by hand, gives the same predictions.
    let alone = recipe(json!([{"model": pls(chosen["best_params"].clone())}]));
    run(
        &json!({"dataset": data(), "pipeline": alone, "workspace": temp.path()}),
        "run:alone",
    )
    .unwrap();
    assert!(chosen["best_params"]["n_components"].is_number());
    assert_eq!(last(&rows("run:alone"))["y_pred"], chosen["y_pred"]);

    let variants =
        json!([{"_or_": [null, {"class": SCALE}]}, {"model": pls(json!({"n_components": 2}))}]);
    for jobs in [1, 2] {
        let id = format!("run:jobs.{jobs}");
        let name = format!("kept.{jobs}");
        let mut request = json!({"dataset": data(), "pipeline": recipe(variants.clone()),
            "n_jobs": jobs, "workspace": temp.path()});
        run(&request, &id).unwrap();
        let label = [("recipe-id", name.as_str()), ("from-run", id.as_str())];
        command(temp.path(), "workspace-recipe-save", &label).unwrap();
        let saved = command(temp.path(), "workspace-recipe", &[("recipe-id", &name)]).unwrap();
        request["pipeline"] = saved["pipeline"].clone();
        request.as_object_mut().unwrap().remove("workspace");
        let again = run(&request, "run:again").unwrap();
        let found = again["training_outcome"]["variant_records"]
            .as_array()
            .unwrap();
        assert_eq!(found.len(), 2, "{saved}");
    }
}

/// The names of the classes come back from the workspace, for the rows and for its model file.
#[test]
fn a_workspace_keeps_the_names_of_the_classes() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let mut data = data();
    let names = Vec::from_iter((0..12).map(|row| ["Lot é", "b"][(row / 2) % 2]));
    data["dataset"]["y"] = json!({"dtype": "<U5", "shape": [12], "values": names});
    data["dataset"]["task_type"] = json!("classification");
    let model = json!({"model": {"class": "n4m:models.classification.pls_lda"}});
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [model]});
    let request = json!({"dataset": data, "pipeline": recipe, "workspace": temp.path()});
    let made = run(&request, "run:named").unwrap();
    let classes = json!([["Lot é", "b"]]);
    let query = json!({"name": "query", "run_id": "run:named", "arrays": true});
    let stored = call(temp.path(), query).unwrap()["result"].take();
    assert_eq!(stored["predictions"], made["results"]["predictions"]);
    let axes = stored["manifest"]["classification_axes"]
        .as_array()
        .unwrap();
    assert!(!axes.is_empty());
    for axis in axes {
        assert_eq!(axis["label_names"], classes[0]);
    }
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("model.n4a");
    let named = [
        ("run-id", "run:named"),
        ("destination", path.to_str().unwrap()),
    ];
    command(temp.path(), "workspace-export-model", &named).unwrap();
    let trained = stored_model(&path);
    let output = &trained.fit.scored().unwrap().1.output_bindings[0];
    assert_eq!(json!(output.class_labels), classes);
}

#[test]
fn a_stopped_run_and_an_unsupported_recipe_are_no_failed_runs() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("project");
    let request = json!({"dataset": data(), "pipeline": recipe("one", 2), "workspace": root});
    let watcher = crate::runs::RunWatcher {
        on_task: Arc::new(|_| ()),
        on_trial: Arc::new(|_| ()),
        stop: Arc::new(|| true),
    };
    let error = crate::runs::watch(watcher, || run(&request, "run:one")).unwrap_err();
    assert!(error.stopped, "{error}");
    // More variants than a run can hold.
    let mut large = request;
    large["pipeline"]["dsl"]["pipeline"][1]["model"]["params"]["n_components"] =
        json!({"_range_": [1, 20_000]});
    let error = run(&large, "run:two").unwrap_err();
    assert!(error.unsupported, "{error}");
    assert_eq!(command(&root, "workspace-runs", &[]).unwrap(), json!([]));
}

#[test]
fn the_folder_and_workspace_get_the_same_archive_once() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("workspace");
    let folder = temp.path().join("results");
    let request = json!({"dataset":data(),"pipeline":recipe("both",1),"workspace":root,"results_path":folder});
    crate::n4a::WRITES.set(0);
    let record = run(&request, "run:both").unwrap();
    assert_eq!(crate::n4a::WRITES.get(), 1);
    let run = folder.join("run-both");
    let exported = crate::n4a_owner_native::recipe_archive(&record, Default::default()).unwrap();
    assert_eq!(
        std::fs::read(run.join("model.n4a")).unwrap(),
        exported.archive_bytes()
    );
    let saved = call(&root, json!({"name":"list","verify_objects":true})).unwrap();
    let members = saved["result"]["runs"][0]["members"].as_object().unwrap();
    assert_eq!(members.len(), 5);
    for (name, member) in members {
        let file = root
            .join("objects")
            .join(member["sha256"].as_str().unwrap());
        assert_eq!(
            std::fs::read(run.join(name)).unwrap(),
            std::fs::read(file).unwrap()
        );
    }
    let blocked = folder.join("run-blocked");
    std::fs::write(&blocked, "occupied").unwrap();
    let answer = self::run(&request, "run:blocked").unwrap();
    assert!(answer["results"]["manifest"]["run"]["warnings"]
        .to_string()
        .contains("the results are not written"));
    let saved = call(&root, json!({"name":"list","verify_objects":true})).unwrap();
    assert_eq!(saved["result"]["runs"].as_array().unwrap().len(), 2);
    assert_eq!(std::fs::read_to_string(blocked).unwrap(), "occupied");
}

/// A folder without a catalog gets one experiment for each run, which a workspace imports.
#[test]
fn a_folder_of_results_gets_one_experiment_for_each_run() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let folder = temp.path().join("results");
    let mut request = json!({"datasets": [{"dataset": data()}],
        "pipelines": [recipe("a", 1), recipe("b", 2)], "results_path": folder});
    run(&request, "run:pair").unwrap();
    for name in ["run-pair.1", "run-pair.2"] {
        for file in ["experiment.json", "model.n4a"] {
            assert!(folder.join(name).join(file).is_file(), "{name}/{file}");
        }
    }
    let root = temp.path().join("project");
    ensure(&root).unwrap();
    let artifact = folder.join("run-pair.1");
    call(
        &root,
        json!({"name": "import_experiment", "artifact": artifact}),
    )
    .unwrap();

    // A model of two sources has its file too, and a run without a model writes its scores.
    let source = &mut request["datasets"][0]["dataset"]["dataset"]["sources"];
    let mut second = source[0].clone();
    second["name"] = json!("second");
    source.as_array_mut().unwrap().push(second);
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    crate::pipeline_workflow::run(&request, "", library.as_ref(), "run:two").unwrap();
    assert!(folder.join("run-two.1").join("model.n4a").is_file());
    for recipe in request["pipelines"].as_array_mut().unwrap() {
        recipe["refit"] = json!(false);
    }
    crate::pipeline_workflow::run(&request, "", library.as_ref(), "run:several").unwrap();
    assert!(folder
        .join("run-several.1")
        .join("experiment.json")
        .is_file());
    assert!(!folder.join("run-several.1").join("model.n4a").exists());
}

#[test]
fn a_run_that_cannot_be_written_keeps_its_result_with_a_warning() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let plain = run(
        &json!({"dataset": data(), "pipeline": recipe("a", 1)}),
        "run:a",
    )
    .unwrap();
    for (option, reason) in [
        ("workspace", "the run is not saved: "),
        ("results_path", "the results are not written: "),
    ] {
        let folder = temp.path().join(option);
        let options = json!({ option: folder });
        // The folder is lost while the run trains.
        let made = crate::run_options::with_options(&options, || {
            kept("run:a", &Value::Null, &Value::Null, || {
                let _ = std::fs::remove_dir_all(&folder);
                std::fs::write(&folder, "a file").unwrap();
                let native = crate::results_read::results_view(&plain["results"]).unwrap();
                let proofs = crate::n4a_owner_native::recipe_archive::proofs(&plain).unwrap();
                Ok(DslFit::Scored(Box::new((
                    plain.clone(),
                    native,
                    Some(proofs),
                ))))
            })
        });
        let DslFit::Scored(made) =
            made.unwrap_or_else(|error| panic!("{option}: {}", error.message))
        else {
            panic!("{option}: no scores");
        };
        let (mut made, native, _) = *made;
        made["results"] = native.into_value().unwrap();
        let warnings = &made["results"]["manifest"]["run"]["warnings"];
        let warnings = warnings.as_array().unwrap();
        let last = warnings.last().unwrap().as_str().unwrap();
        assert!(last.starts_with(reason), "{last}");
        assert!(last.ends_with("export it to keep it"), "{last}");
        crate::n4a_owner_native::recipe_archive(&made, Default::default()).unwrap();
    }
    // The error of a run that fails stays the first one.
    let folder = temp.path().join("failed");
    let made = crate::run_options::with_options(&json!({ "workspace": folder }), || {
        kept("run:b", &Value::Null, &Value::Null, || {
            let _ = std::fs::remove_dir_all(&folder);
            std::fs::write(&folder, "a file").unwrap();
            Err(RunError::from("the model did not fit"))
        })
    });
    let message = made.err().unwrap().message;
    let first = "the model did not fit. The failed run is not recorded: ";
    assert!(message.starts_with(first), "{message}");
}

#[test]
fn programs_that_create_the_same_workspace_at_once_all_get_it() {
    for _ in 0..20 {
        let folder = tempfile::tempdir().unwrap();
        let root = folder.path().join("shared");
        let start = Arc::new(std::sync::Barrier::new(8));
        let programs = (0..8).map(|_| {
            let (root, start) = (root.clone(), start.clone());
            std::thread::spawn(move || {
                start.wait();
                ensure(&root)
            })
        });
        let programs = programs.collect::<Vec<_>>();
        for program in programs {
            program.join().unwrap().unwrap();
        }
        assert!(root.join(CATALOG).is_file() && root.join("objects").is_dir());
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 2);
    }
}
