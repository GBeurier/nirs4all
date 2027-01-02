use super::*;
use crate::native_workspace::runs::tests::{cells, opened};
use crate::native_workspace::{Filter, Pins};
use crate::open_model::OpenModel;
use crate::run_output::RunOutput;
use crate::test_fixture::{request as asked, written};
use dag_ml_results::store::{Kept, Model, Partition, Predictor, RunStore};
use dag_ml_results::table::Answer;
use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::PathBuf;
use std::sync::Arc;

const SCALE: &str = "n4m:preprocessing.scaling.standard_scale";
const PLS: &str = "n4m:models.pls.pls_regression";
const TEST: [usize; 3] = [2, 5, 11];

/// Twelve rows, three of them for the test.
fn data() -> Value {
    let mut data = crate::test_fixture::dense_training_record();
    for row in TEST {
        data["dataset"]["partitions"]["values"][row] = json!("test");
    }
    data
}

fn recipe(id: &str, components: u32) -> Value {
    let model = json!({"class": PLS, "params": {"n_components": components}});
    json!({"schema": "dag-ml.pipeline-dsl.v1",
        "dsl": {"id": id, "pipeline": [{"class": SCALE}, {"model": model}]}})
}

fn steps(dsl: Value) -> Value {
    json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl})
}

fn library() -> PathBuf {
    std::env::var("NIRS4ALL_METHODS_LIB").unwrap().into()
}

fn run(record: &Value, run_id: &str) -> Result<RunOutput, RunError> {
    let run = crate::test_results::run(record, "spectra", &library(), run_id);
    run.map(|run| run.0)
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

fn ask(root: &Path, question: Value) -> Answer {
    let found = native_workspace::results(root, &Pins::default(), &Filter::default()).unwrap();
    crate::ask::ask(&found, &serde_json::from_value(question).unwrap()).unwrap()
}

fn listed(root: &Path) -> Value {
    call(root, json!({"name": "list", "verify_objects": true})).unwrap()["result"].take()
}

/// The values that the refit of `model` predicts for the rows of the test.
fn tested(store: &RunStore, model: u32) -> Vec<f64> {
    let mut all = store.evaluations.iter();
    let one = all.find(|one| {
        (one.model, one.partition, one.predictor) == (model, Partition::Test, Predictor::Refit)
    });
    let values = match &one.unwrap().predicted {
        Kept::Here(own) => own.values.clone(),
        Kept::InFile(number) => {
            let source = store.source.as_ref().unwrap();
            source.read(*number).unwrap().values
        }
        Kept::Dropped => panic!("no predictions"),
    };
    values.values().to_vec()
}

fn chosen(store: &RunStore) -> (u32, &Model) {
    let model = store.selection.as_ref().unwrap().chosen.unwrap();
    (model, &store.models[model as usize])
}

/// Predict the rows of the test from their spectra.
fn rows_of_the_test() -> Value {
    let data = data();
    let x = &data["dataset"]["sources"][0]["array"]["values"];
    json!(TEST.map(|row| &x[row]))
}

fn answered(answer: &Value) -> Vec<f64> {
    let values = answer["outputs"][0]["predictions"][0]["values"].clone();
    serde_json::from_value::<Vec<Vec<f64>>>(values)
        .unwrap()
        .concat()
}

fn assert_close(left: &[f64], right: &[f64]) {
    let same = |(a, b): (&f64, &f64)| (a - b).abs() < 1e-9;
    let all = left.len() == right.len() && left.iter().zip(right).all(same);
    assert!(all, "{left:?} {right:?}");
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
    assert_eq!(answer.stores.len(), 2);
    assert_eq!(answer.stores[1].failures.len(), 1);
    let message = answer.failed[0]["message"].as_str().unwrap();

    let runs = command(&root, "workspace-runs", &[]).unwrap();
    let shown = |field: &str| {
        let runs = runs.as_array().unwrap().iter();
        runs.map(|run| run[field].clone()).collect::<Vec<_>>()
    };
    assert_eq!(shown("run_id"), ["run:pair.2", "run:pair.1"]);
    assert_eq!(shown("name"), ["bad", "good"]);
    assert_eq!(shown("status"), ["failed", "finished"]);
    for run in runs.as_array().unwrap() {
        let date = |field: &str| run[field].as_str().unwrap().to_owned();
        assert!(date("started") <= date("completed"));
        assert!(date("completed").ends_with('Z'));
        assert_eq!(run["dataset"], runs[0]["dataset"]);
    }
    assert!(message.ends_with(runs[0]["error"].as_str().unwrap()));
    // A failed run is in no ranking.
    let best = command(&root, "workspace-runs", &[("order", "best")]).unwrap();
    assert_eq!(best.as_array().unwrap().len(), 1);
    let (_, model) = chosen(&answer.stores[0]);
    assert_eq!(best[0]["best"]["model"], model.id);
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
    let again = json!({"dataset": data(), "pipeline": saved["recipe"]});
    let again = run(&again, "run:again").unwrap();
    assert_eq!(opened(&root, "run:pair.1").scores, again.stores[0].scores);

    // The run fails again, then it finishes: the catalog shows the last state only.
    request = json!({"dataset": data(), "pipeline": recipe("bad", 500), "workspace": root});
    run(&request, "run:pair.2").unwrap_err();
    let runs = || {
        let runs = command(&root, "workspace-runs", &[]).unwrap();
        runs.as_array().unwrap().clone()
    };
    assert_eq!(runs().len(), 2);
    request["pipeline"] = recipe("bad", 1);
    run(&request, "run:pair.2").unwrap();
    assert_eq!(runs().len(), 2);
    assert!(runs().iter().all(|run| run["status"] == "finished"));
    for left in [1, 0] {
        let id = format!("run:pair.{}", 2 - left);
        command(&root, "workspace-remove-run", &[("run-id", &id)]).unwrap();
        assert_eq!(runs().len(), left);
    }
    assert!(command(&root, "workspace-remove-run", &[("run-id", "other")]).is_err());
}

/// The model in the workspace, the one of `predict_matrix` and the exported file are the same.
#[test]
fn a_model_of_the_workspace_predicts_what_its_run_predicted() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("project");
    let two = json!({"_or_": [1, 2]});
    let mut all = recipe("two", 1);
    all["dsl"]["pipeline"][1]["model"]["params"]["n_components"] = two;
    all["refit"] = json!({"top_k": 2});
    let request = json!({"dataset": data(), "pipeline": all, "workspace": root});
    let made = run(&request, "run:two").unwrap();
    let store = &made.stores[0];
    let (best, _) = chosen(store);
    for (at, id) in [
        (best, None),
        (0, Some(&*store.models[0].id)),
        (1, Some(&*store.models[1].id)),
    ] {
        let expected = tested(store, at);
        let rows = json!({"x": rows_of_the_test()});
        let model = native_workspace::model(&root, &Pins::default(), "run:two", id).unwrap();
        let answer = model.predict(asked(rows.clone()), &library(), "new");
        assert_close(&answered(&answer.unwrap()), &expected);

        let request = json!({"schema": SCHEMA, "operation": {"name": "predict_matrix",
            "run": "run:two", "model": id, "x": rows["x"]}});
        let answer = native_workspace::execute(&root, &request.to_string(), Some(&library()));
        assert_close(&answered(&answer.unwrap()["result"]), &expected);

        let path = temp.path().join(format!("{}.n4a", id.unwrap_or("best")));
        let mut named = vec![
            ("run-id", "run:two"),
            ("destination", path.to_str().unwrap()),
        ];
        named.extend(id.map(|id| ("model", id)));
        command(&root, "workspace-export-model", &named).unwrap();
        let file = OpenModel::open(&path, None).unwrap();
        let answer = file.predict(asked(rows), &library(), "new");
        assert_close(&answered(&answer.unwrap()), &expected);
    }
    // A dataset has the names of its rows already.
    let both = json!({"schema": SCHEMA, "operation": {"name": "predict_matrix",
        "run": "run:two", "dataset": data(), "sample_ids": ["a"]}});
    let both = written(both).to_string();
    let error = native_workspace::execute(&root, &both, Some(&library()));
    let error = error.unwrap_err().to_string();
    assert!(error.contains("give `dataset`, or `x`"), "{error}");
    let none = native_workspace::model(&root, &Pins::default(), "run:two", Some("other"));
    assert!(none.err().unwrap().to_string().contains("`other`"));
}

/// Results read from a snapshot do not see the runs that came after it, and their models open.
#[test]
fn the_results_of_a_snapshot_keep_its_state() {
    use crate::open_results::OpenResults;
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let train = |id: &str| {
        let request =
            json!({"dataset": data(), "pipeline": recipe(id, 1), "workspace": temp.path()});
        run(&request, &format!("run:{id}")).unwrap();
    };
    train("one");
    let request = json!({"schema": SCHEMA, "operation": {"name": "identity"}});
    let seen = native_workspace::execute(temp.path(), &request.to_string(), None).unwrap();
    let pins = |name: &str| {
        let pins = json!({name: seen["revision"], "expected_workspace_id": seen["workspace_id"]});
        serde_json::from_value::<Pins>(pins).unwrap()
    };
    let open = |pins: &Pins| OpenResults::of_workspace(temp.path(), pins, &Value::Null);
    let before = open(&pins("expected_revision")).unwrap();
    train("two");
    let ids = |results: &OpenResults| {
        let stores = results.results().stores.iter();
        stores.map(|store| store.run.id.clone()).collect::<Vec<_>>()
    };
    let snapshot = open(&pins("at_revision")).unwrap();
    assert_eq!(ids(&snapshot), ["run:one"]);
    for results in [&before, &snapshot] {
        assert!(results.model(None).is_ok());
    }
    assert_eq!(ids(&open(&Pins::default()).unwrap()).len(), 2);
    let error = open(&pins("expected_revision")).err().unwrap();
    assert!(error.contains("revision_conflict"), "{error}");
}

/// The list of runs tells which run left a model out, and its results say why.
#[test]
fn a_run_without_one_of_its_models_says_so_in_the_list() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let model =
        |components| json!({"model": {"class": PLS, "params": {"n_components": components}}});
    let pipeline = json!([{"class": SCALE}, model(2), model(500)]);
    let recipe = steps(json!({"id": "two", "pipeline": pipeline}));
    let request = json!({"dataset": data(), "pipeline": recipe, "workspace": temp.path()});
    run(&request, "run:two").unwrap();
    let runs = command(temp.path(), "workspace-runs", &[]).unwrap();
    assert_eq!(
        (&runs[0]["status"], &runs[0]["n_failed"]),
        (&json!("finished"), &json!(1))
    );
    let warnings = opened(temp.path(), "run:two").run.warnings.join(" ");
    assert!(warnings.contains("500"), "{warnings}");
}

/// Hours of trials are not lost when every one of them fails.
#[test]
fn a_failed_run_keeps_the_trials_of_its_search() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"model": {"class": PLS}}],
        "tuning": {"sampler": "grid", "space": {"model__n_components": [500, 600]}}});
    let request = json!({"dataset": data(), "pipeline": recipe, "workspace": temp.path()});
    run(&request, "run:search").unwrap_err();
    let runs = command(temp.path(), "workspace-runs", &[]).unwrap();
    assert_eq!(runs[0]["status"], "failed");
    let trials = runs[0]["trials"].as_array().unwrap();
    assert_eq!(trials.len(), 2);
    for (trial, count) in trials.iter().zip([500, 600]) {
        assert_eq!(trial["params"], json!({"model__n_components": count}));
        assert_eq!(trial["state"], "failed");
        let error = trial["error"].as_str().unwrap();
        assert!(error.contains(&count.to_string()), "{error}");
    }
    let answer = ask(temp.path(), json!({"ask": {"what": "searches"}}));
    assert_eq!(cells(&answer, "state"), ["failed", "failed"]);
}

/// A stored run is the run in memory, and its recipe has every variant.
#[test]
fn a_stored_run_is_the_same_as_in_memory() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let pls = |params: Value| json!({"class": PLS, "params": params});
    let temp = tempfile::tempdir().unwrap();
    let search = json!({"sampler": "grid", "model_params": {"n_components": [1, 2, 3]}});
    let searched = steps(json!([{"model": pls(json!({})), "finetune_params": search}]));
    let request = json!({"dataset": data(), "pipeline": searched, "workspace": temp.path()});
    let live = run(&request, "run:searched").unwrap();
    let live = &*live.stores[0];
    let stored = opened(temp.path(), "run:searched");
    assert_eq!(stored.models, live.models);
    assert_eq!(stored.fits, live.fits);
    assert_eq!(stored.scores, live.scores);
    assert_eq!(stored.selection, live.selection);
    assert_eq!(stored.searches, live.searches);
    let (model, _) = chosen(live);
    assert_eq!(tested(&stored, model), tested(live, model));
    let answer = ask(temp.path(), json!({"ask": {"what": "searches"}}));
    let trials = live.searches.iter().map(|search| search.trials.len());
    assert_eq!(cells(&answer, "trial").len(), trials.sum::<usize>());

    // The same number of components, written by hand, gives the same predictions.
    let refit = live.fits.iter().find(|fit| fit.fold.is_none()).unwrap();
    let found = match refit.params.get("n_components") {
        Some(count) => count,
        None => &live.models[model as usize].params["n_components"],
    };
    let alone = steps(json!([{"model": pls(json!({"n_components": found}))}]));
    let request = json!({"dataset": data(), "pipeline": alone, "workspace": temp.path()});
    run(&request, "run:alone").unwrap();
    let alone = opened(temp.path(), "run:alone");
    assert_close(&tested(&alone, 0), &tested(live, model));

    let variants =
        json!([{"_or_": [null, {"class": SCALE}]}, {"model": pls(json!({"n_components": 2}))}]);
    for jobs in [1, 2] {
        let id = format!("run:jobs.{jobs}");
        let name = format!("kept.{jobs}");
        let mut request = json!({"dataset": data(), "pipeline": steps(variants.clone()),
            "n_jobs": jobs, "workspace": temp.path()});
        run(&request, &id).unwrap();
        let label = [("recipe-id", name.as_str()), ("from-run", id.as_str())];
        command(temp.path(), "workspace-recipe-save", &label).unwrap();
        let saved = command(temp.path(), "workspace-recipe", &[("recipe-id", &name)]).unwrap();
        request["pipeline"] = saved["recipe"].clone();
        request.as_object_mut().unwrap().remove("workspace");
        let again = run(&request, "run:again").unwrap();
        assert_eq!(again.stores[0].models.len(), 2, "{saved}");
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
    let recipe = steps(json!([{"model": {"class": "n4m:models.classification.pls_lda"}}]));
    let request = json!({"dataset": data, "pipeline": recipe, "workspace": temp.path()});
    let made = run(&request, "run:named").unwrap();
    let stored = opened(temp.path(), "run:named");
    let classes = ["Lot é", "b"];
    let own = stored.samples.targets[0].classes.as_ref().unwrap();
    assert_eq!(*own, classes);
    assert_eq!(stored.samples, made.stores[0].samples);
    assert_eq!(tested(&stored, 0), tested(&made.stores[0], 0));
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("model.n4a");
    let named = [
        ("run-id", "run:named"),
        ("destination", path.to_str().unwrap()),
    ];
    command(temp.path(), "workspace-export-model", &named).unwrap();
    let facts = OpenModel::open(&path, None).unwrap().facts();
    assert_eq!(facts["class_names"], json!(classes));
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

/// The names of the files of a folder and of the folders in it.
fn names_in(folder: &Path) -> BTreeSet<String> {
    let mut names = BTreeSet::new();
    for file in std::fs::read_dir(folder).unwrap() {
        let path = file.unwrap().path();
        let name = path.file_name().unwrap().to_str().unwrap().to_owned();
        match path.is_dir() {
            true => names.extend(names_in(&path).iter().map(|own| format!("{name}/{own}"))),
            false => drop(names.insert(name)),
        }
    }
    names
}

#[test]
fn the_folder_and_the_workspace_get_the_same_files_written_once() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("workspace");
    let folder = temp.path().join("results");
    let request = json!({"dataset": data(), "pipeline": recipe("both", 1), "workspace": root,
        "results_path": folder});
    crate::n4a::WRITES.set(0);
    let made = run(&request, "run:both").unwrap();
    assert_eq!(crate::n4a::WRITES.get(), 1);
    let own = folder.join("run-both");
    let runs = listed(&root)["runs"].take();
    let members = runs[0]["members"].as_object().unwrap();
    assert_eq!(
        members.keys().cloned().collect::<BTreeSet<_>>(),
        names_in(&own)
    );
    let model = crate::run_folder::model_file(&made.stores[0].models[0].id);
    assert!(members.contains_key(&model), "{members:?}");
    for (name, hash) in members {
        let object = root.join("objects").join(hash.as_str().unwrap());
        assert_eq!(
            std::fs::read(own.join(name)).unwrap(),
            std::fs::read(object).unwrap()
        );
    }

    // What is no folder of results stays, and the workspace has the run.
    let blocked = folder.join("run-blocked");
    std::fs::write(&blocked, "occupied").unwrap();
    let answer = run(&request, "run:blocked").unwrap();
    let header = &answer.stores[0].run;
    let warning = header.warnings.last().unwrap();
    assert!(
        warning.starts_with("the results are not written: "),
        "{warning}"
    );
    assert!(!warning.contains("export it"), "{warning}");
    let notice = header.notices.last().unwrap();
    assert!(notice.contains(root.to_str().unwrap()), "{notice}");
    assert_eq!(listed(&root)["runs"].as_array().unwrap().len(), 2);
    assert_eq!(std::fs::read_to_string(blocked).unwrap(), "occupied");
}

/// A folder without a catalog gets one folder for each run, which a workspace adds.
#[test]
fn a_folder_of_results_gets_one_folder_for_each_run() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let folder = temp.path().join("results");
    let mut request = json!({"datasets": [{"dataset": data()}],
        "pipelines": [recipe("a", 1), recipe("b", 2)], "results_path": folder});
    let made = run(&request, "run:pair").unwrap();
    let models = |name: &str| {
        let names = names_in(&folder.join(name));
        assert!(names.contains("run.json"), "{names:?}");
        names.iter().filter(|name| name.ends_with(".n4a")).count()
    };
    assert_eq!((models("run-pair.1"), models("run-pair.2")), (1, 1));
    // The folder opens as the results of all its runs.
    let all = crate::run_folder::open(&folder).unwrap();
    let ids = all.stores.iter().map(|store| store.run.id.as_str());
    assert_eq!(ids.collect::<Vec<_>>(), ["run:pair.1", "run:pair.2"]);
    let root = temp.path().join("project");
    ensure(&root).unwrap();
    let add = json!({"name": "add", "results": folder.join("run-pair.1")});
    call(&root, add).unwrap();
    assert_eq!(opened(&root, "run:pair.1").scores, made.stores[0].scores);

    // A model of two sources has its file too, and a run without a refit writes its scores.
    let sources = &mut request["datasets"][0]["dataset"]["dataset"]["sources"];
    let mut second = sources[0].clone();
    second["name"] = json!("second");
    sources.as_array_mut().unwrap().push(second);
    crate::test_results::run(&request, "", &library(), "run:two").unwrap();
    assert_eq!(models("run-two.1"), 1);
    for recipe in request["pipelines"].as_array_mut().unwrap() {
        recipe["refit"] = json!(false);
    }
    crate::test_results::run(&request, "", &library(), "run:several").unwrap();
    assert_eq!(models("run-several.1"), 0);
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
                let store = (*plain.stores[0]).clone();
                Ok(Box::new((plain.runs[0].clone(), store)))
            })
        });
        let made = made.unwrap_or_else(|error| panic!("{option}: {}", error.message));
        let (trained, store) = *made;
        let last = store.run.warnings.last().unwrap();
        assert!(last.starts_with(reason), "{last}");
        assert!(last.ends_with("export it to keep it"), "{last}");
        crate::run_folder::files(&trained, &store).unwrap();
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
