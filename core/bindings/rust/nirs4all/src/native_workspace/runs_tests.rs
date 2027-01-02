//! Runs whose scores are known by hand: each model misses every measured value by the same number, so
//! this number is its RMSE. They need no library of Methods.
use std::collections::BTreeMap;
use std::path::PathBuf;

use dag_ml_core::Matrix;
use dag_ml_results::store::{
    Evaluation, Fit, Model, Output, Partition, Predicted, Ranked, RowRole, Samples, Selection,
    Target,
};
use dag_ml_results::table::Answer;

use super::*;
use crate::native_workspace::{
    execute, load_predictions, results as results_of, save_predictions, CATALOG, LOCK, SCHEMA,
};

const MEASURED: [f64; 4] = [1.0, 2.0, 3.0, 5.0];

pub(crate) fn call(root: &Path, operation: Value) -> Result<Value> {
    let request = json!({"schema": SCHEMA, "operation": operation});
    execute(root, &request.to_string(), None)
}

fn refused(root: &Path, operation: Value, reason: &str) {
    let error = call(root, operation.clone()).unwrap_err().to_string();
    assert!(error.contains(reason), "{operation}: {error}");
}

pub(crate) fn create(folder: &Path, name: &str) -> PathBuf {
    let root = folder.join(name);
    call(&root, json!({"name": "create", "project_id": "test"})).unwrap();
    root
}

/// A run with the models `<id>-0`, `<id>-1`… that predict the test rows with these errors.
pub(crate) fn store(id: &str, dataset: &str, day: u32, errors: &[f64]) -> RunStore {
    let rows = (0..MEASURED.len() as u32).collect::<Arc<[u32]>>();
    let column = |values: Vec<f64>| Matrix::new(values, MEASURED.len()).unwrap();
    let ranked = (0..).zip(errors).map(|(model, error)| Ranked {
        model,
        value: error.abs(),
    });
    let mut ranked = ranked.collect::<Vec<_>>();
    ranked.sort_by(|a, b| a.value.total_cmp(&b.value));
    let chosen = ranked.first().map(|first| first.model);
    let mut store = RunStore {
        run: RunHeader {
            id: id.into(),
            name: format!("recipe of {id}"),
            dataset: dataset.into(),
            dataset_id: format!("rows of {dataset}"),
            recipe_id: "recipe-1".into(),
            recipe: json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"class": "n4m:snv"}]}),
            started: Some(format!("2026-12-{day:02}T08:00:00Z")),
            completed: Some(format!("2026-12-{day:02}T09:00:00Z")),
            ..RunHeader::default()
        },
        samples: Samples {
            names: rows.iter().map(|row| format!("s{row}")).collect(),
            role: vec![RowRole::Test; MEASURED.len()],
            targets: vec![Target {
                name: "protein".into(),
                ..Target::default()
            }],
            measured: column(MEASURED.to_vec()),
            ..Samples::default()
        },
        selection: Some(Selection {
            score: "test.rmse".into(),
            objective: Some(MetricObjective::Minimize),
            ranked,
            chosen,
            effective: chosen,
            ..Selection::default()
        }),
        ..RunStore::default()
    };
    for (at, error) in (0..).zip(errors) {
        store.models.push(Model {
            id: format!("{}-{at}", id.replace(':', "-")),
            recipe_id: format!("recipe-{at}"),
            name: format!("model {at}"),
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
            predicted: Kept::Here(Arc::new(Predicted {
                values: column(MEASURED.iter().map(|value| value + error).collect()),
                ..Predicted::default()
            })),
            ..Evaluation::default()
        });
    }
    store.seal();
    store
}

/// A complete `.n4a` file that holds `text`, and no model.
pub(crate) fn archive(text: &str) -> Vec<u8> {
    use crate::n4a::*;
    let manifest = json!({"schema": N4A_SCHEMA, "schema_version": 1, "minimum_reader_version": 1,
        "container_id": "workspace-test", "required_features": [],
        "physical_profile": N4A_PHYSICAL_PROFILE,
        "members": [{"path": "note.txt", "byte_length": 0, "sha256": ""}],
        "artifacts": [{"id": "note", "kind": "attachment", "owner": "test",
            "content_type": {"id": "test.note.v1", "version": 1},
            "identity": {"owner": "test", "schema": "test.note.v1", "schema_version": 1,
                "fingerprint_profile": "test", "fingerprint": "note"},
            "storage": {"kind": "embedded", "root_member": "note.txt", "member_paths": ["note.txt"]},
            "requirements": null}],
        "links": [], "entrypoints": []});
    let request = N4aWriteRequest {
        manifest: serde_json::from_value(manifest).unwrap(),
        members: vec![N4aMemberInput {
            path: "note.txt",
            bytes: text.as_bytes(),
        }],
    };
    write_n4a_bytes(request, N4aMemoryBudget::default())
        .unwrap()
        .1
}

/// The files of a run. Its models have files with these texts.
pub(crate) fn files(store: &RunStore, texts: &[&str]) -> Vec<(String, Vec<u8>)> {
    let mut files = store.files(&Parts::all()).unwrap();
    for (model, text) in store.models.iter().zip(texts) {
        files.push((model_file(&model.id), archive(text)));
    }
    files
}

fn write(folder: &Path, store: &RunStore, texts: &[&str]) {
    crate::run_folder::write(folder, &files(store, texts)).unwrap();
}

fn find(root: &Path, mut filter: Value) -> Vec<Value> {
    filter["name"] = json!("find_runs");
    let found = call(root, filter).unwrap()["result"].take();
    found.as_array().unwrap().clone()
}

fn ids(root: &Path, filter: Value) -> Vec<String> {
    let found = find(root, filter).into_iter();
    found
        .map(|entry| entry["run_id"].as_str().unwrap().into())
        .collect()
}

/// The cells of a column of an answer.
pub(crate) fn cells(answer: &Answer, name: &str) -> Vec<Value> {
    let table = &answer.tables[0];
    let found = table.columns.iter().find(|(own, _)| own == name);
    let (_, column) = found.unwrap_or_else(|| panic!("no column {name}"));
    let cell = |row: usize| match column {
        Column::Number(cells) => json!(cells[row]),
        Column::Integer(cells) => json!(cells[row]),
        Column::Bool(cells) => json!(cells[row]),
        Column::Text(cells) => json!(cells.values.get(cells.codes[row] as usize)),
    };
    (0..table.rows).map(cell).collect()
}

/// The digest and the size of each object.
fn objects(root: &Path) -> BTreeMap<String, u64> {
    let found = fs::read_dir(root.join("objects")).unwrap();
    let found = found.map(|object| {
        let object = object.unwrap();
        let name = object.file_name().into_string().unwrap();
        (name, object.metadata().unwrap().len())
    });
    found.filter(|(name, _)| name != LOCK).collect()
}

pub(crate) fn opened(root: &Path, run: &str) -> Arc<RunStore> {
    let filter = Filter {
        run: Some(OneOrMore::One(run.into())),
        ..Filter::default()
    };
    let found = results_of(root, &Pins::default(), &filter).unwrap();
    found.stores[0].clone()
}

/// The numbers that the model at this place predicts, read from the workspace.
fn predicted(store: &RunStore, model: u32) -> std::result::Result<Vec<f64>, String> {
    let mut all = store.evaluations.iter();
    match all.find(|one| one.model == model).unwrap().predicted {
        Kept::InFile(number) => {
            let read = store.source.as_ref().unwrap().read(number)?;
            Ok(read.values.values().to_vec())
        }
        ref other => Err(format!("{other:?}")),
    }
}

#[test]
fn runs_are_listed_and_ranked_without_a_file() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    for (id, dataset, day, errors) in [
        ("a", "corn", 1, vec![0.5, 0.25]),
        ("b", "wheat", 2, vec![1.0]),
        ("c", "corn", 3, vec![-0.125, 2.0, 4.0]),
        ("d", "corn", 4, vec![0.75]),
    ] {
        save(&root, &files(&store(id, dataset, day, &errors), &["x"])).unwrap();
    }
    call(
        &root,
        json!({"name": "record_failed_run", "run_id": "e", "recipe": "large", "dataset": "corn",
            "error": "no memory", "started": "2026-12-05T08:00:00Z"}),
    )
    .unwrap();
    for object in objects(&root).keys() {
        fs::remove_file(root.join("objects").join(object)).unwrap();
    }

    assert_eq!(ids(&root, json!({})), ["e", "d", "c", "b", "a"]);
    let corn = json!({"dataset": "corn", "order": "best"});
    let ranked = find(&root, corn.clone());
    assert_eq!(ids(&root, corn), ["c", "a", "d"]);
    let best = json!({"model": "c-0", "name": "model 0", "score": "test.rmse", "value": 0.125,
        "test": 0.125, "objective": "minimize", "unit": "scan"});
    assert_eq!(ranked[0]["best"], best);
    assert_eq!(ranked[1]["best"]["model"], "a-1");
    assert_eq!(ranked[1]["best"]["value"], 0.25);
    assert_eq!(
        (&ranked[0]["n_models"], &ranked[0]["n_failed"]),
        (&json!(3), &json!(0))
    );
    for (field, value) in [
        ("name", "recipe of c"),
        ("dataset_id", "rows of corn"),
        ("recipe_id", "recipe-1"),
        ("task", "regression"),
        ("status", "finished"),
        ("started", "2026-12-03T08:00:00Z"),
        ("completed", "2026-12-03T09:00:00Z"),
    ] {
        assert_eq!(ranked[0][field], value, "{field}");
    }
    assert!(ranked[0]["members"]["run.json"].is_string());
    // Each dataset has its own ranking.
    assert_eq!(ids(&root, json!({"order": "best"})), ["c", "a", "d", "b"]);

    assert_eq!(ids(&root, json!({"run": ["a", "c"]})), ["c", "a"]);
    assert_eq!(ids(&root, json!({"dataset": ["wheat", "rice"]})), ["b"]);
    let days = json!({"started": {"min": "2026-12-02", "max": "2026-12-03"}});
    assert_eq!(ids(&root, days), ["c", "b"]);
    let hours = json!({"started": {"min": "2026-12-03T08:00:01Z"}});
    assert_eq!(ids(&root, hours), ["e", "d"]);
    let both = find(&root, json!({"status": ["failed", "finished"]}));
    assert_eq!(both, find(&root, json!({})));
    let failed = find(&root, json!({"status": "failed"}));
    assert_eq!(failed.len(), 1);
    assert_eq!(
        (&failed[0]["name"], &failed[0]["error"]),
        (&json!("large"), &json!("no memory"))
    );
    refused(
        &root,
        json!({"name": "find_runs", "run": "f"}),
        "no run `f`",
    );
    refused(
        &root,
        json!({"name": "find_runs", "status": "done"}),
        "done",
    );
}

#[test]
fn the_highest_accuracy_is_the_best() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    let classes = |values: &[f64]| Matrix::new(values.to_vec(), values.len()).unwrap();
    for (id, predicted, score) in [
        ("weak", [0.0, 1.0, 1.0, 0.0], 0.5),
        ("good", [0.0, 1.0, 0.0, 1.0], 1.0),
    ] {
        let mut run = store(id, "corn", 1, &[0.0]);
        run.run.task = Task::Classification;
        run.samples.targets[0].classes = Some(vec!["low".into(), "high".into()]);
        run.samples.measured = classes(&[0.0, 1.0, 0.0, 1.0]);
        run.evaluations[0].predicted = Kept::Here(Arc::new(Predicted {
            values: classes(&predicted),
            ..Predicted::default()
        }));
        let selection = run.selection.as_mut().unwrap();
        selection.score = "test.balanced_accuracy".into();
        selection.objective = Some(MetricObjective::Maximize);
        selection.ranked[0].value = score;
        run.seal();
        save(&root, &files(&run, &[])).unwrap();
    }
    let ranked = find(&root, json!({"order": "best"}));
    let shown = ranked.iter().map(|entry| {
        let best = &entry["best"];
        (
            entry["run_id"].as_str().unwrap(),
            best["value"].as_f64().unwrap(),
        )
    });
    assert_eq!(shown.collect::<Vec<_>>(), [("good", 1.0), ("weak", 0.5)]);
    assert_eq!(ranked[0]["task"], "classification");
}

#[test]
fn a_folder_of_one_run_or_of_a_call_is_added() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    let (first, second) = (
        store("run:a", "corn", 1, &[0.5]),
        store("run:b", "corn", 2, &[0.25, 1.0]),
    );
    let folder = temp.path().join("call");
    let mut all = Vec::new();
    for (name, run) in [("run-a", &first), ("run-b", &second)] {
        let own = files(run, &["model"]).into_iter();
        all.extend(own.map(|(file, bytes)| (format!("{name}/{file}"), bytes)));
    }
    let names = json!({"runs": ["run-a", "run-b"]}).to_string();
    all.push(("call.json".into(), names.into_bytes()));
    crate::run_folder::write(&folder, &all).unwrap();

    let add = json!({"name": "add", "results": folder});
    let added = call(&root, add.clone()).unwrap();
    assert_eq!(added["revision"], 2);
    assert_eq!(added["result"]["runs"][1]["run_id"], "run:b");
    assert_eq!(
        added["result"]["runs"][1]["members"]["models/run-b-0.n4a"],
        digest(&archive("model"))
    );
    let read = opened(&root, "run:b");
    assert_eq!(read.scores, second.scores);
    assert_eq!(read.selection, second.selection);
    assert_eq!(predicted(&read, 1).unwrap(), [2.0, 3.0, 4.0, 6.0]);
    call(&root, json!({"name": "verify_objects"})).unwrap();

    // The same runs again change nothing. A model that was refitted later is added to its run.
    assert_eq!(call(&root, add).unwrap()["revision"], 2);
    let alone = temp.path().join("alone");
    write(&alone, &second, &["model", "other"]);
    let add = json!({"name": "add", "results": alone});
    let again = call(&root, add.clone()).unwrap();
    assert_eq!(again["revision"], 3);
    assert!(again["result"]["runs"][0]["members"]["models/run-b-1.n4a"].is_string());
    assert_eq!(ids(&root, json!({})), ["run:b", "run:a"]);

    // Another run under a known id, and a damaged model, leave the workspace as it was.
    write(&alone, &store("run:b", "corn", 9, &[0.25]), &[]);
    refused(&root, add.clone(), "another id");
    write(&alone, &store("run:c", "corn", 9, &[0.25]), &["model"]);
    fs::write(alone.join(model_file("run-c-0")), "damaged").unwrap();
    refused(&root, add, "run-c-0.n4a");
    assert_eq!(call(&root, json!({"name": "list"})).unwrap()["revision"], 3);
}

#[test]
fn a_run_is_added_with_its_project_and_the_models_that_it_wrote() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    let run = store("a", "corn", 1, &[0.5, 1.0]);
    let folder = temp.path().join("run");
    // `run.json` names the model files, as a saved run does.
    let write_known = |models: &[&str]| {
        let mut all = files(&run, models);
        let known = (0..).zip(models).map(|(at, text)| {
            let name = model_file(&format!("a-{at}"));
            (name, json!(digest(&archive(text))))
        });
        let known = known.collect::<serde_json::Map<_, _>>();
        let (_, text) = all.iter_mut().find(|(name, _)| name == RUN).unwrap();
        let mut told: Value = serde_json::from_slice(text).unwrap();
        told["model_files"] = known.into();
        *text = serde_json::to_vec_pretty(&told).unwrap();
        crate::run_folder::write(&folder, &all).unwrap();
    };
    let add = json!({"name": "add", "results": folder, "project": "harvest"});
    write_known(&["first"]);
    let added = call(&root, add.clone()).unwrap();
    assert_eq!(added["result"]["runs"][0]["project"], "harvest");
    // A model that was fitted later belongs to the same run, which keeps its project.
    write_known(&["first", "second"]);
    let more = json!({"name": "add", "results": folder});
    let more = call(&root, more).unwrap();
    assert_eq!(more["revision"], 2);
    let entry = &more["result"]["runs"][0];
    assert_eq!(entry["project"], "harvest");
    assert_eq!(entry["sha256"], added["result"]["runs"][0]["sha256"]);
    let mut other = add.clone();
    other["project"] = json!("trial");
    assert_eq!(call(&root, other).unwrap()["revision"], 3);
    assert_eq!(ids(&root, json!({"project": "trial"})), ["a"]);
    let mut blank = add.clone();
    blank["project"] = json!(" ");
    refused(&root, blank, "give the project a name");
    fs::write(folder.join(model_file("a-1")), archive("changed")).unwrap();
    refused(&root, add, "is not the model file of this run");
}

#[test]
fn damaged_predictions_do_not_replace_the_good_ones() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    let folder = temp.path().join("run");
    write(&folder, &store("a", "corn", 1, &[0.5]), &[]);
    let add = json!({"name": "add", "results": folder});
    call(&root, add.clone()).unwrap();
    let file = folder.join("predictions.parquet");
    let mut bytes = fs::read(&file).unwrap();
    let half = bytes.len() / 2;
    bytes[4..half].fill(0);
    fs::write(&file, bytes).unwrap();
    refused(&root, add, "the predictions cannot be read");
    let named = json!({"name": "save_predictions", "saved_as": "new", "predictions": folder});
    refused(&root, named, "the predictions cannot be read");
    assert_eq!(call(&root, json!({"name": "list"})).unwrap()["revision"], 1);
    assert_eq!(
        predicted(&opened(&root, "a"), 0).unwrap(),
        [1.5, 2.5, 3.5, 5.5]
    );
}

#[test]
fn an_exported_run_is_the_same_in_another_workspace() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    save(&root, &files(&store("a", "corn", 1, &[0.5]), &["x"])).unwrap();
    let folder = temp.path().join("run");
    let export = json!({"name": "export_run", "run": "a", "destination": folder});
    call(&root, export.clone()).unwrap();
    assert!(call(&root, export).is_err());
    let other = create(temp.path(), "other");
    let record = json!({"profile": "note.v1", "record_id": "one", "fingerprint": "f",
        "payload_json": "{}", "references": [{"kind": "run", "run_id": "a",
            "sha256": find(&root, json!({}))[0]["sha256"]}]});
    let add = json!({"name": "add", "results": folder, "record": record});
    let added = call(&other, add).unwrap();
    assert_eq!(added["revision"], 1);
    assert_eq!(added["result"]["record"]["record_id"], "one");
    assert_eq!(find(&other, json!({})), find(&root, json!({})));
    // The workspace of a list of folders has all of them from its creation.
    let third = temp.path().join("third");
    let create = json!({"name": "create", "project_id": "test", "folders": [folder]});
    assert_eq!(call(&third, create).unwrap()["revision"], 1);
    assert_eq!(ids(&third, json!({})), ["a"]);
}

#[test]
fn the_predictions_of_some_models_go_and_their_scores_stay() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    let (large, shared) = ("large ".repeat(2000), "shared ".repeat(2000));
    let run = store("a", "corn", 1, &[0.5, 0.25, 1.0]);
    let given = files(&run, &[&large, "kept", &shared]);
    save(&root, &given).unwrap();
    // Another run has the same file, so it stays.
    save(&root, &files(&store("b", "corn", 2, &[1.0]), &[&shared])).unwrap();
    let before = (find(&root, json!({"run": "a"})), objects(&root));
    let earlier = opened(&root, "a");

    let mut remove = json!({"name": "remove_predictions", "run": "a", "models": ["a-0", "a-2"],
        "dry_run": true});
    let counted = call(&root, remove.clone()).unwrap();
    assert_eq!(counted["revision"], 2);
    let bytes = counted["result"]["bytes"].as_u64().unwrap();
    assert!(bytes > 12_000 && bytes < 24_000, "{bytes}");
    assert_eq!((find(&root, json!({"run": "a"})), objects(&root)), before);

    remove["dry_run"] = json!(false);
    let removed = call(&root, remove.clone()).unwrap();
    assert_eq!(removed["revision"], 3);
    assert_eq!(removed["result"], counted["result"]);
    let after = objects(&root);
    let size = |objects: &BTreeMap<String, u64>| objects.values().sum::<u64>();
    assert_eq!(size(&before.1) - size(&after), bytes);
    assert!(after.contains_key(&digest(&archive(&shared))));
    call(&root, json!({"name": "verify_objects"})).unwrap();

    let entry = &find(&root, json!({"run": "a"}))[0];
    for field in ["best", "n_models", "n_failed", "sha256", "started"] {
        assert_eq!(entry[field], before.0[0][field], "{field}");
    }
    assert!(entry["members"].get("models/a-1.n4a").is_some());
    assert!(entry["members"].get("models/a-0.n4a").is_none());
    let read = opened(&root, "a");
    assert_eq!(read.scores, run.scores);
    assert_eq!(read.models, run.models);
    assert_eq!(read.evaluations.len(), 3);
    assert_eq!(read.evaluations[0].predicted, Kept::Dropped);
    assert_eq!(predicted(&read, 1).unwrap(), [1.25, 2.25, 3.25, 5.25]);
    let notice = read.run.notices.last().unwrap();
    assert!(notice.contains("model 0, model 2"), "{notice}");
    // Results that were opened before say what happened.
    let error = predicted(&earlier, 0).unwrap_err();
    assert!(error.contains("open the results again"), "{error}");

    // The same removal has nothing left to do, and a reader of the former state is told.
    assert_eq!(call(&root, remove).unwrap()["result"]["bytes"], 0);
    let past = json!({"schema": SCHEMA, "at_revision": 2, "operation": {"name": "list"}});
    let error = execute(&root, &past.to_string(), None).unwrap_err();
    assert_eq!(error.to_string(), "revision_conflict");
    refused(
        &root,
        json!({"name": "remove_predictions", "run": "a", "models": "b-0"}),
        "no model `b-0`",
    );
    // The complete folder of the run brings them back.
    save(&root, &given).unwrap();
    assert_eq!(
        predicted(&opened(&root, "a"), 0).unwrap(),
        [1.5, 2.5, 3.5, 5.5]
    );
}

#[test]
fn a_crash_between_the_objects_and_the_catalogue_loses_no_run() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    let given = files(&store("a", "corn", 1, &[0.5, 0.25]), &["first", "second"]);
    // The writer stopped after its objects.
    publish_all(&root, &given).unwrap();
    assert!(ids(&root, json!({})).is_empty());
    let verify = json!({"name": "verify_objects"});
    let count = call(&root, verify.clone()).unwrap()["result"]["object_count"].take();
    assert_eq!(count, 0);
    save(&root, &given).unwrap();
    assert_eq!(objects(&root).len(), given.len());

    // The removal stopped between its commit and the deletion.
    let mut db = open_catalog(&root, true, &Pins::default()).unwrap().db;
    let models = ["a-0".to_owned()];
    let freed = remove_predictions(&mut db, &root, "a", &models, false, None).unwrap();
    drop(db);
    assert!(freed
        .objects
        .iter()
        .all(|hash| objects(&root).contains_key(hash)));
    call(&root, verify.clone()).unwrap();
    assert_eq!(
        predicted(&opened(&root, "a"), 1).unwrap(),
        [1.25, 2.25, 3.25, 5.25]
    );
    // A copy of the workspace leaves the files that nobody uses.
    let copy = temp.path().join("copy");
    call(&root, json!({"name": "backup", "path": copy})).unwrap();
    call(&copy, verify).unwrap();
    let copied = objects(&copy);
    assert!(freed.objects.iter().all(|hash| !copied.contains_key(hash)));
    assert_eq!(ids(&copy, json!({})), ["a"]);
}

#[test]
fn programs_write_at_the_same_time() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    std::thread::scope(|scope| {
        for writer in 0..6 {
            let root = &root;
            scope.spawn(move || {
                let id = format!("run:{writer}");
                save(
                    root,
                    &files(&store(&id, "corn", writer + 1, &[0.5]), &["x"]),
                )
                .unwrap();
                // All of them have this run.
                save(root, &files(&store("same", "corn", 9, &[0.5]), &["x"])).unwrap();
            });
        }
    });
    let listed = call(&root, json!({"name": "list", "verify_objects": true})).unwrap();
    assert_eq!(listed["revision"], 7);
    assert_eq!(listed["result"]["runs"].as_array().unwrap().len(), 7);
}

/// A program removes a file when another one is about to use the same.
#[test]
fn a_removal_waits_for_a_writer_of_the_same_file() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    save(&root, &files(&store("a", "corn", 1, &[0.5]), &["x"])).unwrap();
    let revision = || call(&root, json!({"name": "identity"})).unwrap()["revision"].as_i64();
    let other = files(&store("b", "corn", 2, &[0.5]), &["x"]);
    std::thread::scope(|scope| {
        let writer = super::super::in_use(&root).unwrap();
        publish_all(&root, &other).unwrap();
        let removal = scope.spawn(|| {
            let remove = json!({"name": "remove_predictions", "run": "a", "models": "a-0"});
            call(&root, remove).map_err(|error| error.to_string())
        });
        while revision() != Some(2) {
            std::thread::yield_now();
        }
        save(&root, &other).unwrap();
        drop(writer);
        removal.join().unwrap().unwrap();
    });
    call(&root, json!({"name": "verify_objects"})).unwrap();
    assert!(objects(&root).contains_key(&digest(&archive("x"))));
}

#[test]
fn runs_are_put_in_projects() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    for (day, id) in [(1, "a"), (2, "b"), (3, "c")] {
        save(&root, &files(&store(id, "corn", day, &[0.5]), &[])).unwrap();
    }
    let failed = json!({"name": "record_failed_run", "run_id": "d", "error": "no memory"});
    call(&root, failed).unwrap();
    let set = |run: Value, project: Value| {
        let operation = json!({"name": "set_project", "run": run, "project": project});
        call(&root, operation).unwrap()["revision"].as_i64()
    };
    assert_eq!(set(json!(["a", "b", "d"]), json!("2026 harvest")), Some(7));
    assert_eq!(set(json!("a"), json!("2026 harvest")), Some(7));
    set(json!("c"), json!("trial"));
    let projects = || call(&root, json!({"name": "projects"})).unwrap()["result"].take();
    assert_eq!(
        projects(),
        json!([{"project": "2026 harvest", "n_runs": 3}, {"project": "trial", "n_runs": 1}])
    );
    let harvest = json!({"project": "2026 harvest", "status": "finished"});
    assert_eq!(ids(&root, harvest), ["b", "a"]);
    let rename = json!({"name": "rename_project", "project": "trial", "new_name": "2026 harvest"});
    call(&root, rename.clone()).unwrap();
    assert_eq!(
        projects(),
        json!([{"project": "2026 harvest", "n_runs": 4}])
    );
    refused(&root, rename, "no project `trial`");
    set(json!(["a", "b", "c", "d"]), Value::Null);
    assert_eq!(projects(), json!([]));
    refused(
        &root,
        json!({"name": "set_project", "run": "z", "project": "x"}),
        "no run `z`",
    );
    call(&root, json!({"name": "verify_objects"})).unwrap();
}

#[test]
fn a_failed_run_is_among_the_results_with_its_trials() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    save(&root, &files(&store("a", "corn", 1, &[0.5]), &[])).unwrap();
    let trial = json!({"state": "completed", "params": {"n": 3}, "score": 0.5, "seconds": null});
    call(
        &root,
        json!({"name": "record_failed_run", "run_id": "b", "dataset": "corn",
            "error": "no memory", "trials": [trial]}),
    )
    .unwrap();
    let found = results_of(&root, &Pins::default(), &Filter::default()).unwrap();
    assert_eq!(found.stores.len(), 2);
    let failed = found.stores.iter().find(|one| one.run.id == "b").unwrap();
    assert_eq!(failed.failures[0].message, "no memory");
    assert_eq!(failed.searches[0].trials[0].score, Some(0.5));
    let question = Question {
        ask: Ask::Runs,
        ..Question::default()
    };
    assert_eq!(ask(&found, &question).unwrap().tables[0].rows, 2);
}

#[test]
fn the_predictions_of_new_samples_are_kept_under_a_name() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    let plot = store("new", "plot 7", 1, &[0.5]);
    let note = json!({"field": "north"});
    save_predictions(&root, "plot 7, été", &plot, note.clone()).unwrap();
    save_predictions(&root, "plot 7, été", &plot, note).unwrap();
    let error = save_predictions(&root, "plot 7, été", &plot, Value::Null).unwrap_err();
    assert!(error.to_string().contains("Choose another name"), "{error}");
    let two = store("new", "plot 7", 1, &[0.5, 1.0]);
    let error = save_predictions(&root, "two", &two, Value::Null).unwrap_err();
    assert!(error.to_string().contains("one model"), "{error}");

    let folder = temp.path().join("predictions");
    write(&folder, &store("other", "plot 8", 2, &[0.25]), &[]);
    let operation =
        json!({"name": "save_predictions", "predictions": folder, "saved_as": "plot 8"});
    assert_eq!(call(&root, operation).unwrap()["revision"], 2);
    let saved = call(&root, json!({"name": "saved_predictions"})).unwrap()["result"].take();
    assert_eq!(saved[0]["predictions"], "plot 8");
    assert_eq!(saved[1]["predictions"], "plot 7, été");
    assert_eq!(
        (
            &saved[1]["n_rows"],
            &saved[1]["model_name"],
            &saved[1]["metadata"]["field"]
        ),
        (&json!(4), &json!("model 0"), &json!("north"))
    );
    let loaded = load_predictions(&root, &Pins::default(), "plot 7, été").unwrap();
    assert_eq!(
        predicted(&loaded.stores[0], 0).unwrap(),
        [1.5, 2.5, 3.5, 5.5]
    );
    let none = load_predictions(&root, &Pins::default(), "plot 9");
    assert!(none.err().unwrap().to_string().contains("`plot 9`"));
    // They are no run.
    assert!(ids(&root, json!({})).is_empty());
    call(&root, json!({"name": "verify_objects"})).unwrap();
}

#[test]
fn a_merge_takes_the_runs_of_the_chosen_datasets() {
    let temp = tempfile::tempdir().unwrap();
    let (left, right) = (create(temp.path(), "left"), create(temp.path(), "right"));
    for (id, dataset) in [("a", "corn"), ("b", "wheat"), ("c", "corn")] {
        save(&right, &files(&store(id, dataset, 1, &[0.5]), &["x"])).unwrap();
    }
    save(&left, &files(&store("a", "corn", 1, &[0.5]), &["x"])).unwrap();
    save(&left, &files(&store("c", "corn", 2, &[0.25]), &["x"])).unwrap();
    let hash = find(&right, json!({"run": "b"}))[0]["sha256"].take();
    call(
        &right,
        json!({"name": "append_record", "profile": "note.v1", "record_id": "on b",
            "fingerprint": "f", "payload_json": "{}",
            "references": [{"kind": "run", "run_id": "b", "sha256": hash}]}),
    )
    .unwrap();
    // A project, and removed predictions, do not make another run.
    call(
        &right,
        json!({"name": "set_project", "run": "a", "project": "harvest"}),
    )
    .unwrap();
    call(
        &right,
        json!({"name": "remove_predictions", "run": "a", "models": "a-0"}),
    )
    .unwrap();

    let merge = json!({"name": "merge", "source": right, "dataset": "corn"});
    let merged = call(&left, merge).unwrap()["result"].take();
    assert_eq!(merged["copied"], json!({}));
    let out = merged["left_out"].as_array().unwrap();
    let names = out.iter().map(|one| one["id"].as_str().unwrap());
    let mut names = names.collect::<Vec<_>>();
    names.sort_unstable();
    assert_eq!(names, ["c", "on b"]);
    assert!(predicted(&opened(&left, "a"), 0).is_ok());

    let merged = call(&left, json!({"name": "merge", "source": right})).unwrap();
    assert_eq!(merged["result"]["copied"], json!({"run": 1, "record": 1}));
    assert_eq!(opened(&left, "b").run.dataset, "wheat");
    call(&left, json!({"name": "verify_objects"})).unwrap();
}

#[test]
fn several_runs_are_removed_at_once_and_their_ids_stay_taken() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    let first = files(&store("a", "corn", 1, &[0.5]), &["x"]);
    save(&root, &first).unwrap();
    save(&root, &files(&store("b", "corn", 2, &[0.5]), &["x"])).unwrap();
    let opened = call(&root, json!({"name": "list"})).unwrap();
    let remove = |runs: Value| {
        let request = json!({"schema": SCHEMA, "expected_revision": 2,
            "expected_workspace_id": opened["workspace_id"],
            "operation": {"name": "remove_run", "run": runs}});
        execute(&root, &request.to_string(), None)
    };
    assert!(remove(json!(["a", "z"])).is_err());
    assert_eq!(ids(&root, json!({})), ["b", "a"]);
    let removed = remove(json!(["a", "b"])).unwrap();
    assert_eq!(removed["revision"], 4);
    assert_eq!(removed["result"][1]["run_id"], "b");
    assert!(ids(&root, json!({})).is_empty());
    let error = save(&root, &first).unwrap_err().to_string();
    assert!(error.contains("was removed"), "{error}");
}

#[test]
fn a_former_workspace_is_refused() {
    let temp = tempfile::tempdir().unwrap();
    let root = create(temp.path(), "project");
    let db = rusqlite::Connection::open(root.join(CATALOG)).unwrap();
    db.execute_batch("PRAGMA user_version=2").unwrap();
    drop(db);
    refused(&root, json!({"name": "list"}), "does not read 2");
}
