//! Results on a disk: a folder, one file, a page.
use super::*;
use crate::given_results::Said;
use crate::native_workspace::runs::tests::create;
use crate::pipeline_workflow::fold_answers::tests::test_rows;
use crate::run_store::tests::{data, folds, ridges, SCALE, TEST};
use crate::test_fixture::request;
use dag_ml_results::store::{Column, Partition};
use dag_ml_results::table::Table;
use serde_json::json;

fn library() -> PathBuf {
    std::env::var("NIRS4ALL_METHODS_LIB").unwrap().into()
}

/// The results of a recipe with more fields beside it.
fn run(dsl: Value, more: Value) -> OpenResults {
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
    let mut asked = json!({"dataset": data(), "pipeline": recipe});
    asked
        .as_object_mut()
        .unwrap()
        .extend(more.as_object().unwrap().clone());
    let output = crate::pipeline_workflow::run(&request(asked), "spectra", &library(), "first");
    OpenResults::of_run(output.unwrap())
}

fn results() -> OpenResults {
    run(ridges(), json!({"folds": folds()}))
}

fn table(results: &OpenResults) -> String {
    written(results, json!({"what": "scores"}))
}

fn written(results: &OpenResults, content: Value) -> String {
    let question = json!({"ask": {"what": "save", "content": content, "format": "csv"}});
    let answer = results.ask(&serde_json::from_value(question).unwrap());
    String::from_utf8(answer.unwrap().files.remove(0).1).unwrap()
}

#[test]
fn one_file_holds_the_results_and_the_models() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let results = results();
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("all.zip");
    results.save(&file).unwrap();
    let read = OpenResults::open(&file).unwrap();
    assert_eq!(table(&read), table(&results));
    let (own, first) = (read.model(None).unwrap(), results.model(None).unwrap());
    assert_eq!(own.facts(), first.facts());
    let store = &results.results().stores[0];
    let best = store.selection.as_ref().unwrap().effective.unwrap();
    let model = &store.models[best as usize];
    assert_eq!(first.facts()["id"], json!(model.id));
    assert_eq!(first.facts()["node"], json!(model.node));
    assert!(own.file().is_ok());

    // Two runs in one file, after a round through a folder.
    let second = {
        let path = folder.path().join("second");
        let mut files = results.files().unwrap();
        for (name, bytes) in &mut files {
            if name == crate::run_folder::RUN {
                let text = String::from_utf8(std::mem::take(bytes)).unwrap();
                *bytes = text.replace("\"first\"", "\"second\"").into_bytes();
            }
        }
        crate::run_folder::write(&path, &files).unwrap();
        OpenResults::open(&path).unwrap()
    };
    let both = OpenResults::join(&[&read, &second]);
    both.save(&file).unwrap();
    assert_eq!(OpenResults::open(&file).unwrap().results().stores.len(), 2);

    // One run opened twice is one run, and its choice stays.
    let again = OpenResults::open(&file).unwrap();
    for (parts, count) in [
        (vec![&results, &read], 1),
        (vec![&both, &again, &results], 2),
    ] {
        let joined = OpenResults::join(&parts);
        assert_eq!(joined.results().stores.len(), count);
        assert_eq!(joined.results().call, parts[0].results().call);
    }
    // Two other runs can have one name: here the scores differ.
    let mut other = results.clone();
    let store = Arc::make_mut(&mut other.results.stores[0]);
    store.scores[0].value = Ok(1e6);
    assert_eq!(
        OpenResults::join(&[&results, &other])
            .results()
            .stores
            .len(),
        2
    );

    let page = folder.path().join("report.html");
    results.save(&page).unwrap();
    let page = std::fs::read_to_string(page).unwrap();
    assert!(page.contains("<table") && page.contains("<svg"), "{page}");
}

#[test]
fn a_folder_of_the_user_is_never_replaced() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let results = results();
    let folder = tempfile::tempdir().unwrap();
    let own = folder.path().join("own");
    std::fs::create_dir(&own).unwrap();
    std::fs::write(own.join("notes.txt"), "mine").unwrap();
    let error = results.save(&own).unwrap_err();
    assert!(error.ends_with("exists and holds no results"), "{error}");
    let left = std::fs::read_dir(folder.path()).unwrap().count();
    assert_eq!(left, 1, "nothing stays beside it");
    assert_eq!(std::fs::read(own.join("notes.txt")).unwrap(), b"mine");

    // Results take the place of older ones, without the files of these.
    let kept = folder.path().join("kept");
    results.save(&kept).unwrap();
    std::fs::write(kept.join("older.n4a"), "older").unwrap();
    results.save(&kept).unwrap();
    assert!(!kept.join("older.n4a").exists());
    assert_eq!(std::fs::read_dir(folder.path()).unwrap().count(), 2);
}

#[test]
fn a_part_of_a_run_is_no_other_run() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let results = results();
    let store = &results.results().stores[0];
    let files = store.files(&dag_ml_results::files::Parts::model()).unwrap();
    let read = move |name: &str| {
        let found = files.iter().find(|(own, _)| own == name);
        found
            .map(|(_, bytes)| bytes.clone())
            .ok_or_else(|| std::io::ErrorKind::NotFound.into())
    };
    let part = OpenResults::of_predictions(RunStore::open(Arc::new(read)).unwrap());
    for parts in [[&part, &results], [&results, &part]] {
        let joined = OpenResults::join(&parts);
        let [only] = &joined.results().stores[..] else {
            panic!("one run");
        };
        assert_eq!(only.samples.names.len(), 12);
    }
}

#[test]
fn given_predictions_are_one_when_their_numbers_are() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    // The same rows and the same name make the same id, whatever the predicted numbers.
    let run = results();
    let given = |model: usize| {
        let mut store = RunStore::clone(&run.results().stores[0]);
        store.evaluations[0].predicted = store.evaluations[model].predicted.clone();
        store.fits.clear();
        store.scores.clear();
        for model in &mut store.models {
            model.node.clear();
        }
        OpenResults::of_predictions(store)
    };
    let last = run.results().stores[0].evaluations.len() - 1;
    let count = |other: usize| {
        let joined = OpenResults::join(&[&given(0), &given(other)]);
        joined.results().stores.len()
    };
    assert_eq!((count(0), count(last)), (1, 2));
}

#[test]
fn a_model_file_that_its_run_did_not_write_is_refused() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let results = results();
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("own");
    results.save(&path).unwrap();
    let model = results.model(None).unwrap();
    let id = model.facts()["id"].take();
    let name = crate::run_folder::model_file(id.as_str().unwrap());
    let open = || OpenResults::open(&path)?.model(None).map(|_| ());
    open().unwrap();

    // The same model with other parts is another file.
    let all = serde_json::from_value(json!("all")).unwrap();
    let other = model.archive(&all, Vec::new()).unwrap();
    std::fs::write(path.join(&name), other.archive_bytes()).unwrap();
    let error = open().unwrap_err();
    assert!(
        error.contains(&name) && error.contains("SHA-256"),
        "{error}"
    );
    let alone = OpenModel::open(&path.join(&name), None).map(|_| ());
    assert_eq!(alone.unwrap_err(), error);

    // A run that does not say its files opens.
    let run = path.join(crate::run_folder::RUN);
    let mut text: Value = serde_json::from_slice(&std::fs::read(&run).unwrap()).unwrap();
    text.as_object_mut()
        .unwrap()
        .shift_remove("model_files")
        .unwrap();
    std::fs::write(&run, text.to_string()).unwrap();
    open().unwrap();
}

#[test]
fn predictions_of_a_workspace_are_predictions_as_others() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let results = results();
    let model = results.model(None).unwrap();
    let asked = request(json!({"dataset": test_rows(&data())}));
    let found = model.predictions(asked, &library(), "run:new").unwrap();
    let folder = tempfile::tempdir().unwrap();
    let root = create(folder.path(), "kept");
    let store = &found.results().stores[0];
    crate::native_workspace::save_predictions(&root, "plot", store, Value::Null).unwrap();
    let kept = OpenResults::of_saved_predictions(&root, &Default::default(), "plot").unwrap();
    let rows = || json!({"what": "predictions"});
    assert_eq!(written(&kept, rows()), written(&found, rows()));

    let values = data()["dataset"]["y"]["values"].take();
    let values = TEST.map(|row| values[row].as_f64().unwrap());
    let measured = Answer {
        tables: vec![Table {
            name: "measured".into(),
            columns: vec![("measured".into(), Column::Number(values.as_slice().into()))],
            rows: values.len(),
            notes: Vec::new(),
        }],
        ..Answer::default()
    };
    let scored = kept.with_measured(&measured).unwrap();
    assert_eq!(
        scored.results().stores[0].evaluations[0].partition,
        Partition::Test
    );
    assert_eq!(
        table(&scored),
        table(&found.with_measured(&measured).unwrap())
    );

    let mut bench = data();
    let names = (0..12)
        .map(|row| format!("bench-{row}"))
        .collect::<Vec<_>>();
    bench["origin_ids"] = json!(names);
    bench["dataset"]["sample_ids"] = json!(names);
    bench["dataset"]["sources"][0]["sample_ids"] = json!(names);
    let asked = request(json!({"dataset": bench, "options": {"coverages": [0.5]}}));
    let calibration = model
        .calibrate(asked, None, &library(), "run:bench")
        .unwrap();
    let calibration = PredictionCalibration::from_value(calibration).unwrap();
    let limits = written(&kept.calibrated(&calibration).unwrap(), rows());
    assert_ne!(limits, written(&kept, rows()));
    assert_eq!(
        limits,
        written(&found.calibrated(&calibration).unwrap(), rows())
    );

    // The added predictions are in the folder too, beside the models of the run.
    let said = Said {
        name: Some("plot".into()),
        ..Said::default()
    };
    let both = results.add(&kept, &said).unwrap();
    let path = folder.path().join("both");
    both.save(&path).unwrap();
    let read = OpenResults::open(&path).unwrap();
    assert_eq!(read.results().stores.len(), 2);
    assert_eq!(read.model(None).unwrap().facts(), model.facts());
}

#[test]
fn a_recipe_without_a_model_gives_rows_and_no_model() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let results = run(json!([{"class": SCALE}]), json!({}));
    assert_eq!(results.rows().len(), 1);
    let error = results.model(None).map(|_| ()).unwrap_err();
    assert!(error.contains("has no model"), "{error}");
    assert!(super::tests::results().rows().is_empty());
}

/// What results answer, each question as its tables and its record.
fn answers(results: &OpenResults) -> Vec<String> {
    let questions = [
        json!({"ask": {"what": "table"}}),
        json!({"ask": {"what": "scores"}}),
        json!({"ask": {"what": "best"}}),
        json!({"ask": {"what": "folds"}}),
        json!({"ask": {"what": "predictions", "partition": ["cv", "test"]}}),
    ];
    let answers = questions.iter().map(|question| {
        let question = serde_json::from_value(question.clone()).unwrap();
        match results.ask(&question) {
            Ok(answer) => format!("{:?} {:?}", answer.record, answer.tables),
            Err(error) => error,
        }
    });
    answers.collect()
}

fn same_when_opened(results: &OpenResults) -> OpenResults {
    let folder = tempfile::tempdir().unwrap();
    let mut opened = results.clone();
    // A file, then the folder of what the file gave.
    for name in ["all.zip", "all"] {
        let path = folder.path().join(name);
        opened.save(&path).unwrap();
        opened = match name {
            "all" => OpenResults::of_folder(read_folder(&path)).unwrap(),
            _ => OpenResults::open(&path).unwrap(),
        };
        for (new, old) in answers(&opened).iter().zip(answers(results)) {
            assert_eq!(*new, old, "{name}");
        }
    }
    opened
}

/// The files of a folder in memory, which can leave the disk.
fn read_folder(path: &Path) -> Folder {
    let mut files = std::collections::BTreeMap::new();
    let mut folders = vec![path.to_owned()];
    while let Some(folder) = folders.pop() {
        for entry in std::fs::read_dir(folder).unwrap() {
            let own = entry.unwrap().path();
            match own.is_dir() {
                true => folders.push(own),
                false => {
                    let name = own.strip_prefix(path).unwrap().to_str().unwrap().to_owned();
                    files.insert(name, std::fs::read(own).unwrap());
                }
            }
        }
    }
    Folder::Files(Arc::new(files))
}

/// Predictions of another program for the test rows of [`results`], all equal to `value`.
fn of_program(results: &OpenResults, name: &str, value: f64) -> OpenResults {
    let run = &results.results().stores[0];
    let rows = run.samples.names.iter().zip(&run.samples.role);
    let rows = rows.filter(|(_, role)| **role == dag_ml_results::store::RowRole::Test);
    let names = rows.map(|(name, _)| Some(name.clone())).collect::<Vec<_>>();
    let count = names.len();
    let names = crate::run_store::labels(names.into_iter()).unwrap();
    let column = |name: &str, cells| (name.to_owned(), cells);
    let table = dag_ml_results::table::Table {
        name: "predictions".into(),
        columns: vec![
            column("sample_ids", dag_ml_results::store::Column::Text(names)),
            column(
                "predicted",
                dag_ml_results::store::Column::Number(vec![value; count].into()),
            ),
        ],
        rows: count,
        notes: Vec::new(),
    };
    let given = Answer {
        record: json!({"name": name}),
        tables: vec![table],
        ..Answer::default()
    };
    OpenResults::of_predictions(given_results::of_frame(&given).unwrap())
}

#[test]
fn a_file_has_all_that_the_results_hold() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let run = results();
    same_when_opened(&run);
    let said = given_results::Said::default();
    let added = run.add(&of_program(&run, "other", 1.0), &said).unwrap();
    let opened = same_when_opened(&added);
    assert_eq!(opened.results().stores.len(), 2);
    assert!(opened.model(None).is_ok());
    // The same after the run came from a file.
    let added = opened.add(&of_program(&run, "third", 2.0), &said).unwrap();
    assert_eq!(same_when_opened(&added).results().stores.len(), 3);

    // Two predictions of one name and of the same samples have one id.
    let (one, two) = (of_program(&run, "one", 1.0), of_program(&run, "one", 2.0));
    let joined = OpenResults::join(&[&run, &one, &two]);
    assert_eq!(same_when_opened(&joined).results().stores.len(), 3);
}

#[test]
fn a_file_keeps_what_the_call_says_of_its_failures() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let text = "the recipe 2 failed";
    let files = results().files().unwrap();
    let mut call = files
        .iter()
        .map(|(name, bytes)| (format!("first/{name}"), bytes.clone()))
        .collect::<std::collections::BTreeMap<_, _>>();
    let said = json!({"runs": ["first"], "failed": [{"pipeline": 2}], "warnings": [text]});
    call.insert(
        crate::run_folder::CALL.into(),
        said.to_string().into_bytes(),
    );
    let run = OpenResults::of_folder(Folder::Files(Arc::new(call))).unwrap();
    let said = given_results::Said::default();
    let added = run.add(&of_program(&run, "other", 1.0), &said).unwrap();
    let files = added.files().unwrap();
    let (_, call) = files
        .iter()
        .find(|(name, _)| name == crate::run_folder::CALL)
        .unwrap();
    let call: Value = serde_json::from_slice(call).unwrap();
    assert_eq!(call["failed"], json!([{"pipeline": 2}]));
    assert_eq!(call["warnings"], json!([text]));
}
