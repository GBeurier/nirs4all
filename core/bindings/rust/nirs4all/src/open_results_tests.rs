//! Results on a disk: a folder, one file, a page.
use super::*;
use crate::run_store::tests::{data, folds, ridges};

fn results() -> OpenResults {
    let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": ridges()});
    let record = json!({"dataset": data(), "pipeline": recipe, "folds": folds()});
    let run = crate::pipeline_workflow::run(&record, "spectra", library.as_ref(), "first");
    OpenResults::of_run(run.unwrap(), StatesBeside::default())
}

fn table(results: &OpenResults) -> String {
    let question = json!({"ask": {"what": "save", "content": {"what": "scores"}, "format": "csv"}});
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
    call.insert(crate::run_folder::CALL.into(), said.to_string().into_bytes());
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
