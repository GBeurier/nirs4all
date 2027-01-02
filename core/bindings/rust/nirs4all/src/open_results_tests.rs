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
