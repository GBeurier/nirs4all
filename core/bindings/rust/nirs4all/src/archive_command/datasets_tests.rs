use super::*;
use dag_ml_data_crate::frame::{Array, Order};

fn call(folder: &Path, command: &str, files: &[(&str, &str)]) -> Result<()> {
    let mut words = vec![OsString::from(command)];
    for (option, file) in files {
        words.extend([(*option).into(), folder.join(file).into_os_string()]);
    }
    crate::archive_command::execute_archive_command(words)
}

fn answer(folder: &Path, name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(folder.join(name)).unwrap()).unwrap()
}

#[test]
fn arrays_of_a_host_become_a_dataset_in_a_file() {
    let temp = tempfile::tempdir().unwrap();
    let folder = temp.path();
    let array = Array {
        name: "nir".into(),
        shape: vec![3, 2],
        // R and Octave keep their numbers in this order.
        order: Order::Column,
        numbers: Some(vec![0.1, 0.3, 0.5, 0.2, 0.4, 0.6].into()),
    };
    let fold =
        json!({"fold_id": "one", "train_sample_ids": ["a", "b"], "validation_sample_ids": ["c"]});
    let given = Frame {
        record: Cow::Owned(json!({
            "rows": {"name": "wheat", "sample_ids": ["a", "b", "c"], "targets": [[9.5, 10.5, 11.0]], "folds": [fold]},
            "sources": [{"name": "nir", "values": {"array": 0}}],
        })),
        arrays: vec![array],
        ..Frame::default()
    };
    std::fs::write(folder.join("given.n4f"), given.write()).unwrap();
    std::fs::write(folder.join("request.json"), r#"{"editable": true}"#).unwrap();
    let files = [
        ("--input", "request.json"),
        ("--data", "given.n4f"),
        ("--output-data", "made.n4f"),
        ("--record", "record.json"),
        ("--output", "answer.json"),
    ];
    call(folder, "dataset", &files).unwrap();
    let told = answer(folder, "answer.json");
    assert_eq!(told["summary"]["samples"], 3);
    assert_eq!(told["summary"]["partitions"], json!({"train": 3}));
    assert_eq!(told["warnings"], json!([]));
    assert_eq!(told["folds"].as_array().unwrap().len(), 1);
    assert!(told.get("dataset").is_none());

    // The file, its written form and the view of the host give one dataset.
    let made = super::super::read_data(&folder.join("made.n4f")).unwrap();
    assert_eq!(made.record(), answer(folder, "record.json"));
    let bytes = std::fs::read(folder.join("made.n4f")).unwrap();
    let mut frame = Frame::read(&bytes).unwrap();
    assert_eq!(frame.files[0].0, VIEW);
    frame.record = Cow::Owned(json!({}));
    frame.tables.clear();
    std::fs::write(folder.join("view.n4f"), frame.write()).unwrap();
    let of_view = super::super::read_data(&folder.join("view.n4f")).unwrap();
    assert_eq!(of_view.record(), made.record());

    // A question on the same file.
    frame.record = Cow::Owned(json!({"options": {"sample_ids": ["c"]}}));
    std::fs::write(folder.join("asked.n4f"), frame.write()).unwrap();
    let asked = [("--input", "asked.n4f"), ("--output", "x.n4f")];
    call(folder, "x_rows", &asked).unwrap();
    let bytes = std::fs::read(folder.join("x.n4f")).unwrap();
    let spectra = Frame::read(&bytes).unwrap();
    assert_eq!(spectra.arrays[0].numbers.as_deref(), Some(&[0.5, 0.6][..]));
}

#[test]
fn a_refusal_is_that_of_io() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(temp.path().join("request.json"), r#"{"input": "none.csv"}"#).unwrap();
    let refused = call(temp.path(), "dataset", &[("--input", "request.json")]).unwrap_err();
    let refused = refused.to_string();
    assert!(refused.contains("there is no file `none.csv`"), "{refused}");
}
