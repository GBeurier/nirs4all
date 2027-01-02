use super::*;
use crate::dataset_read::VIEW;
use dag_ml_data_crate::frame::{Array, Column, Order};
use std::borrow::Cow;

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
    let read = |name: &str| {
        let bytes = std::fs::read(folder.join(name)).unwrap();
        let built =
            crate::dataset_read::dataset_of_frame((Frame::read(&bytes).unwrap(), Vec::new()))
                .unwrap();
        built.dataset.check().unwrap()
    };
    let made = read("made.n4f");
    assert_eq!(made.record(), answer(folder, "record.json"));
    let bytes = std::fs::read(folder.join("made.n4f")).unwrap();
    let mut frame = Frame::read(&bytes).unwrap();
    assert_eq!(frame.files[0].0, VIEW);
    frame.record = Cow::Owned(json!({}));
    frame.tables.clear();
    std::fs::write(folder.join("view.n4f"), frame.write()).unwrap();
    let of_view = read("view.n4f");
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

/// The numbers of the array `x` in the file `x.n4f`.
fn spectra(folder: &Path) -> Vec<f64> {
    let bytes = std::fs::read(folder.join("x.n4f")).unwrap();
    let mut frame = Frame::read(&bytes).unwrap();
    frame.arrays.remove(0).numbers.unwrap().into_owned()
}

#[test]
fn the_view_of_a_declared_dataset_has_no_matrix() {
    let temp = tempfile::tempdir().unwrap();
    let folder = temp.path();
    let array = Array {
        name: "nir".into(),
        shape: vec![3, 2],
        order: Order::Row,
        numbers: Some(vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6].into()),
    };
    let rows = json!({"name": "wheat", "sample_ids": ["a", "b", "c"], "targets": [[9.5, 10.5, 11.0]],
        "partitions": {"test": [0], "train": [2, 1]}});
    let given = Frame {
        record: Cow::Owned(json!({ "rows": rows })),
        arrays: vec![array],
        ..Frame::default()
    };
    std::fs::write(folder.join("given.n4f"), given.write()).unwrap();
    let files = [
        ("--data", "given.n4f"),
        ("--output-view", "view.n4f"),
        ("--output", "answer.json"),
    ];
    call(folder, "dataset", &files).unwrap();
    assert_eq!(answer(folder, "answer.json")["summary"]["samples"], 3);
    let bytes = std::fs::read(folder.join("view.n4f")).unwrap();
    let frame = Frame::read(&bytes).unwrap();
    assert_eq!((frame.files.len(), frame.arrays.len()), (1, 0));
    // IO puts the rows of one partition together.
    let order = &frame.tables[0].columns[0].1;
    assert!(matches!(order, Column::Int(rows) if **rows == [0.0, 2.0, 1.0]));
}

#[test]
fn a_row_of_another_partition_keeps_its_place_in_the_matrices() {
    let temp = tempfile::tempdir().unwrap();
    let folder = temp.path();
    std::fs::write(
        folder.join("nir.csv"),
        "1100;1102;y\n1;2;10\n3;4;20\n5;6;30\n7;8;40\n",
    )
    .unwrap();
    let request = json!({"input": folder.join("nir.csv"), "target": "y", "editable": true,
        "rows": {"sample_ids": ["a", "b", "c", "d"], "partitions": ["train", "slave", "train", "test"]}});
    std::fs::write(folder.join("request.json"), request.to_string()).unwrap();
    let files = [
        ("--input", "request.json"),
        ("--output-data", "made.n4f"),
        ("--record", "record.json"),
    ];
    call(folder, "dataset", &files).unwrap();
    let bytes = std::fs::read(folder.join("made.n4f")).unwrap();
    let mut frame = Frame::read(&bytes).unwrap();
    frame.record = Cow::Owned(json!({"options": {"sample_ids": ["d", "b", "c"]}}));
    std::fs::write(folder.join("asked.n4f"), frame.write()).unwrap();
    let asked = [("--input", "asked.n4f"), ("--output", "x.n4f")];
    call(folder, "x_rows", &asked).unwrap();
    assert_eq!(spectra(folder), [7.0, 8.0, 3.0, 4.0, 5.0, 6.0]);

    // A run reads the same dataset from the file, with the partition `slave` apart.
    let frame = Frame::read(&bytes).unwrap();
    let read = crate::dataset_read::dataset_of_frame((frame, Vec::new())).unwrap();
    let read = read.dataset.check().unwrap();
    assert_eq!(read.record(), answer(folder, "record.json"));
    assert_eq!(read.domains["slave"].names.len(), 1);
}
