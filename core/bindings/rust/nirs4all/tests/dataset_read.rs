//! The command `dataset`: files, or the frame of a host, as the dataset of a run.
use std::borrow::Cow;
use std::path::Path;

use dag_ml_data_crate::frame::{Array, Frame, Order};
use nirs4all::archive_command::execute_archive_command as run;
use serde_json::{json, Value};

/// The answer of the command and the dataset in its written form.
fn command(
    folder: &Path,
    request: &Value,
    data: Option<Frame<'_>>,
) -> Result<(Value, Value), String> {
    let place = |name: &str| folder.join(name).to_string_lossy().into_owned();
    std::fs::write(place("request.json"), request.to_string()).unwrap();
    let mut args = vec!["dataset".to_owned()];
    args.extend(["--input".into(), place("request.json")]);
    args.extend(["--output".into(), place("answer.json")]);
    args.extend(["--record".into(), place("record.json")]);
    if let Some(data) = data {
        std::fs::write(place("data.n4f"), data.write()).unwrap();
        args.extend(["--data".into(), place("data.n4f")]);
    }
    run(args.into_iter().map(Into::into)).map_err(|error| error.to_string())?;
    let read = |name: &str| std::fs::read(place(name)).unwrap();
    let read = |name: &str| serde_json::from_slice(&read(name)).unwrap();
    Ok((read("answer.json"), read("record.json")))
}

#[test]
fn arrays_and_a_file_give_the_same_record() {
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("wheat.csv");
    std::fs::write(&file, "1100,1102,protein\n0.1,0.2,9.5\n0.3,0.4,10.5\n").unwrap();
    let array = Array {
        name: "spectra".into(),
        shape: vec![2, 2],
        order: Order::Row,
        numbers: Some(vec![0.1, 0.2, 0.3, 0.4].into()),
    };
    let declared = Frame {
        record: Cow::Owned(json!({
            "rows": {"name": "wheat", "targets": [[9.5, 10.5]]},
            "sources": [{"headers": [1100, 1102], "values": {"array": 0}}],
        })),
        arrays: vec![array],
        ..Frame::default()
    };
    let (answer, arrays) = command(folder.path(), &json!({}), Some(declared)).unwrap();
    assert_eq!(answer["summary"]["samples"], 2);
    assert_eq!(answer["summary"]["partitions"], json!({"train": 2}));
    assert_eq!(answer["warnings"], json!([]));

    let other = tempfile::tempdir().unwrap();
    let request = json!({"input": file, "target": "protein", "rows": {"task_type": "regression"}});
    let (_, record) = command(other.path(), &request, None).unwrap();
    for part in ["sample_ids", "partitions", "y"] {
        assert_eq!(record["dataset"][part], arrays["dataset"][part], "{part}");
    }
    let values = |record: &Value| record["dataset"]["sources"][0]["array"].clone();
    assert_eq!(values(&record), values(&arrays));
}

#[test]
fn a_refusal_is_that_of_io() {
    let folder = tempfile::tempdir().unwrap();
    let refused = command(folder.path(), &json!({"input": "none.csv"}), None).unwrap_err();
    assert!(refused.contains("there is no file `none.csv`"), "{refused}");
}
