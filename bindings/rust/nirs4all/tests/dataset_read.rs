//! The command `dataset-read`: files or arrays as the dataset of a run.
use nirs4all::archive_command::execute_archive_command as run;
use serde_json::{json, Value};
use std::path::Path;

fn command(
    folder: &Path,
    request: &Value,
    record: bool,
) -> Result<(Value, Option<String>), String> {
    let place = |name: &str| folder.join(name).to_string_lossy().into_owned();
    std::fs::write(place("request.json"), request.to_string()).unwrap();
    let mut args = vec![
        "dataset-read".to_owned(),
        "--input".into(),
        place("request.json"),
    ];
    args.extend(["--output".into(), place("answer.json")]);
    if record {
        args.extend(["--record".into(), place("record.json")]);
    }
    run(args.into_iter().map(Into::into)).map_err(|error| error.to_string())?;
    let read = |name: &str| std::fs::read_to_string(place(name)).unwrap();
    Ok((
        serde_json::from_str(&read("answer.json")).unwrap(),
        record.then(|| read("record.json")),
    ))
}

#[test]
fn arrays_and_a_file_give_the_same_record() {
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("wheat.csv");
    std::fs::write(&file, "1100,1102,protein\n0.1,0.2,9.5\n0.3,0.4,10.5\n").unwrap();
    let (arrays, _) = command(
        folder.path(),
        &json!({
            "rows": {"name": "wheat", "sources": [{"headers": [1100, 1102]}], "targets": [[9.5, 10.5]]},
            "matrices": [[[0.1, 0.2], [0.3, 0.4]]],
            "operands": {"domains": {"b": {"mode": "partition", "rows": {}}}},
        }),
        false,
    )
    .unwrap();
    assert_eq!(arrays["summary"]["samples"], 2);
    assert_eq!(arrays["summary"]["partitions"], json!({"train": 2}));
    assert_eq!(arrays["operands"]["domains"]["b"]["mode"], "partition");
    assert_eq!(arrays["warnings"], json!([]));

    let other = tempfile::tempdir().unwrap();
    let request = json!({"input": file, "target": "protein", "rows": {"task_type": "regression"}});
    let (beside, record) = command(other.path(), &request, true).unwrap();
    assert!(beside.get("dataset").is_none());
    let record: Value = serde_json::from_str(&record.unwrap()).unwrap();
    for part in ["sample_ids", "partitions", "y"] {
        assert_eq!(
            record["dataset"][part], arrays["dataset"]["dataset"][part],
            "{part}"
        );
    }
    let values = |record: &Value| record["dataset"]["sources"][0]["array"].clone();
    assert_eq!(values(&record), values(&arrays["dataset"]));
}

#[test]
fn a_refusal_is_that_of_io() {
    let folder = tempfile::tempdir().unwrap();
    let refused = command(folder.path(), &json!({"input": "none.csv"}), false).unwrap_err();
    assert!(refused.contains("there is no file `none.csv`"), "{refused}");
}
