use super::*;

const SPECTRA: [f64; 6] = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];

fn matrix(cells: &[f64]) -> Array<'_> {
    Array {
        name: "spectra".into(),
        shape: vec![cells.len() / 2, 2],
        order: Order::Row,
        numbers: Some(Cow::Borrowed(cells)),
    }
}

fn rows() -> Value {
    json!({
        "name": "wheat", "sample_ids": ["a", "b", "c"], "targets": [[9.5, 10.5, 11.0]],
        "target_names": ["protein"],
    })
}

fn source() -> Value {
    json!({"name": "nir", "headers": [1100, 1102], "signal": "absorbance"})
}

/// What a host declares, with the numbers in the frame.
fn declared() -> Frame<'static> {
    let mut source = source();
    source["values"] = json!({"array": 0});
    Frame {
        record: Cow::Owned(json!({"rows": rows(), "sources": [source]})),
        arrays: vec![matrix(&SPECTRA)],
        ..Frame::default()
    }
}

fn read(request: Value, data: Option<Frame<'_>>) -> Result<ReadDataset, String> {
    read_request(
        request,
        Files::default(),
        data.map(|data| (data, Vec::new())),
    )
}

/// A frame with the view of a host and the matrix of its source.
fn of_view(view: &EditableView, options: Value) -> Frame<'static> {
    Frame {
        record: Cow::Owned(json!({ "options": options })),
        files: vec![(VIEW.into(), Cow::Owned(view.view.write()))],
        arrays: vec![matrix(&SPECTRA)],
        ..Frame::default()
    }
}

#[test]
fn a_frame_json_and_a_file_give_one_dataset() {
    let of_frame = read(json!({}), Some(declared())).unwrap().dataset;
    let mut rows = rows();
    rows["sources"] = json!([source()]);
    let matrices = json!([[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]]);
    let (of_json, warnings) = read_dataset(json!({"rows": rows, "matrices": matrices})).unwrap();
    assert!(warnings.is_empty(), "{warnings:?}");
    assert_eq!(of_frame.identity(), of_json.identity());

    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("wheat.csv");
    std::fs::write(
        &file,
        "1100,1102,protein\n0.1,0.2,9.5\n0.3,0.4,10.5\n0.5,0.6,11\n",
    )
    .unwrap();
    let (of_file, _) = read_dataset(json!({"input": file, "target": "protein"})).unwrap();
    let parts = |data: &CheckedDataset| {
        let record = data.record();
        let array = record["dataset"]["sources"][0]["array"].clone();
        (array, record["dataset"]["y"].clone())
    };
    assert_eq!(parts(&of_file), parts(&of_json));

    // What Core wrote is read again, as a frame and as the file of a written dataset.
    let bytes = of_json.frame().frame().write();
    let again = dataset_of_frame((Frame::read(&bytes).unwrap(), Vec::new()));
    let again = again.unwrap().dataset.check().unwrap();
    assert_eq!(again.record(), of_json.record());
    let written = folder.path().join("wheat.json");
    std::fs::write(&written, of_json.record().to_string()).unwrap();
    for editable in [false, true] {
        let request = json!({"input": written, "editable": editable});
        let read = read(request, None).unwrap();
        assert_eq!(read.dataset.identity(), of_json.identity());
        assert_eq!(read.view.is_some(), editable);
    }
}

#[test]
fn a_host_lends_its_numbers() {
    let mut frame = declared();
    frame.arrays[0].numbers = None;
    let lent = Numbers::from(SPECTRA.to_vec());
    let given = (frame.clone(), vec![Some(lent)]);
    let read_lent = read_request(json!({}), Files::default(), Some(given)).unwrap();
    let own = read(json!({}), Some(declared())).unwrap();
    assert_eq!(read_lent.dataset.identity(), own.dataset.identity());
    assert!(read(json!({}), Some(frame)).is_err());
}

#[test]
fn the_rows_of_a_host_are_asked_and_changed_without_its_numbers() {
    let read = read(json!({"editable": true}), Some(declared())).unwrap();
    let view = read.view.unwrap();
    assert!(view.order.is_none());
    let made = dataset_of_frame((of_view(&view, json!({})), Vec::new())).unwrap();
    let made = made.dataset.check().unwrap();
    assert_eq!(made.identity(), read.dataset.identity());

    let answer = |bytes: Result<Vec<u8>, String>| Message::read_from(&bytes.unwrap()).unwrap();
    let all = answer(rows_of(&of_view(&view, json!({})).write()));
    assert_eq!(positions(&all).unwrap(), [0, 1, 2]);
    let spectra = |bytes: Vec<u8>| {
        let frame = Frame::read(&bytes).unwrap();
        let [array] = &frame.arrays[..] else {
            panic!("one array")
        };
        (
            array.shape.clone(),
            array.numbers.as_ref().unwrap().to_vec(),
        )
    };
    let whole = x(&of_view(&view, json!({})).write()).unwrap();
    assert_eq!(spectra(whole), (vec![3, 2], SPECTRA.to_vec()));
    let asked = of_view(&view, json!({"sample_ids": ["c", "a"]})).write();
    assert_eq!(
        spectra(x_rows(&asked).unwrap()),
        (vec![2, 2], vec![0.5, 0.6, 0.1, 0.2])
    );
    let unnamed = of_view(&view, json!({})).write();
    assert_eq!(x_rows(&unnamed).unwrap_err(), "Give sample_ids");
    let signal = answer(signal_type(&of_view(&view, json!({"src": 0})).write()));
    assert_eq!(signal.record, "absorbance");
    let mut without = of_view(&view, json!({}));
    without.arrays.clear();
    let refused = x(&without.write()).unwrap_err();
    assert_eq!(refused, "Give the matrices of the dataset");
}

/// The command `rows`: here it has the name of the rows of a host.
fn rows_of(request: &[u8]) -> Result<Vec<u8>, String> {
    view_command("rows").unwrap()(request)
}

#[test]
fn operands_are_checked_against_the_dataset() {
    let asked = |operands: Value| {
        read(json!({ "operands": operands }), Some(declared())).map(|read| read.dataset.len())
    };
    assert_eq!(asked(Value::Null), Ok(3));
    let domain = json!({"mode": "partition", "rows": {}});
    assert_eq!(asked(json!({"domains": {"b": domain}})), Ok(3));
    assert!(asked(json!([])).unwrap_err().contains("is an object"));
}

#[test]
fn the_folds_of_a_request_replace_those_of_its_files() {
    let folder = tempfile::tempdir().unwrap();
    let file = folder.path().join("wheat.json");
    let data = read(json!({}), Some(declared())).unwrap().dataset;
    std::fs::write(&file, data.record().to_string()).unwrap();
    let fold =
        json!({"fold_id": "one", "train_sample_ids": ["a", "b"], "validation_sample_ids": ["c"]});
    let beside = Map::from_iter([("folds".to_owned(), json!([fold]))]);
    let (with_folds, _) = read_named(json!(file), beside).unwrap();
    assert_eq!(with_folds.listed_folds.len(), 1);
    let (plain, _) = read_named(json!(file), Map::new()).unwrap();
    assert_eq!(plain.identity(), data.identity());
}

#[test]
fn a_refusal_is_that_of_io() {
    let refused = read(json!({"input": "none.csv"}), None).err().unwrap();
    assert!(refused.contains("there is no file `none.csv`"), "{refused}");
    let refused = read(json!({"input": "a.csv"}), Some(declared()))
        .err()
        .unwrap();
    assert!(refused.contains("the request of a dataset"), "{refused}");
}
