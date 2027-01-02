use super::*;
use dag_ml_data_crate::frame;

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
fn a_dataset_that_nobody_can_edit_is_read() {
    let record = json!({
        "schema": "nirs4all.dataset.v4", "schema_version": 4, "origin_ids": ["a", "a", "b"], "fold_ids": [null, null, null],
        "copy_of": [null, "a", null],
        "dataset": {
            "name": "copies", "sample_ids": ["a", "noisy", "b"], "task_type": "regression", "target_names": ["y"],
            "groups": null,
            "partitions": {"dtype": "<U5", "shape": [3], "values": ["train", "train", "train"]},
            "sources": [{"name": "nir", "sample_ids": ["a", "noisy", "b"],
                         "array": {"dtype": "float64", "shape": [3, 1], "values": [0.1, 0.2, 0.3]}}],
            "y": {"dtype": "float64", "shape": [3], "values": [1.0, 1.0, 2.0]},
        },
    });
    let read = read(json!({"input": record, "editable": true}), None).unwrap();
    assert!(read.view.is_none());
    let refused = EditableView::open(&read.dataset).err().unwrap();
    assert_eq!(refused, "Copies must follow the measured rows");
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
    let refused = read(json!({"target": "protein"}), Some(declared()));
    let refused = refused.err().unwrap();
    assert!(refused.contains("the request of a dataset"), "{refused}");
    let refused = read(json!({"input": "a.csv"}), Some(declared()));
    let refused = refused.err().unwrap();
    assert!(
        refused.contains("the frame beside a configuration"),
        "{refused}"
    );
}

#[test]
fn a_written_dataset_takes_another_name_its_folds_and_its_scans() {
    let mut given = declared();
    let depth = json!({"lot": ["u", "u", "v"]});
    given.record.to_mut()["rows"]["metadata"] = depth;
    let data = read(json!({}), Some(given)).unwrap().dataset;
    let fold =
        json!({"fold_id": "one", "train_sample_ids": ["a", "b"], "validation_sample_ids": ["c"]});
    let rows = json!({
        "name": "barley", "folds": [fold], "repetition": "lot", "aggregate": {"column": "lot"},
    });
    for editable in [false, true] {
        let asked = json!({"input": data.record(), "rows": rows, "editable": editable});
        let found = read(asked, None).unwrap();
        assert_eq!(found.dataset.name, "barley");
        assert_eq!(found.dataset.listed_folds.len(), 1);
        let scans = &found.dataset.scans;
        assert_eq!(scans.repetition.as_deref(), Some("lot"));
        assert_eq!(scans.aggregate.as_ref().unwrap().column, "lot");
        assert_eq!(found.view.is_some(), editable);
    }
    let plain = read(json!({"input": data.record()}), None).unwrap().dataset;
    assert_eq!(plain.identity(), data.identity());
    for (rows, told) in [
        (json!({"folds": []}), "`folds` lists no folds"),
        (json!({"name": 3}), "the `name` of a dataset is a text"),
        (json!({"targets": [[1, 2, 3]]}), "change them there"),
    ] {
        let refused = read(json!({"input": data.record(), "rows": rows}), None);
        let refused = refused.err().unwrap();
        assert!(refused.contains(told), "{refused}");
    }
}

#[test]
fn a_dataset_without_tables_of_numbers_has_no_view() {
    use nirs4all_io_core::dataset::{Axis, Column, Representation};
    let data = read(json!({}), Some(declared())).unwrap().dataset;
    let bytes = data.frame().frame().write();
    let written = Frame::read(&bytes).unwrap();
    let found = read(json!({"editable": true}), Some(written)).unwrap();
    assert!(found.view.is_some());

    let kind = Column::of_texts(["clay", "sand", "clay"].map(Some));
    let soil = Source::new(
        "soil",
        Representation::MixedTable,
        Values::Table(vec![kind].into()),
        [Axis::new("column", 1)],
    );
    let data = data.with_sources(vec![soil]).unwrap();
    let bytes = data.frame().frame().write();
    let written = Frame::read(&bytes).unwrap();
    let of_frame = read(json!({"editable": true}), Some(written)).unwrap();
    let of_json = read(json!({"input": data.record(), "editable": true}), None).unwrap();
    for found in [of_frame, of_json] {
        assert!(found.view.is_none());
        assert_eq!(found.dataset.identity(), data.identity());
    }
    // A question about its rows has no view to read.
    let refused = rows_of(&bytes).unwrap_err();
    assert_eq!(refused, "Give the dataset view");
}

#[test]
fn the_tables_that_a_configuration_names_come_in_a_frame() {
    let y = [9.5, 10.5, 11.0];
    let array = |name: &'static str, shape: &[usize], cells: &'static [f64]| Array {
        name: name.into(),
        shape: shape.to_vec(),
        order: Order::Row,
        numbers: Some(Cow::Borrowed(cells)),
    };
    let names = frame::Column::Text {
        values: vec!["a".into(), "b".into(), "c".into()],
        codes: vec![0, 1, 2].into(),
    };
    let rows = frame::Table {
        name: "rows".into(),
        rows: 3,
        notes: Cow::default(),
        columns: vec![("row.name".into(), names)],
    };
    let labels = json!({
        "<train_x>": {"columns": ["1100", "1102"]}, "<train_y>": {"columns": ["protein"]},
    });
    let given = || Frame {
        record: Cow::Owned(json!({ "tables": labels })),
        tables: vec![rows.clone()],
        arrays: vec![
            array("<train_x>", &[3, 2], &SPECTRA),
            Array {
                numbers: Some(Cow::Owned(y.to_vec())),
                ..array("<train_y>", &[3], &[])
            },
        ],
        ..Frame::default()
    };
    let config = json!({"train_x": "<train_x>", "train_y": "<train_y>"});
    let tables = json!([
        {"name": "<train_x>", "columns": ["1100", "1102"], "rows": [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]},
        {"name": "<train_y>", "columns": ["protein"], "rows": [[9.5], [10.5], [11.0]]},
    ]);
    let in_json = json!({
        "input": config, "tables": tables, "rows": {"name": "wheat", "sample_ids": ["a", "b", "c"]},
    });
    let (in_json, _) = read_dataset(in_json).unwrap();
    for editable in [false, true] {
        let asked = json!({"input": config, "rows": {"name": "wheat"}, "editable": editable});
        let found = read(asked.clone(), Some(given())).unwrap();
        assert_eq!(found.dataset.item(), in_json.item());
        assert_eq!(found.dataset.identity(), in_json.identity());
        assert_eq!(found.view.is_some(), editable);

        // The arrays of a host that keeps them.
        let mut frame = given();
        let lent = frame.arrays.iter_mut();
        let lent = lent.map(|array| Some(array.numbers.take().unwrap().into_owned().into()));
        let lent = lent.collect();
        let found = read_request(asked, Files::default(), Some((frame, lent))).unwrap();
        assert_eq!(found.dataset.identity(), in_json.identity());
    }
}
