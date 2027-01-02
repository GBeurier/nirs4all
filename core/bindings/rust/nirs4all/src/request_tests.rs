use std::borrow::Cow;

use dag_ml_data_crate::frame::{self, Array, Frame, Table};
use dag_ml_data_crate::{Codes, NONE};

use super::*;

const X: [f64; 6] = [1.0, 2.0, f64::NAN, 4.0, 5.0, 6.0];
/// The same numbers with the first axis first.
const BY_COLUMN: [f64; 6] = [1.0, f64::NAN, 5.0, 2.0, 4.0, 6.0];

fn array(order: Order) -> Array<'static> {
    let cells = match order {
        Order::Row => X,
        Order::Column => BY_COLUMN,
    };
    Array {
        name: "x".into(),
        shape: vec![3, 2],
        order,
        numbers: Some(cells.to_vec().into()),
    }
}

fn texts(cells: &[Option<&'static str>]) -> frame::Column<'static> {
    let codes = Codes::of(cells.iter().copied());
    let words = codes.words().iter();
    frame::Column::Text {
        values: words.map(|word| Cow::Owned(word.to_string())).collect(),
        codes: codes.rows().to_vec().into(),
    }
}

/// New rows in a frame, with the columns of their table.
fn rows(
    array: Array<'static>,
    columns: Vec<(&'static str, frame::Column<'static>)>,
) -> Frame<'static> {
    let columns = columns.into_iter();
    let table = Table {
        name: "rows".into(),
        rows: 3,
        notes: Cow::default(),
        columns: columns.map(|(name, cells)| (name.into(), cells)).collect(),
    };
    Frame {
        arrays: vec![array],
        tables: vec![table],
        ..Frame::default()
    }
}

/// What a host declares of a dataset with one source.
fn dataset(name: &str) -> Frame<'static> {
    let mut array = array(Order::Row);
    array.name = "nir".into();
    Frame {
        record: Cow::Owned(json!({"rows": {"name": name, "sample_ids": ["a", "b", "c"]}})),
        arrays: vec![array],
        ..Frame::default()
    }
}

fn of_frames(fields: Value, frames: Vec<Frame<'_>>) -> Result<Request, String> {
    let frames = frames.into_iter().map(|frame| (frame, Vec::new()));
    Ok(Request::of_frames(fields, frames.collect())?.0)
}

/// The numbers by their bits, because NaN is not itself.
fn bits(x: &NumericMatrix) -> (usize, usize, Vec<u64>) {
    (
        x.rows,
        x.cols,
        x.values.iter().map(|cell| cell.to_bits()).collect(),
    )
}

fn named(request: &Request) -> &PlainRows {
    request.rows.as_ref().expect("new rows")
}

#[test]
fn a_list_of_rows_and_an_array_are_the_same_new_rows() {
    let of_json = Request::of_json(json!({
        "x": [[1, 2], [null, 4], [5, 6]], "sample_ids": ["p", "q", "r"],
        "metadata": {"site": ["n", null, "s"]}, "predictor": "refit",
    }));
    let of_json = of_json.unwrap();
    // The fields keep what is not a row.
    assert_eq!(of_json.fields, json!({"predictor": "refit"}));
    let columns = || {
        vec![
            ("row.name", texts(&[Some("p"), Some("q"), Some("r")])),
            ("metadata.site", texts(&[Some("n"), None, Some("s")])),
        ]
    };
    for order in [Order::Row, Order::Column] {
        let fields = || json!({"x": {"frame": 0}, "predictor": "refit"});
        let own = of_frames(fields(), vec![rows(array(order), columns())]).unwrap();
        let mut frame = rows(array(order), columns());
        let lent = frame.arrays[0].numbers.take().unwrap().into_owned().into();
        let lent = Request::of_frames(fields(), vec![(frame, vec![Some(lent)])]);
        for read in [own, lent.unwrap().0] {
            assert_eq!(read.fields, of_json.fields);
            let (read, json) = (named(&read), named(&of_json));
            assert_eq!(bits(&read.x), bits(&json.x));
            assert_eq!(read.names, json.names);
            assert_eq!(read.metadata, json.metadata);
        }
    }
}

#[test]
fn the_numbers_of_a_host_stay_where_they_are() {
    let mut frame = rows(array(Order::Row), vec![]);
    frame.arrays[0].numbers = None;
    let lent = Numbers::from(X.to_vec());
    let place = lent.as_ptr();
    let fields = json!({"x": {"frame": 0}});
    let (read, _) = Request::of_frames(fields, vec![(frame, vec![Some(lent)])]).unwrap();
    assert_eq!(named(&read).x.values.as_ptr(), place);
}

#[test]
fn the_rows_have_the_names_of_the_user_of_their_metadata_or_their_numbers() {
    let read = |fields: Value| {
        let mut asked = json!({"x": [[1], [2]]});
        asked
            .as_object_mut()
            .unwrap()
            .extend(fields.as_object().unwrap().clone());
        let request = Request::of_json(asked).unwrap();
        let rows = named(&request);
        (rows.names.is_some(), rows.names())
    };
    let names = |names: [&str; 2]| names.map(String::from).to_vec();
    let both = json!({"sample_ids": ["s", "t"], "metadata": {"sample_id": ["q", "r"]}});
    assert_eq!(read(both), (true, names(["s", "t"])));
    let column = json!({"metadata": {"sample_id": ["q", "r"]}});
    assert_eq!(read(column), (true, names(["q", "r"])));
    let numbers = names(["predict:1", "predict:2"]);
    // Scans of one sample do not name their rows.
    let twice = json!({"metadata": {"sample_id": ["q", "q"]}});
    assert_eq!(read(twice), (false, numbers.clone()));
    assert_eq!(read(json!({"sample_ids": null})), (false, numbers));

    // So do the columns of a frame.
    let ids = texts(&[Some("q"), Some("r"), Some("s")]);
    let frame = rows(array(Order::Row), vec![("metadata.sample_id", ids)]);
    let request = of_frames(json!({"x": {"frame": 0}}), vec![frame]).unwrap();
    assert_eq!(named(&request).names(), ["q", "r", "s"]);
}

#[test]
fn each_frame_keeps_its_number() {
    let fields = json!({"dataset": {"frame": 0}, "test_data": {"frame": 2}, "x": {"frame": 1}});
    let frames = vec![
        dataset("first"),
        rows(array(Order::Row), vec![]),
        dataset("last"),
    ];
    let mut request = of_frames(fields, frames).unwrap();
    assert_eq!(request.dataset("dataset").unwrap().name, "first");
    assert_eq!(request.dataset("test_data").unwrap().name, "last");
    assert_eq!(named(&request).x.rows, 3);
    // The frame of `x` is no dataset.
    assert!(request.datasets.of(&json!({"frame": 1})).is_err());

    let added = request.dataset("test_data").unwrap().clone();
    request.add("dataset", added);
    assert_eq!(request.dataset("dataset").unwrap().name, "last");
    assert_eq!(request.fields["dataset"], json!({"frame": 3}));
}

#[test]
fn a_refusal_names_what_is_wrong_in_the_new_rows() {
    let x = || json!({"x": {"frame": 0}});
    let row = || array(Order::Row);
    let beside = |name: &str| {
        let mut fields = x();
        fields[name] = json!(["p", "q", "r"]);
        fields
    };
    let cube = Array {
        shape: vec![3, 1, 2],
        ..row()
    };
    let cut = Array {
        shape: vec![2, 2],
        ..row()
    };
    let two = Frame {
        arrays: vec![row(), row()],
        ..Frame::default()
    };
    let blank = texts(&[Some("n"), Some(" "), None]);
    let short = frame::Column::F64(vec![1.0].into());
    let unnamed = texts(&[Some("p"), None, Some("r")]);
    for (fields, frame, told) in [
        (
            beside("sample_ids"),
            rows(row(), vec![]),
            "`sample_ids` is in the frame of `x`",
        ),
        (
            beside("metadata"),
            rows(row(), vec![]),
            "`metadata` is in the frame of `x`",
        ),
        (
            json!({"x": {"frame": 4}}),
            dataset("one"),
            "`x` names the frame 4, and the call has 1",
        ),
        (x(), two, "the frame of `x` has one array"),
        (x(), dataset("one"), "the frame of `x` has one array"),
        (x(), rows(cube, vec![]), "the array `x` has 3 axes"),
        (
            x(),
            rows(cut, vec![]),
            "the array `x` has not the numbers of its shape [2, 2]",
        ),
        (
            x(),
            rows(row(), vec![("row.name", unnamed)]),
            "`row.name` has a name for each row",
        ),
        (
            x(),
            rows(row(), vec![("row.fold", short.clone())]),
            "the column `row.fold` has 1 cells",
        ),
        (
            x(),
            rows(
                row(),
                vec![("target.y", frame::Column::F64(vec![1.0; 3].into()))],
            ),
            "the rows of `x` have the columns `row.name` and `metadata.<name>`, and no `target.y`",
        ),
        (
            x(),
            rows(row(), vec![("metadata.site", blank)]),
            "metadata column 'site' accepts text, numbers, booleans or null",
        ),
        (
            x(),
            rows(
                row(),
                vec![("metadata.partition", texts(&[Some("a"), None, None]))],
            ),
            "metadata column 'partition' has a reserved name",
        ),
    ] {
        let refused = of_frames(fields, vec![frame]).unwrap_err();
        assert!(refused.starts_with(told), "{refused}");
    }
    for (fields, told) in [
        (json!({"x": {"frame": 0}}), "`x` is a list of rows"),
        (
            json!({"x": [[1], [2, 3]]}),
            "the rows of the matrix need the same columns",
        ),
        (
            json!({"x": [[1]], "sample_ids": "p"}),
            "`sample_ids` is a list with one name for each row",
        ),
        (
            json!({"x": [[1]], "metadata": {"site": []}}),
            "metadata column 'site' needs one value for each of the 1 samples",
        ),
    ] {
        let refused = Request::of_json(fields).unwrap_err();
        assert!(refused.starts_with(told), "{refused}");
    }
}

/// A word that no row has is no cell.
#[test]
fn an_empty_word_without_a_row_is_no_empty_text() {
    let site = frame::Column::Text {
        values: vec!["".into(), "n".into()],
        codes: vec![1, 1, NONE].into(),
    };
    let frame = rows(array(Order::Row), vec![("metadata.site", site)]);
    let request = of_frames(json!({"x": {"frame": 0}}), vec![frame]).unwrap();
    assert_eq!(named(&request).metadata["site"].texts().text(1), Some("n"));
}

/// Beside a dataset, the fields keep the rows, and the call refuses them.
#[test]
fn a_dataset_has_no_rows_beside_it() {
    let fields = json!({"dataset": null, "x": [[1]], "sample_ids": ["p"]});
    let request = Request::of_json(fields.clone()).unwrap();
    assert!(request.rows.is_none());
    assert_eq!(request.fields, fields);
}
