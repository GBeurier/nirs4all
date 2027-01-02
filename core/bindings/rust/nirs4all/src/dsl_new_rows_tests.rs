//! How a run and a fitted model read the sources of a dataset, without a training.
use super::*;
use dag_ml_data_crate::NONE;
use nirs4all_io_core::dataset::{Name, Places, Representation, Values};
use std::ptr::eq;

/// Numbers in `width` columns, for rows that follow each other.
fn source(name: &str, width: usize, cells: Vec<f64>) -> Source {
    let rows = cells.len() / width;
    let values = Values::Numbers(Matrix::new(cells, rows).unwrap().into());
    Source::new(
        name,
        Representation::NumericTable,
        values,
        [Axis::new("feature", width)],
    )
}

/// Three rows named `a`, `b`, `c`. The source `second` lacks `b`.
fn two() -> CheckedDataset {
    let names = dataset::sample_names(["a", "b", "c"]).unwrap();
    let partitions = Codes::of([Some("predict"); 3]);
    let first = source("first", 2, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mut second = source("second", 1, vec![7.0, 9.0]);
    second.places = Places::At(vec![0, NONE, 1].into());
    let rows = dataset::Rows::new(names, partitions);
    let mut data = Dataset::new("new", rows, vec![first, second]);
    let site = Column::of_texts(["A", "B", "A"].map(Some));
    data.metadata.insert("site".into(), site);
    data.check().unwrap()
}

/// The configuration of a model that read these sources.
fn config(sources: &[&Source], presence: bool) -> Value {
    let schemas = sources.iter().map(|source| source.schema());
    json!({"source_id": JOINED, "presence": presence, "lacked": [],
        "sources": schemas.collect::<Vec<_>>(), "pipeline": {"dsl": [{"model": "any"}]}})
}

fn rows(config: &Value, data: &CheckedDataset) -> Result<NewRows, String> {
    new_rows(config, &Value::Null, data)
}

#[test]
fn new_rows_have_the_columns_of_the_training_in_its_order() {
    let data = two();
    let [first, second] = &data.sources[..] else {
        panic!("two sources");
    };
    let model = config(&[second, first], true);
    let read = rows(&model, &data).unwrap();
    assert_eq!(read.sample_ids, ["a", "b", "c"]);
    assert_eq!((read.matrix.rows, read.matrix.cols), (3, 5));
    let expected = [
        [7.0, 1.0, 1.0, 2.0, 1.0],
        [0.0, 0.0, 3.0, 4.0, 1.0],
        [9.0, 1.0, 5.0, 6.0, 1.0],
    ];
    assert_eq!(*read.matrix.values, expected.concat());
    assert_eq!(read.columns.starts, [0, 2]);
    let names = [
        "second:x0",
        "second:presence",
        "first:x0",
        "first:x1",
        "first:presence",
    ];
    assert_eq!(read.columns.names, names);
    let [told] = &read.warnings[..] else {
        panic!("{:?}", read.warnings);
    };
    assert!(told.starts_with(r#"the source "second" has no row for 1 of 3 samples (b): "#));
    assert!(told.ends_with("the model did not learn what its absence means"));

    // Without the column of presence, an absent row has no value to give.
    let refused = rows(&config(&[second, first], false), &data).err().unwrap();
    assert!(refused.contains(r#"the source "second" has no row for 1 sample(s): b"#));
}

#[test]
fn one_source_gives_its_own_numbers_without_a_copy() {
    let data = two();
    let first = &data.sources[0];
    let model = json!({"source_id": "first", "pipeline": {"dsl": []}});
    let signed = json!(first.schema());
    let read = new_rows(&model, &signed, &data).unwrap();
    assert!(eq(
        read.matrix.values.as_ptr(),
        first.matrix(&[0, 1, 2]).unwrap().values().as_ptr()
    ));
    assert_eq!(read.columns.names, ["x0", "x1"]);
    assert_eq!(read.metadata["site"].texts().text(1), Some("B"));
}

/// A source that no step reads can be absent from new rows, or have any columns.
#[test]
fn an_unread_source_holds_zeros() {
    let data = two();
    let mut model = config(
        &[&data.sources[0], &source("third", 2, vec![1.0; 6])],
        false,
    );
    let missing = rows(&model, &data).err().unwrap();
    let text = r#"the model reads the source "third", and the dataset has none with this name: it has "first" and "second""#;
    assert_eq!(missing, text);
    model["sources"][1][UNREAD] = json!(true);
    let read = rows(&model, &data).unwrap();
    assert_eq!(read.matrix.values[..4], [1.0, 2.0, 0.0, 0.0]);

    // A matrix has the columns of the only source that the model reads, or those of both.
    let x = NumericMatrix {
        values: vec![8.0, 9.0].into(),
        rows: 1,
        cols: 2,
    };
    let schemas = model["sources"].as_array().unwrap();
    let sources = sources_of_rows(schemas, &x).unwrap();
    let cells = |source: &Source| source.matrix(&[0]).unwrap();
    assert!(eq(cells(&sources[0]).values().as_ptr(), x.values.as_ptr()));
    assert_eq!(cells(&sources[1]).values(), [0.0, 0.0]);
    let read = matrix_rows(&model, &Value::Null, vec!["q".into()], x, IndexMap::new()).unwrap();
    assert_eq!(read.matrix.values[..], [8.0, 9.0, 0.0, 0.0]);
    let wide = NumericMatrix {
        values: vec![1.0; 3].into(),
        rows: 1,
        cols: 3,
    };
    let refused = matrix_rows(
        &model,
        &Value::Null,
        vec!["q".into()],
        wide,
        IndexMap::new(),
    );
    let text = "the matrix has 3 columns where the sources of the training have 2 + 2";
    assert!(refused.err().unwrap().contains(text));
}

/// The cells of a table that are not numbers are texts beside the matrix.
#[test]
fn a_table_gives_its_words_as_metadata() {
    let data = two();
    let cells = |cells: [Cell; 2]| Column::Mixed(cells.to_vec().into());
    let text = |text: &str| Cell::Text(text.into());
    let columns = [
        cells([text("red"), Cell::Number(2.0, true)]),
        cells([Cell::None, Cell::Bool(true)]),
        cells([Cell::Number(1.5, false), Cell::Number(2.5, false)]),
    ];
    let mut table = Source::new(
        "soil",
        Representation::MixedTable,
        Values::Table(columns.to_vec().into()),
        [Axis::new("feature", 3)],
    );
    table.features = Some(["colour", "wet", "depth"].map(Name::from).to_vec().into());
    table.places = Places::At(vec![0, NONE, 1].into());
    let data = data
        .with_sources(vec![data.sources[0].clone(), table])
        .unwrap();
    let features = Features::of(&data, "", true).unwrap();
    assert_eq!(features.read.name, JOINED);
    assert_eq!(features.read.places, [0, 1]);
    assert_eq!(features.absent, [Vec::new(), vec![1u32]]);
    assert_eq!(features.lacked, ["soil"]);
    let metadata = &features.dataset.metadata;
    let texts = |name: &str| {
        let texts = metadata[name].texts();
        let texts = (0..3).map(|row| texts.text(row).map(str::to_owned));
        texts.collect::<Vec<_>>()
    };
    let some = |text: &str| Some(text.to_owned());
    assert_eq!(texts("soil:colour"), [some("\"red\""), None, None]);
    // An empty cell is `null`, and an absent row has no cell.
    assert_eq!(texts("soil:wet"), [some("null"), None, some("true")]);
    assert!(!metadata.contains_key("soil:depth"));

    let refused = Features::of(&data, "soil", false).err().unwrap();
    assert_eq!(
        refused,
        "Dense workflow requires a complete numeric rank-2 source"
    );
    let refused = Features::of(&data, "rain", false).err().unwrap();
    assert_eq!(refused, "Unknown selected source");
    // A model of numbers cannot read the words.
    let model = config(&[&source("soil", 3, vec![0.0; 9])], true);
    let refused = rows(&model, &data).err().unwrap();
    let text = r#"the source "soil" has words or empty cells; the model was trained on numbers"#;
    assert_eq!(refused, text);
}

#[test]
fn the_columns_of_a_training_are_found_from_schemas_or_from_a_dataset() {
    let bands = |names: [&str; 2]| {
        json!([{"name": "nir", "axes": ["sample", "wavelength"], "shape": [null, 2],
        "representation_id": "signal_1d", "feature_names": names, "axis_units": {"wavelength": "nm"}}])
    };
    let (given, trained) = (bands(["1100", "1000"]), bands(["1000", "1100"]));
    let ask = |fields: Value| training_columns(None, &crate::test_fixture::request(fields));
    let found = ask(json!({"given": given, "trained": trained})).unwrap();
    assert_eq!(found["columns"], json!([[1, 0]]));
    // Without a training, each source keeps its columns.
    let alone = ask(json!({ "given": given })).unwrap();
    assert_eq!(alone, json!({"columns": [[0, 1]], "warnings": []}));
    let model = Trained {
        config: Arc::new(json!({ "sources": trained })),
        outcome: None,
        fitted: None,
    };
    let asked = crate::test_fixture::request(json!({ "given": given }));
    assert_eq!(training_columns(Some(&model), &asked).unwrap(), found);
    let data = two().with_sources(vec![two().sources[0].clone()]).unwrap();
    let fields = json!({"given": data.record(), "trained": data.record()});
    assert_eq!(ask(fields).unwrap()["columns"], json!([[0, 1]]));
    let refused = ask(json!({"given": 3})).unwrap_err();
    assert_eq!(refused, "`given` is a dataset or the list of its sources");
}

#[test]
fn the_metadata_of_a_request_has_a_value_for_each_row() {
    let given = json!({"site": ["A", null, "B"], "lot": [1, 2.5, true]});
    let read = metadata_columns(&given, 3).unwrap();
    assert_eq!(Vec::from_iter(read.keys()), ["site", "lot"]);
    let cells = Vec::from_iter(read["lot"].cells().map(|cell| cell.json()));
    assert_eq!(cells, [json!(1), json!(2.5), json!(true)]);
    assert!(metadata_columns(&Value::Null, 3).unwrap().is_empty());
    let accepts =
        "metadata column 'site' accepts text, numbers, booleans or null; an empty text is null";
    for (given, text) in [
        (
            json!({}),
            "metadata must be an object with at least one named column",
        ),
        (
            json!({" ": [1, 2, 3]}),
            "metadata column names must be non-empty",
        ),
        (
            json!({"site": ["A"]}),
            "metadata column 'site' needs one value for each of the 3 samples",
        ),
        (json!({"site": ["A", " ", "B"]}), accepts),
        (json!({"site": ["A", [1], "B"]}), accepts),
    ] {
        assert_eq!(metadata_columns(&given, 3).unwrap_err(), text);
    }
}

#[test]
fn the_sample_ids_of_the_metadata_name_the_rows() {
    let named = json!({"metadata": {"sample_id": ["q", "r"]}});
    assert_eq!(given_names(&named, 2), Some(json!(["q", "r"])));
    let twice = json!({"metadata": {"sample_id": ["q", "q"]}});
    assert_eq!(given_names(&twice, 2), None);
    assert_eq!(
        names_of_new_rows(&twice, 2),
        json!(["predict:1", "predict:2"])
    );
    let both = json!({"sample_ids": ["s", "t"], "metadata": {"sample_id": ["q", "r"]}});
    assert_eq!(names_of_new_rows(&both, 2), json!(["s", "t"]));
}

#[test]
fn one_number_can_be_written_in_two_ways() {
    let same = |left: Value, right: Value| same_content(&left, &right).unwrap();
    assert!(same(
        json!({"a": [1, 2], "b": null}),
        json!({"b": null, "a": [1.0, 2.0]})
    ));
    assert!(!same(json!([1, 2]), json!([1])));
    assert!(!same(json!({"a": 1}), json!({"b": 1})));
}
