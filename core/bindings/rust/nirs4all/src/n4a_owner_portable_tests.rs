use dag_ml_data_crate::{Codes, Matrix};
use nirs4all_io_core::dataset::{sample_names, Axis, Representation, Rows, Source, Values};

use super::*;

/// Two rows to predict, with one source of two columns for each name.
fn rows(sources: &[&str]) -> CheckedDataset {
    let partitions = Codes::of([Some("predict"); 2]);
    let rows = Rows::new(sample_names(["a", "b"]).unwrap(), partitions);
    let source = |name: &&str| {
        let values = Matrix::new(vec![1.0, 2.0, 3.0, 4.0], 2).unwrap();
        let axes = [Axis::new("feature", 2)];
        let values = Values::Numbers(values.into());
        Source::new(*name, Representation::NumericTable, values, axes)
    };
    let data = Dataset::new("new", rows, sources.iter().map(source).collect());
    data.check().unwrap()
}

#[test]
fn a_dataset_is_read_from_its_bytes() {
    let given = rows(&["nir"]);
    let bytes = given.record().to_string();
    let read = decode_record(bytes.as_bytes(), Default::default()).unwrap();
    assert_eq!(read.identity(), given.identity());

    let old = bytes.replace("nirs4all.dataset.v4", "nirs4all.dataset.v1");
    for bytes in ["{", "{}", old.as_str()] {
        let refused = decode_record(bytes.as_bytes(), Default::default());
        assert!(matches!(refused, Err(NativeActionError::Record(_))));
    }
}

#[test]
fn new_rows_have_the_source_of_the_training() {
    let config = json!({ "source_id": "nir" });
    let signed = raw_source_schema(&rows(&["nir"]), "nir").unwrap();
    let (read, known) = rows_as_read(&config, Some(&signed), &rows(&["nir"])).unwrap();
    assert_eq!((&*read.read.name, known), ("nir", true));
    assert!(!rows_as_read(&config, None, &rows(&["nir"])).unwrap().1);

    let refused = |names: &[&str]| {
        let refused = rows_as_read(&config, Some(&signed), &rows(names));
        refused.err().unwrap().to_string()
    };
    assert_eq!(refused(&["mir"]), "Unknown selected source");
    let several = refused(&["nir", "mir"]);
    assert!(several.contains("single source IO record required"));
    assert_eq!(raw_source_schema(&rows(&["nir"]), "native_features"), None);
}
