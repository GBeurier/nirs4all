use dag_ml_data_crate::{Codes, Matrix};
use nirs4all_io_core::dataset::{
    sample_names, Axis, Dataset, Representation, Rows, Source, Values,
};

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
fn new_rows_have_the_source_of_the_training() {
    let config = json!({ "source_id": "nir" });
    let signed = raw_source_schema(&rows(&["nir"]), "nir").unwrap();
    // The only source is read under any name.
    for name in ["nir", "mir"] {
        let (read, known) = rows_as_read(&config, Some(&signed), &rows(&[name])).unwrap();
        assert_eq!((&*read.read.name, known), ("nir", true));
    }
    assert!(!rows_as_read(&config, None, &rows(&["nir"])).unwrap().1);

    let refused = |names: &[&str]| {
        let refused = rows_as_read(&config, Some(&signed), &rows(names));
        refused.err().unwrap().to_string()
    };
    let several = refused(&["nir", "mir"]);
    assert!(several.contains("single source IO record required"));
    assert_eq!(raw_source_schema(&rows(&["nir"]), "native_features"), None);
}
