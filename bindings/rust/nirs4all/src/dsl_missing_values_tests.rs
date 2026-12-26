//! Missing values of the features. The numbers of an imputer of scikit-learn are checked by
//! `bindings/python/tests/test_missing_values.py`.
use super::*;

/// The fixture without the cells `(row, column)`.
fn without(cells: &[(usize, usize)]) -> Value {
    let mut data = data();
    for (row, column) in cells {
        data["dataset"]["sources"][0]["array"]["values"][*row][*column] = Value::Null;
    }
    data
}

/// The fixture where the cells `(row, column)` have the number `value`.
fn written(cells: &[(usize, usize)], value: f64) -> Value {
    let mut data = data();
    for (row, column) in cells {
        data["dataset"]["sources"][0]["array"]["values"][*row][*column] = json!(value);
    }
    data
}

fn ridge() -> Value {
    json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}})
}

#[test]
fn a_method_refuses_a_missing_cell_with_its_name_and_the_count() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = without(&[(1, 0), (1, 3), (4, 2)]);
    for (steps, method) in [
        (json!([{"class": SNV}, ridge()]), "scatter.snv"),
        (json!([ridge()]), "regularized.ridge"),
        (
            json!([{"exclude": {"class": "n4m:filters.x_outlier"}}, ridge()]),
            "filters.x_outlier",
        ),
        (
            json!([{"sample_augmentation": {"transformers": ["n4m:augmentation.noise.gaussian_noise"]}}, ridge()]),
            "gaussian_noise",
        ),
    ] {
        let error = run(steps, &data).unwrap_err();
        assert!(error.contains("rows have missing values ("), "{error}");
        assert!(error.contains(method), "{error}");
        assert!(error.contains("put an imputer before this step"), "{error}");
    }
    // A splitter reads the rows of the whole dataset.
    let mut free = data.clone();
    free["fold_ids"] = json!(vec![Value::Null; 12]);
    let split = json!({"split": {"class": "n4m:splitters.kennard_stone"}});
    let error = run(json!([split, ridge()]), &free).unwrap_err();
    assert!(
        error.contains("2 of 12 rows") && error.contains("(3 cells)"),
        "{error}"
    );
}

#[test]
fn a_step_with_the_na_policy_replace_reads_its_number() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let cells = [(1, 0), (4, 2), (9, 6)];
    for (step, value) in [
        (json!({"class": SNV, "na_policy": "replace"}), 0.0),
        (
            json!({"class": SNV, "na_policy": "replace", "fill_value": 0.25}),
            0.25,
        ),
    ] {
        let filled = run(json!([step, ridge()]), &without(&cells)).unwrap();
        let plain = run(json!([{"class": SNV}, ridge()]), &written(&cells, value)).unwrap();
        assert_eq!(oof(&filled), oof(&plain));
        assert_eq!(predict(&filled), predict(&plain));
    }
}
