//! Rows of a dataset that are copies of other rows. The fits of scikit-learn are checked by
//! `bindings/python/tests/test_copied_rows.py`.
use super::*;

const NOISE: &str = "n4m:augmentation.noise.gaussian_noise";

/// The fixture with a copy of each of these rows, whose spectrum is `shift` higher at each
/// second band. The copies stand before the row 5, so that no order hides them.
fn copied(rows: &[usize], shift: f64) -> Value {
    let mut data = data();
    data["copy_of"] = json!(vec![Value::Null; 12]);
    let ids = data["dataset"]["sample_ids"].clone();
    for (number, &row) in rows.iter().enumerate() {
        let name = json!(format!("{}:{number}", ids[row].as_str().unwrap()));
        let from = match row {
            row if row < 5 => row,
            row => row + number,
        };
        for path in [
            "/origin_ids",
            "/fold_ids",
            "/dataset/y/values",
            "/dataset/partitions/values",
        ] {
            let list = data.pointer_mut(path).unwrap();
            let cell = list[from].clone();
            list.as_array_mut().unwrap().insert(5, cell);
        }
        let x = "/dataset/sources/0/array/values";
        let mut spectrum = data.pointer(x).unwrap()[from].clone();
        for cell in spectrum.as_array_mut().unwrap().iter_mut().step_by(2) {
            *cell = json!(cell.as_f64().unwrap() + shift);
        }
        for (path, value) in [
            (x, spectrum),
            ("/copy_of", ids[row].clone()),
            ("/dataset/sample_ids", name.clone()),
            ("/dataset/sources/0/sample_ids", name),
        ] {
            let list = data.pointer_mut(path).unwrap();
            list.as_array_mut().unwrap().insert(5, value);
        }
    }
    for path in [
        "/dataset/sources/0/array",
        "/dataset/y",
        "/dataset/partitions",
    ] {
        data.pointer_mut(path).unwrap()["shape"][0] = json!(12 + rows.len());
    }
    data
}

fn recipe() -> Value {
    json!([{"class": SCALE}, {"model": {"class": RIDGE, "params": {"alpha": 0.5}}}])
}

#[test]
fn a_copy_trains_with_its_row_and_is_never_predicted() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let plain = run(recipe(), &data()).unwrap();
    // The rows 0, 3 and 6 are of the fold `f0`: the models that predict this fold do not
    // learn from them, nor from their copies.
    let run_copies = run(recipe(), &copied(&[0, 3, 6], 0.4)).unwrap();
    let (before, after) = (oof(&plain).remove(0), oof(&run_copies).remove(0));
    assert_eq!(
        before.keys().collect::<Vec<_>>(),
        after.keys().collect::<Vec<_>>()
    );
    let ids = data()["dataset"]["sample_ids"].clone();
    for row in 0..12 {
        let id = ids[row].as_str().unwrap();
        let same = (before[id][0] - after[id][0]).abs() < 1e-12;
        assert_eq!(same, row % 3 == 0, "row {row}");
    }
    assert_ne!(predict(&plain), predict(&run_copies));
}

#[test]
fn equal_copies_give_the_numbers_of_an_augmentation_that_changes_nothing() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let step = json!({"sample_augmentation": {"transformers": [{"class": NOISE, "params": {"sigma": 0.0}}]}});
    let mut augmented = recipe();
    augmented.as_array_mut().unwrap().insert(0, step.clone());
    let every = (0..12).collect::<Vec<_>>();
    let made = run(augmented, &data()).unwrap();
    let given = run(recipe(), &copied(&every, 0.0)).unwrap();
    close_rows(&made, &given);
    // The search and the folds of a splitter read them too.
    let search =
        json!([{"class": SCALE}, {"_grid_": {"alpha": [0.01, 5.0]}, "model": {"class": RIDGE}}]);
    let mut augmented = search.clone();
    augmented.as_array_mut().unwrap().insert(0, step);
    close_rows(
        &run(augmented, &data()).unwrap(),
        &run(search, &copied(&every, 0.0)).unwrap(),
    );
}

fn close_rows(left: &Value, right: &Value) {
    let (left_rows, right_rows) = (oof(left), oof(right));
    assert_eq!(left_rows.len(), right_rows.len());
    for (left, right) in left_rows.iter().zip(&right_rows) {
        assert_eq!(left.len(), 12);
        for (id, values) in left {
            assert!((values[0] - right[id][0]).abs() < 1e-9, "{id}");
        }
    }
    let values = |run: &Value| serde_json::from_value::<Vec<Vec<f64>>>(predict(run)).unwrap();
    for (left, right) in values(left).iter().zip(values(right)) {
        assert!((left[0] - right[0]).abs() < 1e-9);
    }
}

#[test]
fn a_filter_judges_the_measured_rows_and_their_copies_follow() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let filter = json!({"exclude": {"class": "n4m:filters.y_outlier", "params": {"method": "iqr", "threshold": 0.2}}});
    let mut steps = recipe();
    steps.as_array_mut().unwrap().insert(0, filter);
    let every = (0..12).collect::<Vec<_>>();
    // Equal copies of every kept row change a standardization by nothing, and a ridge as half
    // its penalty does. The rows that the filter removes are those of the plain run.
    let given = run(steps.clone(), &copied(&every, 0.0)).unwrap();
    let mut half = steps;
    half[2]["model"]["params"]["alpha"] = json!(0.25);
    close_rows(&run(half, &data()).unwrap(), &given);
}

#[test]
fn copies_that_no_step_can_read_are_refused() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = copied(&[0], 0.1);
    let steps = json!([{"role": "regressor", "method_id": "models.regularized.ridge"}]);
    let record = json!({"dataset": data, "pipeline": {"steps": steps, "candidates": [{}]}});
    let error =
        crate::pipeline_workflow::run(&record, "spectra", &library(), "copies").unwrap_err();
    assert!(
        error
            .to_string()
            .contains("1 rows of the dataset are copies"),
        "{error}"
    );
}

/// The user reads how many copies train, whoever made them.
#[test]
fn a_notice_counts_the_copies() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let notices = |dsl: Value, data: &Value| {
        let record = run(dsl, data).unwrap();
        record["results"]["manifest"]["run"]["notices"].to_string()
    };
    let rule = "A copy trains where its row trains, and no score counts it";
    let told = notices(recipe(), &copied(&[2, 7], 0.1));
    assert!(
        told.contains(&format!(
            "the dataset has 2 copies of training rows. {rule}"
        )),
        "{told}"
    );
    let made = |options: Value| {
        let mut step = json!({"transformers": [NOISE]});
        step.as_object_mut()
            .unwrap()
            .extend(options.as_object().unwrap().clone());
        let mut dsl = recipe();
        dsl.as_array_mut()
            .unwrap()
            .insert(0, json!({"sample_augmentation": step}));
        notices(dsl, &data())
    };
    let told = made(json!({"count": 2}));
    assert!(
        told.contains("step 1: adds 2 copies of each of the "),
        "{told}"
    );
    assert_eq!(told.matches(rule).count(), 1, "{told}");
    assert!(!notices(recipe(), &data()).contains(rule));
}
