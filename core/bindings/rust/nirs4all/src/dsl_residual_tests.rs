//! A residual model against the same models fitted alone, one call for each fit.
use super::*;
use crate::test_results::numbers;
use dag_ml_results::store::ModelRole;

pub(super) const ROWS: usize = 24;

/// The text order of the names is not the order of the rows.
fn name(row: usize) -> String {
    format!("s{:02}", (row * 5 + 3) % ROWS)
}

pub(super) fn spectrum(row: usize) -> Vec<f64> {
    (0..5)
        .map(|j| ((row * row * (j + 1) + 3 * j) as f64 * 0.31).sin() + j as f64 * 0.3)
        .collect()
}

/// PLS with one component leaves a linear rest, and the last term one that no model
/// learns: the gates of the folds and of the refit are between 0 and 1.
pub(super) fn target(row: usize) -> f64 {
    let x = spectrum(row);
    3.0 * x[0] - 2.0 * x[1] + x[3] + x[4] * x[2]
}

/// The rows with the target `y`. The fold labels, when they are given, follow `rows`.
pub(super) fn table(rows: &[usize], y: &[f64], folds: Option<Vec<String>>) -> Value {
    let ids = rows.iter().copied().map(name).collect::<Vec<_>>();
    let x = rows.iter().copied().map(spectrum).collect::<Vec<_>>();
    let mut data = dense_training_record();
    data["origin_ids"] = json!(ids);
    data["fold_ids"] = folds.map_or_else(|| json!(vec![Value::Null; rows.len()]), |f| json!(f));
    data["dataset"]["sample_ids"] = json!(ids);
    let source = &mut data["dataset"]["sources"][0];
    source["sample_ids"] = json!(ids);
    source["array"] = json!({"dtype": "float64", "shape": [rows.len(), 5], "values": x});
    data["dataset"]["y"] = json!({"dtype": "float64", "shape": [rows.len()], "values": y});
    data["dataset"]["partitions"]["shape"] = json!([rows.len()]);
    data["dataset"]["partitions"]["values"] = json!(vec!["train"; rows.len()]);
    data
}

pub(super) fn everything() -> Vec<usize> {
    (0..ROWS).collect()
}

pub(super) fn full_table() -> Value {
    let y = everything().into_iter().map(target).collect::<Vec<_>>();
    let folds = (0..ROWS).map(|row| format!("f{}", row % 3)).collect();
    table(&everything(), &y, Some(folds))
}

pub(super) fn predict_rows(record: &Value, rows: &[usize]) -> BTreeMap<usize, f64> {
    let ids = rows.iter().copied().map(name).collect::<Vec<_>>();
    let x = rows.iter().copied().map(spectrum).collect::<Vec<_>>();
    let stored = crate::native_pipeline_contract::read_pipeline(&record.to_string()).unwrap();
    let request = json!({"model": stored, "sample_ids": ids, "x": x});
    let replay =
        crate::pipeline_workflow::predict(&request, &library(), "residual-replay").unwrap();
    let block = &replay["outputs"][0]["predictions"][0];
    assert_eq!(block["sample_ids"], json!(ids));
    let values: Vec<Vec<f64>> = serde_json::from_value(block["values"].clone()).unwrap();
    rows.iter()
        .copied()
        .zip(values.into_iter().map(|row| row[0]))
        .collect()
}

fn base() -> Value {
    json!({"class": PLS, "params": {"n_components": 1}})
}

fn learner() -> Value {
    json!({"class": RIDGE, "params": {"alpha": 0.3}})
}

/// Two alternating halves of the names in text order: `(fitted, held out)`.
fn halves(rows: &[usize]) -> [(Vec<usize>, Vec<usize>); 2] {
    let mut rows = rows.to_vec();
    rows.sort_by_key(|row| name(*row));
    [0, 1].map(|half| {
        let (held, fitted): (Vec<_>, Vec<_>) = (0..rows.len()).partition(|index| index % 2 == half);
        let pick = |indices: Vec<usize>| indices.into_iter().map(|index| rows[index]).collect();
        (pick(fitted), pick(held))
    })
}

/// One scaled model, trained alone on `y` and used on `new`.
fn fit_predict(model: Value, y: &BTreeMap<usize, f64>, new: &[usize]) -> BTreeMap<usize, f64> {
    let rows = y.keys().copied().collect::<Vec<_>>();
    let data = table(&rows, &y.values().copied().collect::<Vec<_>>(), None);
    let record = run(json!([{"class": SCALE}, {"model": model}]), &data).unwrap();
    predict_rows(&record, new)
}

fn observed(rows: &[usize]) -> BTreeMap<usize, f64> {
    rows.iter().map(|row| (*row, target(*row))).collect()
}

fn residuals(rows: &[usize]) -> BTreeMap<usize, f64> {
    let held = halves(rows).into_iter().flat_map(|(fitted, held)| {
        let predicted = fit_predict(base(), &observed(&fitted), &held);
        predicted
            .into_iter()
            .map(|(row, value)| (row, target(row) - value))
    });
    held.collect()
}

fn gate(rows: &[usize]) -> f64 {
    let target = residuals(rows);
    let learned = halves(rows)
        .into_iter()
        .flat_map(|(fitted, held)| fit_predict(learner(), &residuals(&fitted), &held))
        .collect::<BTreeMap<_, _>>();
    let mean = target.values().sum::<f64>() / target.len() as f64;
    let spread = target.values().map(|y| (y - mean).powi(2)).sum::<f64>();
    let error = target.iter().map(|(row, y)| (y - learned[row]).powi(2));
    if error.sum::<f64>() >= spread {
        return 0.0;
    }
    let product = target.iter().map(|(row, y)| y * learned[row]).sum::<f64>();
    (product / learned.values().map(|y| y * y).sum::<f64>()).clamp(0.0, 1.0)
}

/// `base + weight * learner`, each of them fitted alone on `rows`.
fn by_hand(rows: &[usize], weight: f64, new: &[usize]) -> BTreeMap<usize, f64> {
    let base = fit_predict(base(), &observed(rows), new);
    let learner = fit_predict(learner(), &residuals(rows), new);
    base.into_iter()
        .map(|(row, value)| (row, value + weight * learner[&row]))
        .collect()
}

fn assert_close(left: &BTreeMap<usize, f64>, right: &BTreeMap<usize, f64>, what: &str) {
    assert!(left.keys().eq(right.keys()), "{what}");
    for (row, value) in left {
        let other = right[row];
        assert!(
            (value - other).abs() < 1e-9,
            "{what}, row {row}: {value} and {other}"
        );
    }
}

fn residual_dsl(options: Value) -> Value {
    let mut step = json!({"base": base(), "learner": learner()});
    step.as_object_mut()
        .unwrap()
        .extend(options.as_object().unwrap().clone());
    json!([{"class": SCALE}, {"residual": step}])
}

/// The out-of-fold rows of one variant, from its last node: the others are its parts.
pub(super) fn oof_rows(record: &Value, variant: usize) -> BTreeMap<usize, f64> {
    oof_cells(record, variant)
        .into_iter()
        .map(|(row, values)| (row, values[0]))
        .collect()
}

pub(super) fn oof_cells(record: &Value, variant: usize) -> BTreeMap<usize, Vec<f64>> {
    let outcome = &record["training_outcome"];
    let id = &outcome["effective_plan"]["variants"][variant]["variant_id"];
    let mut others = outcome["variant_oof_averages"]
        .as_array()
        .into_iter()
        .flatten();
    let blocks = others
        .find(|entry| entry["variant_id"] == *id)
        .map_or(&outcome["oof_averages"], |entry| &entry["oof_averages"]);
    let mut blocks = blocks.as_array().unwrap().iter().rev();
    let block = &blocks
        .find(|block| block["predictions"]["fold_id"] == "avg")
        .unwrap()["predictions"];
    let units = block["unit_ids"].as_array().unwrap().iter();
    let values: Vec<Vec<f64>> = serde_json::from_value(block["values"].clone()).unwrap();
    units
        .map(|unit| {
            let mut rows = everything().into_iter();
            rows.find(|row| unit["id"] == json!(name(*row))).unwrap()
        })
        .zip(values)
        .collect()
}

#[test]
fn a_residual_model_equals_its_two_models_fitted_alone() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = full_table();
    for (options, fixed) in [
        (json!({}), None),
        (json!({"gate": false, "lam": 0.5}), Some(0.5)),
    ] {
        let record = run(residual_dsl(options.clone()), &data).unwrap();
        let mut expected = BTreeMap::new();
        // One fold is enough: the value of its gate by hand takes twelve fits.
        for fold in 0..1 {
            let (held, fitted): (Vec<_>, Vec<_>) =
                everything().into_iter().partition(|row| row % 3 == fold);
            let weight = fixed.unwrap_or_else(|| gate(&fitted));
            expected.extend(by_hand(&fitted, weight, &held));
        }
        let mut scored = oof_rows(&record, 0);
        assert_eq!(scored.len(), ROWS);
        scored.retain(|row, _| expected.contains_key(row));
        assert_close(&scored, &expected, "out of fold");

        // The stored model holds the scaling, both models and the gate.
        let bundle = &record["package"]["execution_bundle"];
        assert_eq!(bundle["refit_artifacts"].as_array().unwrap().len(), 3);
        let new = (100..104).collect::<Vec<_>>();
        let weight = fixed.unwrap_or_else(|| gate(&everything()));
        assert!(weight > 0.0 && weight < 1.0, "{weight}");
        let expected = by_hand(&everything(), weight, &new);
        assert_close(&predict_rows(&record, &new), &expected, "stored model");

        // Retraining fits the base, the learner and the gate again.
        let request = json!({"dataset": data, "pipeline": record["config"]["pipeline"]});
        let retrained =
            crate::test_results::run(&request, "spectra", &library(), "residual-retrain").unwrap();
        assert_eq!(oof_rows(&retrained, 0), oof_rows(&record, 0));
        assert_eq!(predict_rows(&retrained, &new), predict_rows(&record, &new));
        if fixed.is_some() {
            continue;
        }
        let first = everything()[..20].to_vec();
        let y = first.iter().copied().map(target).collect::<Vec<_>>();
        let request =
            json!({"dataset": table(&first, &y, None), "pipeline": record["config"]["pipeline"]});
        let retrained =
            crate::test_results::run(&request, "spectra", &library(), "residual-other").unwrap();
        assert_eq!(gate(&first), 0.0, "the gate of these rows is another one");
        let expected = by_hand(&first, 0.0, &new);
        assert_close(&predict_rows(&retrained, &new), &expected, "other rows");
    }
}

/// The stored model gives the predictions of the refit that made it, and no test
/// row takes part in a fit.
#[test]
fn a_stored_residual_model_gives_the_predictions_of_its_refit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = full_table();
    let held = [4, 9, 20];
    for row in held {
        data["dataset"]["partitions"]["values"][row] = json!("test");
        data["fold_ids"][row] = Value::Null;
    }
    let record = run(residual_dsl(json!({})), &data).unwrap();
    let trained = oof_rows(&record, 0).into_keys().collect::<Vec<_>>();
    assert_eq!(trained.len(), ROWS - held.len());
    let refit = &record["training_outcome"]["outputs"][0]["predictions"][0];
    assert_eq!(refit["partition"], "final");
    let stored = predict_rows(&record, &trained);
    let values = refit["values"].as_array().unwrap();
    assert_eq!(values.len(), trained.len());
    for (id, value) in refit["sample_ids"].as_array().unwrap().iter().zip(values) {
        let row = trained.iter().find(|row| json!(name(**row)) == *id);
        let value = value[0].as_f64().unwrap();
        assert!((value - stored[row.unwrap()]).abs() < 1e-12);
    }
    let weight = gate(&trained);
    let expected = by_hand(&trained, weight, &held);
    assert_close(&predict_rows(&record, &held), &expected, "test rows");
    data["dataset"]["y"]["values"][4] = json!(1e7);
    let other = run(residual_dsl(json!({})), &data).unwrap();
    assert_eq!(oof_rows(&other, 0), oof_rows(&record, 0));
    assert_eq!(predict_rows(&other, &held), predict_rows(&record, &held));
}

/// The sum of both models has the name of the user. The learner predicts what the base leaves, so
/// its name says what it is, and it has no score.
#[test]
fn a_residual_model_has_the_name_of_the_user() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    for (options, name) in [
        (json!({"gate": false, "name": "mine"}), "mine"),
        (json!({"gate": false}), "Residual_pls_regression+ridge"),
    ] {
        let record = run(residual_dsl(options), &full_table()).unwrap();
        let store = record.store();
        let learner = format!("{name} (learner)");
        let expected = BTreeSet::from(["pls_regression", name, learner.as_str()]);
        let names = store.models.iter().map(|model| model.name.as_str());
        assert_eq!(names.collect::<BTreeSet<_>>(), expected);
        let part = store.models.iter().position(|model| model.name == learner);
        let part = part.unwrap();
        assert_eq!(store.models[part].role, ModelRole::Part);
        assert!(score_of(store, part as u32, "cv.rmse").is_err());
        let line = record.line(json!({"name": name, "partition": "cv", "fold": "folds"}));
        let names: Vec<String> = serde_json::from_value(line["sample_ids"].clone()).unwrap();
        let own = names.into_iter().zip(numbers(&line["predicted"]));
        let sum = oof_rows(&record, 0).into_iter();
        let sum = sum.map(|(row, value)| (self::name(row), value));
        assert_eq!(own.collect::<BTreeMap<_, _>>(), sum.collect());
    }
}

#[test]
fn a_residual_model_competes_and_predicts_several_targets() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = full_table();
    let residual = residual_dsl(json!({"gate": false}));
    let plain = json!([{"class": SCALE}, {"model": base()}]);
    let record = run(json!([{"_or_": [plain, residual]}]), &data).unwrap();
    let alone = run(residual, &data).unwrap();
    let plain = oof_rows(&run(plain, &data).unwrap(), 0);
    assert_eq!(oof_rows(&record, 0), plain);
    assert_eq!(oof_rows(&record, 1), oof_rows(&alone, 0));
    let error = |oof: &BTreeMap<usize, f64>| {
        let squares = oof
            .iter()
            .map(|(row, value)| (value - target(*row)).powi(2));
        squares.sum::<f64>()
    };
    assert!(error(&oof_rows(&alone, 0)) < error(&plain));
    assert_eq!(selected(&record), 1);
    let new = [101, 102];
    assert_eq!(predict_rows(&record, &new), predict_rows(&alone, &new));

    // Ridge fits each target alone, so each column is a residual model of its own.
    let ridges = json!([{"class": SCALE}, {"residual": {
        "base": {"class": RIDGE, "params": {"alpha": 5.0}}, "learner": learner(), "gate": false}}]);
    let second = |row: usize| spectrum(row)[2] * 4.0 - 1.0;
    let mut double = data.clone();
    let y = everything()
        .into_iter()
        .map(|row| json!([target(row), second(row)]));
    double["dataset"]["y"] =
        json!({"dtype": "float64", "shape": [ROWS, 2], "values": y.collect::<Vec<_>>()});
    double["dataset"]["target_names"] = json!(["first", "second"]);
    let mut other = data.clone();
    let y = everything().into_iter().map(second).collect::<Vec<_>>();
    other["dataset"]["y"]["values"] = json!(y);
    let both = oof_cells(&run(ridges.clone(), &double).unwrap(), 0);
    for (column, single) in [data, other].iter().enumerate() {
        let single = oof_rows(&run(ridges.clone(), single).unwrap(), 0);
        for (row, values) in &both {
            assert!(
                (values[column] - single[row]).abs() < 1e-9,
                "{row} {column}"
            );
        }
    }
}

/// Both models scale the spectra themselves, so a scaler before them changes nothing.
#[test]
fn a_residual_model_reads_the_spectra_without_a_step_before_it() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let residual = json!({"residual": {
        "base": {"class": PLS, "params": {"n_components": 1, "scale_x": true}},
        "learner": {"class": RIDGE, "params": {"alpha": 0.3, "scale_x": true}},
    }});
    let data = full_table();
    let alone = run(json!([residual]), &data).unwrap();
    let scaled = run(json!([{"class": SCALE}, residual]), &data).unwrap();
    assert_close(&oof_rows(&alone, 0), &oof_rows(&scaled, 0), "folds");
    let rows = everything();
    let new = predict_rows(&alone, &rows);
    assert_close(&new, &predict_rows(&scaled, &rows), "new rows");
}

#[test]
fn a_residual_step_changes_no_other_request() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let record = run(json!([{"model": learner()}]), &full_table()).unwrap();
    let request = record["training_outcome"].to_string();
    assert!(!request.contains("residual"), "{request}");
}
