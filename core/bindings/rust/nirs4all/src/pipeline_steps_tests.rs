//! The rows after the steps of a stored model, against values computed here from their formula.
use super::*;
use crate::pipeline_workflow::pipeline_steps::steps_of;
use crate::pipeline_workflow::transform;
use crate::test_fixture::request;
use crate::trained::Trained;

type Table = Vec<Vec<f64>>;

fn table(value: &Value) -> Table {
    serde_json::from_value(value.clone()).unwrap()
}

fn new_rows() -> Table {
    let row = |row: i32| (0..7).map(move |col| f64::from((row * 5 + col * col) % 11) + 0.5);
    (0..3).map(|at| row(at).collect()).collect()
}

fn ask(model: &Trained, x: &Table, step: Value) -> Result<Vec<Value>, String> {
    let ids = ["z", "a", "m"];
    let asked = request(json!({"x": x, "sample_ids": ids, "step": step}));
    let answer = transform(model, &asked, &library(), "transform")?;
    let tables = answer["tables"].as_array().unwrap().clone();
    for table in &tables {
        assert_eq!(table["sample_ids"], json!(ids));
    }
    Ok(tables)
}

fn same(value: &Value, expected: &Table) {
    let value = table(value);
    assert_eq!(value.len(), expected.len());
    for (left, right) in value.iter().zip(expected) {
        assert_eq!(left.len(), right.len());
        for (a, b) in left.iter().zip(right) {
            assert!((a - b).abs() < 1e-10, "{a} {b}");
        }
    }
}

/// The mean and the spread of some numbers, over their count.
fn spread(values: &[f64]) -> (f64, f64) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let squares = values.iter().map(|value| (value - mean).powi(2));
    (mean, (squares.sum::<f64>() / values.len() as f64).sqrt())
}

fn snv(rows: &Table) -> Table {
    let row = |row: &Vec<f64>| {
        let (mean, spread) = spread(row);
        row.iter().map(|value| (value - mean) / spread).collect()
    };
    rows.iter().map(row).collect()
}

/// `rows` with the means and the spreads of the columns of `fit`.
fn scaled(fit: &Table, rows: &Table) -> Table {
    let columns = (0..fit[0].len()).map(|col| fit.iter().map(|row| row[col]).collect::<Vec<_>>());
    let columns = columns.map(|column| spread(&column)).collect::<Vec<_>>();
    let row = |row: &Vec<f64>| {
        let cells = row.iter().zip(&columns);
        cells.map(|(cell, (mean, by))| (cell - mean) / by).collect()
    };
    rows.iter().map(row).collect()
}

fn model() -> Value {
    json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}})
}

#[test]
fn new_rows_go_through_the_fitted_steps() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let wavelengths = (0..7).map(|at| 1100.0 + 2.0 * f64::from(at));
    let wavelengths = json!(wavelengths.collect::<Vec<_>>());
    let source = &mut data["dataset"]["sources"][0];
    let axis = source["axes"][1].as_str().unwrap().to_owned();
    source["axis_units"] = json!({&axis: "nm"});
    source["axis_coordinates"] = json!({&axis: wavelengths});
    let y = json!({"y_processing": {"class": SCALE}});
    let steps = json!([y, {"class": SNV}, {"class": SCALE, "name": "scaler"}, model()]);
    let record = run(steps, &data).unwrap();

    let fit = snv(&table(&data["dataset"]["sources"][0]["array"]["values"]));
    let new = new_rows();
    let [read] = &ask(&record, &new, Value::Null).unwrap()[..] else {
        panic!("one model reads the rows")
    };
    same(&read["values"], &scaled(&fit, &snv(&new)));
    let source = &read["sources"][0];
    assert_eq!(source["name"], "spectra");
    assert_eq!(
        source["feature_names"],
        json!(["f0", "f1", "f2", "f3", "f4", "f5", "f6"])
    );
    assert_eq!(
        (&source["unit"], &source["coordinates"]),
        (&json!("nm"), &wavelengths)
    );
    let after = ask(&record, &new, json!("snv")).unwrap();
    same(&after[0]["values"], &snv(&new));

    let described = steps_of(&record).unwrap();
    let names = described.iter().map(|step| (&step["name"], &step["kind"]));
    let on_rows = json!("transform");
    assert_eq!(
        names.collect::<Vec<_>>(),
        [
            (&json!("standard_scale"), &json!("y_transform")),
            (&json!("snv"), &on_rows),
            (&json!("scaler"), &on_rows)
        ]
    );
    let node = described[2]["node"].clone();
    assert_eq!(
        ask(&record, &new, node).unwrap()[0]["values"],
        read["values"]
    );
    // The step on the target is not one of the columns.
    for wrong in ["msc", "standard_scale"] {
        let refused = ask(&record, &new, json!(wrong)).unwrap_err();
        assert!(
            refused.contains("`snv` (") && refused.contains("`scaler` ("),
            "{refused}"
        );
    }
}

#[test]
fn each_branch_and_each_model_has_its_rows() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let fit = table(&data["dataset"]["sources"][0]["array"]["values"]);
    let new = new_rows();
    let sides =
        json!({"branch": {"raw": [{"class": SCALE}], "flat": [{"class": SNV}, {"class": SCALE}]}});
    let joined = run(json!([sides, {"merge": "features"}, model()]), &data).unwrap();
    let (raw, flat) = (scaled(&fit, &new), scaled(&snv(&fit), &snv(&new)));
    let tables = ask(&joined, &new, json!("standard_scale")).unwrap();
    assert_eq!(
        (&tables[0]["branch"], &tables[1]["branch"]),
        (&json!("raw"), &json!("flat"))
    );
    same(&tables[0]["values"], &raw);
    same(&tables[1]["values"], &flat);
    let read = ask(&joined, &new, Value::Null).unwrap();
    let both = raw.iter().zip(&flat);
    let both = both.map(|(raw, flat)| [&raw[..], &flat[..]].concat());
    same(&read[0]["values"], &both.collect());

    // The last model of a stack reads the predictions of the others, which are of no source.
    let sides = json!({"branch": {"raw": [model()], "flat": [{"class": SNV}, model()]}});
    let stack = run(json!([sides, {"merge": "predictions"}, model()]), &data).unwrap();
    let tables = ask(&stack, &new, Value::Null).unwrap();
    assert_eq!(tables.len(), 3);
    same(&tables[0]["values"], &new);
    same(&tables[1]["values"], &snv(&new));
    assert_eq!(tables[0]["sources"][0]["name"], "spectra");
    let last = &tables[2]["sources"][0];
    assert_eq!((&last["columns"], &last["name"]), (&json!(2), &Value::Null));

    let twice = json!([{"class": SNV}, {"class": SCALE}, {"class": SNV}, model()]);
    let twice = run(twice, &data).unwrap();
    let refused = ask(&twice, &new, json!("snv")).unwrap_err();
    assert!(refused.contains("follow each other"), "{refused}");
}

#[test]
fn each_source_keeps_its_place_and_its_name() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = two_sources(0..3, 3..7);
    let dsl = json!([{"class": SNV}, model()]);
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl});
    let asked = json!({"dataset": data, "pipeline": recipe});
    let record = crate::test_results::run(&asked, "", &library(), "step-sources").unwrap();
    let mut rows = data.clone();
    rows["dataset"]["partitions"]["values"] = json!(vec!["predict"; 12]);
    rows["dataset"]["partitions"]["dtype"] = json!("<U7");
    rows["fold_ids"] = json!(vec![Value::Null; 12]);
    let asked = request(json!({"dataset": rows}));
    let answer = transform(&record, &asked, &library(), "transform").unwrap();
    let read = &answer["tables"][0];
    assert_eq!(read["sample_ids"], data["dataset"]["sample_ids"]);
    let own = |at: usize| snv(&table(&data["dataset"]["sources"][at]["array"]["values"]));
    let both = own(0).into_iter().zip(own(1));
    same(
        &read["values"],
        &both.map(|(swir, nir)| [swir, nir].concat()).collect(),
    );
    let sources = read["sources"].as_array().unwrap().iter();
    let sources = sources.map(|source| (source["name"].clone(), source["columns"].clone()));
    assert_eq!(
        sources.collect::<Vec<_>>(),
        [(json!("swir"), json!(3)), (json!("nir"), json!(4))]
    );
}
