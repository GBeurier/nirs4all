//! The `.n4a` of a model that reads several sources, or the repetitions of each sample.
use super::super::super::{repetitions::scanned, sources::two};
use super::*;

const MSC: &str = "n4m:preprocessing.scatter.msc";

/// The two sources, `nir` with whole coordinates, which JSON can write as `1000` or `1000.0`.
fn measured() -> Value {
    let mut data = two();
    let nir = &mut data["dataset"]["sources"][1];
    nir["axes"] = json!(["sample", "wavelength"]);
    nir["axis_units"] = json!({"wavelength": "nm"});
    nir["axis_coordinates"] = json!({"wavelength": [1000.0, 1010.0, 1020.0, 1030.0]});
    data
}

fn trained(steps: &Value, data: &Value) -> Value {
    let record = json!({
        "dataset": data,
        "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps},
    });
    let run = with_toys(&[&toy("toy")], || {
        run_pipeline(&record, "", &library(), "archive-sources")
    });
    run.unwrap_or_else(|error| panic!("{steps}: {error}"))
}

/// The predictions of a record for the rows of `data`.
fn asked(record: &Value, data: &Value) -> Result<Rows, String> {
    let request = json!({"model": record, "dataset": data});
    let answer = with_toys(&[&toy("toy")], || {
        predict_pipeline(&request, &library(), "archive-replay")
    })?;
    let block = &answer["outputs"][0]["predictions"][0];
    let ids: Vec<String> = serde_json::from_value(block["sample_ids"].clone()).unwrap();
    let values: Vec<Vec<f64>> = serde_json::from_value(block["values"].clone()).unwrap();
    Ok(ids.into_iter().zip(values).collect())
}

fn model(steps: &[Value]) -> Value {
    let model = json!({"model": ridge()});
    Value::from_iter(steps.iter().cloned().chain([model]))
}

/// Recipes with steps of Methods and of a host, that learn from each source or from the row.
fn recipes() -> Vec<Value> {
    let by_source =
        json!({"branch": {"by_source": true, "steps": {"swir": [CENTER], "nir": [MSC]}}});
    let ridges =
        json!({"model": {"_or_": [ridge(), {"class": PLS, "params": {"n_components": 1}}]}});
    vec![
        json!([MSC, ridges]),
        model(&[by_source, json!({"merge": {"sources": "concat"}})]),
        json!([SCALE, {"model": LINE}]),
    ]
}

#[test]
fn an_archive_of_several_sources_predicts_and_retrains() {
    let data = measured();
    let mut turned = data.clone();
    let sources = turned["dataset"]["sources"].as_array_mut().unwrap();
    sources.reverse();
    let mut other = sources[1].clone();
    other["name"] = json!("mir");
    sources.push(other);
    for steps in recipes() {
        let record = trained(&steps, &data);
        let archive = sealed(&record);
        let host = toy("toy");
        let replay =
            |archive: &OwnedN4a, data: &Value| with_toys(&[&host], || replayed(archive, data));
        let (values, warnings) = replay(&archive, &data).unwrap();
        assert_eq!(values, in_the_run(&record), "{steps}");
        assert!(warnings.is_empty());
        // Sources are found by their name, and the model leaves the others aside.
        assert_eq!(replay(&archive, &turned).unwrap().0, values, "{steps}");
        let opened = recipe_record(&archive).unwrap();
        assert_eq!(opened["config"]["source_id"], "");
        assert_eq!(asked(&opened, &turned).unwrap(), values, "{steps}");

        let made = with_toys(&[&host], || again(&archive, &turned, RetrainMode::Full)).unwrap();
        assert_eq!(made.source_id, "");
        assert_eq!(replay(&made.container, &data).unwrap().0, values);
        let stored = with_toys(&[&host], || stored_rows(&made.container)).unwrap();
        assert_eq!(stored.0, values, "{steps}");

        let transfer = || RetrainMode::Transfer { new_model: None };
        let mut new = turned.clone();
        let rows = new["dataset"]["sources"][1]["array"]["values"].as_array_mut();
        for (index, row) in rows.unwrap().iter_mut().enumerate() {
            row[0] = json!(row[0].as_f64().unwrap() + index as f64);
        }
        let moved = with_toys(&[&host], || again(&archive, &new, transfer())).unwrap();
        let kept = |archive: &OwnedN4a| {
            let mut kept = states(archive).0;
            kept.sort();
            kept
        };
        assert_eq!(kept(&moved.container), kept(&archive), "{steps}");
        assert_ne!(replay(&moved.container, &data).unwrap().0, values);
        let whole = with_toys(&[&host], || {
            again(&moved.container, &data, RetrainMode::Full)
        });
        assert!(replay(&whole.unwrap().container, &data).is_ok());
    }
}

#[test]
fn an_archive_refuses_other_sources_by_their_name() {
    let data = measured();
    let archive = sealed(&trained(&model(&[json!(MSC)]), &data));
    let refused = |change: &dyn Fn(&mut Value), text: &str| {
        let mut new = data.clone();
        change(&mut new["dataset"]["sources"]);
        let transfer = RetrainMode::Transfer { new_model: None };
        for error in [
            replayed(&archive, &new).err(),
            again(&archive, &new, transfer).err(),
        ] {
            let error = error.unwrap_or_else(|| panic!("no refusal: {text}"));
            assert!(error.contains(text), "{error}");
        }
    };
    refused(
        &|sources| sources[1]["name"] = json!("mir"),
        r#"the model reads the source "nir", and the dataset has none with this name"#,
    );
    refused(
        &|sources| sources[1]["axis_units"]["wavelength"] = json!("um"),
        "the units of the source `nir` differ",
    );
    refused(
        &|sources| {
            let source = &mut sources[0];
            source["array"]["shape"][1] = json!(2);
            for row in source["array"]["values"].as_array_mut().unwrap() {
                row.as_array_mut().unwrap().pop();
            }
        },
        r#"the source "swir" has 2 columns; the model was trained on 3"#,
    );
    let mut one = data.clone();
    one["dataset"]["sources"].as_array_mut().unwrap().pop();
    let error = again(&archive, &one, RetrainMode::Full).err().unwrap();
    assert!(error.contains(r#"the source "nir""#), "{error}");
}

#[test]
fn an_archive_keeps_the_repetitions_of_a_sample() {
    let data = scanned(3);
    for step in ["rep_to_sources", "rep_to_pp"] {
        for steps in [json!([MSC]), json!([CENTER])] {
            let options = json!({"column": "leaf", "on_unequal": "truncate", "expected_reps": 2});
            let steps = model(&[json!({ step: options }), steps[0].clone()]);
            let record = trained(&steps, &data);
            let archive = sealed(&record);
            let host = toy("toy");
            let replay =
                |archive: &OwnedN4a, data: &Value| with_toys(&[&host], || replayed(archive, data));
            let (values, warnings) = replay(&archive, &data).unwrap();
            assert_eq!(values, in_the_run(&record), "{steps}");
            assert!(warnings[0].contains("`truncate` reads the first 2 repetitions"));
            let opened = recipe_record(&archive).unwrap();
            assert_eq!(opened["config"]["repetitions"], 2);
            assert_eq!(asked(&opened, &data).unwrap(), values);
            let error = replay(&archive, &scanned(1)).unwrap_err();
            assert!(
                error.contains("has 1 repetition(s); the model needs 2"),
                "{error}"
            );

            for mode in [RetrainMode::Full, RetrainMode::Transfer { new_model: None }] {
                let made = with_toys(&[&host], || again(&archive, &data, mode)).unwrap();
                let (new, _) = replay(&made.container, &data).unwrap();
                for (id, row) in &values {
                    assert!((new[id][0] - row[0]).abs() < 1e-9, "{steps}: {id}");
                }
                assert_eq!(
                    with_toys(&[&host], || stored_rows(&made.container))
                        .unwrap()
                        .0,
                    new
                );
            }
        }
    }
}

#[test]
fn a_workspace_predicts_a_dataset_of_several_sources() {
    let data = measured();
    for (steps, data) in [
        (json!([CENTER, {"model": LINE}]), data),
        (model(&[json!({"rep_to_sources": "leaf"})]), scanned(2)),
    ] {
        let record = trained(&steps, &data);
        let folder = tempfile::tempdir().unwrap();
        let call = saved(&record, folder.path());
        let host = toy("toy");
        let ask = json!({"name": "predict_matrix", "run_id": "archive-sources", "dataset": data});
        let answer = with_toys(&[&host], || call(ask)).unwrap();
        let expected = in_the_run(&record);
        let ids = answer["sample_ids"].as_array().unwrap();
        assert_eq!(ids.len(), 12);
        for (id, row) in ids.iter().zip(answer["y_pred"].as_array().unwrap()) {
            assert_eq!(json!(expected[id.as_str().unwrap()]), *row);
        }
        let ask = json!({"name": "predict_matrix", "run_id": "archive-sources",
            "x": [[1., 2., 3., 4., 5., 6., 7.]], "sample_ids": ["q"]});
        let error = call(ask).unwrap_err();
        assert!(error.contains("give `dataset`"), "{error}");
    }
}
