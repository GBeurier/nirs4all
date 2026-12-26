//! The options beside an operator: `train_params`, `refit_params`, `fit_inputs`, `group_by`.
use super::*;

fn model(options: Value) -> Value {
    let mut step = json!({"model": {"class": RIDGE, "params": {"alpha": 1.0}}});
    let options = options.as_object().unwrap().clone();
    step.as_object_mut().unwrap().extend(options);
    json!([step])
}

#[test]
fn the_final_fit_has_its_own_parameters() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let of = |options| run(model(options), &data).unwrap();
    let (one, hundred) = (
        of(json!({})),
        of(json!({"train_params": {"alpha": 100.0, "verbose": 0}})),
    );
    assert_ne!(oof(&one), oof(&hundred));
    let both = of(json!({"refit_params": {"alpha": 100, "use_all_partitions": true}}));
    assert_eq!(oof(&both), oof(&one));
    assert_eq!(predict(&both), predict(&hundred));
    let turned = of(json!({"train_params": {"alpha": 100}, "refit_params": {"alpha": 1}}));
    assert_eq!(oof(&turned), oof(&hundred));
    assert_eq!(predict(&turned), predict(&one));

    let refused = run(model(json!({"refit_params": {"alfa": 2.0}})), &data).unwrap_err();
    assert!(
        refused.contains("refit_params") && refused.contains("alfa"),
        "{refused}"
    );
}

#[test]
fn no_fold_separates_a_group_of_a_metadata_column() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = no_labels(data());
    let batch = (0..12)
        .map(|row| format!("lot {}", row % 6))
        .collect::<Vec<_>>();
    let year = (0..12)
        .map(|row| (2020 + row / 6).to_string())
        .collect::<Vec<_>>();
    data["dataset"]["metadata"] = json!({"batch": batch, "year": year});
    let recipe = |options: Value| {
        let split = json!({"class": "n4m:splitters.kennard_stone", "params": {"test_size": 0.3}});
        let mut step = json!({"split": split});
        let options = options.as_object().unwrap().clone();
        step.as_object_mut().unwrap().extend(options);
        json!([step, {"model": {"class": RIDGE}}])
    };
    let held = |options: Value| {
        let outcome = run(recipe(options), &data).unwrap()["training_outcome"].clone();
        let fold = outcome["effective_plan"]["fold_set"]["folds"][0].clone();
        let held = fold["validation_sample_ids"].as_array().unwrap().clone();
        let held = held.iter().map(|id| id.as_str().unwrap().to_owned());
        held.collect::<BTreeSet<_>>()
    };
    let names = data["dataset"]["sample_ids"].as_array().unwrap();
    let position = |id: &str| names.iter().position(|name| name == id).unwrap();
    let grouped = held(json!({"group_by": "batch"}));
    // Two of the six groups, of two rows each.
    assert_eq!(grouped.len(), 4);
    let lots = grouped.iter().map(|id| batch[position(id)].clone());
    assert_eq!(lots.collect::<BTreeSet<_>>().len(), 2);
    // A group of the two columns has one row, so the split is the one of the rows.
    let rows = held(json!({}));
    assert_eq!(held(json!({"group": ["batch", "year"]})), rows);
    for (options, message) in [
        (
            json!({"group_by": "plant"}),
            "has no column `plant`; it has: `batch`, `year`",
        ),
        (json!({"group_by": ["batch", 2]}), "write the name"),
    ] {
        let error = run(recipe(options), &data).unwrap_err();
        assert!(error.contains(message), "{error}");
    }
    // The groups of the dataset. The user chose a splitter that does not read them.
    let mut declared = data.clone();
    declared["dataset"]["groups"] = json!({"dtype": "<U5", "shape": [12], "values": batch});
    let told = |options: Value, data: &Value| {
        let outcome = run(recipe(options), data).unwrap()["training_outcome"].clone();
        let fold = &outcome["effective_plan"]["fold_set"]["folds"][0];
        let held: BTreeSet<String> =
            serde_json::from_value(fold["validation_sample_ids"].clone()).unwrap();
        (held, outcome["warnings"].to_string())
    };
    let (held, warnings) = told(json!({}), &declared);
    assert_eq!(held, rows);
    assert!(warnings.contains("The 6 'groups' of the dataset are not used: kennard_stone"));
    for name in ["groups", "batch"] {
        let (held, warnings) = told(json!({"group_by": name}), &declared);
        assert_eq!((held, warnings.as_str()), (grouped.clone(), "[]"));
    }
    // The rows without a group are one group.
    let mut empty = data.clone();
    for row in [3, 4, 5] {
        empty["dataset"]["metadata"]["batch"][row] = Value::Null;
    }
    let (held, warnings) = told(json!({"group_by": "batch"}), &empty);
    assert!(
        warnings.contains("3 of 12 rows have no `batch`"),
        "{warnings}"
    );
    let unknown = [3, 4, 5].map(|row| held.contains(names[row].as_str().unwrap()));
    assert!(unknown == [true; 3] || unknown == [false; 3]);
}

#[test]
fn a_metadata_column_gives_the_weights_of_a_fit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let weights = (0..12).map(|row| 1.0 + f64::from(row % 4));
    let ids = data["dataset"]["sample_ids"].as_array().unwrap();
    let by_id = ids.iter().map(|id| id.as_str().unwrap().to_owned());
    let by_id = by_id.zip(weights.clone()).collect::<BTreeMap<_, _>>();
    data["dataset"]["metadata"] =
        json!({"weight": weights.map(|w| w.to_string()).collect::<Vec<_>>()});
    let recipe = |inputs: Value| {
        let model =
            json!({"class": "n4m:models.regularized.weighted_pls", "params": {"n_components": 2}});
        run(json!([{"model": model, "fit_inputs": inputs}]), &data)
    };
    let named = recipe(json!({"sample_weight": "weight"})).unwrap();
    let given = recipe(json!({"sample_weight": {"values": by_id}})).unwrap();
    assert_eq!(oof(&named), oof(&given));
    assert_eq!(predict(&named), predict(&given));
    assert!(recipe(json!({"sample_weight": "mass"})).is_err());
}

#[test]
fn a_step_that_needs_the_wavelengths_reads_those_of_the_spectra() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let recipe = |inputs: Value| {
        let grid = json!({"class": "n4m:preprocessing.resampling.resampler", "params": {"target_wavelengths": [902.0, 905.0, 909.0]}});
        let mut step = json!({"preprocessing": grid});
        let inputs = inputs.as_object().unwrap().clone();
        step.as_object_mut().unwrap().extend(inputs);
        json!([step, {"model": {"class": RIDGE}}])
    };
    let mut data = data();
    let refused = run(recipe(json!({})), &data).unwrap_err();
    assert!(refused.contains("axis_coordinates"), "{refused}");
    let source = &mut data["dataset"]["sources"][0];
    let width = source["array"]["shape"][1].as_u64().unwrap();
    let axis = (0..width).map(|at| 900.0 + 2.0 * at as f64);
    source["axis_units"] = json!({"wavelength": "nm"});
    source["axis_coordinates"] = json!({"wavelength": axis.collect::<Vec<_>>()});
    let named = run(
        recipe(json!({"fit_inputs": {"axis": {"source": true}}})),
        &data,
    )
    .unwrap();
    let plain = run(recipe(json!({})), &data).unwrap();
    assert_eq!(oof(&named), oof(&plain));
    assert_eq!(predict(&named), predict(&plain));
}

#[test]
fn a_split_reads_the_folds_of_a_file() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = no_labels(data());
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("folds.json");
    let part = |rows: std::ops::Range<usize>| rows.collect::<Vec<_>>();
    // Rows 10 and 11 are in no fold.
    let rows = [(part(0..5), part(5..10)), (part(5..10), part(0..5))];
    let file = rows
        .clone()
        .map(|(train, val)| json!({"train": train, "val": val}));
    std::fs::write(&path, json!(file).to_string()).unwrap();
    let recipe = json!([{"split": path}, {"model": {"class": RIDGE}}]);
    let record = run(recipe.clone(), &data).unwrap();

    let named = |rows: Vec<usize>| {
        let ids = rows
            .into_iter()
            .map(|row| data["dataset"]["sample_ids"][row].clone());
        ids.collect::<Vec<_>>()
    };
    let listed = rows.into_iter().enumerate().map(|(fold, (train, val))| {
        json!({"fold_id": format!("fold{fold}"), "train_sample_ids": named(train),
            "validation_sample_ids": named(val)})
    });
    let listed = listed.collect::<Vec<_>>();
    let pipeline =
        json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"model": {"class": RIDGE}}]});
    let request = json!({"dataset": data, "pipeline": pipeline, "folds": listed});
    let by_hand = run_pipeline(&request, "spectra", &library(), "listed").unwrap();
    assert_eq!(oof(&record), oof(&by_hand));
    assert_eq!(predict(&record), predict(&by_hand));
    let warnings = record["training_outcome"]["warnings"].to_string();
    assert!(
        warnings.contains("2 of 12 training rows are in no fold"),
        "{warnings}"
    );
    assert_eq!(record["config"]["pipeline"]["dsl"], recipe);

    std::fs::write(&path, r#"[{"train": [0, 1, 2], "val": [12]}]"#).unwrap();
    let refused = run(recipe, &data).unwrap_err();
    assert!(refused.contains("names the training row 12"), "{refused}");
}
