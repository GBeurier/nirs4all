//! The options beside an operator: `train_params`, `refit_params`, `fit_inputs`, `group_by`.
use super::*;

/// The host draws the charts that the results name. The run is the one without them.
#[test]
fn the_results_name_the_charts_of_a_recipe() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    data["dataset"]["metadata"] = json!({"site": vec!["A"; 12]});
    let model = json!({"model": {"class": RIDGE}});
    let charts =
        json!([{"chart_2d": {"renderer": "toy:lines"}}, {"fold_site": {}}, SNV, "y_chart", model]);
    let drawn = run_with(charts.clone(), &data, json!({"charts": true})).unwrap();
    let plain = run(json!([SNV, model]), &data).unwrap();
    let facts = &drawn["results"]["manifest"]["run"];
    let expected = json!([
        {"keyword": "chart_2d", "chart": "spectra", "column": null, "renderer": "toy:lines"},
        {"keyword": "fold_site", "chart": "folds", "column": "site"},
        {"keyword": "y_chart", "chart": "targets", "column": null},
    ]);
    assert_eq!(facts["charts"], expected);
    assert_eq!(drawn["charts"][0]["description"]["renderer"], "toy:lines");
    assert_eq!(drawn["config"], plain["config"]);
    let without = run(charts, &data).unwrap();
    assert!(without["results"]["manifest"]["run"]["charts"].is_null());
    for record in [&drawn, &without] {
        assert_eq!(oof(record), oof(&plain));
        assert_eq!(predict(record), predict(&plain));
    }
    for (step, words) in [
        ("fold_farm", "the metadata column `farm`"),
        ("chart_4d", "there is no chart of this name"),
    ] {
        let error = run_with(json!([step, model]), &data, json!({"charts": true})).unwrap_err();
        assert!(error.contains(words), "{error}");
    }
}

/// A run takes a recipe as its author wrote it, with options beside it or not, as the record of
/// DAG-ML. Several recipes share the options.
#[test]
fn a_run_reads_the_recipe_and_the_options_of_its_author() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let choice = json!({"_or_": [{"class": RIDGE, "params": {"alpha": 1.0}}, {"class": RIDGE, "params": {"alpha": 100.0}}]});
    let steps = json!([SNV, {"model": choice}]);
    let options = json!({"name": "corn", "random_state": 5, "refit": {"top_k": 2}, "selection": {"metric": "mae"}});
    let mut whole = options.clone();
    whole["steps"] = steps.clone();
    whole["description"] = json!("Two ridges");
    let mut half = options.clone();
    half["refit"] = Value::Null;
    half["pipeline"] = steps.clone();
    let record = json!({
        "schema": "dag-ml.pipeline-dsl.v1", "refit": {"top_k": 2}, "selection": {"metric": "mae"},
        "dsl": {"id": "corn", "root_seed": 5, "pipeline": steps},
    });
    let ask = |recipe: &Value, options: &Value| {
        let mut request = options.clone();
        request["dataset"] = data.clone();
        request["pipeline"] = recipe.clone();
        crate::pipeline_workflow::run(&request, "spectra", &library(), "dsl-test")
    };
    let expected = ask(&record, &json!({})).unwrap();
    let seed = &expected["results"]["manifest"]["run"]["random_state"]["seed"];
    assert_eq!(*seed, 5);
    let rest = json!({"refit": {"top_k": 2}, "charts": false});
    for (recipe, options) in [(&steps, &options), (&whole, &json!({})), (&half, &rest)] {
        let made = ask(recipe, options).unwrap();
        assert_eq!(made["config"], expected["config"]);
        assert_eq!(oof(&made), oof(&expected));
        assert_eq!(predict(&made), predict(&expected));
    }
    let typo = json!({
        "pipeline": [{"split": "kfold", "n_splits": 3}, {"model": {"class": RIDGE}}],
        "name": "mine", "random_stat": 3
    });
    let error = ask(&typo, &json!({})).unwrap_err().to_string();
    assert!(error.contains("random_stat"), "{error}");
    let other = ask(&whole, &json!({"random_state": 6})).unwrap();
    let seed = &other["results"]["manifest"]["run"]["random_state"]["seed"];
    assert_eq!(*seed, 6);
    let mut several = options.clone();
    several["datasets"] = json!([{"dataset": data}]);
    several["pipelines"] = json!([steps, half]);
    let runs = crate::pipeline_workflow::run(&several, "spectra", &library(), "dsl-test").unwrap();
    for made in runs["runs"].as_array().unwrap() {
        assert_eq!(oof(made), oof(&expected));
    }
}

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
    // Each row shows the parameters of its own fit.
    let rows = crate::results(&turned["results"], &json!({"name": "query"})).unwrap();
    for row in &rows {
        let alpha = if row["fold_id"] == "final" {
            1.0
        } else {
            100.0
        };
        assert_eq!(row["params"]["alpha"].as_f64(), Some(alpha), "{row}");
    }
    assert!(rows.iter().any(|row| row["fold_id"] == "final"));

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
    let held_of = |options: Value, data: &Value| {
        let outcome = run(recipe(options), data).unwrap()["training_outcome"].clone();
        let fold = outcome["effective_plan"]["fold_set"]["folds"][0].clone();
        let held = fold["validation_sample_ids"].as_array().unwrap().clone();
        let held = held.iter().map(|id| id.as_str().unwrap().to_owned());
        held.collect::<BTreeSet<_>>()
    };
    let held = |options: Value| held_of(options, &data);
    let names = data["dataset"]["sample_ids"].as_array().unwrap();
    let position = |id: &str| names.iter().position(|name| name == id).unwrap();
    let split =
        json!({"class": "n4m:splitters.binned_strat_group_kfold", "params": {"n_splits": 3}});
    let ridge = json!({"model": {"class": RIDGE}});
    let error = run(json!([{"split": split}, ridge]), &data).unwrap_err();
    assert!(
        error
            .split_once("requires groups")
            .is_some_and(|(_, hint)| hint.contains("`group_by` beside `split`")),
        "{error}"
    );
    let result = run(json!([{"split": split, "group_by": "batch"}, ridge]), &data).unwrap();
    let folds = result["training_outcome"]["effective_plan"]["fold_set"]["folds"]
        .as_array()
        .unwrap();
    assert_eq!(folds.len(), 3);
    for fold in folds {
        let held = fold["validation_sample_ids"].as_array().unwrap();
        for id in held {
            let other = (position(id.as_str().unwrap()) + 6) % 12;
            assert!(held.contains(&names[other]), "{held:?}");
        }
    }

    // A group column for the split cannot hide a scan of a training leaf in the test set.
    let mut scans = repetitions::declared_scans();
    scans["dataset"]["dataset"]["partitions"]["values"][23] = json!("test");
    scans["dataset"]["dataset"]["metadata"]["batch"] = json!(["A", "B", "C"].repeat(8));
    scans["pipeline"] = json!({"schema":"dag-ml.pipeline-dsl.v1",
        "dsl":[{"split":split, "group_by":"batch"}, ridge]});
    let error = crate::pipeline_workflow::run(&scans, "", &library(), "partition")
        .unwrap_err()
        .to_string();
    assert!(error.contains("cannot cross partitions"), "{error}");

    let grouped = held(json!({"group_by": "batch"}));
    // Two of the six groups, of two rows each.
    assert_eq!(grouped.len(), 4);
    let lots = grouped.iter().map(|id| batch[position(id)].clone());
    assert_eq!(lots.collect::<BTreeSet<_>>().len(), 2);
    // A group of the two columns has one row, so the split is the one of the rows.
    let rows = held(json!({}));
    assert_eq!(held(json!({"group": ["batch", "year"]})), rows);
    // The two spectra of a batch are far apart, and their mean is the centre of the others.
    // Kennard-Stone trains on the far ones and holds out the centre.
    let mut far = data.clone();
    let spectra = &mut far["dataset"]["sources"][0]["array"]["values"];
    let width = spectra[0].as_array().unwrap().len();
    for (row, side) in [(2, 1.0), (8, -1.0)] {
        for wave in 0..width {
            let others = (0..12).filter(|other| other % 6 != 2);
            let sum: f64 = others
                .map(|other| spectra[other][wave].as_f64().unwrap())
                .sum();
            spectra[row][wave] = json!(sum / 10.0 + side * 100.0);
        }
    }
    let far_is_held = |reads: &str| {
        let options = json!({"group_by": "batch", "group_features": reads});
        let held = held_of(options, &far);
        assert_eq!(held.len(), 4);
        held.iter().any(|id| position(id) == 2)
    };
    assert!(far_is_held("mean") && far_is_held("median"));
    assert!(!far_is_held("first"));
    for (options, message) in [
        (json!({"group_features": "first"}), "write `group_by` too"),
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
    assert!(warnings
        .contains("The 6 'groups' of the dataset are not used for the folds: kennard_stone"));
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
        warnings.contains("3 of 12 training rows have no label in 'batch'"),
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

/// The reference spectra of a transfer method are of samples that no fold and no score has.
#[test]
fn the_samples_of_a_reference_partition_are_in_no_other_partition() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let run = |named: Value, place: &str, samples: [&str; 2]| {
        let mut partitions = vec!["train"; 12];
        partitions.extend([place, place, "other", "other"]);
        let mut scans = (0..14).map(|row| format!("p{row}")).collect::<Vec<_>>();
        scans.extend(samples.map(String::from));
        let row = |row: usize| {
            (0..5)
                .map(|column| ((row * 7 + column * 3) % 11) as f64)
                .collect::<Vec<_>>()
        };
        let mut rows = json!({"partitions": partitions,
            "targets": [(0..16).map(|row| row as f64 / 3.0).collect::<Vec<_>>()],
            // The number of a group is not the name of a sample.
            "metadata": {"plot": scans, "lot": (0..16).map(|row| format!("p{}", 14 + row % 3)).collect::<Vec<_>>()},
            "groups": "lot"});
        rows.as_object_mut()
            .unwrap()
            .extend(named.as_object().unwrap().clone());
        let (dataset, _) = crate::dataset_read::read_dataset(json!({
            "matrices": [(0..16).map(row).collect::<Vec<_>>()], "rows": rows,
        }))?;
        let model = json!({"class": "n4m:models.transfer.di_pls", "params": {"n_components": 2}});
        let split = json!({"split": "kfold", "n_splits": 3});
        let step = json!({"model": model, "fit_inputs": {"target_partition": "other"}});
        let mut request = dataset;
        request["pipeline"] = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [split, step]});
        crate::pipeline_workflow::run(&request, "", &library(), "run:reference")
            .map_err(|error| error.to_string())
    };
    let mut names = (0..16).map(|row| format!("row{row}")).collect::<Vec<_>>();
    names[12] = "other:0".into();
    for (named, letter) in [
        (json!({"repetition": "plot"}), "p"),
        (json!({"identity": {"sample_id": "plot"}}), "s"),
        // A row can have any name: those of the reference rows are numbers of their own.
        (json!({"repetition": "plot", "sample_ids": names}), "p"),
    ] {
        run(named.clone(), "test", ["p14", "p15"]).unwrap();
        for (place, sample) in [("test", 3), ("test", 13), ("val", 13)] {
            let error = run(named.clone(), place, ["p14", &format!("p{sample}")]).unwrap_err();
            let expected = format!("the reference rows `other` hold the sample `{letter}{sample}`, which the run has too");
            assert!(error.contains(&expected), "{error}");
        }
    }
}

/// The rows of a partition apart reach the fit of a transfer method through the steps before it.
#[test]
fn the_rows_of_a_named_partition_reach_every_fit() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let rows = data["dataset"]["sources"][0]["array"]["values"]
        .as_array()
        .unwrap();
    let run = |steps: &[Value], partition: &str, scale: f64| {
        let row = |(at, row): (usize, &Value)| {
            let cells = row.as_array().unwrap().iter().enumerate();
            let cells = cells.map(|(column, cell)| {
                scale * (cell.as_f64().unwrap() + 0.3 * column as f64) + scale
            });
            (format!("new:{at}"), json!(cells.collect::<Vec<_>>()))
        };
        let rows = rows.iter().take(5).enumerate().map(row);
        let rows = rows.collect::<serde_json::Map<_, _>>();
        let model = json!({"class": "n4m:models.transfer.di_pls", "params": {"n_components": 2}});
        let model = match partition {
            "" => json!({"model": {"class": RIDGE}}),
            name => json!({"model": model, "fit_inputs": {"target_partition": name}}),
        };
        let steps = steps.iter().cloned().chain([model]).collect::<Vec<_>>();
        crate::pipeline_workflow::run(
            &json!({
                "dataset": data,
                "operands": {"domains": {"new instrument": {"mode": "partition", "rows": rows}}},
                "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps},
            }),
            "",
            &library(),
            "run:partition",
        )
    };
    let snv = json!({"class": "n4m:preprocessing.scatter.snv"});
    let own = |steps: &[Value], scale: f64| oof(&run(steps, "new instrument", scale).unwrap());
    // SNV takes the scale of a row away, so the fit has read the rows after it.
    let (one, three) = (own(std::slice::from_ref(&snv), 1.0), own(&[snv], 3.0));
    for (one, three) in one.iter().zip(&three) {
        for (id, values) in one {
            assert!((values[0] - three[id][0]).abs() < 1e-9, "{id}");
        }
    }
    assert_ne!(own(&[], 1.0), own(&[], 3.0));

    let error = run(&[], "test", 1.0).unwrap_err().to_string();
    assert!(
        error.contains("a separate target reference partition"),
        "{error}"
    );
    let unread = run(&[], "", 1.0).unwrap();
    let warnings = unread["training_outcome"]["warnings"].to_string();
    assert!(warnings.contains("The 5 rows of the partition `new instrument` are not used"));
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
    // Positions in the names of the columns are enough for this method, and no unit is guessed.
    let mut bare = data.clone();
    let names = (0..7).map(|at| format!("{}", 900.0 + 2.0 * at as f64));
    bare["dataset"]["sources"][0]["feature_names"] = json!(names.collect::<Vec<_>>());
    let bare_run = run(recipe(json!({})), &bare).unwrap();
    let notices = bare_run["results"]["manifest"]["run"]["notices"].to_string();
    assert!(
        notices.contains("reads the positions `900` to `912`"),
        "{notices}"
    );
    let twice = json!([
        {"class": "n4m:preprocessing.resampling.resampler", "params": {"target_wavelengths": [901.0, 903.0, 909.0]}},
        {"class": "n4m:preprocessing.resampling.resampler", "params": {"target_wavelengths": [902.0, 905.0]}},
        {"model": {"class": RIDGE}},
    ]);
    let bare_twice = run(twice.clone(), &bare).unwrap();
    let nm = json!([{"class": "n4m:preprocessing.signal_conversion.to_atr"}, {"model": {"class": RIDGE}}]);
    let refused = run(nm, &bare).unwrap_err();
    let asked = json!([{"class": "n4m:preprocessing.resampling.resampler", "params": {"target_wavelengths": [902.0, 905.0], "axis_unit": "nm"}}, {"model": {"class": RIDGE}}]);
    let not_known = run(asked, &bare).unwrap_err();
    assert!(not_known.contains("with their unit"), "{not_known}");
    assert!(
        refused.contains("needs the wavelengths of the spectra with their unit"),
        "{refused}"
    );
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
    assert_eq!(oof(&bare_run), oof(&plain));
    assert_eq!(oof(&bare_twice), oof(&run(twice, &data).unwrap()));
    let notices = plain["results"]["manifest"]["run"]["notices"].to_string();
    assert!(!notices.contains("reads the positions"), "{notices}");
    assert_eq!(predict(&named), predict(&plain));

    // Positions of the axis in the other unit: the values are those of the same columns.
    let waves = (0..width).map(|at| 11000.0 + 100.0 * at as f64);
    let waves = waves.collect::<Vec<_>>();
    let mut at = |unit: &str, axis: &[f64], grids: &[Value]| {
        let source = &mut data["dataset"]["sources"][0];
        source["axis_units"] = json!({"wavelength": unit});
        source["axis_coordinates"] = json!({"wavelength": axis});
        let id = "n4m:preprocessing.resampling.resampler";
        let steps = grids
            .iter()
            .map(|params| json!({"class": id, "params": params}));
        let mut steps = steps.collect::<Vec<_>>();
        steps.push(json!({"model": {"class": RIDGE}}));
        run(json!(steps), &data)
    };
    let same = |one: &Value, other: &Value| {
        for (one, other) in oof(one).iter().zip(oof(other)) {
            for (row, values) in one {
                assert!((values[0] - other[row][0]).abs() < 1e-8, "{row}");
            }
        }
    };
    let nm = waves.iter().map(|wave| 1e7 / wave).collect::<Vec<_>>();
    let grid = json!({"target_wavelengths": [11100.0, 11250.0, 11400.0]});
    let plain = at("cm-1", &waves, std::slice::from_ref(&grid)).unwrap();
    let mut in_waves = grid.clone();
    in_waves["axis_unit"] = json!("cm-1");
    same(&plain, &at("nm", &nm, &[in_waves]).unwrap());
    // In the unit of the spectra, every value of this grid would be the one outside the axis.
    let beside = at("nm", &nm, std::slice::from_ref(&grid)).unwrap_err();
    assert!(
        beside.contains("from 11100 to 11400 of an axis from 862.0"),
        "{beside}"
    );
    assert!(beside.contains("`axis_unit`"), "{beside}");
    let cropped = json!({"target_wavelengths": [870.0, 900.0], "use_crop": true,
        "crop_min": 11000.0, "crop_max": 11300.0});
    let refused = at("nm", &nm, &[cropped]).unwrap_err();
    assert!(refused.contains("an axis from 909.0909"), "{refused}");

    // A second grid reads the positions of the first one.
    let ends = json!({"target_wavelengths": [11100.0, 11400.0]});
    let alone = at("cm-1", &waves, std::slice::from_ref(&ends)).unwrap();
    same(&alone, &at("cm-1", &waves, &[grid, ends]).unwrap());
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
    let by_hand = crate::pipeline_workflow::run(&request, "spectra", &library(), "listed").unwrap();
    assert_eq!(oof(&record), oof(&by_hand));
    assert_eq!(predict(&record), predict(&by_hand));
    let warnings = record["training_outcome"]["warnings"].to_string();
    assert!(
        warnings.contains("2 of 12 training rows are in no fold"),
        "{warnings}"
    );
    assert_eq!(record["config"]["pipeline"]["dsl"], recipe);

    // One scan of every specimen on each side of a file holdout.
    let mut scans = repetitions::declared_scans();
    scans["pipeline"] = json!({"schema":"dag-ml.pipeline-dsl.v1", "dsl":recipe});
    std::fs::write(
        &path,
        json!([{"train": part(0..12), "val": part(12..24)}]).to_string(),
    )
    .unwrap();
    let error = crate::pipeline_workflow::run(&scans, "", &library(), "holdout")
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("An origin cannot cross partitions or folds"),
        "{error}"
    );

    std::fs::write(&path, r#"[{"train": [0, 1, 2], "val": [12]}]"#).unwrap();
    let refused = run(recipe, &data).unwrap_err();
    let expected = "name 1 of 4 rows that are not training rows of the dataset: 12.";
    assert!(refused.contains(expected), "{refused}");
}

/// The folds that a splitter made, read in the results and written in a file, make the same run.
#[test]
fn the_folds_of_a_run_written_in_a_file_give_the_same_run() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = no_labels(data());
    let split = json!({"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 3}});
    let recipe = |split: Value| json!([{"split": split}, SCALE, {"model": {"class": RIDGE}}]);
    let made = run(recipe(split), &data).unwrap();
    let rows = made["results"]["predictions"].as_array().unwrap().iter();
    let folds = rows.filter(|row| {
        let fold = row["fold_id"].as_str().unwrap();
        row["partition"] == "val" && fold.starts_with("fold")
    });
    let folds = folds.map(|row| {
        let val: Vec<usize> = serde_json::from_value(row["sample_indices"].clone()).unwrap();
        let train = Vec::from_iter((0..12).filter(|row| !val.contains(row)));
        json!({"train": train, "val": val})
    });
    let folds = Vec::from_iter(folds);
    assert_eq!(folds.len(), 3);
    let folder = tempfile::tempdir().unwrap();
    let path = folder.path().join("folds.json");
    std::fs::write(&path, json!(folds).to_string()).unwrap();
    let read = run(recipe(json!(path)), &data).unwrap();
    assert_eq!(oof(&read), oof(&made));
    assert_eq!(predict(&read), predict(&made));
    let scores = |record: &Value| {
        let reports = record["training_outcome"]["score_set"]["reports"]
            .as_array()
            .unwrap();
        Vec::from_iter(reports.iter().map(|report| report["metrics"].clone()))
    };
    assert_eq!(scores(&read), scores(&made));
}

/// The numbers of a file count every row of the dataset, and one in ten can be unknown.
#[test]
fn a_few_unknown_rows_of_a_fold_file_are_left_out() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = no_labels(data());
    // Two test rows come first.
    data["dataset"]["partitions"]["values"] = json!((0..12)
        .map(|row| ["test", "train"][usize::from(row > 1)])
        .collect::<Vec<_>>());
    let recipe = |folds: Value| json!([{"split": {"folds": folds}}, {"model": {"class": RIDGE}}]);
    let clean = json!([
        {"train": [2, 3, 4, 5, 6], "val": [7, 8, 9, 10, 11]},
        {"train": [7, 8, 9, 10, 11], "val": [2, 3, 4, 5, 6]},
    ]);
    let mut stale = clean.clone();
    stale[0]["train"].as_array_mut().unwrap().push(json!(999));
    let clean = run(recipe(clean), &data).unwrap();
    let validated = |record: &Value| oof(record)[0].keys().cloned().collect::<BTreeSet<_>>();
    let names = data["dataset"]["sample_ids"].as_array().unwrap()[2..].iter();
    let names = names.map(|id| id.as_str().unwrap().to_string());
    assert_eq!(validated(&clean), names.collect::<BTreeSet<_>>());
    // One of 11 numbers.
    let found = run(recipe(stale.clone()), &data).unwrap();
    assert_eq!(
        (oof(&found), predict(&found)),
        (oof(&clean), predict(&clean))
    );
    let expected =
        "the folds of the recipe name 1 of 11 rows that are not training rows of the dataset: 999.";
    let told = warnings(&found).join(" ");
    assert!(
        told.contains(expected) && told.contains("leaves them out"),
        "{told}"
    );
    // Two of 12 numbers are too many. The row 0 is a test row.
    stale[1]["val"].as_array_mut().unwrap().push(json!(0));
    let refused = run(recipe(stale), &data).unwrap_err();
    assert!(refused.contains("name 2 of 12 rows"), "{refused}");
}

/// A file names samples in `sample_id`, and numbers rows in `index`. In a dataset without names,
/// `sample_id` can only hold numbers.
#[test]
fn a_fold_file_names_the_samples_of_the_dataset() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let directory = tempfile::tempdir().unwrap();
    let file = |column: &str, names: &[String]| {
        let path = directory.path().join(format!("{column}-{}.csv", names[0]));
        let lines = names.iter().enumerate();
        let lines = lines.map(|(row, name)| {
            format!(
                "{name},{}",
                if row < 3 {
                    0
                } else if row < 8 {
                    1
                } else {
                    2
                }
            )
        });
        let lines = lines.collect::<Vec<_>>().join("\n");
        std::fs::write(&path, format!("{column},fold\n{lines}\n")).unwrap();
        path.to_str().unwrap().to_string()
    };
    let recipe = |path: String| json!([{"split": path}, {"model": {"class": RIDGE}}]);
    // The names are the numbers of the rows in the reverse order.
    let mut data = no_labels(data());
    let reversed = (0..12).rev().map(|row| row.to_string());
    let reversed = reversed.collect::<Vec<_>>();
    data["dataset"]["sample_ids"] = json!(reversed);
    data["dataset"]["sources"][0]["sample_ids"] = json!(reversed);
    data["origin_ids"] = json!(reversed);
    let numbers = (0..12).map(|row| row.to_string()).collect::<Vec<_>>();
    let named = run(recipe(file("sample_id", &reversed)), &data).unwrap();
    let counted = run(recipe(file("index", &numbers)), &data).unwrap();
    assert_eq!(warnings(&named), warnings(&counted));
    assert_eq!(oof(&named), oof(&counted));
    let other = run(recipe(file("index", &reversed)), &data).unwrap();
    assert_ne!(oof(&named), oof(&other));
    data["numbered_rows"] = json!(true);
    let unnamed = run(recipe(file("sample_id", &numbers)), &data).unwrap();
    assert_eq!(oof(&unnamed), oof(&counted));
    data.as_object_mut().unwrap().remove("numbered_rows");
    let strange = (0..12).map(|row| format!("leaf{row}")).collect::<Vec<_>>();
    let refused = run(recipe(file("sample_id", &strange)), &data).unwrap_err();
    assert!(refused.contains("name the column `index`"), "{refused}");
}

/// Kennard-Stone after a scaling measures the distances on the scaled spectra. The models
/// still scale with their own training rows.
#[test]
fn a_splitter_reads_the_spectra_after_the_steps_before_it() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = no_labels(data());
    let width = data["dataset"]["sources"][0]["array"]["shape"][1]
        .as_u64()
        .unwrap() as usize;
    let rows = data["dataset"]["sources"][0]["array"]["values"]
        .as_array_mut()
        .unwrap();
    // One wide column rules the distances of the raw spectra.
    for row in rows.iter_mut() {
        row[0] = json!(row[0].as_f64().unwrap() * 1e3);
    }
    let mut scaled = data.clone();
    let rows = scaled["dataset"]["sources"][0]["array"]["values"]
        .as_array_mut()
        .unwrap();
    for column in 0..width {
        let values = rows.iter().map(|row| row[column].as_f64().unwrap());
        let values = values.collect::<Vec<_>>();
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        let spread = values.iter().map(|x| (x - mean).powi(2)).sum::<f64>();
        let spread = (spread / values.len() as f64).sqrt();
        for (row, value) in rows.iter_mut().zip(values) {
            row[column] = json!((value - mean) / spread);
        }
    }
    let split =
        json!({"split": {"class": "n4m:splitters.kennard_stone", "params": {"test_size": 0.3}}});
    let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 1.0}}});
    let folds = |record: &Value| {
        let fold = record["training_outcome"]["effective_plan"]["fold_set"]["folds"][0].clone();
        let ids = |name: &str| serde_json::from_value::<BTreeSet<String>>(fold[name].clone());
        (
            ids("train_sample_ids").unwrap(),
            ids("validation_sample_ids").unwrap(),
        )
    };
    let record = run(json!([{"class": SCALE}, split, ridge]), &data).unwrap();
    let by_hand = run(json!([split, ridge]), &scaled).unwrap();
    assert_eq!(folds(&record), folds(&by_hand));
    let raw = run(json!([split, {"class": SCALE}, ridge]), &data).unwrap();
    assert_ne!(folds(&record), folds(&raw));
    // The scaling of all the rows is for the distances alone.
    assert_ne!(oof(&record), oof(&by_hand));

    let selector =
        json!({"class": "n4m:selection.spa", "params": {"procedure": "qr_prefix_mlr", "m_min": 2}});
    for before in [
        json!({"branch": [[{"class": SNV}], [{"class": SCALE}]]}),
        selector,
    ] {
        let mut steps = vec![before.clone()];
        if before.get("branch").is_some() {
            steps.push(json!({"merge": "features"}));
        }
        steps.extend([split.clone(), ridge.clone()]);
        let refused = run(json!(steps), &data).unwrap_err();
        assert!(refused.contains("write `split` before"), "{refused}");
    }
}

/// Folds that the recipe lists separate the groups: the run obeys them, and says it.
#[test]
fn listed_folds_that_separate_groups_run_with_the_numbers() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = no_labels(data());
    let batch = (0..12).map(|row| if row < 4 { "a" } else { "b" });
    data["dataset"]["metadata"] = json!({"batch": batch.collect::<Vec<_>>()});
    let part = |rows: std::ops::Range<usize>| rows.collect::<Vec<_>>();
    let folds = json!([
        {"train": part(4..12), "val": part(0..4)},
        {"train": part(0..6), "val": part(6..12)},
    ]);
    let recipe = |split: Value| {
        let mut split = json!({"split": split});
        split["group_by"] = json!("batch");
        json!([split, {"model": {"class": RIDGE}}])
    };
    let record = run(recipe(json!({"folds": folds})), &data).unwrap();
    let told = warnings(&record).join(" ");
    let expected = "1 of 2 groups of 'batch' are in both the training and the validation part of a fold (1 of 2 folds)";
    assert!(told.contains(expected), "{told}");
    let plain = json!([{"split": {"folds": folds}}, {"model": {"class": RIDGE}}]);
    let plain = run(plain, &data).unwrap();
    assert_eq!(oof(&record), oof(&plain));
    assert!(!warnings(&plain).join(" ").contains("groups of"));

    // The scans of one sample are never separated.
    data["origin_ids"][5] = data["origin_ids"][6].clone();
    let refused = run(recipe(json!({"folds": folds})), &data).unwrap_err();
    assert!(
        refused.contains("leak 1 of 11 samples or groups"),
        "{refused}"
    );
}

/// Only a model that keeps training rows in its state reads the consent to store them.
#[test]
fn a_consent_that_no_model_reads_is_refused() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let model = json!({"model": {"class": RIDGE}, "allow_training_rows_in_artifact": true});
    let refused = run(json!([model]), &data()).unwrap_err();
    let expected = "does not read `allow_training_rows_in_artifact`";
    assert!(refused.contains(expected), "{refused}");
}

/// The short names of the recipes of 1.10 give the methods, for every language.
#[test]
fn a_short_name_stands_for_its_method() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = data();
    let same = |short: Value, written: Value| {
        let short = run(short, &data).unwrap();
        assert_eq!(oof(&short), oof(&run(written, &data).unwrap()));
    };
    let pls = json!({"n_components": 2});
    same(
        json!(["n4m.SNV", {"model": {"class": "n4m.PLS", "params": pls}}]),
        json!([SNV, {"model": {"class": "n4m:models.pls.pls_regression", "params": pls}}]),
    );
    let unscaled = json!({"class": RIDGE, "params": {"scale_x": false}});
    same(
        json!([{"model": "n4m.Ridge"}]),
        json!([{"model": unscaled}]),
    );
    let bands = data["dataset"]["sources"][0]["array"]["shape"][1].as_u64();
    let groups = (0..bands.unwrap()).map(|band| band / 2).collect::<Vec<_>>();
    let group = "n4m:models.sparse.group_sparse_pls";
    same(
        json!([{"model": {"class": "n4m.GroupSparsePLS", "params": {"n_components": 2, "group_assignment": groups}}}]),
        json!([{"model": {"class": group, "params": pls}, "fit_inputs": {"feature_groups": groups}}]),
    );
    for (name, words) in [
        ("n4m.VSN", "two methods"),
        ("n4m.Nothing", "n4m:<method id>"),
    ] {
        let error = run(json!([name, {"model": RIDGE}]), &data).unwrap_err();
        assert!(error.contains(words), "{error}");
    }
}
