//! The `.n4a` of a model that reads several sources, or the repetitions of each sample.
use super::super::super::{
    repetitions::scanned,
    sources::{filled, incomplete, two},
};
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
        crate::pipeline_workflow::run(&record, "", &library(), "archive-sources")
    });
    run.unwrap_or_else(|error| panic!("{steps}: {error}"))
}

/// The predictions of a record for the rows of `data`.
fn asked(record: &Value, data: &Value) -> Result<Rows, String> {
    let request = json!({"model": record, "dataset": data});
    let answer = with_toys(&[&toy("toy")], || {
        crate::pipeline_workflow::predict(&request, &library(), "archive-replay")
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

/// One source keeps its wavelengths too, for a run and for its archive.
#[test]
fn a_model_of_one_source_refuses_other_wavelengths() {
    let mut data = measured();
    data["dataset"]["sources"] = json!([data["dataset"]["sources"][1]]);
    let record = trained(&model(&[]), &data);
    asked(&record, &data).unwrap();
    let mut moved = data.clone();
    moved["dataset"]["sources"][0]["axis_coordinates"] =
        json!({"wavelength": [1400.0, 1410.0, 1420.0, 1430.0]});
    let error = asked(&record, &moved).unwrap_err();
    let text = "the source `nir` lacks 4 band(s) of the training data: 1000, 1010, 1020, 1030";
    assert!(error.contains(text), "{error}");
    assert!(replayed(&sealed(&record), &moved).is_err());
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
            kept.sort_by_key(|(_, state)| state.sha256().to_owned());
            kept
        };
        assert_eq!(kept(&moved.container), kept(&archive), "{steps}");
        assert_ne!(replay(&moved.container, &data).unwrap().0, values);
        let mut rows = data.clone();
        let count = rows["dataset"]["sample_ids"].as_array().unwrap().len();
        rows["dataset"]["partitions"]["values"] = json!(vec!["predict"; count]);
        rows["dataset"]["partitions"]["dtype"] = json!("<U7");
        rows["fold_ids"] = json!(vec![Value::Null; count]);
        let rows = rows.to_string();
        let answer = with_toys(&[&host], || {
            let answer = predict_model(
                &moved.container,
                rows.as_bytes(),
                "predict",
                &library(),
                "run:moved",
            );
            answer.unwrap().answer_json().unwrap()
        });
        let answer = &answer["outputs"][0]["predictions"][0]["values"];
        assert_eq!(answer.as_array().unwrap().len(), count, "{steps}");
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
        "the bands of the source `nir` are in um, and those of the training data in nm",
    );
    refused(
        &|sources| {
            let source = &mut sources[0];
            source["array"]["shape"][1] = json!(2);
            for row in source["array"]["values"].as_array_mut().unwrap() {
                row.as_array_mut().unwrap().pop();
            }
        },
        "the source `swir` has 2 columns and the training data has 3, without a name that says which ones are the same",
    );
    let mut one = data.clone();
    one["dataset"]["sources"].as_array_mut().unwrap().pop();
    let error = again(&archive, &one, RetrainMode::Full).err().unwrap();
    assert!(error.contains(r#"the source "nir""#), "{error}");
}

/// A step fitted against `master` teaches the ridge from `nir`, so new rows are those of `nir`.
#[test]
fn a_model_never_predicts_from_the_source_that_it_was_fitted_against() {
    let mut data = data();
    let mut nir = data["dataset"]["sources"][0].take();
    nir["name"] = json!("nir");
    let mut master = nir.clone();
    master["name"] = json!("master");
    for row in master["array"]["values"].as_array_mut().unwrap() {
        for (at, cell) in row.as_array_mut().unwrap().iter_mut().enumerate() {
            *cell = json!(cell.as_f64().unwrap() * 1.3 + at as f64);
        }
    }
    data["dataset"]["sources"] = json!([nir, master]);
    let transfer = json!({"class": "n4m:models.transfer.ds",
        "params": {"fit_inputs": {"target_source": 1}}});
    let record = trained(&model(&[transfer]), &data);
    let archive = sealed(&record);
    let with = |sources: Value| {
        let mut new = data.clone();
        new["dataset"]["sources"] = sources;
        [
            asked(&record, &new),
            asked(&recipe_record(&archive).unwrap(), &new),
            replayed(&archive, &new).map(|answer| answer.0),
        ]
    };
    let named = |source: &Value, name: &str| {
        let mut source = source.clone();
        source["name"] = json!(name);
        source
    };
    let [expected, ..] = with(json!([nir]));
    let expected = expected.unwrap();
    for found in with(json!([nir])) {
        assert_eq!(found.unwrap(), expected);
    }
    // The second one has the name of a source whose user gives none.
    for sources in [json!([nir, master]), json!([named(&nir, "spectra")])] {
        let [run, opened, _] = with(sources);
        assert_eq!(
            (run.unwrap(), opened.unwrap()),
            (expected.clone(), expected.clone())
        );
    }
    let reads =
        r#"the model reads the source "nir", and the dataset has none with this name: it has "#;
    for (name, text) in [
        ("master", r#""master", which the model was fitted against"#),
        ("other", r#""other""#),
    ] {
        let [run, opened, native] = with(json!([named(&master, name)]));
        for found in [run, opened] {
            let error = found.expect_err(name);
            assert!(error.contains(&format!("{reads}{text}")), "{error}");
        }
        native.expect_err(name);
    }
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

/// The scans of two instruments: a transfer pairs the instruments and their bands by name.
#[test]
fn a_transfer_pairs_the_instruments_of_repeated_scans() {
    let mut data = scanned(2);
    let mut other = data["dataset"]["sources"][0].clone();
    for (at, row) in other["array"]["values"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        for (band, cell) in row.as_array_mut().unwrap().iter_mut().enumerate() {
            *cell = json!(cell.as_f64().unwrap() * 30. + (at * (band + 2) % 5) as f64);
        }
    }
    data["dataset"]["sources"][0]["name"] = json!("nir");
    other["name"] = json!("uv");
    data["dataset"]["sources"]
        .as_array_mut()
        .unwrap()
        .push(other);
    for source in data["dataset"]["sources"].as_array_mut().unwrap() {
        let width = source["array"]["shape"][1].as_u64().unwrap();
        let names = (0..width).map(|band| format!("b{band}"));
        source["feature_names"] = json!(names.collect::<Vec<_>>());
        source["axis_coordinates"] = json!({});
    }
    let record = trained(
        &model(&[json!({"rep_to_sources": "leaf"}), json!(SCALE)]),
        &data,
    );
    let archive = sealed(&record);
    let expected = in_the_run(&record);
    let transfer = |data: &Value| again(&archive, data, RetrainMode::Transfer { new_model: None });
    let close = |data: &Value| {
        let made = transfer(data).unwrap_or_else(|error| panic!("{error}"));
        for data in [data, &self::swapped(data)] {
            let (rows, _) = replayed(&made.container, data).unwrap();
            for (id, row) in &expected {
                assert!((rows[id][0] - row[0]).abs() < 1e-8, "{id}");
            }
        }
    };
    close(&data);
    close(&swapped(&data));
    let mut reversed = data.clone();
    for source in reversed["dataset"]["sources"].as_array_mut().unwrap() {
        source["feature_names"].as_array_mut().unwrap().reverse();
        for row in source["array"]["values"].as_array_mut().unwrap() {
            row.as_array_mut().unwrap().reverse();
        }
    }
    close(&reversed);
    let mut more = data.clone();
    let mut third = more["dataset"]["sources"][0].clone();
    third["name"] = json!("third");
    more["dataset"]["sources"]
        .as_array_mut()
        .unwrap()
        .insert(0, third);
    close(&more);

    let mut renamed = data.clone();
    renamed["dataset"]["sources"][0]["name"] = json!("other");
    let error = transfer(&renamed).err().unwrap().to_string();
    assert!(
        error.contains("the model reads the source \"nir\""),
        "{error}"
    );
    let mut narrow = data.clone();
    let source = &mut narrow["dataset"]["sources"][0];
    let width = source["array"]["shape"][1].as_u64().unwrap() - 1;
    source["array"]["shape"][1] = json!(width);
    source["feature_names"].as_array_mut().unwrap().pop();
    for row in source["array"]["values"].as_array_mut().unwrap() {
        row.as_array_mut().unwrap().pop();
    }
    let error = transfer(&narrow).err().unwrap().to_string();
    assert!(
        error.contains("the source `nir` lacks 1 band(s)"),
        "{error}"
    );
}

/// The sources in the other order.
fn swapped(data: &Value) -> Value {
    let mut data = data.clone();
    data["dataset"]["sources"].as_array_mut().unwrap().reverse();
    data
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
            "x": [[1., 2., 3., 4., 5., 6.]], "sample_ids": ["q"]});
        let error = call(ask).unwrap_err();
        assert!(error.contains("give "), "{error}");
    }
}

/// The rows of all the sources side by side, as one matrix without names.
fn side_by_side(data: &Value) -> Value {
    let data = &data["dataset"];
    let row = |id: &Value| {
        let sources = data["sources"].as_array().unwrap().iter();
        let cells = sources.flat_map(|source| {
            let ids = source["sample_ids"].as_array().unwrap();
            let at = ids.iter().position(|own| own == id).unwrap();
            source["array"]["values"][at].as_array().unwrap().clone()
        });
        cells.collect::<Value>()
    };
    let ids = data["sample_ids"].as_array().unwrap();
    json!({"sample_ids": ids, "x": ids.iter().map(row).collect::<Value>()})
}

/// One matrix has no names: Core cuts it by the widths of the sources, in the order of the training.
#[test]
fn a_matrix_with_the_columns_of_all_the_sources_predicts() {
    let full = measured();
    let lacking = incomplete(&[1, 4]);
    let alone = json!([{"branch": {"by_source": true, "steps": {"swir": [CENTER, ridge()], "nir": [CENTER, ridge()]}}}]);
    let cases = [
        (recipes(), &full, Some(1)),
        (
            vec![json!([CENTER, filled(), {"model": LINE}])],
            &lacking,
            Some(0),
        ),
        // The run checks the bands of its two models, and the file of the best one those of `swir`.
        (vec![alone], &full, None),
    ];
    for (recipes, data, unchecked) in cases {
        for steps in recipes {
            let record = trained(&steps, data);
            let archive = sealed(&record);
            let new = if data == &full { full.clone() } else { two() };
            let mut rows = side_by_side(&new);
            let host = toy("toy");
            let by_name = asked(&record, &new).unwrap();
            let of_archive = |rows: &Value| {
                let answer = with_toys(&[&host], || {
                    predict_rows(&archive, rows, &library(), "run:rows")
                });
                answer.map_err(|error| error.to_string())
            };
            let of_run = |rows: &Value| {
                let mut ask = rows.clone();
                ask["model"] = record.clone();
                with_toys(&[&host], || {
                    crate::pipeline_workflow::predict(&ask, &library(), "archive-replay")
                })
            };
            for answer in [of_archive(&rows).unwrap(), of_run(&rows).unwrap()] {
                let block = &answer["outputs"][0]["predictions"][0];
                let ids = block["sample_ids"].as_array().unwrap().iter();
                for (id, row) in ids.zip(block["values"].as_array().unwrap()) {
                    let expected = &by_name[id.as_str().unwrap()];
                    let gap = row[0].as_f64().unwrap() - expected[0];
                    assert!(gap.abs() < 1e-9, "{steps}: {gap}");
                }
                let warnings = answer["warnings"].as_array().unwrap().iter();
                let bands = warnings.filter(|text| text.to_string().contains("bands of `nir`"));
                assert!(
                    unchecked.is_none_or(|count| bands.count() == count),
                    "{steps}"
                );
            }
            for row in rows["x"].as_array_mut().unwrap() {
                row.as_array_mut().unwrap().pop();
            }
            for error in [of_archive(&rows).unwrap_err(), of_run(&rows).unwrap_err()] {
                assert!(error.contains("6 columns where the sources"), "{error}");
            }
        }
    }
}

#[test]
fn an_archive_keeps_the_setting_of_the_missing_rows() {
    let data = incomplete(&[1, 4]);
    let steps = json!([CENTER, filled(), {"model": LINE}]);
    let record = trained(&steps, &data);
    let archive = sealed(&record);
    let host = toy("toy");
    let replay = |archive: &OwnedN4a, data: &Value| with_toys(&[&host], || replayed(archive, data));
    let (values, warnings) = replay(&archive, &data).unwrap();
    assert_eq!(values, in_the_run(&record));
    assert!(
        warnings[0].contains("no row for 2 of 12 samples"),
        "{warnings:?}"
    );
    assert!(replay(&archive, &two()).unwrap().1.is_empty());
    // Two sources lack rows, and the first one comes last in the alphabet.
    let mut both = data.clone();
    let swir = &mut both["dataset"]["sources"][0];
    swir["sample_ids"].as_array_mut().unwrap().remove(0);
    swir["array"]["values"].as_array_mut().unwrap().remove(0);
    swir["array"]["shape"][0] = json!(11);
    let warnings = replay(&archive, &both).unwrap().1;
    assert_eq!(warnings.len(), 2, "{warnings:?}");
    for mode in [RetrainMode::Full, RetrainMode::Transfer { new_model: None }] {
        let made = with_toys(&[&host], || again(&archive, &data, mode)).unwrap();
        assert_eq!(replay(&made.container, &data).unwrap().0, values);
    }
}

const READ: &str = "toy:lib.Read";
const FUSION: &str = "toy:lib.Fusion";

/// `measured` with an image and a table of numbers and words, or with the numbers that
/// `lib.Read` makes of them.
fn formed(read: bool) -> Value {
    let mut data = measured();
    let ids = data["dataset"]["sample_ids"].clone();
    let image = |i: usize| [i as f64, (i * i % 7) as f64, 1.0, (i % 3) as f64];
    let site = |i: usize| (i as f64 / 2.0, i % 4 == 1);
    let (image, site) = match read {
        true => (
            Value::from_iter((0..12).map(|i| json!([image(i).iter().sum::<f64>()]))),
            Value::from_iter((0..12).map(|i| json!([site(i).0, f64::from(site(i).1)]))),
        ),
        false => (
            Value::from_iter((0..12).map(|i| json!([image(i)[..2], image(i)[2..]]))),
            Value::from_iter(
                (0..12).map(|i| json!([site(i).0, if site(i).1 { "clay" } else { "silt" }])),
            ),
        ),
    };
    let source = |name: &str, kind: &str, axes: Value, dtype: &str, shape: Value, values: Value| {
        json!({"name": name, "sample_ids": ids, "representation_id": kind, "axes": axes,
            "feature_names": null, "axis_units": {}, "axis_coordinates": {},
            "array": {"dtype": dtype, "shape": shape, "values": values}})
    };
    let added = match read {
        true => ["image", "metadata"].map(|name| {
            let (columns, values) = if name == "image" {
                (1, &image)
            } else {
                (2, &site)
            };
            let axes = json!(["sample", "feature"]);
            source(
                name,
                "tabular_numeric",
                axes,
                "float64",
                json!([12, columns]),
                values.clone(),
            )
        }),
        false => [
            source(
                "image",
                "gray_image",
                json!(["sample", "height", "width"]),
                "float64",
                json!([12, 2, 2]),
                image,
            ),
            source(
                "metadata",
                "tabular_mixed",
                json!(["sample", "column"]),
                "object",
                json!([12, 2]),
                site,
            ),
        ],
    };
    data["dataset"]["sources"]
        .as_array_mut()
        .unwrap()
        .extend(added);
    data
}

fn steps_by_source(image: &str) -> Value {
    json!({"branch": {"by_source": true, "steps": {
        "swir": [MSC], "nir": [], "image": [image], "metadata": [READ]}}})
}

#[test]
fn a_host_reads_images_and_words_in_their_form() {
    let (data, numbers) = (formed(false), formed(true));
    let steps = model(&[steps_by_source(READ), json!({"merge": "features"})]);
    let plain = json!({"branch": {"by_source": true, "steps": {
        "swir": [MSC], "nir": [], "image": [], "metadata": []}}});
    let plain = model(&[plain, json!({"merge": "features"})]);
    let record = trained(&steps, &data);
    let expected = trained(&plain, &numbers);
    assert_eq!(oof(&record), oof(&expected));

    // New rows bring their own words, one that the training did not have too.
    let mut new = data.clone();
    new["dataset"]["sources"][3]["array"]["values"][0][1] = json!("peat");
    new["dataset"]["sources"][3]["array"]["values"][1][1] = json!(null);
    let mut other = numbers.clone();
    for row in [0, 1] {
        other["dataset"]["sources"][3]["array"]["values"][row][1] = json!(0.0);
    }
    let values = asked(&expected, &other).unwrap();
    assert_eq!(asked(&record, &new).unwrap(), values);
    let archive = sealed(&record);
    let replay = with_toys(&[&toy("toy")], || replayed(&archive, &new));
    assert_eq!(replay.unwrap().0, values);

    // One image alone goes the same way.
    let mut image = data.clone();
    image["dataset"]["sources"] = json!([data["dataset"]["sources"][2]]);
    let steps = json!({"branch": {"by_source": true, "steps": {"image": [READ]}}});
    let alone = trained(&model(&[steps, json!({"merge": "features"})]), &image);
    let replay = with_toys(&[&toy("toy")], || replayed(&sealed(&alone), &image));
    assert_eq!(replay.unwrap().0, asked(&alone, &image).unwrap());

    let mut wide = data.clone();
    wide["dataset"]["sources"][0] = data["dataset"]["sources"][2].clone();
    wide["dataset"]["sources"][0]["name"] = json!("swir");
    let error = asked(&record, &wide).unwrap_err();
    assert!(
        error.contains("has 2 x 2 columns; the model was trained on 3"),
        "{error}"
    );
}

#[test]
fn a_model_of_a_host_takes_its_sources_apart() {
    let data = formed(false);
    let host = toy("toy");
    let record = json!({
        "dataset": data,
        "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [{"model": FUSION}]},
    });
    let run = with_toys(&[&host], || {
        crate::pipeline_workflow::run(&record, "", &library(), "fusion")
    })
    .unwrap();
    for action in ["fit", "predict"] {
        let sources = calls(&host, action)[0]["rows"]["sources"].clone();
        let names = sources
            .as_array()
            .unwrap()
            .iter()
            .map(|source| &source["name"]);
        assert_eq!(
            names.collect::<Vec<_>>(),
            ["swir", "nir", "image", "metadata"]
        );
        assert_eq!(sources[2]["shape"], json!([2, 2]));
        assert_eq!(sources[3]["words"][0], json!([]));
        assert!(sources[3]["words"][1].to_string().contains("clay"));
    }
    let request = json!({"model": run, "dataset": data});
    let error = crate::pipeline_workflow::explain(&request, &library(), "words").unwrap_err();
    assert!(
        error.contains("the source \"metadata\" has words"),
        "{error}"
    );
}

#[test]
fn numbers_only_steps_refuse_images_and_words() {
    let data = formed(false);
    let refused = |steps: Value, text: &str| {
        let record = json!({
            "dataset": data,
            "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps},
        });
        let run = with_toys(&[&toy("toy")], || {
            crate::pipeline_workflow::run(&record, "", &library(), "forms")
        });
        let error = run.unwrap_err().to_string();
        assert!(error.contains(text), "{error}");
    };
    let image = "the source `image` has an array of 2 x 2 values for each sample";
    let merge = json!({"merge": "features"});
    refused(model(&[steps_by_source(MSC), merge.clone()]), image);
    refused(model(&[]), image);
    refused(
        json!([{"model": LINE}]),
        "takes the columns of several sources as one matrix",
    );
    let mut raw = steps_by_source(READ);
    raw["branch"]["steps"]["metadata"] = json!([]);
    refused(
        model(&[raw, merge]),
        "the source `metadata` has a table with words or empty cells for each sample",
    );
}
