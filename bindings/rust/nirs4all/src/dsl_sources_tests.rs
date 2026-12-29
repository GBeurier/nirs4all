//! Several sources: a step reads each one alone, until a join or the model. The values of the
//! steps that learn come from an independent reference
//! (`conformance/tools/derive_source_scenarios.py`). These tests check the rows and columns.
use super::*;

const NOISE: &str = "n4m:augmentation.noise.multiplicative_noise";

fn ridge() -> Value {
    json!({"model": {"class": RIDGE, "params": {"alpha": 0.5, "scale_x": false}}})
}

fn by_source(steps: Value) -> Value {
    json!({"branch": {"by_source": true, "steps": steps}})
}

/// A source with these columns of the spectra. Its rows come in the order `rows`.
fn source(data: &Value, name: &str, columns: std::ops::Range<usize>, rows: &[usize]) -> Value {
    let mut source = data["dataset"]["sources"][0].clone();
    let ids = &data["dataset"]["sample_ids"];
    let row = |i: &usize| values(data, *i)[columns.clone()].to_vec();
    source["name"] = json!(name);
    source["sample_ids"] = json!(rows.iter().map(|i| &ids[*i]).collect::<Vec<_>>());
    source["array"]["values"] = json!(rows.iter().map(row).collect::<Vec<_>>());
    source["array"]["shape"] = json!([rows.len(), columns.len()]);
    source["feature_names"] = Value::Null;
    source
}

/// Three columns in `swir`, then four in `nir`, with the rows in another order.
pub(super) fn two() -> Value {
    let mut data = data();
    let turned = (0..12).map(|i| (i * 5 + 2) % 12).collect::<Vec<_>>();
    let sources = json!([
        source(&data, "swir", 0..3, &(0..12).collect::<Vec<_>>()),
        source(&data, "nir", 3..7, &turned),
    ]);
    data["dataset"]["sources"] = sources;
    data
}

/// The one source of `data`, with SNV on the first three columns and on the last four.
fn prepared() -> Value {
    let mut data = data();
    let rows = data["dataset"]["sources"][0]["array"]["values"].as_array_mut();
    for row in rows.unwrap() {
        let mut x = serde_json::from_value::<Vec<f64>>(row.clone()).unwrap();
        for part in [0..3, 3..7] {
            let part = &mut x[part];
            let mean = part.iter().sum::<f64>() / part.len() as f64;
            let spread = part.iter().map(|v| (v - mean).powi(2)).sum::<f64>();
            let spread = (spread / part.len() as f64).sqrt();
            part.iter_mut().for_each(|v| *v = (*v - mean) / spread);
        }
        *row = json!(x);
    }
    data
}

fn fit(dsl: Value, data: &Value) -> Result<Value, String> {
    let record = json!({
        "dataset": data,
        "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl},
    });
    let run = crate::pipeline_workflow::run(&record, "", &library(), "sources-test");
    run.map_err(String::from)
}

fn ask(record: &Value, data: &Value) -> Result<Value, String> {
    let stored = crate::native_pipeline_contract::parse_native_pipeline_record(&record.to_string());
    let request = json!({"model": stored?, "dataset": data});
    let replay = crate::pipeline_workflow::predict(&request, &library(), "sources-replay")?;
    Ok(replay["outputs"][0]["predictions"][0]["values"].clone())
}

fn same(left: &Value, right: &Value) {
    for (left, right) in oof(left).iter().zip(oof(right)) {
        assert_eq!(left.len(), 12);
        for (id, row) in left {
            for (a, b) in row.iter().zip(&right[id]) {
                assert!((a - b).abs() < 1e-9 * (1.0 + b.abs()), "{id}: {a} != {b}");
            }
        }
    }
}

#[test]
fn a_step_prepares_each_source_alone() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (data, hand) = (two(), prepared());
    let snv = json!({"class": SNV});
    let expected = fit(json!([ridge()]), &hand).unwrap();
    let record = fit(json!([snv, ridge()]), &data).unwrap();
    same(&record, &expected);
    for steps in [json!([snv]), json!({"nir": [snv], "swir": [snv]})] {
        let written = json!([by_source(steps), {"merge": "features"}, ridge()]);
        assert_eq!(oof(&fit(written, &data).unwrap()), oof(&record));
    }
    // A join before the step gives it whole rows.
    let whole = json!([{"merge": {"sources": "concat"}}, snv, ridge()]);
    let whole = fit(whole, &data).unwrap();
    same(&whole, &fit(json!([snv, ridge()]), &super::data()).unwrap());
    assert_ne!(oof(&whole), oof(&record));

    // New rows come with their sources, in any order.
    let mut new = data.clone();
    new["dataset"]["sources"].as_array_mut().unwrap().reverse();
    let predicted = ask(&record, &new).unwrap();
    let expected = ask(&expected, &hand).unwrap();
    for i in 0..12 {
        let [a, b] = [&predicted, &expected].map(|values| values[i][0].as_f64().unwrap());
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }
    let again = json!({"dataset": data, "pipeline": record["config"]["pipeline"]});
    let again = crate::pipeline_workflow::run(&again, "", &library(), "sources-again").unwrap();
    assert_eq!(oof(&again), oof(&record));
}

/// `target_wavelengths` with one list for each source, against the interpolation by hand.
#[test]
fn a_list_of_wavelengths_for_each_source() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = two();
    let mut by_hand = two();
    // Halfway between two wavelengths is the mean of their columns.
    let axes = [
        (
            "swir",
            vec![1., 2., 3.],
            vec![1.5, 2.5],
            vec![(0, 1), (1, 2)],
        ),
        (
            "nir",
            vec![10., 20., 30., 40.],
            vec![15., 40.],
            vec![(0, 1), (3, 3)],
        ),
    ];
    let mut lists = Vec::new();
    for (index, (_, axis, wanted, pairs)) in axes.into_iter().enumerate() {
        let source = &mut data["dataset"]["sources"][index];
        source["axis_coordinates"] = json!({"wavelength": axis});
        source["axis_units"] = json!({"wavelength": "nm"});
        let array = &mut by_hand["dataset"]["sources"][index]["array"];
        array["shape"] = json!([12, 2]);
        for row in array["values"].as_array_mut().unwrap() {
            let x = serde_json::from_value::<Vec<f64>>(row.clone()).unwrap();
            let means = pairs.iter().map(|(a, b)| (x[*a] + x[*b]) / 2.);
            *row = json!(means.collect::<Vec<_>>());
        }
        lists.push(json!(wanted));
    }
    let step = |lists: Value| {
        json!({"class": "n4m:preprocessing.resampling.resampler",
        "params": {"target_wavelengths": lists}})
    };
    let record = fit(json!([step(json!(lists)), ridge()]), &data).unwrap();
    let expected = fit(json!([ridge()]), &by_hand).unwrap();
    same(&record, &expected);
    let asked = [ask(&record, &data), ask(&expected, &by_hand)].map(Result::unwrap);
    let numbers = |value: &Value| serde_json::from_value::<Vec<Vec<f64>>>(value.clone()).unwrap();
    for (a, b) in numbers(&asked[0]).iter().zip(numbers(&asked[1])) {
        assert!((a[0] - b[0]).abs() < 1e-9, "{a:?} {b:?}");
    }
    let one = data_with_axis();
    let plain = fit(json!([step(json!([1.5, 6.])), ridge()]), &one).unwrap();
    same(
        &fit(json!([step(json!([[1.5, 6.]])), ridge()]), &one).unwrap(),
        &plain,
    );
    // A splitter that measures distances reads the columns that the step gives.
    let split = json!({"split": {"class": "n4m:splitters.spxy_fold", "params": {"n_splits": 3}}});
    let steps = |lists: Value| json!([step(lists), split, ridge()]);
    let mut free = one.clone();
    free["fold_ids"] = json!(vec![Value::Null; 12]);
    same(
        &fit(steps(json!([[1.5, 6.]])), &free).unwrap(),
        &fit(steps(json!([1.5, 6.])), &free).unwrap(),
    );
    let merge = json!({"merge": {"sources": "concat"}});
    for (steps, data, text) in [
        (
            steps(json!(lists)),
            &data,
            "the steps before it are no single chain",
        ),
        (
            json!([step(json!([lists[0]])), ridge()]),
            &data,
            "has 1 lists, and the dataset has 2 sources",
        ),
        (
            json!([merge, step(json!(lists)), ridge()]),
            &data,
            "reads all the sources joined",
        ),
        (
            json!([step(json!(lists)), ridge()]),
            &one,
            "has 2 lists, and the dataset has one source",
        ),
    ] {
        let error = fit(steps, data).unwrap_err();
        assert!(error.contains(text), "{error}");
    }
}

fn data_with_axis() -> Value {
    let mut data = data();
    let source = &mut data["dataset"]["sources"][0];
    source["feature_names"] = Value::Null;
    source["axis_coordinates"] = json!({"wavelength": [1, 2, 3, 4, 5, 6, 7]});
    source["axis_units"] = json!({"wavelength": "nm"});
    data
}

#[test]
fn new_rows_need_the_sources_of_the_training() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = two();
    let record = fit(json!([{"class": SNV}, ridge()]), &data).unwrap();
    // The columns of the sources side by side, in the order of the training, are the same rows.
    let joined = &super::data()["dataset"]["sources"][0];
    let request = json!({
        "model": record, "sample_ids": joined["sample_ids"], "x": joined["array"]["values"],
    });
    let given = crate::pipeline_workflow::predict(&request, &library(), "sources-replay").unwrap();
    assert_eq!(
        given["outputs"][0]["predictions"][0]["values"],
        ask(&record, &data).unwrap()
    );
    let request = json!({"model": record, "sample_ids": ["q"], "x": [[1, 2, 3, 4]]});
    let error =
        crate::pipeline_workflow::predict(&request, &library(), "sources-replay").unwrap_err();
    let text = r#"["swir","nir"], and the matrix has 4 columns where the sources of the training have 3 + 4; give a dataset"#;
    assert!(error.contains(text), "{error}");
    let refused = |change: &dyn Fn(&mut Value), text: &str| {
        let mut new = data.clone();
        change(&mut new["dataset"]["sources"]);
        let error = ask(&record, &new).unwrap_err();
        assert!(error.contains(text), "{error}");
    };
    refused(
        &|sources| sources[1]["name"] = json!("mir"),
        r#"reads the source "nir""#,
    );
    let rows = (0..12).collect::<Vec<_>>();
    let wide = source(&super::data(), "nir", 0..7, &rows);
    refused(
        &|sources| sources[1] = wide.clone(),
        "the source `nir` has 7 columns and the training data has 4, without a name",
    );
    // A source that the model did not read stays aside.
    let mut more = data.clone();
    let other = source(&super::data(), "mir", 0..7, &rows);
    more["dataset"]["sources"]
        .as_array_mut()
        .unwrap()
        .insert(0, other);
    assert_eq!(ask(&record, &more).unwrap(), ask(&record, &data).unwrap());
}

/// One source has the same request with and without its name.
#[test]
fn one_source_keeps_its_request() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let steps = json!([{"class": SNV}, ridge()]);
    let named = run(steps.clone(), &data()).unwrap();
    let request = |record: &Value| record["training_outcome"]["request_fingerprint"].clone();
    let record = fit(steps, &data()).unwrap();
    assert_eq!(request(&record), request(&named));
    assert_eq!(record["config"], named["config"]);
    assert!(record["config"].get("sources").is_none());
}

/// Sources inside branches of rows, views, stacks, candidates and copies.
#[test]
fn sources_go_through_the_other_steps() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = two();
    let site = (0..12).map(|i| ["A", "B"][i % 2]).collect::<Vec<_>>();
    data["dataset"]["metadata"] = json!({"site": site});
    let snv = json!({"class": SNV});
    let expected = fit(json!([ridge()]), &prepared()).unwrap();
    for steps in [
        json!([{"branch": {"by_metadata": "site", "steps": [snv]}}, {"merge": "features"}, ridge()]),
        json!([snv, {"branch": {"by_metadata": "site", "steps": [snv]}}, {"merge": "features"}, ridge()]),
        json!([{"tag": {"class": "n4m:filters.high_leverage", "params": {"n_components": 2}}}, snv, ridge()]),
    ] {
        same(&fit(steps, &data).unwrap(), &expected);
    }
    // The same columns twice, with twice the penalty.
    let twice = json!({"model": {"class": RIDGE, "params": {"alpha": 1.0, "scale_x": false}}});
    let views = json!([{"branch": [[snv], [snv]]}, {"merge": "features"}, twice]);
    same(&fit(views, &data).unwrap(), &expected);

    let choice = json!([{"_or_": [snv, {"class": SCALE}]}, ridge()]);
    let choice = fit(choice, &data).unwrap();
    assert_eq!(oof(&choice).len(), 2);
    assert_eq!(
        oof(&choice)[0],
        oof(&fit(json!([snv, ridge()]), &data).unwrap())[0]
    );
    ask(&choice, &data).unwrap();

    // One model for each source, then their mean.
    let models = json!([by_source(json!([snv, ridge()])), {"merge": "mean"}]);
    let models = fit(models, &data).unwrap();
    let mut alone = Vec::new();
    for name in ["swir", "nir"] {
        let record = json!({"dataset": data,
            "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": [snv, ridge()]}});
        let record =
            crate::pipeline_workflow::run(&record, name, &library(), "sources-alone").unwrap();
        alone.push(oof(&record).remove(0));
    }
    for (id, value) in super::stack::held_out(&models) {
        let mean = (alone[0][&id][0] + alone[1][&id][0]) / 2.0;
        assert!((value - mean).abs() < 1e-9, "{id}: {value} != {mean}");
    }
    ask(&models, &data).unwrap();
}

/// Copies before the steps of the sources: every source has the copy of the same row.
#[test]
fn copies_change_each_source_alone() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = two();
    let copies = |params: Value| {
        json!([{"sample_augmentation": {"transformers": [{"class": NOISE, "params": params}], "count": 2}},
            {"class": SNV}, ridge()])
    };
    let record = fit(copies(json!({})), &data).unwrap();
    for node in record["training_outcome"]["lineage"].as_array().unwrap() {
        if let Some(rows) = node["metrics"]["native_fit_rows"].as_f64() {
            let expected = if node["fold_id"].is_null() {
                36.0
            } else {
                24.0
            };
            assert_eq!(rows, expected);
        }
    }
    assert_ne!(
        oof(&record),
        oof(&fit(json!([{"class": SNV}, ridge()]), &data).unwrap())
    );
    ask(&record, &data).unwrap();
}

#[test]
fn a_source_that_cannot_be_joined_is_refused() {
    let refused = |change: &dyn Fn(&mut Value), text: &str| {
        let mut data = two();
        change(&mut data["dataset"]);
        let error = fit(json!([ridge()]), &data).unwrap_err();
        assert!(error.contains(text), "{error}");
    };
    refused(
        &|data| data["sources"][0]["name"] = json!("native_features"),
        "`native_features` is reserved; rename the source",
    );
    refused(
        &|data| {
            let short = source(&super::data(), "nir", 3..7, &(1..12).collect::<Vec<_>>());
            data["sources"][1] = short;
            data["source_alignment"] = json!("left");
        },
        r#"the source "nir" has no row for 1 sample(s): s03"#,
    );
    let recipe = json!({"steps": [{"method_id": "models.regularized.ridge", "role": "regressor"}], "candidates": [{}]});
    let error = json!({"dataset": two(), "pipeline": recipe});
    let error = crate::pipeline_workflow::run(&error, "", &library(), "sources").unwrap_err();
    assert!(
        error.to_string().contains("name it with `source_id`"),
        "{error}"
    );
}

#[test]
fn a_scenario_changes_the_sources_that_it_names() {
    use crate::pipeline_robustness::change_spectra;
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = two();
    let absent = data["dataset"]["sources"][1]["sample_ids"].as_array_mut();
    let absent = absent.unwrap().pop().unwrap();
    let rows = data["dataset"]["sources"][1]["array"]["values"].as_array_mut();
    rows.unwrap().pop();
    data["dataset"]["sources"][1]["array"]["shape"][0] = json!(11);
    data["dataset"]["source_alignment"] = json!("left");
    let before = nirs4all_io_core::public_dataset::normalize_dataset(&data).unwrap();
    let ask = |more: Value| {
        let mut request =
            json!({"datasets": [data], "scenario": {"kind": "spectral_offset", "severity": 0.5}});
        for (key, value) in more.as_object().unwrap() {
            request[key] = value.clone();
        }
        change_spectra(&request.to_string(), &library())
    };
    let ids = before["dataset"]["sample_ids"].as_array().unwrap();
    for (names, touched) in [(Value::Null, [true, true]), (json!(["nir"]), [false, true])] {
        let after = ask(json!({"sources": names})).unwrap();
        for (source, touched) in touched.into_iter().enumerate() {
            let cells = |record: &Value, row: usize| {
                let array = &record["dataset"]["sources"][source]["array"]["values"][row];
                serde_json::from_value::<Vec<Option<f64>>>(array.clone()).unwrap()
            };
            for (row, id) in ids.iter().enumerate() {
                let added = match touched && !(source == 1 && *id == absent) {
                    true => 0.5,
                    false => 0.0,
                };
                for (old, new) in cells(&before, row)
                    .iter()
                    .zip(cells(&after["datasets"][0], row))
                {
                    let (old, new) = (old.unwrap_or_default(), new.unwrap_or_default());
                    assert!((new - old - added).abs() < 1e-12, "{source} {id}");
                }
            }
        }
    }
    let refused = ask(json!({"sources": ["mir"]})).unwrap_err();
    assert_eq!(refused, "a dataset has no source mir");
}

/// A scaler works column by column, so two sources have the values of the same columns in one
/// source. A group of columns never joins two sources.
#[test]
fn an_explanation_reads_each_source() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let (joined, apart) = (data(), two());
    let explain = |data: &Value, options: Value| {
        let model = fit(json!([{"class": SCALE}, ridge()]), data).unwrap();
        let request = json!({"model": model, "dataset": data, "options": options});
        crate::pipeline_workflow::explain(&request, &library(), "explain")
    };
    let explained = |data: &Value, options: Value| explain(data, options).unwrap();
    let refused = explain(&apart, json!({"visualizations": ["spectral"]})).unwrap_err();
    assert!(refused.contains("reads one source"), "{refused}");
    let flat = |answer: &Value| {
        let rows: Vec<Vec<Vec<f64>>> =
            serde_json::from_value(answer["attributions"].clone()).unwrap();
        Vec::from_iter(rows.into_iter().flatten().flatten())
    };
    for method in ["linear", "permutation"] {
        let one = explained(&joined, json!({"method": method}));
        let several = explained(&apart, json!({"method": method}));
        assert_eq!(several["rows"]["sample_ids"], one["rows"]["sample_ids"]);
        let (one, several) = (flat(&one), flat(&several));
        assert_eq!((one.len(), several.len()), (12 * 7, 12 * 7));
        for (one, several) in one.iter().zip(&several) {
            assert!((one - several).abs() < 1e-7, "{one} {several}");
        }
    }
    let grouped = explained(&apart, json!({"group_width": 3}));
    let ends = grouped["groups"].as_array().unwrap().iter();
    let ends = Vec::from_iter(ends.map(|group| group["feature_end"].as_u64().unwrap()));
    assert_eq!(ends, [3, 6, 7]);
}

#[test]
fn fitted_importance_and_shap_keep_ranges_in_one_source() {
    let data = two();
    let model = fit(
        json!([{"model":{"class":PLS,"params":{"n_components":2}}}]),
        &data,
    )
    .unwrap();
    for method in ["vip", "linear"] {
        let explain = |ranges: Value| {
            let request = json!({"model":model,"dataset":data,"options":{"method":method,"group_ranges":ranges}});
            crate::pipeline_workflow::explain(&request, &library(), "explain")
        };
        explain(json!([[1, 3], [3, 5]])).unwrap();
        let error = explain(json!([[2, 4]])).unwrap_err();
        assert!(error.contains("swir") && error.contains("nir"), "{error}");
    }
}

/// `two`, without the rows `gone` of `nir`.
pub(super) fn incomplete(gone: &[usize]) -> Value {
    lacking(two(), gone)
}

/// `data`, without the rows `gone` of its second source.
pub(super) fn lacking(mut data: Value, gone: &[usize]) -> Value {
    data["schema"] = json!("nirs4all.dataset.v2");
    data["schema_version"] = json!(2);
    data["dataset"]["source_alignment"] = json!("left");
    let gone = gone
        .iter()
        .map(|i| data["dataset"]["sample_ids"][*i].clone());
    let gone = gone.collect::<Vec<_>>();
    let nir = &mut data["dataset"]["sources"][1];
    let ids = nir["sample_ids"].as_array().unwrap().clone();
    let keep = |list: &Value| {
        let rows = list.as_array().unwrap().iter().zip(&ids);
        let rows = rows.filter(|(_, id)| !gone.contains(id));
        Value::from_iter(rows.map(|(row, _)| row.clone()))
    };
    let (kept, rows) = (keep(&nir["sample_ids"]), keep(&nir["array"]["values"]));
    nir["array"]["shape"][0] = json!(ids.len() - gone.len());
    (nir["sample_ids"], nir["array"]["values"]) = (kept, rows);
    data
}

pub(super) fn filled() -> Value {
    json!({"merge": {"sources": {"strategy": "concat", "missing_source_policy": "zero_with_indicator"}}})
}

/// One model for each source, and a ridge on their predictions.
fn stack_of_sources(steps: Value) -> Value {
    let policy = "zero_with_indicator";
    json!([
        {"branch": {"by_source": true, "missing_source_policy": policy, "steps": steps}},
        {"merge": "predictions"},
        ridge(),
    ])
}

/// The numbers of the steps on incomplete sources are those of the scenario
/// `native.sources.missing_rows`.
#[test]
fn a_source_can_lack_samples() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = incomplete(&[1, 4]);
    let scale = json!({"class": "n4m:preprocessing.scaling.standard_scale"});
    let error = fit(json!([scale, ridge()]), &data).unwrap_err();
    assert!(
        error.contains(r#""nir" has no row for 2 sample(s)"#),
        "{error}"
    );
    assert!(error.contains("missing_source_policy"), "{error}");

    let views = json!({"concat_transform": [{"class": SNV}, scale]});
    for steps in [
        json!([scale, filled(), ridge()]),
        json!([filled(), scale, ridge()]),
        json!([views, filled(), ridge()]),
        json!([{"branch": [[scale], [{"class": SNV}]]}, {"merge": "features"}, filled(), ridge()]),
        stack_of_sources(json!([scale, ridge()])),
        stack_of_sources(json!([ridge()])),
        json!([{"_or_": [stack_of_sources(json!([scale, ridge()])), [scale, filled(), ridge()]]}]),
    ] {
        let record = fit(steps.clone(), &data).unwrap_or_else(|error| panic!("{steps}: {error}"));
        let warnings = record["package"]["warnings"].to_string();
        let said = warnings.contains("has no row for 2 of 12 samples")
            || record
                .to_string()
                .contains("has no row for 2 of 12 samples");
        assert!(said, "{steps}");
        // The hidden rows of new data change nothing, and a source can be absent from all of them.
        let all = ask(&record, &incomplete(&(0..12).collect::<Vec<_>>())).unwrap();
        let complete = ask(&record, &two()).unwrap();
        let some = ask(&record, &data).unwrap();
        for i in 0..12 {
            let same = if [1, 4].contains(&i) { &all } else { &complete };
            assert_eq!(some[i], same[i], "{steps}: {i}");
        }
    }

    // Without another source, nothing is known of these samples.
    let mut alone = data.clone();
    let sources = alone["dataset"]["sources"].as_array_mut().unwrap();
    sources.remove(0);
    let error = fit(json!([scale, ridge()]), &alone).unwrap_err();
    assert!(
        error.contains(r#""nir" has no row for 2 sample(s)"#),
        "{error}"
    );
    let error = fit(json!([scale, filled(), ridge()]), &alone).unwrap_err();
    assert!(
        error.contains("leave these samples or this source out"),
        "{error}"
    );

    // Copies of a source that has every sample, and of one that has not.
    let noise = json!({"sample_augmentation": {"transformers": [{"class": NOISE}], "count": 1}});
    let steps = json!([noise, filled(), ridge()]);
    assert!(fit(steps.clone(), &two()).is_ok());
    let error = fit(steps, &data).unwrap_err();
    assert!(
        error.contains("the source `nir` alone, which lacks 2 sample(s)"),
        "{error}"
    );
    // No training row of a fold has the source.
    let error = fit(
        json!([scale, filled(), ridge()]),
        &incomplete(&(1..12).collect::<Vec<_>>()),
    );
    let error = error.unwrap_err();
    assert!(error.contains("no training sample of the fold"), "{error}");
}

/// A model on each source: one candidate for each, which reads its source alone.
#[test]
fn a_model_of_each_source_is_a_candidate_that_needs_this_source_alone() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = two();
    let alone = |index: usize| {
        let mut data = data.clone();
        let source = data["dataset"]["sources"][index].take();
        data["dataset"]["sources"] = json!([source]);
        data
    };
    let snv = json!({"class": SNV});
    let dsl = json!([by_source(json!([snv, ridge()]))]);
    let record = fit(dsl.clone(), &data).unwrap();
    let finals = (0..2).map(|i| fit(json!([snv, ridge()]), &alone(i)).unwrap());
    let finals = finals.collect::<Vec<_>>();
    let error = |record: &Value| {
        let y = data["dataset"]["y"]["values"].as_array().unwrap();
        let ids = data["dataset"]["sample_ids"].as_array().unwrap();
        let target = |id: &String| y[ids.iter().position(|other| other == id).unwrap()].as_f64();
        let all = oof(record);
        assert_eq!(all[0].len(), 12);
        let errors = all[0]
            .iter()
            .map(|(id, row)| (row[0] - target(id).unwrap()).powi(2));
        errors.sum::<f64>()
    };
    let best = usize::from(error(&finals[1]) < error(&finals[0]));
    assert_eq!(oof(&record), [oof(&finals[0]), oof(&finals[1])].concat());

    // The file of the winner reads its source, in a dataset or as a matrix.
    let expected = ask(&finals[best], &alone(best)).unwrap();
    assert_eq!(ask(&record, &data).unwrap(), expected);
    assert_eq!(ask(&record, &alone(best)).unwrap(), expected);
    let source = &data["dataset"]["sources"][best];
    let request = json!({
        "model": record, "sample_ids": source["sample_ids"], "x": source["array"]["values"],
    });
    let given = crate::pipeline_workflow::predict(&request, &library(), "one-source").unwrap();
    let given = &given["outputs"][0]["predictions"][0];
    let place = |id: &Value| {
        let ids = data["dataset"]["sample_ids"].as_array().unwrap();
        ids.iter().position(|other| other == id).unwrap()
    };
    let ids = given["sample_ids"].as_array().unwrap().iter();
    for (id, row) in ids.zip(given["values"].as_array().unwrap()) {
        assert_eq!(*row, expected[place(id)]);
    }
    let other = ask(&record, &alone(1 - best)).unwrap_err();
    assert!(other.contains("the model reads the source"), "{other}");

    // `merge: auto` is the same recipe.
    let merged = json!([dsl[0], {"merge": "auto"}]);
    assert_eq!(oof(&fit(merged, &data).unwrap()), oof(&record));
}

/// The best model of each source learns from every row, also the one that is not the best of all.
#[test]
fn each_source_has_its_own_final_model() {
    use crate::read_run::{final_model, read_run};
    if !crate::methods::test_runtime::available() {
        return;
    }
    let data = two();
    let record = fit(json!([by_source(json!([ridge()]))]), &data).unwrap();
    let rows = read_run(&record, &json!({"name": "top"})).unwrap();
    assert_eq!(rows.len(), 2);
    for source in data["dataset"]["sources"].as_array().unwrap() {
        let row = rows
            .iter()
            .find(|row| row["branch_name"] == source["name"])
            .unwrap();
        let model = final_model(&record, Some(row)).unwrap();
        let mut alone = data.clone();
        alone["dataset"]["sources"] = json!([source]);
        let expected = ask(&fit(json!([ridge()]), &alone).unwrap(), &alone).unwrap();
        assert_eq!(ask(&model, &alone).unwrap(), expected);
    }
}

#[test]
fn choices_in_one_source_do_not_repeat_models_of_the_other() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let scale = json!({"class": SCALE});
    let normalize = json!({"class": "n4m:preprocessing.scaling.normalize"});
    let choice = json!({"_or_": [scale, normalize]});
    let chain = json!({"_chain_": [scale, normalize]});
    let snv = json!({"class": SNV});
    let product = |options: Value| json!({"_cartesian_": [choice, {"_or_": options}]});
    let params =
        |values: Value| json!({"model": {"class": RIDGE, "params": {"alpha": {"_or_": values}}}});
    let both = json!([choice, ridge()]);
    let first = |steps: Value| json!({"swir": steps, "nir": [scale, ridge()]});
    let data = no_labels(two());
    // Two pairs of alternatives make four chains within a source. Across sources
    // each choice belongs to its own source, including when both share the list.
    for (steps, counts) in [
        (first(both.clone()), [2, 1]),
        (first(json!([product(json!([null, snv])), ridge()])), [4, 1]),
        (first(json!([product(json!([snv, null])), ridge()])), [4, 1]),
        (first(json!([chain, ridge()])), [2, 1]),
        (first(json!([scale, params(json!([0.1, 1.0]))])), [2, 1]),
        (
            first(json!([scale, params(json!([0.1, 1.0, 10.0]))])),
            [3, 1],
        ),
        (json!({"swir": both, "nir": both}), [2, 2]),
        (both, [2, 2]),
    ] {
        let dsl = json!([{"y_processing": scale}, {"split": "shuffle_split", "n_splits": 2},
            by_source(steps), {"merge": {"sources": "concat"}}]);
        let record = fit(dsl, &data).unwrap();
        let rows = crate::results(&record["results"], &json!({"name": "query"})).unwrap();
        for (name, count) in ["swir", "nir"].into_iter().zip(counts) {
            let own = rows.iter().filter(|row| row["branch_name"] == name);
            let scores = own
                .clone()
                .filter(|row| row["partition"] == "val" && row["fold_id"] == "avg")
                .map(|row| {
                    (
                        row["variant_id"].as_str().unwrap(),
                        row["val_score"].as_f64().unwrap(),
                    )
                })
                .collect::<BTreeMap<_, _>>();
            assert_eq!(scores.len(), count);
            let (best, _) = scores
                .into_iter()
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .unwrap();
            let finals = own
                .filter(|row| row["fold_id"] == "final")
                .map(|row| row["variant_id"].as_str().unwrap())
                .collect::<BTreeSet<_>>();
            assert_eq!(finals, BTreeSet::from([best]));
        }
    }
}

#[test]
fn two_ranked_variants_and_the_winner_of_each_source_are_refitted() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let steps = json!([{"_or_": [{"class": SCALE}, {"class": "n4m:preprocessing.scaling.normalize"}]},
          {"model": {"class": RIDGE, "params": {"alpha": 0.001}}}]);
    let dsl = json!([{"split": "shuffle_split", "n_splits": 2}, by_source(json!({"swir": steps, "nir": steps})), {"merge": {"sources": "concat"}}]);
    let mut data = no_labels(two());
    // The target follows the first source. The best two scores should both belong to it.
    data["dataset"]["y"]["values"] = (0..12)
        .map(|i| data["dataset"]["sources"][0]["array"]["values"][i][0].clone())
        .collect();
    let request = json!({"dataset": data, "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": dsl, "refit": {"top_k": 2}}});
    let record = crate::pipeline_workflow::run(&request, "", &library(), "ranked").unwrap();
    let rows = crate::results(&record["results"], &json!({"name": "query"})).unwrap();
    let ranked = crate::read_run::read_run(&record, &json!({"name": "top"})).unwrap();
    assert_eq!(ranked.len(), 4);
    assert_eq!(ranked[0]["branch_name"], ranked[1]["branch_name"]);
    let mut expected = BTreeSet::from(
        [&ranked[0]["variant_id"], &ranked[1]["variant_id"]].map(|v| v.as_str().unwrap()),
    );
    for name in ["swir", "nir"] {
        let best = ranked.iter().find(|r| r["branch_name"] == name).unwrap();
        expected.insert(best["variant_id"].as_str().unwrap());
    }
    let finals = rows
        .iter()
        .filter(|r| r["fold_id"] == "final")
        .map(|r| r["variant_id"].as_str().unwrap())
        .collect::<BTreeSet<_>>();
    assert_eq!(finals, expected);
}

#[test]
fn automatic_merges_keep_the_scores_of_both_sources() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let models = json!([{"class": SCALE}, ridge()]);
    let branch = by_source(json!({"swir": models, "nir": models}));
    let data = no_labels(two());
    for merge in [json!("auto"), json!(true), json!({"branch": "auto"})] {
        let dsl = json!([{"y_processing": {"class": SCALE}}, {"split": "shuffle_split", "n_splits": 2}, branch, {"merge": merge}]);
        let record = fit(dsl, &data).unwrap();
        let rows = crate::results(
            &record["results"],
            &json!({"name": "query", "arrays": true}),
        )
        .unwrap();
        let names = rows
            .iter()
            .map(|r| r["branch_name"].as_str().unwrap())
            .collect::<BTreeSet<_>>();
        assert_eq!(names, BTreeSet::from(["swir", "nir"]));
        let validation = rows.iter().filter(|r| r["partition"] == "val");
        for row in validation.clone() {
            let count = row["y_pred"].as_array().unwrap().len();
            assert!(count > 0 && row["val_score"].as_f64().unwrap().is_finite());
            assert_eq!(count, row["y_true"].as_array().unwrap().len());
        }
        for fold in ["avg", "w_avg"] {
            let sources = validation
                .clone()
                .filter(|r| r["fold_id"] == fold)
                .map(|r| r["branch_name"].as_str().unwrap())
                .collect::<Vec<_>>();
            assert_eq!(sources.len(), 2);
            assert_eq!(sources.into_iter().collect::<BTreeSet<_>>(), names);
        }
    }
}

/// The blocks are the columns that each source has after its own steps.
#[test]
fn a_model_of_several_blocks_reads_one_for_each_source() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let model = |blocks: Value| {
        let params = json!({"n_components": 2});
        let mut step = json!({"class": "n4m:models.multiblock.mb_pls", "params": params});
        if !blocks.is_null() {
            step["params"]["fit_inputs"] = json!({"blocks": blocks});
        }
        json!({"model": step})
    };
    let snv = json!({"class": SNV});
    let (data, hand) = (two(), prepared());
    let expected = fit(json!([model(json!([3, 4]))]), &hand).unwrap();
    let found = fit(json!([snv, model(Value::Null)]), &data).unwrap();
    same(&found, &expected);
    assert_ne!(
        oof(&found),
        oof(&fit(json!([model(json!([7]))]), &hand).unwrap())
    );
    let (found, expected) = (ask(&found, &data).unwrap(), ask(&expected, &hand).unwrap());
    for i in 0..12 {
        let [a, b] = [&found, &expected].map(|values| values[i][0].as_f64().unwrap());
        assert!((a - b).abs() < 1e-9, "{a} != {b}");
    }
    // A step that learns other columns gives a block for each source too.
    let pca = json!({"class": "n4m:preprocessing.feature_selection.flexible_pca", "params": {"n_components": 2}});
    let learned = fit(json!([pca, model(Value::Null)]), &data).unwrap();
    let same_sizes = fit(json!([pca, model(json!([2, 2]))]), &data).unwrap();
    assert_eq!(oof(&learned), oof(&same_sizes));
    let joined = json!([{"merge": {"sources": "concat"}}, pca, model(Value::Null)]);
    let error = fit(joined, &data).unwrap_err();
    assert!(error.contains("apply the step to each source"), "{error}");
}

/// A network of several branches can do without blocks, and has one for each source here.
#[test]
fn a_network_of_several_branches_has_one_for_each_source() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let model = |blocks: Value| {
        let mut params = json!({"epochs": 3, "seed": 1});
        if !blocks.is_null() {
            params["fit_inputs"] = json!({"blocks": blocks});
        }
        json!({"model": {"class": "n4m:models.neural.multibranch_regressor", "params": params}})
    };
    let pca = json!({"class": "n4m:preprocessing.feature_selection.flexible_pca", "params": {"n_components": 2}});
    let fitted = |dsl: Value| oof(&fit(dsl, &two()).unwrap());
    let found = fitted(json!([model(Value::Null)]));
    assert_eq!(found, fitted(json!([model(json!([3, 4]))])));
    assert_ne!(found, fitted(json!([model(json!([7]))])));
    // The columns of a source alone are one block, whatever its steps.
    let alone = |blocks: Value| fitted(json!([by_source(json!([pca, model(blocks)]))]));
    assert_eq!(alone(Value::Null), alone(json!([2])));
}

/// A transform of several blocks reads them after a join of the sources.
#[test]
fn a_transform_of_several_blocks_says_to_join_the_sources() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let joint = |blocks: Value| {
        let mut params = json!({"n_joint": 1, "n_unique_per_block": [1, 1]});
        if !blocks.is_null() {
            params["fit_inputs"] = json!({"blocks": blocks});
        }
        json!({"class": "n4m:models.multiblock.on_pls", "params": params})
    };
    let error = fit(json!([joint(Value::Null), ridge()]), &two()).unwrap_err();
    assert!(
        error.contains(r#"write {"merge": {"sources": "concat"}} before it"#),
        "{error}"
    );
    let join = json!({"merge": {"sources": "concat"}});
    let found = fit(json!([join, joint(Value::Null), ridge()]), &two()).unwrap();
    let expected = fit(json!([joint(json!([3, 4])), ridge()]), &data()).unwrap();
    same(&found, &expected);
}

/// `target_source` is one of two sources, so the steps read the other one.
#[test]
fn a_step_that_fits_against_a_source_reads_the_other() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = data();
    let mut other = data["dataset"]["sources"][0].clone();
    other["name"] = json!("master");
    for (i, row) in other["array"]["values"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .enumerate()
    {
        for (j, cell) in row.as_array_mut().unwrap().iter_mut().enumerate() {
            *cell = json!(cell.as_f64().unwrap() * 1.1 + ((i * j) as f64).cos() * 0.01);
        }
    }
    let sources = data["dataset"]["sources"].as_array_mut().unwrap();
    sources.push(other.clone());
    let steps = |position: Value| {
        let params = json!({"fit_inputs": {"target_source": position}});
        json!([{"class": "n4m:models.transfer.ds", "params": params}, ridge()])
    };
    for (position, read) in [(1, "spectra"), (0, "master")] {
        let record = json!({
            "dataset": data,
            "pipeline": {"schema": "dag-ml.pipeline-dsl.v1", "dsl": steps(json!(position))},
        });
        let named =
            crate::pipeline_workflow::run(&record, read, &library(), "sources-test").unwrap();
        let found = fit(steps(json!(position)), &data).unwrap();
        assert_eq!(oof(&found), oof(&named));
        assert_eq!(found["config"]["source_id"], read);
    }
    let error = fit(steps(json!(2)), &data).unwrap_err();
    assert!(error.contains("the position, 0 or 1"), "{error}");
    other["name"] = json!("third");
    let sources = data["dataset"]["sources"].as_array_mut().unwrap();
    sources.push(other);
    let error = fit(steps(json!(1)), &data).unwrap_err();
    assert!(error.contains("exactly two sources"), "{error}");
}

/// Every branch prepares the sources for its own copy of the model.
#[test]
fn a_model_after_a_branch_reads_the_steps_of_each_source() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let [snv, scale] = [SNV, SCALE].map(|class| json!({"class": class}));
    let shared = json!([{"branch": {"a": [snv], "b": [scale, snv]}}, ridge()]);
    let record = fit(shared, &two()).unwrap();
    let alone = [json!([snv, ridge()]), json!([scale, snv, ridge()])];
    let alone = alone.map(|steps| oof(&fit(steps, &two()).unwrap()).remove(0));
    assert_eq!(oof(&record), alone);
}

/// Each branch gives the columns of all the sources to `merge: all`, also without a step.
#[test]
fn a_merge_reads_the_sources_of_every_branch() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    use super::stack::{held_out, neutral};
    let neutral = neutral();
    let other = json!({"model": {"class": RIDGE, "params": {"alpha": 5.0, "scale_x": false}}});
    let (plain, all) = (
        json!({"branch": [[ridge()], [other]]}),
        json!({"merge": "all"}),
    );
    let stepped = json!({"branch": [[neutral, ridge()], [neutral, other]]});
    let expected = fit(json!([stepped, all, ridge()]), &two()).unwrap();
    let (rows, new) = (held_out(&expected), ask(&expected, &two()).unwrap());
    for dsl in [
        json!([plain, all, ridge()]),
        json!([plain, all, neutral, ridge()]),
    ] {
        let record = fit(dsl, &two()).unwrap();
        for (id, value) in held_out(&record) {
            assert!(
                (value - rows[&id]).abs() < 1e-9,
                "{id}: {value} {}",
                rows[&id]
            );
        }
        let found = ask(&record, &two()).unwrap();
        for (a, b) in found
            .as_array()
            .unwrap()
            .iter()
            .zip(new.as_array().unwrap())
        {
            assert!((a[0].as_f64().unwrap() - b[0].as_f64().unwrap()).abs() < 1e-9);
        }
    }
    let once = json!({"merge": {"predictions": "all", "include_original": true}});
    let once = held_out(&fit(json!([plain, once, ridge()]), &two()).unwrap());
    assert!(once
        .iter()
        .any(|(id, value)| (value - rows[id]).abs() > 1e-4));
}

#[test]
fn the_axis_notice_names_only_the_source_that_the_step_reads() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = two();
    let sources = &mut data["dataset"]["sources"];
    sources[0]["name"] = json!("a");
    sources[0]["feature_names"] = json!(["900", "902", "904"]);
    sources[1]["name"] = json!("a/z");
    sources[1]["feature_names"] = json!(["900", "902", "904", "906"]);
    let step = json!({"class": "n4m:preprocessing.resampling.resampler", "params": {"target_wavelengths": [901.0, 903.0]}});
    let recipe = json!({"schema": "dag-ml.pipeline-dsl.v1", "dsl": [step, ridge()]});
    let record = json!({"dataset": data, "pipeline": recipe});
    let run = crate::pipeline_workflow::run(&record, "a", &library(), "sources-test").unwrap();
    let notices = run["results"]["manifest"]["run"]["notices"].to_string();
    assert!(notices.contains("source `a` has no unit"), "{notices}");
    assert!(!notices.contains("source `a/z` has no unit"), "{notices}");
}

#[test]
fn each_preprocessing_branch_of_several_sources_has_its_own_name_and_scores() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let mut data = no_labels(data());
    let rows = (0..12).collect::<Vec<_>>();
    data["dataset"]["sources"] = json!([
        source(&data, "vis", 0..5, &rows),
        source(&data, "nir", 1..6, &rows),
        source(&data, "swir", 2..7, &rows)
    ]);
    let snv = json!({"class": SNV});
    let smooth =
        json!({"class": SAVGOL, "params": {"window_length": 5, "polyorder": 3, "mode": "interp"}});
    let derivative = json!({"class": "n4m:preprocessing.derivatives.first_derivative"});
    let split = json!({"split": "shuffle_split", "n_splits": 2, "random_state": 42});
    let scale = json!({"class": SCALE});
    let model = json!({"model": {"class": PLS, "params": {"n_components": 5}}});
    let unnamed =
        json!([scale, {"y_processing": scale}, split, {"branch": [[snv], [smooth]]}, model]);
    let named = json!([scale, split, {"branch": {
        "snv": [snv], "savgol": [smooth], "deriv": [derivative]}}, model]);
    for (steps, count) in [(unnamed, 2), (named, 3)] {
        let record = fit(steps, &data).unwrap();
        let rows = crate::results(&record["results"], &json!({"name": "query"})).unwrap();
        let mut branches = BTreeSet::new();
        for row in &rows {
            branches.insert(row["branch_name"].as_str().unwrap());
            assert!(["val_score", "test_score"]
                .iter()
                .any(|key| row[key].as_f64().is_some_and(f64::is_finite)));
        }
        assert_eq!(branches.len(), count);
        if count == 3 {
            assert_eq!(branches, BTreeSet::from(["snv", "savgol", "deriv"]));
        }
    }
}

#[test]
fn final_choices_of_blocks_per_component() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let ask = |class: &str| {
        let model = json!({"class":class,"params":{"n_components":2}});
        let run = fit(json!([{"model":model}]), &two()).unwrap();
        crate::results(&run["results"], &json!({"name":"choices"})).unwrap()
    };
    assert!(ask("n4m:models.multiblock.mb_pls").is_empty());
    let rows = ask("n4m:models.multiblock.rosa");
    assert_eq!(rows.len(), 1);
    let entries = rows[0]["entries"].as_object().unwrap();
    assert_eq!(entries.len(), 1);
    assert_eq!(
        entries["selected_block_per_component"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}
