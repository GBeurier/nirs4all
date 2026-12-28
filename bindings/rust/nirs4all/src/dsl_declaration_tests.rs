//! The same scans, declared in different ways, throughout a recipe.
use super::*;
use crate::pipeline_workflow as workflow;
use nirs4all_io_core::dataset_item::{dataset_item, declared_rows};
use nirs4all_io_core::dataset_view::DatasetView;
use nirs4all_io_core::training_record::keep_rows;

const CASES: &[&str] = &[
    "csv",
    "yaml",
    "copies",
    "text",
    "rows",
    "bands",
    "sources",
    "targets",
    "integers",
    "metadata",
    "unnamed",
    "test_data",
    "source_rows",
    "append",
    "edits",
    "float32",
];

fn scans(case: &str) -> Value {
    let mut order: Vec<_> = (0..24).collect();
    if case == "rows" {
        order.sort_by_key(|i| (i * 7) % 24);
    }
    let column = |cell: fn(usize) -> Value| order.iter().copied().map(cell).collect::<Value>();
    let ids = column(|i| json!((23 - i).to_string()));
    let parts = column(|i| json!(if i < 16 { "train" } else { "test" }));
    let mut metadata = json!({
        "scan": ids, "leaf":column(|i|json!(i/2)), "plot":column(|i|json!(format!("unit{}",i/2))),
        "weight":column(|i|json!(1+i%3)),
    });
    let names = match case {
        "metadata" => {
            metadata["sample_id"] = column(|i| json!(23 - i));
            Value::Null
        }
        "unnamed" => Value::Null,
        "integers" => column(|i| json!(23 - i)),
        _ => ids.clone(),
    };
    let mut sources = [
        json!({"name":"nir","headers":["a","b"]}),
        json!({"name":"mir","headers":["c","d"]}),
    ];
    let mut matrices = [
        column(|i| json!([i as f64 / 4., (i * i % 17) as f64 / 8.])),
        column(|i| json!([(i * 3 % 13) as f64 / 4., (i * i + i) % 11])),
    ];
    let mut targets = [
        column(|i| json!((i / 2) as f64 + 0.25)),
        column(|i| json!((i != 23).then_some(100. + (i / 2 % 7) as f64))),
    ];
    let mut labels = ["protein", "oil"];
    if matches!(case, "text" | "mixed") {
        for cell in targets.iter_mut().flat_map(|t| t.as_array_mut().unwrap()) {
            if !cell.is_null() {
                *cell = json!(cell.to_string());
            }
        }
    }
    if case == "targets" {
        targets.reverse();
        labels.reverse();
    }
    if case == "sources" {
        sources.reverse();
        matrices.reverse();
    }
    if case == "bands" {
        for (src, matrix) in sources.iter_mut().zip(&mut matrices) {
            src["headers"].as_array_mut().unwrap().reverse();
            for row in matrix.as_array_mut().unwrap() {
                row.as_array_mut().unwrap().reverse();
            }
        }
    }
    let settings = json!({"name":"leaves","independent_unit_ids":"plot","groups":"leaf","task_type":"regression"});
    let mut rows = json!({"sources":sources,"sample_ids":names,"partitions":parts,"metadata":metadata,"targets":targets,"target_names":labels});
    if matches!(case, "append" | "edits" | "copies") {
        let mut view = DatasetView::default();
        let chunks: &[usize] = if case == "append" {
            &[0, 16, 24]
        } else {
            &[0, 24]
        };
        for ends in chunks.windows(2) {
            let range = ends[0]..ends[1];
            let take = |v: &Value| json!(v.as_array().unwrap()[range.clone()]);
            let shape = [range.len(), 2];
            view.change("add_samples",json!({"sources":sources,"shapes":[shape,shape],"sample":take(&names),"partition":take(&parts)})).unwrap();
            let mut columns = targets.iter().map(take).collect::<Vec<_>>();
            if range.start > 0 {
                columns.reverse();
                labels.reverse();
            }
            view.change(
                "add_targets",
                json!({"columns":columns,"target_names":labels}),
            )
            .unwrap();
        }
        view.change("add_metadata", json!({"columns":metadata}))
            .unwrap();
        view.change("declare", settings).unwrap();
        if case == "copies" {
            view.change("augment_samples", json!({"shapes":[[1,2],[1,2]],"sources":sources,"selector":{"sample":["23"]},"augmentation":"shift"})).unwrap();
            for matrix in &mut matrices {
                matrix.as_array_mut().unwrap().push(json!([99., 99.]));
            }
        }
        rows = json!(view.declared());
    } else {
        rows.as_object_mut()
            .unwrap()
            .extend(settings.as_object().unwrap().clone());
    }
    if case == "mixed" {
        rows.as_object_mut().unwrap().remove("task_type");
        rows["targets"]
            .as_array_mut()
            .unwrap()
            .push(column(|i| json!(if i % 2 == 0 { "ash" } else { "oak" })));
        rows["target_names"]
            .as_array_mut()
            .unwrap()
            .push(json!("kind"));
    }
    if matches!(case, "csv" | "yaml") {
        let dir = tempfile::tempdir().unwrap();
        for ((file, header), matrix) in [("nir.csv", "a;b"), ("mir.csv", "c;d")]
            .into_iter()
            .zip(matrices)
        {
            let mut text = format!("{header}\n");
            for row in matrix.as_array().unwrap() {
                text.push_str(&format!("{};{}\n", row[0], row[1]));
            }
            std::fs::write(dir.path().join(file), text).unwrap();
        }
        let mut input = json!({"sources":[{"id":"nir","role":"features","input":"nir.csv"},{"id":"mir","role":"features","input":"mir.csv"}]});
        if case == "yaml" {
            std::fs::write(dir.path().join("data.yaml"), "sources:\n  - {id: nir, role: features, input: nir.csv}\n  - {id: mir, role: features, input: mir.csv}\n").unwrap();
            input = json!("data.yaml");
        }
        rows.as_object_mut().unwrap().remove("sources");
        let (mut item, warnings) = crate::dataset_read::read_dataset(
            json!({"input":input,"base_dir":dir.path(),"rows":rows}),
        )
        .unwrap();
        assert!(warnings.is_empty(), "{warnings:?}");
        return item["dataset"].take();
    }
    let input = declared_rows(
        rows.as_object().unwrap().clone(),
        serde_json::from_value(json!(matrices)).unwrap(),
    )
    .unwrap();
    let mut data = dataset_item(input).unwrap().item["dataset"].take();
    if case == "copies" {
        assert_eq!(data["copy_of"][24], "23");
        return crate::pipeline_uncertainty::selected(&data, Some(&json!({"sample":ids}))).unwrap();
    }
    if case == "source_rows" {
        let source = &mut data["dataset"]["sources"][1];
        source["sample_ids"].as_array_mut().unwrap().reverse();
        source["array"]["values"].as_array_mut().unwrap().reverse();
    }
    // Every value is a multiple of 1/8, exactly representable in either dtype.
    if case == "float32" {
        for source in data["dataset"]["sources"].as_array_mut().unwrap() {
            source["array"]["dtype"] = json!("float32");
        }
        data["dataset"]["y"]["dtype"] = json!("float32");
    }
    data
}

fn part(data: &Value, name: &str) -> Value {
    let mut own = data.clone();
    let keep = data["dataset"]["partitions"]["values"]
        .as_array()
        .unwrap()
        .iter()
        .map(|p| p == name)
        .collect::<Vec<_>>();
    keep_rows(&mut own, &keep);
    own
}

fn recipe(data: &Value, other: Option<(&str, &Value)>) -> Result<Value, String> {
    let model = json!({"model":{"class":RIDGE,"params":{"alpha":0.5,"scale_x":false}}});
    let split = json!({"split":{"class":"n4m:splitters.kennard_stone","params":{"test_size":0.375}},"group_by":"leaf"});
    let mut request =
        json!({"dataset":data,"pipeline":{"schema":"dag-ml.pipeline-dsl.v1","dsl":[split,model]}});
    if let Some((key, held)) = other {
        request[key] = held.clone();
        if key == "score_data" {
            request["pipeline"]["dsl"] = json!([model]);
            request["pipeline"]["tuning"] = json!({"engine":"n4m","sampler":"grid","metric":"rmse","space":{"alpha":[0.5,2.0]}});
        }
    }
    workflow::run(&request, "", &library(), "declarations").map_err(String::from)
}

type Numbers = BTreeMap<String, f64>;

/// Join by scan and target, including declarations for which IO generated the row names.
fn predictions(
    out: &mut Numbers,
    operation: &str,
    data: &Value,
    ids: &Value,
    values: &Value,
    targets: &Value,
) {
    let names = data["dataset"]["sample_ids"].as_array().unwrap();
    let scans = &data["dataset"]["metadata"]["scan"];
    let labels = targets.as_array().unwrap();
    let rows = ids.as_array().unwrap();
    let flat = values[0].is_number();
    assert_eq!(
        rows.len() * if flat { labels.len() } else { 1 },
        values.as_array().unwrap().len()
    );
    for (i, id) in rows.iter().enumerate() {
        let row = names.iter().position(|v| v == id).unwrap();
        for (j, name) in labels.iter().enumerate() {
            let key = format!("{operation}/{}/{name}", scans[row]);
            let v = if flat {
                &values[i * labels.len() + j]
            } else {
                &values[i][j]
            };
            assert!(out.insert(key, v.as_f64().unwrap()).is_none());
        }
    }
}

fn scores(out: &mut Numbers, op: &str, data: &Value, run: &Value) {
    for (partition, fold, metric) in [("val", "avg", "val_score"), ("test", "final", "test_score")]
    {
        let rows = run["results"]["predictions"].as_array().unwrap();
        let row = rows
            .iter()
            .find(|r| r["partition"] == partition && r["fold_id"] == fold)
            .unwrap();
        let prefix = format!("{op}/{partition}");
        out.insert(prefix.clone(), row[metric].as_f64().unwrap());
        predictions(
            out,
            &prefix,
            data,
            &row["sample_ids"],
            &row["y_pred"],
            &row["target_names"],
        );
    }
}

fn numbers(case: &str, model: &Value) -> Result<Numbers, String> {
    let mut out = Numbers::new();
    let data = scans(case);
    let train = part(&data, "train");
    let test = if case == "test_data" {
        part(&scans("targets"), "test")
    } else {
        part(&data, "test")
    };
    let run = match case {
        "reference" => model.clone(),
        "test_data" => recipe(&train, Some(("test_data", &test)))?,
        _ => recipe(&data, None)?,
    };
    scores(&mut out, "run", &data, &run);
    let again = workflow::retrain(json!({"model":model,"dataset":data}), &library(), "retrain")?;
    scores(&mut out, "retrain", &data, &again);
    // The third target is a species. Only the two measurements belong to this model.
    let held = if case == "text" {
        part(&scans("mixed"), "test")
    } else {
        test.clone()
    };
    let query = json!({"model":model,"dataset":held});
    let predicted = workflow::predict(&query, &library(), "predict")?;
    predictions(
        &mut out,
        "predict",
        &test,
        &predicted["sample_ids"],
        &predicted["y_pred"],
        &predicted["target_names"],
    );
    let explanation = workflow::explain(&query, &library(), "explain")?;
    let ids = &explanation["rows"]["sample_ids"];
    let labels = &explanation["output_labels"];
    predictions(
        &mut out,
        "explain",
        &test,
        ids,
        &explanation["prediction"],
        labels,
    );
    for (j, band) in explanation["feature_names"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let values = explanation["attributions"]
            .as_array()
            .unwrap()
            .iter()
            .map(|row| row[j].clone())
            .collect();
        predictions(
            &mut out,
            &format!("explain/{band}"),
            &test,
            ids,
            &values,
            labels,
        );
    }
    let budget = crate::n4a::N4aMemoryBudget::host_allocator();
    let mut robust = query;
    robust["scenarios"] = json!([]);
    let report = crate::pipeline_robustness::robustness(
        &robust.to_string(),
        None,
        &library(),
        "robustness",
        budget,
    )?;
    let metrics = report["reference"]["metrics"].as_array().unwrap();
    assert_eq!(metrics.len(), 2);
    for item in metrics {
        out.insert(
            format!("robustness/{}", item["target"]),
            item["metrics"]["rmse"].as_f64().unwrap(),
        );
    }
    let calibrate = |held: &Value| {
        let cal = json!({"model":model,"dataset":held,"options":{"coverages":[0.5],"multi_target_policy":"marginal","small_sample_policy":"error"}});
        crate::pipeline_uncertainty::calibrate(
            &cal.to_string(),
            None,
            None,
            &library(),
            "calibrate",
            budget,
        )
    };
    let search = |held: &Value| recipe(&train, Some(("score_data", held)));
    // Only these operations refuse a missing measurement. Also compare them on complete scans.
    for (op, result, reason) in [
        ("score_data", search(&test), "is not a training row"),
        ("calibrate", calibrate(&test), "is not a number: null"),
    ] {
        let error = result
            .err()
            .unwrap_or_else(|| panic!("{case}/{op} accepted the missing target"));
        assert!(error.contains(reason), "{case}/{op}: {error}");
    }
    let mut complete = test.clone();
    let mask = test["dataset"]["target_mask"]["values"].as_array().unwrap();
    let keep = mask
        .iter()
        .map(|row| row.as_array().unwrap().iter().all(|v| v == true))
        .collect::<Vec<_>>();
    assert_eq!(keep.iter().filter(|&&b| !b).count(), 1);
    keep_rows(&mut complete, &keep);
    let search = search(&complete).map_err(|e| format!("score_data: {e}"))?;
    let trials = search["training_outcome"]["variant_records"]
        .as_array()
        .unwrap();
    assert_eq!(trials.len(), 2);
    for (i, trial) in trials.iter().enumerate() {
        out.insert(format!("score_data/{i}"), trial["score"].as_f64().unwrap());
    }
    let cal = calibrate(&complete).map_err(|e| format!("calibrate: {e}"))?;
    let radii = cal["calibrators"].as_array().unwrap();
    assert_eq!(radii.len(), 2);
    for (i, target) in radii.iter().enumerate() {
        out.insert(
            format!("calibrate/{i}"),
            target["[]"]["radii"][0]["value"].as_f64().unwrap(),
        );
    }
    Ok(out)
}

#[test]
fn same_scans_same_numbers() {
    if !crate::methods::test_runtime::available() {
        return;
    }
    let model = recipe(&scans("reference"), None).unwrap();
    let reference = numbers("reference", &model).unwrap();
    for &case in CASES {
        let actual = numbers(case, &model).unwrap_or_else(|e| panic!("{case}: {e}"));
        assert_eq!(actual.len(), reference.len(), "{case}");
        for (name, expected) in &reference {
            let value = actual
                .get(name)
                .unwrap_or_else(|| panic!("{case} lacks {name}"));
            assert!(
                (value - expected).abs() <= 1e-9,
                "{case}/{name}: {value} vs {expected}"
            );
        }
    }
}

#[test]
fn digit_headers_follow_the_training_columns() {
    let dir = tempfile::tempdir().unwrap();
    for header in [Some(true), None, Some(false)] {
        let named = header != Some(false);
        let names = if named { ["0", "1"] } else { ["y0", "y1"] };
        let write = |file: &str, labels: &str, values: &str| {
            let text = if named {
                format!("{labels}\n{values}")
            } else {
                values.to_string()
            };
            std::fs::write(dir.path().join(file), text).unwrap();
        };
        write("train.csv", "0;1", "2;3");
        write("y.csv", "0;1", "6;7");
        let mut input =
            json!({"train_x":"train.csv","test_x":"test.csv","train_y":"y.csv","test_y":"yt.csv"});
        if let Some(header) = header {
            input["global_params"] = json!({"has_header":header});
        }
        for (labels, x, y) in [("0;1", "4;5", "8;9"), ("1;0", "5;4", "9;8")] {
            write("test.csv", labels, x);
            write("yt.csv", labels, y);
            let request = json!({"input":input,"base_dir":dir.path()});
            let (item, _) = crate::dataset_read::read_dataset(request).unwrap();
            let data = &item["dataset"]["dataset"];
            let swapped = !named && labels == "1;0";
            let bands = if swapped { [5., 4.] } else { [4., 5.] };
            let targets = if swapped { [9., 8.] } else { [8., 9.] };
            assert_eq!(data["sources"][0]["array"]["values"][1], json!(bands));
            assert_eq!(data["y"]["values"][1], json!(targets));
            assert_eq!(data["target_names"], json!(names));
        }
    }
}
