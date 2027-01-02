use dag_ml_core::{FoldAssignment, SampleId};
use nirs4all::formats;
use nirs4all::pipeline_workflow::run;
use nirs4all::request::Request;
use serde_json::json;
use std::fs;
use std::path::PathBuf;
#[test]
fn real_delimited_format_preserves_its_rows() {
    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let path = directory.path().join("tiny_nirs.csv");
    fs::write(
        &path,
        concat!(
            "sample_id,protein,1100.0,1200.0,1300.0\n",
            "S001,10.1,0.10,0.20,0.30\n",
            "S002,11.2,0.15,0.25,0.35\n",
            "S003,12.3,0.20,0.30,0.40\n",
        ),
    )
    .expect("write real delimited-text fixture");

    let parsed = formats::open_path(&path).expect("Formats parses the fixture");
    assert_eq!(parsed.len(), 3);
    assert_eq!(parsed[0].provenance.format, "delimited-text");
}

#[test]
fn unsupported_format_refuses_without_fallback() {
    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let path = directory.path().join("not-a-spectrum.bin");
    fs::write(&path, b"not a supported spectral format").expect("write refusal fixture");

    let error = formats::open_path(&path).expect_err("unknown format must fail closed");
    assert!(matches!(error, formats::Error::UnsupportedFormat { .. }));
}

#[test]
fn real_spectrum_file_trains_archive_reloads_and_fresh_predicts() {
    let library = std::env::var_os("N4M_LIBRARY_PATH")
        .map(PathBuf::from)
        .expect("N4M_LIBRARY_PATH must name the exact candidate ABI 2.20 libn4m");
    let directory = tempfile::tempdir().expect("temporary E2E directory");
    let spectrum_path = directory.path().join("canonical_raw_pls.csv");
    fs::write(
        &spectrum_path,
        concat!(
            "sample_id,protein,1100.0,1150.0,1200.0,1250.0,1300.0\n",
            "S001,3.1,1.0,1.8,3.2,4.1,5.3\n",
            "S002,5.2,1.4,2.7,3.0,4.8,5.1\n",
            "S003,7.3,1.9,2.2,3.8,4.4,5.9\n",
            "S004,9.4,2.3,3.1,3.6,5.2,5.6\n",
            "S005,11.5,2.8,3.5,4.7,5.0,6.4\n",
            "S006,13.6,3.2,4.4,4.2,5.9,6.1\n",
            "S007,15.7,3.7,3.9,5.3,5.5,7.0\n",
            "S008,17.8,4.1,4.8,4.9,6.3,6.7\n",
        ),
    )
    .expect("write real supported spectrum file");
    let (dataset, _) = nirs4all::dataset_read::read_dataset(json!({
        "input": spectrum_path, "target":"protein", "metadata":["sample_id"]
    }))
    .unwrap();
    let recipe = json!({"schema":"dag-ml.pipeline-dsl.v1","dsl":[
        {"model":{"class":"n4m:models.pls.pls_regression","params":{"n_components":1}}}
    ]});
    let request = json!({"dataset": {"frame": 0}, "pipeline": recipe});
    let request = Request::new(request, vec![dataset]).unwrap();
    let run = run(&request, "", &library, "run:spectrum").unwrap();
    let trained = run.model(None).unwrap();
    let archive = nirs4all::n4a_owner_native::recipe_archive(&trained, Default::default()).unwrap();
    let model = directory.path().join("model.n4a");
    fs::write(&model, archive.archive_bytes()).unwrap();
    let file =
        nirs4all::n4a::open_owned_n4a_bytes(fs::read(model).unwrap().into(), Default::default())
            .unwrap();
    let rows = json!({"sample_ids":["fresh:1","fresh:2"],
        "x":[[4.5, 5.1, 5.7, 6.8, 7.2], [4.9, 5.7, 5.4, 7.1, 7.6]]});
    let request = Request::of_json(rows.clone()).unwrap();
    let replay =
        nirs4all::n4a_owner_native::predict_rows(&file, &request, &library, "run:fresh").unwrap();
    let block = &replay["outputs"][0]["predictions"][0];
    assert_eq!(block["sample_ids"], rows["sample_ids"]);
    assert_eq!(block["target_names"], json!(["protein"]));
    let values: Vec<[f64; 1]> = serde_json::from_value(block["values"].clone()).unwrap();
    assert_eq!(values.len(), 2);
    assert!(values.iter().all(|row| row[0].is_finite()));
}

/// Eight rows whose names are not sorted; `scan` names each row once.
const ROWS: &str = "sid,scan,fold,w,y,x0,x1,x2
s7,o4,a,1.0,1.0,0.10,0.90,0.31
s2,o8,a,2.0,2.5,0.45,0.20,0.77
s10,o1,b,1.0,0.7,0.22,0.64,0.15
s1,o6,b,1.5,3.1,0.83,0.37,0.52
s5,o3,a,1.0,1.9,0.36,0.58,0.94
s3,o7,c,1.0,2.2,0.61,0.11,0.08
s12,o2,b,0.5,4.0,0.97,0.75,0.43
s4,o5,c,1.0,0.4,0.05,0.49,0.66
";

/// The training and validation rows of each fold, for a file with the lines `text`.
fn folds(text: &str, declared: bool) -> Vec<[Vec<String>; 2]> {
    let directory = tempfile::tempdir().unwrap();
    fs::write(directory.path().join("rows.csv"), text).unwrap();
    let mut spec = json!({"name":"rows","task_type":"regression",
        "sample_index":{"by":"id","key":"sid"},
        "sources":[{"id":"nir","role":"mixed","input":"rows.csv",
            "params":{"delimiter":",","na_policy":"ignore"},"columns":[
                {"role":"features","select":["x0","x1","x2"]},
                {"role":"targets","select":["y"]},
                {"role":"metadata","select":["sid","scan","fold","w"]}]}]});
    if declared {
        spec["folds"] = json!({"column":"fold"});
    }
    if text.starts_with("set,") {
        spec["sources"][0]["columns"][2]["select"] = json!(["set", "sid", "scan", "fold", "w"]);
        spec["partitions"] =
            json!({"by":"column","column":"set","train_values":["train"],"test_values":["test"]});
    }
    let request = json!({"input": spec, "base_dir": directory.path()});
    let (dataset, _) = nirs4all::dataset_read::read_dataset(request).unwrap();
    let recipe = json!([{"model":{"class":"n4m:models.pls.pls_regression",
        "params":{"n_components":1}}}]);
    let request = json!({"dataset": {"frame": 0}, "pipeline": recipe});
    let request = Request::new(request, vec![dataset]).unwrap();
    let library = std::env::var_os("N4M_LIBRARY_PATH").expect("Methods library");
    let run = run(&request, "", &PathBuf::from(library), "run:folds").unwrap();
    let outcome = run.runs[0].models[0].outcome.as_ref().unwrap();
    let folds = &outcome.effective_plan.fold_set.as_ref().unwrap().folds;
    let names = |ids: &[SampleId]| Vec::from_iter(ids.iter().map(ToString::to_string));
    let rows = |fold: &FoldAssignment| {
        [&fold.train_sample_ids, &fold.validation_sample_ids].map(|ids| names(ids))
    };
    folds.iter().map(rows).collect()
}

/// scikit-learn: PredefinedSplit([0, 1, 0, 1, 0, 1, 0, 1]) over the rows of the file.
#[test]
fn default_folds_hold_the_rows_of_the_file() {
    let even = ["s7", "s10", "s5", "s12"].map(String::from).to_vec();
    let odd = ["s2", "s1", "s3", "s4"].map(String::from).to_vec();
    let expected = [[odd.clone(), even.clone()], [even, odd]];
    assert_eq!(folds(ROWS, false), expected);
    // Test rows between the training rows change no fold.
    let mut lines: Vec<_> = ROWS.lines().map(|line| format!("train,{line}")).collect();
    lines[0] = lines[0].replace("train", "set");
    lines.insert(1, "test,s9,o9,a,1.0,1.4,0.27,0.33,0.81".into());
    lines.insert(5, "test,s0,o0,b,1.0,2.8,0.72,0.16,0.49".into());
    assert_eq!(folds(&(lines.join("\n") + "\n"), false), expected);
}

/// scikit-learn: PredefinedSplit([0, 0, 1, 1, 0, 2, 1, 2]) over the rows of the file.
#[test]
fn declared_folds_hold_the_rows_that_the_file_declares() {
    let expected = [
        [vec!["s10", "s1", "s3", "s12", "s4"], vec!["s7", "s2", "s5"]],
        [vec!["s7", "s2", "s5", "s3", "s4"], vec!["s10", "s1", "s12"]],
        [vec!["s7", "s2", "s10", "s1", "s5", "s12"], vec!["s3", "s4"]],
    ];
    assert_eq!(folds(ROWS, true), expected);
}
