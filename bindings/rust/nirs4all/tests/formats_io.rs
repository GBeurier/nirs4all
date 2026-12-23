use nirs4all::n4a_native_package::load_native_predictor_package as load_archive_v2;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use nirs4all::dag_ml::{BundleId, RunId};
use nirs4all::pipeline_workflow::native_pipeline_training_request;
use nirs4all::{
    canonical_pls_training_request, formats, load_spectrum_dataset_package,
    load_spectrum_methods_provider, predict_methods_archive_v2_matrix,
    preflight_methods_archive_v2_library, train_dataset_package_methods_archive_v2,
    CanonicalPlsProfile, DatasetPackage, DatasetPackageMethodsArchiveV2Request,
    DatasetPackageMethodsProvider, FormatsIoError, MethodsArchiveMatrixPredictRequest,
};
use nirs4all_io_crate::core::{
    materialize::{assemble_in_memory, InMemorySource, SourcePayload},
    spec::DatasetSpec,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

fn sha256(path: &Path) -> String {
    let bytes = fs::read(path).expect("read exact Methods library");
    format!("{:x}", Sha256::digest(bytes))
}

#[test]
fn real_delimited_format_reaches_io_package_and_core_provider() {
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

    let loaded = load_spectrum_dataset_package(&path).expect("Formats records assemble through IO");
    assert_eq!(loaded.format, "delimited-text");
    assert_eq!(loaded.record_count, 3);
    assert!(!loaded.package.row_position_fallback.used);
    assert_eq!(
        loaded.package.identity.sample_id.as_deref(),
        Some("sample_id")
    );
    let partition = loaded
        .package
        .partitions
        .get("train")
        .expect("train partition");
    assert_eq!(partition.n_samples, 3);
    assert_eq!(
        partition.source_ids.as_slice(),
        std::slice::from_ref(&loaded.source_id)
    );

    let provider = load_spectrum_methods_provider(&path).expect("IO package reaches Core provider");
    assert_eq!(provider.source_id(), loaded.source_id);
    assert_eq!(provider.relations().records.len(), 3);
}

#[test]
fn unsupported_format_refuses_without_fallback() {
    let directory = tempfile::tempdir().expect("temporary fixture directory");
    let path = directory.path().join("not-a-spectrum.bin");
    fs::write(&path, b"not a supported spectral format").expect("write refusal fixture");

    let error = load_spectrum_dataset_package(&path).expect_err("unknown format must fail closed");
    assert!(matches!(
        error,
        FormatsIoError::Format(formats::Error::UnsupportedFormat { .. })
    ));
}

#[test]
fn real_spectrum_file_trains_archive_reloads_and_fresh_predicts() {
    let library = std::env::var_os("N4M_LIBRARY_PATH")
        .map(PathBuf::from)
        .expect("N4M_LIBRARY_PATH must name the exact candidate ABI 2.20 libn4m");
    let library_sha256 = sha256(&library);
    preflight_methods_archive_v2_library(&library, &library_sha256)
        .expect("exact candidate Methods ABI 2.20 library passes Core preflight");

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
    let archive_path = directory.path().join("canonical_raw_pls.n4a");

    {
        let loaded = load_spectrum_dataset_package(&spectrum_path)
            .expect("Formats parses and IO assembles the spectrum file");
        let provider = load_spectrum_methods_provider(&spectrum_path)
            .expect("IO DatasetPackage reaches the Core data provider");
        let training_request =
            canonical_pls_training_request(&provider, CanonicalPlsProfile::SnvSavitzkyGolay)
                .expect("bounded canonical PLS request composes from provider identities");
        drop(provider);
        let trained =
            train_dataset_package_methods_archive_v2(DatasetPackageMethodsArchiveV2Request {
                dataset: &loaded.package,
                source_id: &loaded.source_id,
                training_request: &training_request,
                outcome_id: "outcome:core001:e2e",
                run_id: RunId::new("run:core001:e2e:train").expect("valid run id"),
                bundle_id: BundleId::new("bundle:core001:e2e").expect("valid bundle id"),
                package_id: "predictor:core001:e2e",
                archive_id: "archive:core001:e2e",
                archive_path: &archive_path,
                methods_library_path: &library,
            })
            .expect("DAG and Methods train canonical PLS and persist Archive V2");
        assert_eq!(trained.training.execution_bundle.refit_artifacts.len(), 1);
        let descriptor = trained.training.execution_bundle.refit_artifacts[0]
            .artifact
            .native_predictor_descriptor
            .as_ref()
            .expect("portable native predictor descriptor");
        assert_eq!(descriptor.format_version, 3);
        assert!(descriptor.writer_abi.minor >= 20);
        assert_eq!(
            trained.training.execution_bundle.refit_artifacts[0]
                .artifact
                .abi_min_minor,
            Some(20)
        );
        assert!(descriptor.pipeline.is_some());
    }

    let archive = load_archive_v2(&archive_path).expect("fresh Archive V2 reload");
    let predicted = predict_methods_archive_v2_matrix(
        &archive,
        MethodsArchiveMatrixPredictRequest {
            sample_ids: vec!["fresh:1".into(), "fresh:2".into()],
            x: vec![vec![4.5, 5.1, 5.7, 6.8, 7.2], vec![4.9, 5.7, 5.4, 7.1, 7.6]],
            expected_target_names: vec!["protein".into()],
            methods_library_path: library,
            methods_library_sha256: library_sha256,
            request_id: "predict:core001:e2e".into(),
            outcome_id: "outcome:core001:e2e:fresh".into(),
            run_id: RunId::new("run:core001:e2e:fresh").expect("valid run id"),
            warnings: vec![],
            diagnostics: BTreeMap::new(),
        },
    )
    .expect("fresh process-style replay predicts from reloaded Archive V2");
    let values = &predicted.outputs[0].predictions[0].values;
    assert_eq!(values.len(), 2);
    assert!(values
        .iter()
        .all(|row| row.len() == 1 && row[0].is_finite()));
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

const NOT_ONCE: &str = "the sample IDs of the dataset must name each relation exactly once";

fn file_package(text: &str, identity: Value, metadata: &[&str], folds: bool) -> DatasetPackage {
    let mut columns = vec![
        json!({"role":"features","select":["x0","x1","x2"]}),
        json!({"role":"targets","select":["y"]}),
        json!({"role":"metadata","select":metadata}),
    ];
    if !metadata.contains(&"w") {
        columns.push(json!({"role":"weights","select":["w"]}));
    }
    let mut spec = json!({"name":"rows","task_type":"regression","sample_index":identity,
        "sources":[{"id":"nir","role":"mixed","input":"rows.csv","params":{"delimiter":",","na_policy":"ignore"},"columns":columns}]});
    if folds {
        spec["folds"] = json!({"column":"fold"});
    }
    if text.starts_with("set,") {
        spec["sources"][0]["columns"][2]["select"] = json!(["set", "sid", "scan", "fold", "w"]);
        spec["partitions"] =
            json!({"by":"column","column":"set","train_values":["train"],"test_values":["test"]});
    }
    let source = InMemorySource {
        name: "rows.csv".into(),
        payload: SourcePayload::Bytes(text.as_bytes().to_vec()),
    };
    let spec = DatasetSpec::from_value(&spec).unwrap();
    let assembled = assemble_in_memory(&spec, &[source], &Default::default(), None).unwrap();
    DatasetPackage::from_assembled(&assembled).unwrap()
}

fn request_folds(package: &DatasetPackage) -> Result<Vec<[Value; 2]>, String> {
    let library = PathBuf::from(std::env::var_os("N4M_LIBRARY_PATH").expect("Methods library"));
    let recipe = serde_json::from_value(json!({"steps":[{"method_id":"models.pls.pls_regression",
        "role":"regressor","params":{"n_components":1}}],"candidates":[{}]}))
    .unwrap();
    let request = native_pipeline_training_request(package, "nir", &recipe, &library)?;
    let request = serde_json::to_value(request).unwrap();
    let folds = &request["campaign"]["split_invocation"]["fold_set"]["folds"];
    Ok(folds
        .as_array()
        .unwrap()
        .iter()
        .map(|fold| {
            [
                fold["train_sample_ids"].clone(),
                fold["validation_sample_ids"].clone(),
            ]
        })
        .collect())
}

/// scikit-learn: PredefinedSplit([0, 1, 0, 1, 0, 1, 0, 1]) over the rows of the file.
#[test]
fn default_folds_hold_the_rows_of_the_file() {
    let expected = vec![
        [
            json!(["s2", "s1", "s3", "s4"]),
            json!(["s7", "s10", "s5", "s12"]),
        ],
        [
            json!(["s7", "s10", "s5", "s12"]),
            json!(["s2", "s1", "s3", "s4"]),
        ],
    ];
    let by_sample = json!({"by":"id","key":"sid"});
    let by_scan = json!({"by":"id","key":"sid","observation_id":"scan"});
    let plain = ["sid", "scan", "fold", "w"];
    let masked = ROWS.replace("0.36,0.58,0.94", "0.36,,0.94");
    for (case, text, identity, metadata) in [
        ("plain", ROWS, &by_sample, &plain[..]),
        ("scan names", ROWS, &by_scan, &plain[..]),
        ("weights", ROWS, &by_sample, &plain[..3]),
        ("masked cell", masked.as_str(), &by_sample, &plain[..]),
    ] {
        let package = file_package(text, identity.clone(), metadata, false);
        assert_eq!(request_folds(&package).unwrap(), expected, "{case}");
    }
    // Test rows between the training rows change no fold.
    let mut lines: Vec<_> = ROWS.lines().map(|line| format!("train,{line}")).collect();
    lines[0] = lines[0].replace("train", "set");
    lines.insert(1, "test,s9,o9,a,1.0,1.4,0.27,0.33,0.81".into());
    lines.insert(5, "test,s0,o0,b,1.0,2.8,0.72,0.16,0.49".into());
    let mixed = file_package(&(lines.join("\n") + "\n"), by_sample, &plain, false);
    assert_eq!(request_folds(&mixed).unwrap(), expected, "test rows");
    // Two scans of one sample have no folds: they are refused, not sorted.
    let repeats = json!({"by":"id","key":"sid","observation_id":"scan","repetition_id":"scan"});
    let text = ROWS.replace("s12,o2,b,0.5,4.0", "s7,o2,a,1.0,1.0");
    let repeated = file_package(&text, repeats, &plain, false);
    assert_eq!(request_folds(&repeated).unwrap_err(), NOT_ONCE);
}

/// An audit without a row, or with one row twice, gives no row order.
#[test]
fn an_audit_that_does_not_name_each_row_once_is_refused() {
    let identity = json!({"by":"id","key":"sid"});
    let mut package = file_package(ROWS, identity, &["sid", "scan", "fold", "w"], false);
    package.audits.push(Value::Null);
    let mut set = |ids: &[&str]| {
        *package.audits.last_mut().unwrap() = json!({"input_sample_ids":ids});
        request_folds(&package)
    };
    let ids = ["s7", "s2", "s10", "s1", "s5", "s3", "s12", "s4"];
    assert!(set(&ids).is_ok());
    let mut twice = ids;
    twice[7] = "s7";
    for wrong in [&ids[..7], &twice[..], &[&ids[..], &["s7"]].concat()[..]] {
        assert_eq!(set(wrong).unwrap_err(), NOT_ONCE);
    }
}

/// scikit-learn: PredefinedSplit([0, 0, 1, 1, 0, 2, 1, 2]) over the rows of the file.
#[test]
fn declared_folds_hold_the_rows_that_the_file_declares() {
    let expected = vec![
        [
            json!(["s10", "s1", "s3", "s12", "s4"]),
            json!(["s7", "s2", "s5"]),
        ],
        [
            json!(["s7", "s2", "s5", "s3", "s4"]),
            json!(["s10", "s1", "s12"]),
        ],
        [
            json!(["s7", "s2", "s10", "s1", "s5", "s12"]),
            json!(["s3", "s4"]),
        ],
    ];
    let plain = ["sid", "scan", "fold", "w"];
    for (identity, metadata) in [
        (json!({"by":"id","key":"sid"}), &plain[..]),
        (json!({"by":"id","key":"sid"}), &plain[..3]),
        (
            json!({"by":"id","key":"sid","observation_id":"scan"}),
            &plain[..],
        ),
    ] {
        let package = file_package(ROWS, identity, metadata, true);
        assert_eq!(request_folds(&package).unwrap(), expected);
        let provider = DatasetPackageMethodsProvider::new(&package, "nir").unwrap();
        let refusal = canonical_pls_training_request(&provider, CanonicalPlsProfile::Raw);
        assert!(refusal.unwrap_err().contains("declared folds"));
    }
}
