use nirs4all::results::{open_experiment_results, save_experiment_results};

#[path = "../src/test_fixture.rs"]
mod test_fixture;

fn result_fixture() -> (
    tempfile::TempDir,
    std::path::PathBuf,
    std::path::PathBuf,
    std::path::PathBuf,
) {
    let root = tempfile::tempdir().unwrap();
    let library = std::path::PathBuf::from(
        std::env::var_os("N4M_LIBRARY_PATH").expect("exact Methods library"),
    )
    .canonicalize()
    .unwrap();
    let dataset = nirs4all_io_crate::core::public_dataset::dense_dataset_package(
        &test_fixture::dense_training_record(),
        "spectra",
    )
    .unwrap();
    let archive = root.path().join("model.n4a");
    let outcome =
        nirs4all::run_dense_regression_workflow(nirs4all::DenseRegressionWorkflowRequest {
            dataset: &dataset,
            source_id: "spectra",
            components: &[1, 2],
            preprocessing: nirs4all::DenseRegressionPreprocessing::SnvSavitzkyGolay,
            methods_library_path: &library,
            archive_path: &archive,
            run_id: "run:results:qualification",
        })
        .unwrap();
    let native = root.path().join("native");
    nirs4all::results::write_training_results(&outcome.training, &dataset, "spectra", &native)
        .unwrap();
    let experiment = root.path().join("experiment");
    save_experiment_results(&native, &experiment, Some(&archive)).unwrap();
    (root, native, archive, experiment)
}

#[test]
fn native_experiment_cold_queries_and_copy_preserve_result() {
    let (_fixture_root, _native, _archive, fixture) = result_fixture();
    eprintln!("native results fixture={}", fixture.display());
    let original = open_experiment_results(&fixture).expect("native experiment opens");
    let scores = original.compare(None, None).expect("score reports");
    assert!(!scores.is_empty());
    let rows = original.predictions(None, None, None).expect("predictions");
    assert!(!rows.is_empty());
    assert!(rows.iter().all(|row| row
        .sample_ids
        .as_ref()
        .is_some_and(|ids| ids.len() == row.sample_indices.len())));
    assert!(original.compare(Some("absent"), None).is_err());
    assert!(original.predictions(Some("absent"), None, None).is_err());
    let root = tempfile::tempdir().unwrap();
    let copied = save_experiment_results(
        std::path::Path::new(&fixture).join("results"),
        root.path().join("copy"),
        original.model_archive.as_deref(),
    )
    .expect("native save");
    assert_eq!(original.native, copied.native);
    assert_eq!(original.run_id, copied.run_id);
    assert_eq!(original.winner_variant_id, copied.winner_variant_id);
    std::fs::write(copied.path.join("results/score_set.json"), b"{}").unwrap();
    assert!(open_experiment_results(copied.path).is_err());
}

#[test]
fn a_workspace_answers_with_the_rows_of_the_owner_and_refuses_a_changed_byte() {
    use serde_json::{json, Value};
    let (temp, _native, _archive, experiment) = result_fixture();
    let root = temp.path().join("project");
    let call = |operation: Value| {
        let request = json!({"schema": "nirs4all.native-workspace.v1", "operation": operation});
        nirs4all::native_workspace::execute(&root, &request.to_string(), None)
            .map(|receipt| receipt["result"].clone())
            .map_err(|error| error.to_string())
    };
    let run = "run:results:qualification";
    let query = |arrays: bool| call(json!({"name": "query", "run_id": run, "arrays": arrays}));
    call(json!({"name": "create", "project_id": "results"})).unwrap();
    call(json!({"name": "import_experiment", "artifact": experiment})).unwrap();

    let owner = dag_ml_results::read_native_results(experiment.join("results")).unwrap();
    let mut expected = serde_json::to_value(&owner).unwrap();
    assert_eq!(query(true).unwrap(), expected);
    for row in expected["predictions"].as_array_mut().unwrap() {
        for field in [
            "sample_ids",
            "sample_indices",
            "y_true",
            "y_true_mask",
            "y_pred",
            "y_proba",
            "weights",
            "independent_units",
        ] {
            row.as_object_mut().unwrap().remove(field);
        }
        assert_eq!(row["y_pred_shape"].as_array().unwrap().len(), 2);
    }
    // Each row also has the fingerprint of the rows that its scores count.
    let bare = |mut view: Value| {
        for row in view["predictions"].as_array_mut().unwrap() {
            assert!(row.as_object_mut().unwrap().remove("scored_rows").is_some());
        }
        view
    };
    assert_eq!(bare(query(false).unwrap()), expected);
    let several = json!({"name": "query", "run_id": [run, run], "arrays": false});
    for view in call(several).unwrap().as_array_mut().unwrap() {
        assert_eq!(bare(view.take()), expected);
    }
    assert!(call(json!({"name": "query", "run_id": [run, "absent"]})).is_err());

    let members = call(json!({"name": "list"})).unwrap()["runs"][0]["members"].clone();
    assert_eq!(members.as_object().unwrap().len(), 5);
    for (name, entry) in members.as_object().unwrap() {
        let object = root.join("objects").join(entry["sha256"].as_str().unwrap());
        for path in [object, experiment.join(name)] {
            let original = std::fs::read(&path).unwrap();
            let mut changed = original.clone();
            *changed.last_mut().unwrap() ^= 1;
            std::fs::write(&path, changed).unwrap();
            if path.starts_with(&root) {
                assert!(call(json!({"name": "list", "verify_objects": true})).is_err());
                // A query does not read the model.
                for arrays in [true, false] {
                    assert_eq!(query(arrays).is_ok(), name == "model.n4a", "{name}");
                }
            } else {
                assert!(open_experiment_results(&experiment).is_err(), "{name}");
            }
            std::fs::write(&path, original).unwrap();
        }
    }
}

/// The archive of this run has no recipe of DAG-ML. Its rows are a matrix.
#[test]
fn a_workspace_predicts_with_the_model_of_a_workflow() {
    use serde_json::{json, Value};
    let (temp, _native, archive, experiment) = result_fixture();
    let library = std::path::PathBuf::from(std::env::var_os("N4M_LIBRARY_PATH").unwrap());
    let library = library.canonicalize().unwrap();
    let root = temp.path().join("project");
    let call = |operation: Value| {
        let request = json!({"schema": "nirs4all.native-workspace.v1", "operation": operation});
        nirs4all::native_workspace::execute(&root, &request.to_string(), Some(&library))
            .map(|receipt| receipt["result"].clone())
            .map_err(|error| error.to_string())
    };
    call(json!({"name": "create", "project_id": "results"})).unwrap();
    call(json!({"name": "import_experiment", "artifact": experiment})).unwrap();

    let record = test_fixture::dense_training_record();
    let x = &record["dataset"]["sources"][0]["array"]["values"]
        .as_array()
        .unwrap()[..3];
    let ids = ["new2", "new0", "new1"];
    let run = "run:results:qualification";
    let ask = json!({"name": "predict_matrix", "run_id": run, "x": x, "sample_ids": ids});
    let answer = call(ask.clone()).unwrap();
    let loaded = nirs4all::n4a_native_package::load_native_predictor_package(&archive).unwrap();
    let alone = nirs4all::predict_methods_archive_v2_matrix(
        &loaded,
        nirs4all::MethodsArchiveMatrixPredictRequest {
            sample_ids: ids.map(String::from).into(),
            x: serde_json::from_value(json!(x)).unwrap(),
            expected_target_names: serde_json::from_value(
                answer["metadata"]["target_names"].clone(),
            )
            .unwrap(),
            methods_library_sha256: format!(
                "{:x}",
                <sha2::Sha256 as sha2::Digest>::digest(std::fs::read(&library).unwrap())
            ),
            methods_library_path: library.clone(),
            request_id: "predict:alone".into(),
            outcome_id: "outcome:alone".into(),
            run_id: nirs4all::dag_ml::RunId::new("run:alone").unwrap(),
            warnings: vec![],
            diagnostics: Default::default(),
        },
    )
    .unwrap();
    // The same archive as a model file, with the rows as a host sends them.
    let bytes = std::fs::read(&archive).unwrap();
    let file = nirs4all::n4a::open_owned_n4a_bytes(bytes.into(), Default::default()).unwrap();
    let rows = json!({"x": x, "sample_ids": ids});
    let read = nirs4all::n4a_owner_native::predict_rows(&file, &rows, &library, "run:rows");
    let block = read.unwrap()["outputs"][0]["predictions"][0].take();
    assert_eq!(
        (&block["sample_ids"], &block["values"]),
        (&answer["sample_ids"], &answer["y_pred"])
    );
    assert_eq!(answer["sample_ids"], json!(ids));
    assert_eq!(
        answer["y_pred"],
        json!(alone.outputs[0].predictions[0].values)
    );
    // It has no metadata to read.
    let mut more = ask;
    more["metadata"] = json!({"site": ["a", "b", "a"]});
    let error = call(more).unwrap_err();
    assert!(
        error.contains("only a DAG-ML recipe reads `metadata`"),
        "{error}"
    );
}

#[test]
fn native_model_closure_rejects_another_training_fingerprint() {
    let (_fixture_root, native, archive, _experiment) = result_fixture();
    let root = tempfile::tempdir().unwrap();
    let saved = save_experiment_results(
        &native,
        root.path().join("model-experiment"),
        Some(std::path::Path::new(&archive)),
    )
    .expect("native model closes over native scores");
    assert!(saved.model_archive.is_some());
    let altered = root.path().join("altered");
    std::fs::create_dir(&altered).unwrap();
    for name in ["manifest.json", "score_set.json", "predictions.parquet"] {
        std::fs::copy(std::path::Path::new(&native).join(name), altered.join(name)).unwrap();
    }
    let mut manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(altered.join("manifest.json")).unwrap()).unwrap();
    manifest["training_outcome_fingerprint"] = serde_json::Value::String("f".repeat(64));
    std::fs::write(
        altered.join("manifest.json"),
        serde_json::to_vec(&manifest).unwrap(),
    )
    .unwrap();
    let rejected = root.path().join("rejected");
    let error =
        match save_experiment_results(altered, &rejected, Some(std::path::Path::new(&archive))) {
            Err(error) => error,
            Ok(_) => panic!("mismatched model closure accepted"),
        };
    assert!(error.contains("does not close"), "{error}");
    assert!(
        !rejected.exists(),
        "failed model closure must not publish experiment"
    );
}

#[test]
fn model_closure_rejects_rewritten_native_prediction_arrays_and_identities() {
    use dag_ml_results::{read_native_results, write_native_results, NativePredictionRow};
    use serde_json::Value;
    let (_fixture_root, source, archive, _experiment) = result_fixture();
    let original = read_native_results(&source).unwrap();
    let root = tempfile::tempdir().unwrap();
    for field in [
        "y_pred",
        "y_true",
        "sample_ids",
        "sample_indices",
        "target_names",
        "refit_context",
    ] {
        let mut rows: Value = serde_json::to_value(&original.predictions).unwrap();
        let row = &mut rows.as_array_mut().unwrap()[0];
        match field {
            "y_pred" | "y_true" => {
                row[field][0] = serde_json::json!(row[field][0].as_f64().unwrap() + 1000.0)
            }
            "sample_ids" | "sample_indices" => row[field].as_array_mut().unwrap().swap(0, 1),
            "target_names" => row[field][0] = "forged-target".into(),
            _ => row[field] = "forged-context".into(),
        }
        let rows: Vec<NativePredictionRow> = serde_json::from_value(rows).unwrap();
        let forged = root.path().join(field);
        std::fs::create_dir(&forged).unwrap();
        write_native_results(
            &forged,
            original.manifest.clone(),
            original.score_set.clone(),
            rows,
        )
        .unwrap();
        let rejected = root.path().join(format!("{field}-experiment"));
        let error =
            match save_experiment_results(&forged, &rejected, Some(std::path::Path::new(&archive)))
            {
                Err(error) => error,
                Ok(_) => panic!("forged {field} accepted by model closure"),
            };
        assert!(error.contains("predictions differ"), "{field}: {error}");
        assert!(!rejected.exists());
        eprintln!("native signed prediction closure rejects forged {field}");
    }
}

fn thirty_rows(ids: &[String]) -> serde_json::Value {
    let x: Vec<[f64; 3]> = (0..30)
        .map(f64::from)
        .map(|i| [(i * 1.7).sin(), (i * 0.9).cos(), (i * i).sin()])
        .collect();
    let y: Vec<f64> = (0..30)
        .map(|i| 2.0 * x[i][0] - x[i][1] + 0.3 * (i as f64 * 3.1).cos())
        .collect();
    serde_json::json!({"schema":"nirs4all.dataset.v1","schema_version":1,"origin_ids":ids,"fold_ids":vec![None::<String>;30],
        "dataset":{"schema":"nirs4all.multimodal-dataset","schema_version":1,"name":"rows","sample_ids":ids,
            "sources":[{"name":"spectra","sample_ids":ids,"representation_id":"tabular_numeric","axes":["sample","feature"],
                "feature_names":null,"axis_units":{},"axis_coordinates":{},"array":{"dtype":"float64","shape":[30,3],"values":x}}],
            "y":{"dtype":"float64","shape":[30],"values":y},"groups":null,
            "partitions":{"dtype":"<U5","shape":[30],"values":vec!["train";30]},"task_type":"regression"}})
}

/// Default folds and scores follow the rows of the dataset, whatever the names.
#[test]
fn sample_names_change_neither_the_default_folds_nor_the_scores() {
    let library = std::path::PathBuf::from(
        std::env::var_os("N4M_LIBRARY_PATH").expect("exact Methods library"),
    )
    .canonicalize()
    .unwrap();
    // `s10` sorts before `s2`; the last names are sorted.
    let names: [Vec<String>; 3] = [
        (0..30).map(|i| format!("s{i}")).collect(),
        (0..30).map(|i| format!("s{}", i * 7 % 30)).collect(),
        (0..30).map(|i| format!("s{i:02}")).collect(),
    ];
    let recipe = serde_json::json!({"steps":[{"method_id":"models.regularized.ridge","role":"regressor",
        "params":{"alpha":0.5,"scale_x":false}}],"candidates":[{}]});
    let mut scores = Vec::new();
    for ids in &names {
        let record = thirty_rows(ids);
        let pipeline = nirs4all::pipeline_workflow::run_pipeline(
            &serde_json::json!({"dataset":record,"pipeline":recipe}),
            "spectra",
            &library,
            "run:rows:pipeline",
        )
        .unwrap()["training_outcome"]
            .clone();
        let dataset =
            nirs4all_io_crate::core::public_dataset::dense_dataset_package(&record, "spectra")
                .unwrap();
        let root = tempfile::tempdir().unwrap();
        let workflow =
            nirs4all::run_dense_regression_workflow(nirs4all::DenseRegressionWorkflowRequest {
                dataset: &dataset,
                source_id: "spectra",
                components: &[1, 2],
                preprocessing: nirs4all::DenseRegressionPreprocessing::Raw,
                methods_library_path: &library,
                archive_path: &root.path().join("model.n4a"),
                run_id: "run:rows:workflow",
            })
            .unwrap();
        let outcomes = [pipeline, serde_json::to_value(&workflow.training).unwrap()];
        for outcome in &outcomes {
            for (fold, assignment) in outcome["effective_plan"]["fold_set"]["folds"]
                .as_array()
                .unwrap()
                .iter()
                .enumerate()
            {
                let held: Vec<_> = ids.iter().skip(fold).step_by(2).collect();
                assert_eq!(assignment["validation_sample_ids"], serde_json::json!(held));
            }
        }
        scores.push(outcomes.map(|outcome| {
            outcome["score_set"]["reports"]
                .as_array()
                .unwrap()
                .iter()
                .map(|report| report["metrics"]["rmse"].as_f64().unwrap())
                .collect::<Vec<_>>()
        }));
    }
    assert_eq!(scores[0], scores[1]);
    assert_eq!(scores[0], scores[2]);
    // scikit-learn: cross_val_predict(Ridge(0.5), x, y, cv=PredefinedSplit(arange(30) % 2)).
    assert!(scores[0][0]
        .iter()
        .any(|rmse| (rmse - 0.4881710927281768).abs() < 1e-12));
}

#[test]
fn charts_of_an_opened_experiment_show_its_stored_scores() {
    let (_root, _native, _archive, fixture) = result_fixture();
    let native = open_experiment_results(&fixture).unwrap().native;
    let request = serde_json::json!({"chart": "observed_predicted", "result": native});
    let chart = nirs4all::charts::describe(&serde_json::from_value(request).unwrap()).unwrap();
    let mut series = chart.panels[0].series.iter();
    let validation = nirs4all::charts::Color::Category("validation".into());
    let points = &series.find(|part| part.color == validation).unwrap().marks;
    let nirs4all::charts::Marks::Points { x, y } = points else {
        panic!("the validation points");
    };
    let squares: f64 = x.iter().zip(y).map(|(x, y)| (x - y).powi(2)).sum();
    let rmse = (squares / x.len() as f64).sqrt();
    let title = &chart.panels[0].title;
    assert!(title.ends_with(&format!("rmse {rmse:.4} [val]")), "{title}");
}
