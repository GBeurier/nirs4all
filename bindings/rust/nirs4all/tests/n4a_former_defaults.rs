//! Archives of release 1.10 leave out parameters whose default changed in Methods 1.11. A
//! retrain gives the model that the published 1.10 gives: `retrained.json` holds its numbers.
use dag_ml_core::TrainingOutcome;
use n4m::{roles::Estimator, Context, MatrixRef};
use nirs4all::{n4a::*, n4a_owner_native::*};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

fn published(name: &str) -> Vec<u8> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR"));
    let folder = folder.join("tests/parity/fixtures/n4a_published_1_10");
    std::fs::read(folder.join(name)).unwrap()
}

fn numbers(values: &Value) -> Vec<f64> {
    let values = values.as_array().unwrap();
    values.iter().map(|v| v.as_f64().unwrap()).collect()
}

/// The decision function of a classifier or the predictions, by the refit state of `outcome`.
fn output(outcome: &TrainingOutcome, x: &Value) -> Vec<f64> {
    let states = &outcome.execution_bundle.raw_artifact_payloads;
    let ctx = Context::new().unwrap();
    let model = Estimator::from_n4me(&ctx, states.values().next().unwrap()).unwrap();
    let rows: Vec<Vec<f64>> = x.as_array().unwrap().iter().map(numbers).collect();
    let flat = rows.concat();
    let x = MatrixRef::row_major(&flat, rows.len(), rows[0].len()).unwrap();
    let decision = model.decision_function(&ctx, x);
    decision.or_else(|_| model.predict(&ctx, x)).unwrap().data
}

fn max_diff(a: &[f64], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0., f64::max)
}

fn recipe(outcome: &TrainingOutcome) -> &Value {
    &outcome.effective_plan.campaign.metadata["native_pipeline_recipe"]
}

struct Runtime(PathBuf, String);

impl Runtime {
    fn new() -> Option<Self> {
        let library = std::env::var_os("N4M_LIBRARY_PATH")?.into();
        Some(Self(
            library,
            std::env::var("N4M_EXPECTED_LIBRARY_SHA256").ok()?,
        ))
    }
    fn runtime(&self) -> NativeRuntime<'_> {
        NativeRuntime {
            library: &self.0,
            expected_sha256: &self.1,
        }
    }
    fn retrain(&self, archive: Vec<u8>, record: &[u8]) -> (Vec<u8>, TrainingOutcome) {
        let budget = N4aMemoryBudget::default();
        let request = NativeRetrainRequest {
            mode: RetrainMode::Full,
            record,
            runtime: self.runtime(),
            run_id: "retrain",
            container_id: "retrain",
            embed_training_record: false,
            memory_budget: budget,
        };
        let archive = open_owned_n4a_bytes(archive.into_boxed_slice(), budget).unwrap();
        let made = retrain_n4a_native(&archive, request).unwrap();
        (
            made.container.into_archive_bytes().into_vec(),
            made.outcome.unwrap(),
        )
    }
}

#[test]
fn archives_of_1_10_retrain_as_1_10() {
    let Some(runtime) = Runtime::new() else {
        eprintln!("SKIPPED: N4M_LIBRARY_PATH / N4M_EXPECTED_LIBRARY_SHA256 are unset");
        return;
    };
    let expected: Value = serde_json::from_slice(&published("retrained.json")).unwrap();
    let x = &expected["predict"]["dataset"]["sources"][0]["array"]["values"];
    let preset = json!({"centring": "column_median", "huber_k": 1.345, "max_irls_iter": 5,
        "preset": "chemometrics_1_4_4"});
    for (name, task, params) in [
        ("robust_pls", "regression", preset),
        (
            "sparse_pls_da",
            "classification",
            json!({"classifier": "indicator"}),
        ),
        (
            "lw_pls",
            "regression",
            json!({"lambda_in_similarity": 0.0, "n_neighbors": 12}),
        ),
    ] {
        let archive = published(&format!("{name}.n4a"));
        let record = serde_json::to_vec(&expected["train"][task]).unwrap();
        let case = &expected["cases"][name];

        let opened = open_owned_n4a_bytes(archive.clone().into(), N4aMemoryBudget::default());
        let stored = read_n4a_training_view(&opened.unwrap()).unwrap().outcome;

        // Core chooses the library of the process, so it comes before the first call to Methods.
        let (again, outcome) = runtime.retrain(archive, &record);
        let diff = max_diff(&output(&stored, x), &numbers(&case["stored"]));
        assert!(diff <= 1e-12, "{name}: stored {diff:e}");
        let diff = max_diff(&output(&outcome, x), &numbers(&case["retrained"]));
        eprintln!("{name}: .n4a retrain vs 1.10 {diff:e}");
        assert!(diff <= 1e-9, "{name}: {diff:e}");
        assert_eq!(recipe(&outcome)["steps"][0]["params"], params, "{name}");
        // The searched parameter stays with its candidates.
        let candidates = json!([{"n_components": 2}, {"n_components": 1}]);
        assert_eq!(recipe(&outcome)["candidates"], candidates, "{name}");
        // The archive of this release keeps its text.
        let (_, twice) = runtime.retrain(again, &record);
        assert_eq!(recipe(&twice), recipe(&outcome), "{name}");

        if name != "robust_pls" {
            continue;
        }
        // The same model in the JSON of the two run commands, through the command line.
        for (file, command, outcome) in [
            ("pipeline", "pipeline-retrain", "/training_outcome"),
            (
                "multimodal",
                "native-multimodal-retrain",
                "/target_models/0/model/training_outcome",
            ),
        ] {
            let model = published(&format!("robust_pls.{file}.json"));
            let model: Value = serde_json::from_slice(&model).unwrap();
            let folder = tempfile::tempdir().unwrap();
            let (input, made) = (
                folder.path().join("in.json"),
                folder.path().join("out.json"),
            );
            let request = json!({"model": model, "dataset": expected["train"][task]});
            std::fs::write(&input, request.to_string()).unwrap();
            let done = std::process::Command::new(env!("CARGO_BIN_EXE_nirs4all-core-archive"))
                .args([command, "--run-id", "run:cli", "--input"])
                .arg(&input)
                .arg("--output")
                .arg(&made)
                .arg("--methods-library")
                .arg(&runtime.0)
                .output()
                .unwrap();
            assert!(
                done.status.success(),
                "{}",
                String::from_utf8_lossy(&done.stderr)
            );
            let made: Value = serde_json::from_slice(&std::fs::read(&made).unwrap()).unwrap();
            let outcome = serde_json::from_value(made.pointer(outcome).unwrap().clone()).unwrap();
            let diff = max_diff(&output(&outcome, x), &numbers(&case["retrained"]));
            eprintln!("{name}: {command} vs 1.10 {diff:e}");
            assert!(diff <= 1e-9, "{command}: {diff:e}");
        }
    }
}

/// Each step of `steps.n4a` gets the values of its own state, after a splitter too.
#[test]
fn every_step_names_its_own_values() {
    let Some(runtime) = Runtime::new() else {
        eprintln!("SKIPPED: N4M_LIBRARY_PATH / N4M_EXPECTED_LIBRARY_SHA256 are unset");
        return;
    };
    let expected: Value = serde_json::from_slice(&published("retrained.json")).unwrap();
    let mut record = expected["train"]["regression"].clone();
    let rows = record["fold_ids"].as_array().unwrap().len();
    record["fold_ids"] = json!(vec![Value::Null; rows]);
    let record = serde_json::to_vec(&record).unwrap();
    let (_, outcome) = runtime.retrain(published("steps.n4a"), &record);
    let steps = recipe(&outcome)["steps"].as_array().unwrap();
    let params: Vec<_> = steps.iter().map(|step| step["params"].clone()).collect();
    let robust = json!({"centring": "column_median", "huber_k": 1.345, "max_irls_iter": 5,
        "preset": "chemometrics_1_4_4"});
    let interval = json!({"n_components": 2, "n_intervals": 4});
    assert_eq!(params, [json!({}), json!({}), interval, robust]);
}

#[test]
fn an_archive_of_this_release_keeps_its_text() {
    let Some(runtime) = Runtime::new() else {
        eprintln!("SKIPPED: N4M_LIBRARY_PATH / N4M_EXPECTED_LIBRARY_SHA256 are unset");
        return;
    };
    let expected: Value = serde_json::from_slice(&published("retrained.json")).unwrap();
    let record = serde_json::to_vec(&expected["train"]["regression"]).unwrap();
    // The winner of the last search takes values from a preset that the other candidate has not.
    for (params, candidates) in [
        (
            json!({"huber_k": 2.0}),
            json!([{"n_components": 1}, {"n_components": 2}]),
        ),
        (
            json!({}),
            json!([{"preset": "chemometrics_1_4_4"}, {"max_irls_iter": 1}]),
        ),
        (
            json!({}),
            json!([{"max_irls_iter": 1}, {"preset": "chemometrics_1_4_4"}]),
        ),
    ] {
        let text = json!({"steps": [{"method_id": "models.regularized.robust_pls",
            "role": "regressor", "params": params}], "candidates": candidates});
        let made = produce_n4a_native_with_view(NativeProduceRequest {
            record: &record,
            source_id: "spectra",
            recipe: &serde_json::from_value(text.clone()).unwrap(),
            runtime: runtime.runtime(),
            run_id: "produce",
            container_id: "produce",
            embed_training_record: false,
            memory_budget: N4aMemoryBudget::default(),
        });
        let archive = made.unwrap().container.into_archive_bytes().into_vec();
        let (_, outcome) = runtime.retrain(archive, &record);
        assert_eq!(recipe(&outcome), &text);
    }
}
