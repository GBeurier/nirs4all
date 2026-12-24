//! Run the shared nirs4all scenarios through the public functions of the crate.
//!
//!   cargo test -p nirs4all --test conformance -- <output-dir>
//!
//! Reads each `<output-dir>/<id>/plan.json` and writes the observation next to it.
//! The owner JSON goes into the observation unchanged. Nothing is judged here: the
//! verifier of the pack does that. Start it with `run.sh`. `N4M_LIBRARY_PATH` names
//! the Methods library. Without an output directory, as in a plain `cargo test`,
//! there is nothing to run.

use std::path::{Path, PathBuf};

use nirs4all::io::core::public_dataset::dense_dataset_package;
use nirs4all::multimodal_workflow::{predict_multimodal, run_multimodal};
use nirs4all::n4a_native_package::load_native_predictor_package;
use nirs4all::pipeline_workflow::{predict_pipeline, run_pipeline};
use nirs4all::predict_methods_archive_v2_matrix_conformal_presentation_v2 as predict_calibrated;
use nirs4all::{conformal, tuning, DenseRegressionPreprocessing, LoadedNativePackage};
use nirs4all::{
    predict_tuning_archive_v2_matrix, MethodsArchiveMatrixPredictRequest as MatrixRequest,
};
use serde_json::{json, Value};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
/// The documents `fit`, `replay` and `retrain`; `null` for an operation that did not run.
type Observed = [Value; 3];

const HOST: &str = "rust";
const SOURCE: &str = "spectra";
const RUN: &str = "run:conformance";

fn read(path: &Path) -> Result<Value> {
    Ok(serde_json::from_slice(&std::fs::read(path)?)?)
}

fn typed<T: serde::de::DeserializeOwned>(value: &Value) -> Result<T> {
    Ok(serde_json::from_value(value.clone())?)
}

/// Run an operation that the crate offers only through its archive command.
fn command(operation: String, input: &Value, flags: &[(&str, &Path)]) -> Result<Value> {
    let folder = tempfile::tempdir()?;
    let (source, output) = (folder.path().join("in"), folder.path().join("out"));
    std::fs::write(&source, input.to_string())?;
    let mut args = vec![operation.into(), "--input".into(), source.into()];
    args.extend(["--output".into(), output.clone().into()]);
    args.extend(
        flags
            .iter()
            .flat_map(|(flag, value)| [flag.into(), value.into()]),
    );
    nirs4all::archive_command::execute_archive_command(args)?;
    read(&output)
}

/// One scenario: its plan, its folder and the Methods library.
struct Scenario<'a> {
    plan: &'a Value,
    work: &'a Path,
    library: &'a Path,
}

impl Scenario<'_> {
    fn runs(&self, operation: &str) -> bool {
        let operations = self.plan["operations"].as_array();
        operations.is_some_and(|list| list.iter().any(|name| name == operation))
    }

    /// The content of an input file; `null` when the scenario does not declare it.
    fn input(&self, key: &str) -> Result<Value> {
        let path = self.plan[key].as_str();
        path.map_or(Ok(Value::Null), |path| read(Path::new(path)))
    }

    fn file(&self, suffix: &str) -> PathBuf {
        self.work.join(format!("{HOST}.{suffix}"))
    }

    /// Export, load, retrain and predict one fitted model of a native pipeline.
    fn replay(
        &self,
        fit: Value,
        family: &str,
        mut query: Value,
        predict: fn(&Value, &Path, &str) -> std::result::Result<Value, String>,
    ) -> Result<Observed> {
        let (mut model, mut replay, mut retrain) = (fit.clone(), Value::Null, Value::Null);
        if self.runs("export") {
            let path = self.file("model.json");
            let flags = [("--destination", &*path)];
            command(format!("{family}-export"), &model, &flags)?;
            model = command(format!("{family}-load"), &read(&path)?, &[])?;
        }
        if self.runs("retrain") {
            let mut input = json!({"model": model, "dataset": self.input("retrain_data")?});
            if !self.plan["operands"].is_null() {
                input["operands"] = self.input("operands")?;
            }
            let run = ("--run-id", Path::new(RUN));
            let flags = [("--methods-library", self.library), run];
            retrain = command(format!("{family}-retrain"), &input, &flags)?;
        }
        if self.runs("predict") {
            query["model"] = model;
            replay = predict(&query, self.library, RUN)?;
        }
        Ok([fit, replay, retrain])
    }

    fn native(&self, recipe: &str) -> Result<Observed> {
        let mut request = json!({"dataset": self.input("data")?, (recipe): self.plan["recipe"]});
        if !self.plan["operands"].is_null() {
            request["operands"] = self.input("operands")?;
        }
        if !self.plan["folds"].is_null() {
            request["folds"] = self.input("folds")?["folds"].take();
        }
        let fit = run_pipeline(&request, SOURCE, self.library, RUN)?;
        let query = self.input("query")?;
        let query = json!({"x": query["x"], "sample_ids": query["sample_ids"]});
        self.replay(fit, "pipeline", query, predict_pipeline)
    }

    fn multimodal(&self) -> Result<Observed> {
        let mut request = self.plan["recipe"].clone();
        request["dataset"] = self.input("data")?;
        let fit = run_multimodal(&request, self.library, RUN)?;
        let query = json!({"dataset": self.input("query_record")?});
        self.replay(fit, "native-multimodal", query, predict_multimodal)
    }

    fn portable(&self) -> Result<Observed> {
        let definition = match self.plan["recipe_file"].as_str() {
            Some(path) => nirs4all::load_pipeline_definition_str(&std::fs::read_to_string(path)?)?,
            None => self.plan["recipe"].clone(),
        };
        let data = self.input("data")?;
        let request = json!({"schema_version": 1, "definition": definition, "dataset": data});
        let fit = nirs4all::portable_execution::run(&request, self.library)?;
        Ok([fit, Value::Null, Value::Null])
    }

    /// The prediction request of an archive for the rows of the query.
    fn matrix_request(&self, archive: &LoadedNativePackage) -> Result<MatrixRequest> {
        let query = self.input("query")?;
        let attested = nirs4all::methods_runtime_attestation()?;
        let output = &archive.predictor_package()?.output_bindings[0];
        Ok(MatrixRequest {
            sample_ids: typed(&query["sample_ids"])?,
            x: typed(&query["x"])?,
            expected_target_names: output.target_names.clone(),
            methods_library_path: self.library.into(),
            methods_library_sha256: attested.runtime.library_sha256,
            request_id: "predict:conformance".into(),
            outcome_id: "outcome:conformance:predict".into(),
            run_id: nirs4all::dag_ml::RunId::new(RUN)?,
            warnings: Vec::new(),
            diagnostics: Default::default(),
        })
    }

    fn tune(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let path = self.file("n4a");
        let outcome = tuning::run_dense_tuning(tuning::DenseTuningRequest {
            dataset: &dense_dataset_package(&self.input("data")?, SOURCE)?,
            source_id: SOURCE,
            trials: typed(&recipe["trials"])?,
            seed: typed(&recipe["seed"])?,
            sampler: typed(&json!("random"))?, // the default of the other SDKs
            metric: typed(&recipe["metric"])?,
            methods_library_path: self.library,
            checkpoint_archive: None,
            archive_path: &path,
            run_id: RUN,
        })?;
        let mut replay = Value::Null;
        if self.runs("predict") {
            let archive = load_native_predictor_package(&path)?;
            let request = self.matrix_request(&archive)?;
            replay = json!(predict_tuning_archive_v2_matrix(&archive, request)?);
        }
        Ok([json!(outcome.training), replay, Value::Null])
    }

    fn conformal(&self) -> Result<Observed> {
        let recipe = &self.plan["recipe"];
        let (model, calibrated) = (self.file("n4a"), self.file("calibrated.n4a"));
        nirs4all::run_dense_regression_workflow(nirs4all::DenseRegressionWorkflowRequest {
            dataset: &dense_dataset_package(&self.input("data")?, SOURCE)?,
            source_id: SOURCE,
            components: &typed::<Vec<u32>>(&recipe["components"])?,
            preprocessing: match recipe["preprocessing"].as_str() {
                Some("raw") => DenseRegressionPreprocessing::Raw,
                Some("snv_savgol") => DenseRegressionPreprocessing::SnvSavitzkyGolay,
                other => return Err(format!("unknown preprocessing {other:?}").into()),
            },
            methods_library_path: self.library,
            archive_path: &model,
            run_id: RUN,
        })?;
        let receipt = conformal::calibrate_archive(conformal::CalibrateArchiveRequest {
            model_archive: &model,
            calibration_record: &self.input("calibration")?,
            source_id: Some(SOURCE),
            methods_library_path: self.library,
            archive_path: &calibrated,
            run_id: RUN,
            coverages: typed(&recipe["coverages"])?,
            small_sample_policy: typed(&recipe["small_sample_policy"])?,
        })?;
        let mut fit = json!({"calibration": receipt});
        if self.runs("predict") {
            let archive = load_native_predictor_package(&calibrated)?;
            let request = self.matrix_request(&archive)?;
            fit["prediction"] = json!(predict_calibrated(&archive, request)?);
        }
        if self.runs("metrics") {
            let query = self.input("query")?;
            let labels: Vec<f64> = typed(&query["y"])?;
            let values: Vec<_> = labels.into_iter().map(|label| [label]).collect();
            let calibration = fit["calibration"]["calibration"].to_string();
            let intervals = fit["prediction"]["interval_block"].to_string();
            let metrics = |ids: &[String]| {
                let truth = json!({"sample_ids": ids, "values": values}).to_string();
                nirs4all::conformal_json::conformal_metrics_json(&calibration, &intervals, &truth)
            };
            let mut ids: Vec<String> = typed(&query["sample_ids"])?;
            fit["metrics"] = serde_json::from_str(&metrics(&ids)?)?;
            ids.reverse();
            let reversed = metrics(&ids).map_or_else(|refusal| refusal, |_| "accepted".into());
            fit["reversed_truth_refusal"] = json!(reversed);
        }
        Ok([fit, Value::Null, Value::Null])
    }

    fn observe(&self) -> Result<Observed> {
        match self.plan["route"].as_str().unwrap_or_default() {
            "native" => self.native("pipeline"),
            "native-stack" => self.native("stack"),
            "native-multimodal" => self.multimodal(),
            "native-tune" => self.tune(),
            "native-conformal" => self.conformal(),
            "portable" => self.portable(),
            // run_pipeline takes a fold list, for catalog models. This route asks for a model of the host.
            "fold-cv" => Err("the Rust SDK has no public function for a model of the host".into()),
            "host" => Err("the Rust SDK has no public function for this recipe".into()),
            route => Err(format!("unknown route {route}").into()),
        }
    }
}

fn main() -> Result<()> {
    // Cargo gives its test filters to every test program: only a folder is an output directory.
    let output = std::env::args_os().nth(1).map(PathBuf::from);
    let Some(output) = output.filter(|path| path.is_dir()) else {
        println!("SKIP: no output directory; see conformance/README.md");
        return Ok(());
    };
    let library = std::env::var_os("N4M_LIBRARY_PATH").ok_or("N4M_LIBRARY_PATH is required")?;
    let library = &std::fs::canonicalize(library)?;
    for entry in std::fs::read_dir(output)? {
        let work = &entry?.path();
        if !work.join("plan.json").is_file() {
            continue;
        }
        let plan = &read(&work.join("plan.json"))?;
        let scenario = Scenario {
            plan,
            work,
            library,
        };
        // A public API refusal is an observation.
        let (status, message, [fit, replay, retrain]) = match scenario.observe() {
            Ok(observed) => ("ok", String::new(), observed),
            Err(refusal) => ("refused", refusal.to_string(), Observed::default()),
        };
        let observation = json!({"schema": "nirs4all.test-observation.v0", "scenario": plan["id"],
            "host": HOST, "versions": {"nirs4all": env!("CARGO_PKG_VERSION")}, "status": status,
            "message": message, "fit": fit, "replay": replay, "retrain": retrain});
        std::fs::write(scenario.file("observation.json"), observation.to_string())?;
    }
    Ok(())
}
