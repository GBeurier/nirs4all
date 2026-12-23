//! Bounded native portable-pipeline sessions backed by libn4m `N4MM` models.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::{
    inspect_portable_model_descriptor, predict_exported_portable_model_with_library,
    run_portable_pipeline_with_exported_model, validate_exported_portable_model_with_library,
    validate_portable_model_plan, PortableDataset, PortablePipelineResult,
};

pub const PORTABLE_SESSION_SCHEMA: &str = "nirs4all-core.portable-session.v2";
const PORTABLE_SESSION_SCHEMA_V1: &str = "nirs4all-core.portable-session.v1";
const CORE_EXTERNAL_PREPROCESSING_OWNER: &str = "core_external";
const EMBEDDED_PREPROCESSING_OWNER: &str = "embedded_methods";
const RAW_INPUT_DOMAIN: &str = "raw";
const MAX_TEMP_ATTEMPTS: u64 = 64;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortableSessionState {
    Open,
    Closed,
}

#[derive(Debug)]
pub enum PortableSessionError {
    Io(std::io::Error),
    Format(String),
    Closed,
    AlreadyExists,
    PublishedWithCleanupError { path: PathBuf, detail: String },
    Run(String),
    Prediction(String),
}
impl fmt::Display for PortableSessionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "portable session I/O error: {e}"),
            Self::Format(e) => write!(f, "portable session format refusal: {e}"),
            Self::Closed => write!(f, "portable session is closed"),
            Self::AlreadyExists => write!(f, "portable session export target already exists"),
            Self::PublishedWithCleanupError { path, detail } => write!(
                f,
                "portable session export was published at {} but temporary cleanup failed: {detail}",
                path.display()
            ),
            Self::Run(e) => write!(f, "portable session run failed: {e}"),
            Self::Prediction(e) => write!(f, "portable session prediction failed: {e}"),
        }
    }
}
impl std::error::Error for PortableSessionError {}
impl From<std::io::Error> for PortableSessionError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// A closeable selected-model session. Its export contains the exact validated
/// portable definition and an opaque libn4m `N4MM` selected-model payload.
#[derive(Debug, Clone, PartialEq)]
pub struct PortableSession {
    export: Value,
    library_path: PathBuf,
    state: PortableSessionState,
}

impl PortableSession {
    pub fn run_with_library(
        input: &str,
        dataset: &PortableDataset,
        library_path: impl AsRef<Path>,
    ) -> Result<Self, PortableSessionError> {
        let library_path = library_path.as_ref().to_path_buf();
        let (result, model_n4mm) =
            run_portable_pipeline_with_exported_model(input, dataset, &library_path)
                .map_err(PortableSessionError::Run)?;
        let definition = crate::portable_execution::decode_definition(input)
            .map_err(PortableSessionError::Run)?;
        let descriptor = inspect_portable_model_descriptor(&model_n4mm, &library_path)
            .map_err(PortableSessionError::Run)?;
        let plan = crate::parse_execution_plan(&definition).map_err(PortableSessionError::Run)?;
        validate_portable_model_plan(&plan, &descriptor).map_err(PortableSessionError::Run)?;
        Ok(Self {
            export: export_from_result(definition, model_n4mm, result, dataset, &descriptor),
            library_path,
            state: PortableSessionState::Open,
        })
    }

    /// Load a persisted native session. The caller supplies the libn4m runtime;
    /// no Python or host fallback is ever attempted.
    pub fn load_with_library(
        path: impl AsRef<Path>,
        library_path: impl AsRef<Path>,
    ) -> Result<Self, PortableSessionError> {
        let path = path.as_ref();
        let mut file = File::open(path)?;
        let metadata = file.metadata()?;
        if !metadata.is_file() {
            return Err(PortableSessionError::Format(
                "session export must be a regular file".into(),
            ));
        }
        let mut bytes = Vec::with_capacity(metadata.len() as usize);
        file.read_to_end(&mut bytes)?;
        let mut export: Value = serde_json::from_slice(&bytes)
            .map_err(|e| PortableSessionError::Format(format!("invalid JSON: {e}")))?;
        let v1 = export["schema"] == PORTABLE_SESSION_SCHEMA_V1;
        if v1 {
            export["schema"] = PORTABLE_SESSION_SCHEMA.into();
        }
        validate_export(&export)?;
        if v1 {
            keep_v1_savgol_defaults(&mut export);
        }
        let root = export.as_object().expect("validated export");
        let model = root["selected_model_n4mm"]
            .as_array()
            .expect("validated export")
            .iter()
            .map(|value| value.as_u64().expect("validated export") as u8)
            .collect::<Vec<_>>();
        let cols = root["result"]["cols"].as_u64().expect("validated export") as usize;
        let descriptor = inspect_portable_model_descriptor(&model, library_path.as_ref())
            .map_err(PortableSessionError::Format)?;
        validate_export_preprocessing_contract(&export, &descriptor)?;
        validate_exported_portable_model_with_library(
            root["definition"].as_str().expect("validated export"),
            &model,
            cols,
            library_path.as_ref(),
        )
        .map_err(PortableSessionError::Format)?;
        Ok(Self {
            export,
            library_path: library_path.as_ref().to_path_buf(),
            state: PortableSessionState::Open,
        })
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), PortableSessionError> {
        self.open()?;
        let path = path.as_ref();
        let bytes = serde_json::to_vec_pretty(&self.export)
            .map_err(|e| PortableSessionError::Format(e.to_string()))?;
        atomic_create(path, &bytes)
    }
    pub fn close(&mut self) {
        self.state = PortableSessionState::Closed;
    }
    pub fn state(&self) -> PortableSessionState {
        self.state
    }
    pub fn export(&self) -> Result<&Value, PortableSessionError> {
        self.open()?;
        Ok(&self.export)
    }
    pub fn can_predict(&self) -> bool {
        self.state == PortableSessionState::Open
    }
    pub fn predict(
        &self,
        x: &[f64],
        rows: usize,
        cols: usize,
    ) -> Result<Vec<f64>, PortableSessionError> {
        self.open()?;
        let root = self.export.as_object().expect("validated export");
        let expected_cols = root["result"]["cols"].as_u64().expect("validated export") as usize;
        if cols != expected_cols {
            return Err(PortableSessionError::Prediction(format!(
                "prediction feature width {cols} does not match session width {expected_cols}"
            )));
        }
        let definition = root["definition"].as_str().expect("validated export");
        let model = root["selected_model_n4mm"]
            .as_array()
            .expect("validated export")
            .iter()
            .map(|v| v.as_u64().expect("validated export") as u8)
            .collect::<Vec<_>>();
        predict_exported_portable_model_with_library(
            definition,
            &model,
            x,
            rows,
            cols,
            &self.library_path,
        )
        .map_err(PortableSessionError::Prediction)
    }
    fn open(&self) -> Result<(), PortableSessionError> {
        if self.state == PortableSessionState::Open {
            Ok(())
        } else {
            Err(PortableSessionError::Closed)
        }
    }
}

fn atomic_create(path: &Path, bytes: &[u8]) -> Result<(), PortableSessionError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let name = path
        .file_name()
        .and_then(|value| value.to_str())
        .ok_or_else(|| {
            PortableSessionError::Format("session export target must name a UTF-8 file".into())
        })?;
    for _ in 0..MAX_TEMP_ATTEMPTS {
        let nonce = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let temporary = parent.join(format!(".{name}.tmp-{}-{nonce}", std::process::id()));
        let mut file = match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)
        {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        };
        if let Err(error) = file.write_all(bytes).and_then(|()| file.sync_all()) {
            drop(file);
            let _ = fs::remove_file(&temporary);
            return Err(error.into());
        }
        drop(file);
        match fs::hard_link(&temporary, path) {
            Ok(()) => match fs::remove_file(&temporary) {
                Ok(()) => return Ok(()),
                Err(error) => {
                    return Err(PortableSessionError::PublishedWithCleanupError {
                        path: path.to_path_buf(),
                        detail: error.to_string(),
                    })
                }
            },
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                let _ = fs::remove_file(&temporary);
                return Err(PortableSessionError::AlreadyExists);
            }
            Err(error) => {
                let _ = fs::remove_file(&temporary);
                return Err(error.into());
            }
        }
    }
    Err(PortableSessionError::Io(std::io::Error::new(
        std::io::ErrorKind::AlreadyExists,
        "could not allocate a unique temporary session export path",
    )))
}

fn export_from_result(
    definition: Value,
    model: Vec<u8>,
    result: PortablePipelineResult,
    dataset: &PortableDataset,
    descriptor: &dag_ml_core::NativePredictorDescriptorV1,
) -> Value {
    let definition = serde_json::to_string(&definition).expect("JSON definition");
    let mut export = json!({"schema": PORTABLE_SESSION_SCHEMA, "preprocessing_owner": CORE_EXTERNAL_PREPROCESSING_OWNER, "definition": definition, "definition_sha256": sha256(definition.as_bytes()), "dataset_sha256": dataset_sha256(dataset), "selected_model_n4mm": model, "result": {"name": result.name, "rows": result.rows, "cols": result.cols, "selected": {"n_components": result.selected.n_components, "rmse": result.selected.rmse, "predictions": result.selected.predictions}, "targets": result.targets}});
    if let Some(pipeline) = &descriptor.pipeline {
        export["preprocessing_owner"] = Value::String(EMBEDDED_PREPROCESSING_OWNER.to_string());
        export["input_domain"] = Value::String(RAW_INPUT_DOMAIN.to_string());
        export["pipeline_fingerprint_algorithm"] =
            Value::String(pipeline.fingerprint_algorithm.clone());
        export["pipeline_fingerprint"] = Value::String(pipeline.native_fingerprint.clone());
    }
    export
}
/// Core completed a Savitzky-Golay step of any name with the defaults of the Python SDK when it wrote v1.
fn keep_v1_savgol_defaults(export: &mut Value) {
    let stored = export["definition"].as_str().expect("validated export");
    let definition = [
        "n4m.SavitzkyGolay",
        "preprocessing.savgol",
        "preprocessing.derivatives.savitzky_golay",
        "n4m:preprocessing.derivatives.savitzky_golay",
    ]
    .iter()
    .fold(stored.to_owned(), |text, id| {
        text.replace(
            &format!("\"{id}\""),
            "\"nirs4all.operators.transforms.SavitzkyGolay\"",
        )
    });
    export["definition_sha256"] = sha256(definition.as_bytes()).into();
    export["definition"] = definition.into();
}
fn validate_export(export: &Value) -> Result<(), PortableSessionError> {
    let root = export
        .as_object()
        .ok_or_else(|| PortableSessionError::Format("export root must be an object".into()))?;
    match root.get("schema").and_then(Value::as_str) {
        Some(PORTABLE_SESSION_SCHEMA) => {}
        Some(schema @ "nirs4all-core.portable-session-export.v1")
        | Some(schema @ "nirs4all-core.portable-session-export.v2") => {
            return Err(PortableSessionError::Format(format!(
                "retired session schema {schema}; re-run to export"
            )));
        }
        _ => {
            return Err(PortableSessionError::Format(
                "unsupported session schema".into(),
            ));
        }
    }
    if !matches!(
        root.get("preprocessing_owner").and_then(Value::as_str),
        Some(CORE_EXTERNAL_PREPROCESSING_OWNER | EMBEDDED_PREPROCESSING_OWNER)
    ) {
        return Err(PortableSessionError::Format(
            "preprocessing_owner must be core_external or embedded_methods".into(),
        ));
    }
    let definition = root
        .get("definition")
        .and_then(Value::as_str)
        .ok_or_else(|| PortableSessionError::Format("definition must be a string".into()))?;
    crate::parse_execution_plan_str(definition).map_err(PortableSessionError::Format)?;
    if root.get("definition_sha256").and_then(Value::as_str)
        != Some(sha256(definition.as_bytes()).as_str())
    {
        return Err(PortableSessionError::Format(
            "definition_sha256 does not match definition".into(),
        ));
    }
    if root
        .get("dataset_sha256")
        .and_then(Value::as_str)
        .filter(|value| value.len() == 64)
        .is_none()
    {
        return Err(PortableSessionError::Format(
            "dataset_sha256 must be a SHA-256 string".into(),
        ));
    }
    let model = root
        .get("selected_model_n4mm")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            PortableSessionError::Format("selected_model_n4mm must be a byte array".into())
        })?;
    if model.is_empty()
        || model
            .iter()
            .any(|v| v.as_u64().filter(|n| *n <= 255).is_none())
    {
        return Err(PortableSessionError::Format(
            "selected_model_n4mm must be a non-empty byte array".into(),
        ));
    }
    let result = root
        .get("result")
        .and_then(Value::as_object)
        .ok_or_else(|| PortableSessionError::Format("result must be an object".into()))?;
    for key in ["name", "rows", "cols", "selected", "targets"] {
        if !result.contains_key(key) {
            return Err(PortableSessionError::Format(format!(
                "result.{key} is required"
            )));
        }
    }
    if !result["name"].is_string()
        || result["rows"].as_u64().filter(|value| *value > 0).is_none()
        || result["cols"].as_u64().filter(|value| *value > 0).is_none()
        || !result["targets"].is_array()
    {
        return Err(PortableSessionError::Format(
            "result has invalid scalar fields".into(),
        ));
    }
    Ok(())
}

fn validate_export_preprocessing_contract(
    export: &Value,
    descriptor: &dag_ml_core::NativePredictorDescriptorV1,
) -> Result<(), PortableSessionError> {
    let root = export.as_object().expect("validated export");
    let definition = root["definition"].as_str().expect("validated export");
    let plan = crate::parse_execution_plan_str(definition).map_err(PortableSessionError::Format)?;
    validate_portable_model_plan(&plan, descriptor).map_err(PortableSessionError::Format)?;
    match (
        root["preprocessing_owner"].as_str(),
        descriptor.pipeline.as_ref(),
    ) {
        (Some(CORE_EXTERNAL_PREPROCESSING_OWNER), None) => {
            for key in [
                "input_domain",
                "pipeline_fingerprint_algorithm",
                "pipeline_fingerprint",
            ] {
                if root.contains_key(key) {
                    return Err(PortableSessionError::Format(format!(
                        "core_external preprocessing must not declare {key}"
                    )));
                }
            }
        }
        (Some(EMBEDDED_PREPROCESSING_OWNER), Some(pipeline)) => {
            if root.get("input_domain").and_then(Value::as_str) != Some(RAW_INPUT_DOMAIN)
                || root
                    .get("pipeline_fingerprint_algorithm")
                    .and_then(Value::as_str)
                    != Some(pipeline.fingerprint_algorithm.as_str())
                || root.get("pipeline_fingerprint").and_then(Value::as_str)
                    != Some(pipeline.native_fingerprint.as_str())
            {
                return Err(PortableSessionError::Format(
                    "embedded Methods preprocessing ownership or fingerprint contradicts N4MM"
                        .to_string(),
                ));
            }
        }
        (Some(CORE_EXTERNAL_PREPROCESSING_OWNER), Some(_)) => {
            return Err(PortableSessionError::Format(
                "core_external preprocessing cannot contain embedded Methods preprocessing"
                    .to_string(),
            ));
        }
        (Some(EMBEDDED_PREPROCESSING_OWNER), None) => {
            return Err(PortableSessionError::Format(
                "embedded_methods preprocessing requires content-inspected embedded Methods preprocessing"
                    .to_string(),
            ));
        }
        _ => unreachable!("validated preprocessing owner"),
    }
    Ok(())
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn dataset_sha256(dataset: &PortableDataset) -> String {
    let mut hasher = Sha256::new();
    hasher.update((dataset.rows as u64).to_le_bytes());
    hasher.update((dataset.cols as u64).to_le_bytes());
    for value in dataset.x.iter().chain(&dataset.y) {
        hasher.update(value.to_bits().to_le_bytes());
    }
    format!("{:x}", hasher.finalize())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    fn path() -> PathBuf {
        std::env::temp_dir().join(format!(
            "n4-session-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ))
    }

    // The session drives libn4m through the raw path-opened C-ABI table: dynamic only.
    #[cfg(feature = "methods-dynamic")]
    #[test]
    fn native_v2_run_save_load_and_predict_round_trip() {
        let Ok(lib) = std::env::var("NIRS4ALL_METHODS_LIB") else {
            return;
        };
        let oracle: Value = serde_json::from_str(include_str!(
            "../tests/parity/expected/portable_python_oracle.json"
        ))
        .unwrap();
        let dataset = PortableDataset::from_json_value(&oracle["dataset"]).unwrap();
        let input = include_str!("../tests/parity/fixtures/portable_methods_pipeline.json");
        let run = crate::run_portable_pipeline_with_library(input, &dataset, &lib).unwrap();
        let expected = run.selected.predictions;
        let mut x_test = Vec::new();
        for index in run.split.test_indices {
            x_test.extend_from_slice(&dataset.x[index * dataset.cols..(index + 1) * dataset.cols]);
        }
        let mut session = PortableSession::run_with_library(input, &dataset, &lib).unwrap();
        let export = session.export().unwrap();
        assert_eq!(export["schema"], PORTABLE_SESSION_SCHEMA);
        assert_eq!(export["preprocessing_owner"], EMBEDDED_PREPROCESSING_OWNER);
        assert_eq!(export["input_domain"], RAW_INPUT_DOMAIN);
        assert_eq!(export["pipeline_fingerprint"].as_str().unwrap().len(), 16);
        let p = path();
        session.save(&p).unwrap();
        session.close();
        let loaded = PortableSession::load_with_library(&p, &lib).unwrap();
        crate::methods_raw::reset_portable_replay_call_counts();
        let actual = loaded
            .predict(&x_test, expected.len(), dataset.cols)
            .unwrap();
        assert_eq!(
            crate::methods_raw::portable_replay_call_counts(),
            (0, 0, 1, 1)
        );
        assert_eq!(actual.len(), expected.len());
        let max_abs_diff = actual
            .iter()
            .zip(&expected)
            .map(|(actual, expected)| (actual - expected).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_abs_diff <= 1e-12,
            "embedded/external prediction max_abs_diff={max_abs_diff:.17e}; actual={actual:?}; expected={expected:?}"
        );
        fs::remove_file(p).unwrap();
    }

    // The session drives libn4m through the raw path-opened C-ABI table: dynamic only.
    #[cfg(feature = "methods-dynamic")]
    #[test]
    fn native_external_session_replays_declared_preprocessing() {
        let Ok(lib) = std::env::var("NIRS4ALL_METHODS_LIB") else {
            return;
        };
        let oracle: Value = serde_json::from_str(include_str!(
            "../tests/parity/expected/portable_python_oracle.json"
        ))
        .unwrap();
        let dataset = PortableDataset::from_json_value(&oracle["dataset"]).unwrap();
        let input = include_str!("../tests/parity/fixtures/portable_snv_pls.json");
        let run = crate::run_portable_pipeline_with_library(input, &dataset, &lib).unwrap();
        let expected = run.selected.predictions;
        let mut x_test = Vec::new();
        for index in run.split.test_indices {
            x_test.extend_from_slice(&dataset.x[index * dataset.cols..(index + 1) * dataset.cols]);
        }
        let session = PortableSession::run_with_library(input, &dataset, &lib).unwrap();
        let export = session.export().unwrap();
        assert_eq!(export["schema"], PORTABLE_SESSION_SCHEMA);
        assert_eq!(
            export["preprocessing_owner"],
            CORE_EXTERNAL_PREPROCESSING_OWNER
        );
        crate::methods_raw::reset_portable_replay_call_counts();
        let actual = session
            .predict(&x_test, expected.len(), dataset.cols)
            .unwrap();
        assert_eq!(
            crate::methods_raw::portable_replay_call_counts(),
            (1, 0, 1, 1)
        );
        assert!(actual
            .iter()
            .zip(expected)
            .all(|(actual, expected)| (actual - expected).abs() <= 1e-12));
    }

    // The session drives libn4m through the raw path-opened C-ABI table: dynamic only.
    #[cfg(feature = "methods-dynamic")]
    #[test]
    fn native_v1_session_keeps_the_savgol_defaults_it_was_trained_with() {
        let Ok(lib) = std::env::var("NIRS4ALL_METHODS_LIB") else {
            return;
        };
        let oracle: Value = serde_json::from_str(include_str!(
            "../tests/parity/expected/portable_python_oracle.json"
        ))
        .unwrap();
        let dataset = PortableDataset::from_json_value(&oracle["dataset"]).unwrap();
        let run = |class: &str| {
            let recipe = json!([{"class": class},
                {"model": {"class": "n4m.PLS", "params": {"n_components": 2}}}]);
            PortableSession::run_with_library(&recipe.to_string(), &dataset, &lib).unwrap()
        };
        let predict = |session: &PortableSession| {
            session
                .predict(&dataset.x, dataset.rows, dataset.cols)
                .unwrap()
        };
        let sdk = run("nirs4all.operators.transforms.SavitzkyGolay");
        let owner = run("n4m.SavitzkyGolay");
        assert_ne!(predict(&sdk), predict(&owner));

        // Core 0.10 trained the owner ID as the SDK class and stored the recipe as it was given.
        let mut v1 = sdk.clone();
        v1.export["schema"] = PORTABLE_SESSION_SCHEMA_V1.into();
        for key in ["definition", "definition_sha256"] {
            v1.export[key] = owner.export[key].clone();
        }
        for (written, expected) in [(&v1, &sdk), (&owner, &owner)] {
            let p = path();
            written.save(&p).unwrap();
            let loaded = PortableSession::load_with_library(&p, &lib).unwrap();
            assert_eq!(predict(&loaded), predict(expected));
            fs::remove_file(p).unwrap();
        }
    }

    // The session drives libn4m through the raw path-opened C-ABI table: dynamic only.
    #[cfg(feature = "methods-dynamic")]
    #[test]
    fn native_v2_session_refuses_contract_contradiction_and_tamper() {
        let Ok(lib) = std::env::var("NIRS4ALL_METHODS_LIB") else {
            return;
        };
        let oracle: Value = serde_json::from_str(include_str!(
            "../tests/parity/expected/portable_python_oracle.json"
        ))
        .unwrap();
        let dataset = PortableDataset::from_json_value(&oracle["dataset"]).unwrap();
        let input = include_str!("../tests/parity/fixtures/portable_methods_pipeline.json");

        let mut bad_fingerprint = PortableSession::run_with_library(input, &dataset, &lib).unwrap();
        bad_fingerprint.export["pipeline_fingerprint"] = Value::String("0".repeat(16));
        let fingerprint_path = path();
        bad_fingerprint.save(&fingerprint_path).unwrap();
        assert!(matches!(
            PortableSession::load_with_library(&fingerprint_path, &lib),
            Err(PortableSessionError::Format(detail)) if detail.contains("fingerprint contradicts")
        ));
        fs::remove_file(fingerprint_path).unwrap();

        let mut bad_definition = PortableSession::run_with_library(input, &dataset, &lib).unwrap();
        let root = bad_definition.export.as_object_mut().unwrap();
        let mut definition: Value =
            serde_json::from_str(root["definition"].as_str().unwrap()).unwrap();
        definition["pipeline"][2]["params"]["window_length"] = Value::from(9);
        let definition = serde_json::to_string(&definition).unwrap();
        root.insert(
            "definition_sha256".to_string(),
            Value::String(sha256(definition.as_bytes())),
        );
        root.insert("definition".to_string(), Value::String(definition));
        let definition_path = path();
        bad_definition.save(&definition_path).unwrap();
        assert!(matches!(
            PortableSession::load_with_library(&definition_path, &lib),
            Err(PortableSessionError::Format(detail)) if detail.contains("contradict")
        ));
        fs::remove_file(definition_path).unwrap();

        let mut tampered = PortableSession::run_with_library(input, &dataset, &lib).unwrap();
        let bytes = tampered.export["selected_model_n4mm"]
            .as_array_mut()
            .unwrap();
        let last = bytes.len() - 1;
        bytes[last] = Value::from(bytes[last].as_u64().unwrap() ^ 1);
        let tampered_path = path();
        tampered.save(&tampered_path).unwrap();
        assert!(matches!(
            PortableSession::load_with_library(&tampered_path, &lib),
            Err(PortableSessionError::Format(_))
        ));
        fs::remove_file(tampered_path).unwrap();
    }

    // The session drives libn4m through the raw path-opened C-ABI table: dynamic only.
    #[cfg(feature = "methods-dynamic")]
    #[test]
    fn native_nondefault_snv_session_round_trip_preserves_parameters() {
        let Ok(lib) = std::env::var("NIRS4ALL_METHODS_LIB") else {
            return;
        };
        let oracle: Value = serde_json::from_str(include_str!(
            "../tests/parity/expected/portable_python_oracle.json"
        ))
        .unwrap();
        let dataset = PortableDataset::from_json_value(&oracle["dataset"]).unwrap();
        let default_input =
            include_str!("../tests/parity/fixtures/portable_kennard_stone_snv_pls.json");
        let default_run =
            crate::run_portable_pipeline_with_library(default_input, &dataset, &lib).unwrap();
        let mut definition: Value = serde_json::from_str(default_input).unwrap();
        definition["pipeline"][1]["params"] = json!({"with_std": false, "ddof": 1});
        let input = serde_json::to_string(&definition).unwrap();
        let run = crate::run_portable_pipeline_with_library(&input, &dataset, &lib).unwrap();
        assert_eq!(run.split.test_indices, default_run.split.test_indices);
        let expected = run.selected.predictions;
        let mut x_test = Vec::new();
        for index in run.split.test_indices {
            x_test.extend_from_slice(&dataset.x[index * dataset.cols..(index + 1) * dataset.cols]);
        }
        let session = PortableSession::run_with_library(&input, &dataset, &lib).unwrap();
        let export = session.export().unwrap();
        assert_eq!(export["schema"], PORTABLE_SESSION_SCHEMA);
        assert_eq!(
            export["preprocessing_owner"],
            CORE_EXTERNAL_PREPROCESSING_OWNER
        );
        let p = path();
        session.save(&p).unwrap();
        let loaded = PortableSession::load_with_library(&p, &lib).unwrap();
        let actual = loaded
            .predict(&x_test, expected.len(), dataset.cols)
            .unwrap();
        fs::remove_file(p).unwrap();
        assert_eq!(actual.len(), expected.len());
        assert!(actual
            .iter()
            .zip(&expected)
            .all(|(actual, expected)| (actual - expected).abs() <= 1e-12));
        assert_eq!(actual.len(), default_run.selected.predictions.len());
        let default_difference = actual
            .iter()
            .zip(&default_run.selected.predictions)
            .map(|(actual, default)| (actual - default).abs())
            .fold(0.0_f64, f64::max);
        assert!(default_difference > 1e-6);
    }

    #[test]
    fn retired_session_tags_are_refused_before_native_loading() {
        let definition = include_str!("../tests/parity/fixtures/portable_snv_pls.json");
        for schema in [
            "nirs4all-core.portable-session-export.v1",
            "nirs4all-core.portable-session-export.v2",
        ] {
            let export = json!({
                "schema": schema,
                "preprocessing_owner": CORE_EXTERNAL_PREPROCESSING_OWNER,
                "definition": definition,
                "definition_sha256": sha256(definition.as_bytes()),
                "dataset_sha256": "0".repeat(64),
                "selected_model_n4mm": [0],
                "result": {"name": "retired", "rows": 1, "cols": 1,
                    "selected": {}, "targets": []}
            });
            let p = path();
            fs::write(&p, serde_json::to_vec(&export).unwrap()).unwrap();
            let result = PortableSession::load_with_library(&p, "/missing/native/library");
            fs::remove_file(p).unwrap();
            assert!(matches!(
                result,
                Err(PortableSessionError::Format(detail))
                    if detail == format!("retired session schema {schema}; re-run to export")
            ));
        }
    }

    #[test]
    fn export_over_64_mib_reaches_schema_validation_without_native_runtime() {
        let p = path();
        let mut bytes = vec![b' '; 64 * 1024 * 1024 + 2];
        let object_start = bytes.len() - 2;
        bytes[object_start..].copy_from_slice(b"{}");
        fs::write(&p, &bytes).unwrap();
        drop(bytes);
        let result = PortableSession::load_with_library(&p, "/missing/native/library");
        fs::remove_file(p).unwrap();
        assert!(matches!(
            result,
            Err(PortableSessionError::Format(detail)) if detail == "unsupported session schema"
        ));
    }

    #[test]
    fn atomic_create_publishes_once_and_never_replaces() {
        let p = path();
        atomic_create(&p, b"first").unwrap();
        assert!(matches!(
            atomic_create(&p, b"second"),
            Err(PortableSessionError::AlreadyExists)
        ));
        assert_eq!(fs::read(&p).unwrap(), b"first");
        fs::remove_file(p).unwrap();
    }
}
