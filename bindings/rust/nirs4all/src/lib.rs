//! Rust surface for the nirs4all-core aggregate distribution.
//!
//! This crate intentionally starts as a registry and namespace layer. Runtime
//! functionality must delegate to the owning upstream crates.

use std::path::Path;

use serde_json::Value;

#[cfg(feature = "methods-dynamic")]
use methods_raw::{transform_portable_preprocessing, MethodsLibrary, PlsFitInput};

mod archive_codec;
pub mod archive_command;
mod archive_storage;
mod archive_view;
mod capability_profiles_data;
pub mod charts;
mod clock;
pub mod conformal;
pub mod conformal_json;
pub mod conformal_rows;
pub mod dataset_read;
mod durability;
mod formats_io;
pub mod generation;
mod io_training;
pub mod n4a_owner_native;
pub use n4a_owner_native::{
    calibrate_n4a_native, parse_native_recipe_json, predict_n4a_model, predict_n4a_native,
    produce_n4a_native, produce_n4a_native_with_view, produce_unscored_n4a_native,
    read_n4a_training_view, retrain_n4a_native, ModelPrediction, N4aTrainingView,
    NativeActionError, NativeActionReceipt, NativeActionRequest, NativeCalibration,
    NativeCalibrationOptions, NativeInput, NativePrediction, NativeProduceRequest,
    NativeProduction, NativeRetrainRequest, NativeRetrained, NativeRuntime, NativeSchemaPolicy,
    RetrainMode,
};
pub mod multimodal_workflow;
pub mod n4a;
pub mod n4a_file;
pub mod n4a_native_package;
#[cfg(feature = "onnx-linear")]
pub mod n4a_onnx_linear;
pub use n4a_native_package::{LoadedNativePackage, NativePackageReference};
#[cfg(feature = "methods-dynamic")]
mod methods_raw;
pub mod n4a_owner;
pub mod n4a_owner_portable;
pub mod n4a_physical;
mod n4m_roles;
#[cfg(test)]
#[allow(dead_code)]
#[path = "../tests/fixtures/n4a_native_actions_v1/data.rs"]
pub(crate) mod native_action_test_data;
mod native_methods_replay;
pub mod native_pipeline_contract;
#[cfg(not(target_arch = "wasm32"))]
pub mod native_workspace;
pub mod pipeline_robustness;
pub mod pipeline_uncertainty;
pub mod pipeline_workflow;
pub mod portable_execution;
pub mod procedure_charts;
#[cfg(unix)]
mod python_provider;
#[cfg(target_os = "linux")]
mod r_provider;
#[cfg(unix)]
mod runtime_provider;
#[cfg(unix)]
mod runtime_restore;
#[cfg(all(target_os = "linux", target_endian = "little"))]
pub mod sealed_signal;
pub use procedure_charts::{
    open_procedure_chart_results, replay_procedure_charts, reproduce_procedure_chart_results,
    run_procedure_charts, seal_procedure_chart_results, validate_procedure_chart_record,
    ProcedureChartArchive, ProcedureChartError, ProcedureChartInput, ProcedureChartRecipe,
    ProcedureChartRun, ProcedureChartSource, EFFECTIVE_INPUT_PROFILE,
};
mod portable_session;
mod publication;
pub mod read_run;
pub mod result_projection;
pub mod results;
mod results_read;
pub use results_read::read_results;
pub mod robustness;
pub mod robustness_json;
mod run_options;
mod run_result;
pub mod run_states;
mod run_watch;
#[cfg(not(target_arch = "wasm32"))]
mod run_workspace;
pub mod runs;
mod step_text;
#[cfg(test)]
mod test_fixture;
pub mod tuning;
mod workflow;
pub use crate::methods::{MethodsRuntime, MethodsRuntimeIdentity, MethodsRuntimeLinkage};
pub use archive_storage::ArchiveStoreError;
pub use archive_view::{native_package_view, ArchiveViewError};
pub use dag_ml_core::NativePredictorDescriptorV1;
pub use formats_io::{
    load_spectrum_dataset_package, load_spectrum_methods_provider, FormatsIoError,
    LoadedSpectrumDataset,
};
pub use io_training::{
    canonical_pls_training_request, train_dataset_package_methods_archive_v2,
    train_dataset_package_methods_conformal_archive_v2, CanonicalPlsProfile, DatasetPackage,
    DatasetPackageMethodsArchiveV2Outcome, DatasetPackageMethodsArchiveV2Request,
    DatasetPackageMethodsConformalArchiveV2Outcome, DatasetPackageMethodsConformalArchiveV2Request,
    DatasetPackageMethodsProvider,
};
pub(crate) use methods::robustness as methods_robustness;
pub use n4m_roles::{
    n4m_role_capabilities, n4m_role_method_id, resolve_n4m_role, CalibrationRetention, ClassLabel,
    ComponentScores, IntegerRowValues, N4mRolePipeline, OrderedDraws, RolePredictions, RoleTarget,
    RowInputs, RowValues, Spectra, SpectraFitInputs, SpectralAxisBasis, SpectralAxisStep,
    TargetDomain, TransformedSpectra, N4M_ROLE_PREFIX, N4M_TRAINED_PIPELINE_SCHEMA,
};
pub use native_methods_replay::{
    inspect_methods_archive_v2_predictors, inspect_methods_archive_v2_predictors_json,
    load_methods_archive_v2_conformal_presentation_v2, methods_runtime_attestation,
    predict_methods_archive_v2_matrix, predict_methods_archive_v2_matrix_conformal_presentation_v2,
    predict_methods_archive_v2_matrix_json, predict_tuning_archive_v2_matrix,
    predict_tuning_archive_v2_matrix_json, preflight_methods_archive_v2_library,
    replay_methods_archive_v2, replay_methods_archive_v2_conformal_presentation_v1,
    replay_methods_archive_v2_conformal_presentation_v1_json,
    replay_methods_archive_v2_conformal_presentation_v1_loaded_json,
    replay_methods_archive_v2_conformal_presentation_v2,
    replay_methods_archive_v2_conformal_presentation_v2_json,
    replay_methods_archive_v2_conformal_presentation_v2_loaded_json,
    replay_methods_archive_v2_json, replay_methods_archive_v2_loaded_json,
    replay_methods_archive_v3, replay_methods_archive_v3_json,
    replay_methods_archive_v3_loaded_json, MethodsArchiveMatrixPredictJsonRequest,
    MethodsArchiveMatrixPredictRequest, MethodsArchivePredictRequest, MethodsArchiveRefitRequestV3,
    MethodsArchiveReplayJsonRequest, MethodsRuntimeAttestation, NativeMethodsReplayError,
    METHODS_RUNTIME_LINKAGE,
};
pub use portable_session::{
    PortableSession, PortableSessionError, PortableSessionState, PORTABLE_SESSION_SCHEMA,
};
pub use publication::publish_directory_noreplace;
pub use workflow::{
    dense_regression_training_request, dense_regression_workflow_config,
    preflight_workflow_archive_path, run_dense_regression_workflow, DenseRegressionPreprocessing,
    DenseRegressionWorkflowRequest,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Upstream {
    pub key: &'static str,
    pub package: &'static str,
    pub role: &'static str,
}

pub const UPSTREAMS: &[Upstream] = &[
    Upstream {
        key: "dag_ml",
        package: "dag-ml",
        role: "Leakage-safe DAG/ML execution coordinator",
    },
    Upstream {
        key: "dag_ml_data",
        package: "dag-ml-data",
        role: "Sample-aligned data contracts for DAG/ML runtimes",
    },
    Upstream {
        key: "formats",
        package: "nirs4all-formats",
        role: "Spectroscopy/NIRS vendor file readers",
    },
    Upstream {
        key: "io",
        package: "nirs4all-io",
        role: "Dataset assembly bridge",
    },
    Upstream {
        key: "datasets",
        package: "nirs4all-datasets",
        role: "DOI-pinned NIRS dataset catalog",
    },
    Upstream {
        key: "methods",
        package: "nirs4all-methods",
        role: "Portable C ABI PLS/NIRS numerical engine",
    },
];

// Private runner constant: the temporary portable runner/compiler still validates
// against it until its callers migrate to owner APIs. It is not a capability claim.
const PORTABLE_OPERATOR_CLASSES: &[&str] = &[
    "nirs4all.operators.transforms.SNV",
    "nirs4all.operators.transforms.StandardNormalVariate",
    "nirs4all.operators.transforms.scalers.StandardNormalVariate",
    "n4m.SNV",
    "nirs4all.operators.transforms.SavitzkyGolay",
    "nirs4all.operators.transforms.nirs.SavitzkyGolay",
    "n4m.SavitzkyGolay",
    "sklearn.cross_decomposition.PLSRegression",
    "sklearn.cross_decomposition._pls.PLSRegression",
    "n4m.PLS",
    "n4m.PLSRegression",
];

pub const RUNTIME_SURFACES: &[&str] = &["python", "javascript_wasm", "rust", "matlab_octave"];

/// Versioned native execution profiles and the external R federation record,
/// parsed from the data generated from `compat/capabilities.toml`.
pub fn execution_profiles() -> Value {
    serde_json::from_str(capability_profiles_data::EXECUTION_PROFILES_JSON)
        .expect("generated execution profiles are valid JSON")
}

pub fn capability_manifest() -> Value {
    serde_json::json!({
        "schema": "nirs4all-core.capabilities.v1",
        "aggregate": "nirs4all-core",
        "runtime_surfaces": RUNTIME_SURFACES,
        "execution_profiles": execution_profiles(),
    })
}

pub fn upstream(key: &str) -> Option<&'static Upstream> {
    UPSTREAMS.iter().find(|item| item.key == key)
}

pub type LocalImplementationRegistry<T> = dag_ml::LocalImplementationRegistry<T>;

pub fn local_implementation_registry<T>() -> LocalImplementationRegistry<T> {
    LocalImplementationRegistry::new()
}

pub fn load_pipeline_definition_str(input: &str) -> Result<Value, String> {
    let mut value = match serde_json::from_str::<Value>(input) {
        Ok(value) => value,
        Err(json_error) => {
            let yaml_value =
                serde_yaml::from_str::<serde_yaml::Value>(input).map_err(|yaml_error| {
                    format!("invalid JSON ({json_error}) and YAML ({yaml_error})")
                })?;
            serde_json::to_value(yaml_value)
                .map_err(|error| format!("could not normalize YAML to JSON value: {error}"))?
        }
    };

    normalize_pipeline_root(&mut value)?;

    let pipeline = value.get_mut("pipeline").ok_or_else(|| {
        "pipeline definition must contain a 'pipeline' or 'steps' key".to_string()
    })?;
    if !pipeline.is_array() {
        return Err(
            "pipeline definition key 'pipeline' or 'steps' must contain an array of steps"
                .to_string(),
        );
    }
    strip_comments_in_place(pipeline);

    let classes = portable_class_names(&value);
    let mut unsupported = Vec::new();
    for name in &classes {
        if n4m_role_method_id(name).is_some() {
            resolve_n4m_role(name)?;
        } else if methods::distance_splitter(name).is_none()
            && !PORTABLE_OPERATOR_CLASSES.contains(&name.as_str())
        {
            unsupported.push(name.clone());
        }
    }
    if !unsupported.is_empty() {
        return Err(format!(
            "unsupported profile/operator {}",
            unsupported.join(", ")
        ));
    }

    Ok(value)
}

pub fn portable_class_names(value: &Value) -> Vec<String> {
    let root = value.get("pipeline").unwrap_or(value);
    let mut classes = Vec::new();
    collect_classes(root, &mut classes);
    classes
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortableDataset {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub rows: usize,
    pub cols: usize,
}

impl PortableDataset {
    pub fn from_json_value(value: &Value) -> Result<Self, String> {
        let rows = value
            .get("rows")
            .or_else(|| value.get("n_samples"))
            .and_then(Value::as_u64)
            .ok_or_else(|| "dataset must provide rows or n_samples".to_string())?
            as usize;
        let cols = value
            .get("cols")
            .or_else(|| value.get("n_features"))
            .and_then(Value::as_u64)
            .ok_or_else(|| "dataset must provide cols or n_features".to_string())?
            as usize;
        let x = flatten_matrix(
            value
                .get("X")
                .ok_or_else(|| "dataset must contain X".to_string())?,
            rows,
            cols,
            "X",
        )?;
        let y = flatten_matrix(
            value
                .get("y")
                .ok_or_else(|| "dataset must contain y".to_string())?,
            rows,
            1,
            "y",
        )?;
        Ok(Self { x, y, rows, cols })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ExecutionPlan {
    pub splitter: Option<PortableSplitter>,
    pub preprocessing: Vec<PortablePreprocessing>,
    pub n_components: Vec<i32>,
    /// Complete owner admission; compact compatibility fields never erase flags.
    pub owner_admission: crate::methods_contracts::PortableLinearAdmission,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortableSplitter {
    pub kind: String,
    pub test_size: f64,
    /// Number of preprocessing steps used for split distances, zero for raw X.
    pub distance_prefix_length: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PortablePreprocessing {
    StandardNormalVariate,
    SavitzkyGolay(SavitzkyGolayParams),
}

#[derive(Debug, Clone, PartialEq)]
pub struct SavitzkyGolayParams {
    pub window_length: i32,
    pub polyorder: i32,
    pub deriv: i32,
    pub mode: i32,
    pub cval: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct EmbeddedPipelineSpec {
    pub(crate) savgol_window: i32,
    pub(crate) savgol_poly_degree: i32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortablePipelineResult {
    pub name: String,
    pub rows: usize,
    pub cols: usize,
    pub split: PortableSplitResult,
    pub splitter: Option<PortableSplitter>,
    pub preprocessing: Vec<PortablePreprocessingResult>,
    pub variants: Vec<PortableVariant>,
    pub selected: PortableVariant,
    pub targets: Vec<f64>,
}

impl PortablePipelineResult {
    /// The reported RMSE is a training or selection score, never an independent test.
    pub fn evaluation_scope(&self) -> &'static str {
        if self.split.kind == "all" {
            "training"
        } else {
            "selection_validation"
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortableSplitResult {
    pub kind: String,
    pub train_indices: Vec<usize>,
    pub test_indices: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortablePreprocessingResult {
    pub kind: String,
    pub params: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PortableVariant {
    pub n_components: i32,
    pub rmse: f64,
    pub predictions: Vec<f64>,
}

pub fn parse_execution_plan_str(input: &str) -> Result<ExecutionPlan, String> {
    parse_execution_plan(&portable_execution::decode_definition(input)?)
}

pub fn parse_execution_plan(definition: &Value) -> Result<ExecutionPlan, String> {
    let admission =
        crate::methods_contracts::admit_portable_linear(definition).map_err(|e| e.to_string())?;
    portable_execution::admission_plan(admission)
}

pub fn run_portable_pipeline_with_library(
    input: &str,
    dataset: &PortableDataset,
    library_path: impl AsRef<Path>,
) -> Result<PortablePipelineResult, String> {
    let definition = portable_execution::decode_definition(input)?;
    // Preserve the historical Rust PLS surface; the generic dispatcher shares
    // the same executor while carrying declared IO identities when supplied.
    parse_execution_plan(&definition)?;
    let result = portable_execution::run(
        &serde_json::json!({"schema_version":1,"definition":definition,
        "dataset":{"X":dataset.x,"y":dataset.y,"rows":dataset.rows,"cols":dataset.cols}}),
        library_path.as_ref(),
    )?;
    portable_execution::legacy_result(&result)
}

/// Run the portable subset and export the selected native PLS model as an
/// `N4MM` payload owned by libn4m. Methods selects the current payload format;
/// exact default SNV -> Savitzky-Golay smoothing may be embedded, while other
/// admitted stateless recipes replay their complete parameters externally.
///
/// The definition uses current owner admission, applying every declared
/// preprocessing parameter. Unversioned definition/N4MM pairs from earlier Core
/// versions that ignored SNV parameters cannot be detected and are unsupported.
/// Use the versioned [`PortableSession`] for persisted exchange.
#[cfg(feature = "methods-dynamic")]
pub fn run_portable_pipeline_with_exported_model(
    input: &str,
    dataset: &PortableDataset,
    library_path: impl AsRef<Path>,
) -> Result<(PortablePipelineResult, Vec<u8>), String> {
    // N4MM representability is decided before any evaluation fit.
    let plan = parse_execution_plan_str(input)?;
    let model_params = plan
        .owner_admission
        .recipe
        .last()
        .ok_or("owner model missing")?["params"]
        .as_object()
        .ok_or("owner model params missing")?
        .clone();
    let embedded_pipeline = embedded_pipeline_spec(&plan);
    let result = run_portable_pipeline_with_library(input, dataset, &library_path)?;
    let methods = MethodsLibrary::load(library_path)?;
    let train = &result.split.train_indices;
    let mut x_train = select_rows(&dataset.x, dataset.rows, dataset.cols, train)?;
    let y_train = select_rows(&dataset.y, dataset.rows, 1, train)?;
    if embedded_pipeline.is_none() {
        x_train =
            transform_portable_preprocessing(&plan, &methods, &x_train, train.len(), dataset.cols)?;
    }
    let (_, model) = methods.fit_predict_pls(
        PlsFitInput {
            x_train: &x_train,
            y_train: &y_train,
            train_rows: train.len(),
            cols: dataset.cols,
            n_components: result.selected.n_components,
            x_test: &x_train,
            test_rows: train.len(),
            embedded_pipeline,
            model_params: &model_params,
        },
        true,
    )?;
    Ok((result, model.expect("model export requested")))
}

/// Replay a selected `N4MM` model under the content-inspected preprocessing
/// contract. Model-only payloads apply the portable definition;
/// embedded Methods pipelines consume raw input directly. This is intentionally
/// limited to the same executable subset accepted by
/// [`run_portable_pipeline_with_library`].
///
/// The definition uses current owner admission, applying every declared
/// preprocessing parameter. Unversioned definition/N4MM pairs from earlier Core
/// versions that ignored SNV parameters cannot be detected and are unsupported.
/// Use the versioned [`PortableSession`] for persisted exchange.
#[cfg(feature = "methods-dynamic")]
pub fn predict_exported_portable_model_with_library(
    input: &str,
    model_n4mm: &[u8],
    x: &[f64],
    rows: usize,
    cols: usize,
    library_path: impl AsRef<Path>,
) -> Result<Vec<f64>, String> {
    let plan = parse_execution_plan_str(input)?;
    let mut transformed = x.to_vec();
    if transformed.len()
        != rows
            .checked_mul(cols)
            .ok_or("prediction matrix dimensions overflow")?
    {
        return Err(format!(
            "prediction matrix length {} does not match {rows}x{cols}",
            transformed.len()
        ));
    }
    let library_path = library_path.as_ref();
    let descriptor = inspect_portable_model_descriptor(model_n4mm, library_path)?;
    validate_portable_model_plan(&plan, &descriptor)?;
    let methods = MethodsLibrary::load(library_path)?;
    if descriptor.pipeline.is_none() {
        transformed = transform_portable_preprocessing(&plan, &methods, &transformed, rows, cols)?;
    }
    methods.import_predict_pls(model_n4mm, &transformed, rows, cols)
}

/// Preflight a persisted selected model against an explicit libn4m runtime.
///
/// The definition uses current owner admission, applying every declared
/// preprocessing parameter. Unversioned definition/N4MM pairs from earlier Core
/// versions that ignored SNV parameters cannot be detected and are unsupported.
/// Use the versioned [`PortableSession`] for persisted exchange.
#[cfg(feature = "methods-dynamic")]
pub fn validate_exported_portable_model_with_library(
    input: &str,
    model_n4mm: &[u8],
    cols: usize,
    library_path: impl AsRef<Path>,
) -> Result<(), String> {
    let plan = parse_execution_plan_str(input)?;
    let library_path = library_path.as_ref();
    let descriptor = inspect_portable_model_descriptor(model_n4mm, library_path)?;
    validate_portable_model_plan(&plan, &descriptor)?;
    let methods = MethodsLibrary::load(library_path)?;
    methods
        .import_predict_pls(model_n4mm, &vec![0.0; cols], 1, cols)
        .map(|_| ())
}

/// A `methods-linked` build never opens a library file. These three portable
/// routes drive libn4m through Core's own path-opened C-ABI table, so they are a
/// prohibited call context there and are refused by name, before any path is read.
#[cfg(feature = "methods-linked")]
fn linked_raw_abi_refusal(entry: &str) -> String {
    format!(
        "{entry} is unavailable in a methods-linked build: it opens libn4m by path through \
         a raw C-ABI table, and a linked build never opens, copies or configures a library \
         file. Use the Methods role pipeline, the Archive V2 replay entries or the Methods \
         DAG routes (they attest the linked image), or build with the default \
         methods-dynamic feature"
    )
}

/// Refused in a `methods-linked` build; see the `methods-dynamic` build.
#[cfg(feature = "methods-linked")]
pub fn run_portable_pipeline_with_exported_model(
    _input: &str,
    _dataset: &PortableDataset,
    _library_path: impl AsRef<Path>,
) -> Result<(PortablePipelineResult, Vec<u8>), String> {
    Err(linked_raw_abi_refusal(
        "run_portable_pipeline_with_exported_model",
    ))
}

/// Refused in a `methods-linked` build; see the `methods-dynamic` build.
#[cfg(feature = "methods-linked")]
pub fn predict_exported_portable_model_with_library(
    _input: &str,
    _model_n4mm: &[u8],
    _x: &[f64],
    _rows: usize,
    _cols: usize,
    _library_path: impl AsRef<Path>,
) -> Result<Vec<f64>, String> {
    Err(linked_raw_abi_refusal(
        "predict_exported_portable_model_with_library",
    ))
}

/// Refused in a `methods-linked` build; see the `methods-dynamic` build.
#[cfg(feature = "methods-linked")]
pub fn validate_exported_portable_model_with_library(
    _input: &str,
    _model_n4mm: &[u8],
    _cols: usize,
    _library_path: impl AsRef<Path>,
) -> Result<(), String> {
    Err(linked_raw_abi_refusal(
        "validate_exported_portable_model_with_library",
    ))
}

fn embedded_pipeline_spec(plan: &ExecutionPlan) -> Option<EmbeddedPipelineSpec> {
    let snv = plan.owner_admission.recipe.first()?;
    if snv["methodId"] != "preprocessing.scatter.snv"
        || snv["params"]["with_mean"] != true
        || snv["params"]["with_std"] != true
        || snv["params"]["ddof"] != 0
    {
        return None;
    }
    let [PortablePreprocessing::StandardNormalVariate, PortablePreprocessing::SavitzkyGolay(sg)] =
        plan.preprocessing.as_slice()
    else {
        return None;
    };
    (sg.deriv == 0
        && sg.mode == 4
        && sg.cval.to_bits() == 0.0f64.to_bits()
        && (3..=501).contains(&sg.window_length)
        && sg.window_length % 2 == 1
        && sg.polyorder >= 0
        && sg.polyorder < sg.window_length)
        .then_some(EmbeddedPipelineSpec {
            savgol_window: sg.window_length,
            savgol_poly_degree: sg.polyorder,
        })
}

pub(crate) fn inspect_portable_model_descriptor(
    model_n4mm: &[u8],
    library_path: &Path,
) -> Result<NativePredictorDescriptorV1, String> {
    let canonical = std::fs::canonicalize(library_path).map_err(|error| {
        format!(
            "cannot resolve libn4m at {} for N4MM inspection: {error}",
            library_path.display()
        )
    })?;
    native_methods_replay::configure_methods_runtime_for_source(&canonical)
        .map_err(|error| format!("cannot configure Methods for N4MM inspection: {error}"))?;
    let controller = dag_ml_core::ControllerId::new("controller:methods.pls")
        .map_err(|error| error.to_string())?;
    crate::methods::inspect_methods_native_predictor_bytes_v1(&controller, model_n4mm)
        .map_err(|error| format!("native Methods predictor inspection failed: {error}"))
}

pub(crate) fn validate_portable_model_plan(
    plan: &ExecutionPlan,
    descriptor: &NativePredictorDescriptorV1,
) -> Result<(), String> {
    if let Some(pipeline) = &descriptor.pipeline {
        let expected = embedded_pipeline_spec(plan).ok_or_else(|| {
            "embedded Methods preprocessing contradicts the portable definition".to_string()
        })?;
        if pipeline.savgol_window != expected.savgol_window
            || pipeline.savgol_poly_degree != expected.savgol_poly_degree
        {
            return Err(
                "embedded Methods pipeline fingerprint parameters contradict the portable definition"
                    .to_string(),
            );
        }
    }
    Ok(())
}

pub mod dag_ml {
    pub use dag_ml_crate::*;

    pub const UPSTREAM_KEY: &str = "dag_ml";
}

pub mod dag_ml_data {
    pub use dag_ml_data_crate::*;

    pub const UPSTREAM_KEY: &str = "dag_ml_data";
}

/// Optional `nirs4all-datasets` surface.
///
/// nirs4all-datasets is kept EXTERNAL/OPTIONAL (to avoid bloat), so this
/// convenience module is gated behind the off-by-default `datasets` Cargo
/// feature. The bundled aggregate is methods + formats + io (+ dag-ml); the
/// datasets host is delegated to at runtime and never vendored.
#[cfg(feature = "datasets")]
pub mod datasets {
    pub const UPSTREAM_KEY: &str = "datasets";
}

pub mod formats {
    pub use nirs4all_formats_crate::*;

    pub const UPSTREAM_KEY: &str = "formats";
}

pub mod io {
    pub use nirs4all_io_crate::*;

    pub const UPSTREAM_KEY: &str = "io";
}

pub mod methods;
pub(crate) use methods::contracts as methods_contracts;

fn normalize_pipeline_root(value: &mut Value) -> Result<(), String> {
    match value {
        Value::Array(items) => {
            let pipeline = Value::Array(std::mem::take(items));
            let mut root = serde_json::Map::new();
            root.insert("pipeline".to_string(), pipeline);
            *value = Value::Object(root);
            Ok(())
        }
        Value::Object(map) => {
            if !map.contains_key("pipeline") {
                let steps = map.remove("steps").ok_or_else(|| {
                    "invalid pipeline definition format: expected an array or an object with a 'pipeline' or 'steps' key"
                        .to_string()
                })?;
                map.insert("pipeline".to_string(), steps);
            }
            Ok(())
        }
        _ => Err(
            "pipeline definition must be an array or an object with a 'pipeline'/'steps' key"
                .to_string(),
        ),
    }
}

fn strip_comments_in_place(value: &mut Value) {
    match value {
        Value::Array(items) => {
            items.retain(|item| !is_comment_step(item));
            for item in items {
                strip_comments_in_place(item);
            }
        }
        Value::Object(map) => {
            map.remove("_comment");
            for item in map.values_mut() {
                strip_comments_in_place(item);
            }
        }
        _ => {}
    }
}

fn is_comment_step(value: &Value) -> bool {
    matches!(value, Value::Object(map) if map.len() == 1 && map.contains_key("_comment"))
}

fn collect_classes(value: &Value, output: &mut Vec<String>) {
    match value {
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::String(token) if n4m_role_method_id(token).is_some() => {
                        output.push(token.clone())
                    }
                    _ => collect_classes(item, output),
                }
            }
        }
        Value::Object(map) => {
            if let Some(Value::String(class_name)) = map.get("class") {
                output.push(class_name.clone());
            }
            for item in map.values() {
                collect_classes(item, output);
            }
        }
        _ => {}
    }
}

fn flatten_matrix(
    value: &Value,
    rows: usize,
    cols: usize,
    label: &str,
) -> Result<Vec<f64>, String> {
    let expected = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("dataset {label} shape overflows"))?;
    let array = value
        .as_array()
        .ok_or_else(|| format!("dataset {label} must be an array"))?;

    let out = if array.first().is_some_and(Value::is_array) {
        let mut flattened = Vec::with_capacity(expected);
        for row in array {
            let row_items = row
                .as_array()
                .ok_or_else(|| format!("dataset {label} rows must be arrays"))?;
            for item in row_items {
                flattened.push(
                    item.as_f64()
                        .ok_or_else(|| format!("dataset {label} contains a non-numeric value"))?,
                );
            }
        }
        flattened
    } else {
        array
            .iter()
            .map(|item| {
                item.as_f64()
                    .ok_or_else(|| format!("dataset {label} contains a non-numeric value"))
            })
            .collect::<Result<Vec<_>, _>>()?
    };

    if out.len() != expected {
        return Err(format!(
            "dataset {label} length {} does not match {rows}x{cols}",
            out.len()
        ));
    }
    Ok(out)
}

#[cfg(feature = "methods-dynamic")]
fn select_rows(
    data: &[f64],
    rows: usize,
    cols: usize,
    indices: &[usize],
) -> Result<Vec<f64>, String> {
    let mut out = Vec::with_capacity(indices.len() * cols);
    for &index in indices {
        if index >= rows {
            return Err(format!("row index {index} is outside 0..{}", rows - 1));
        }
        let start = index * cols;
        out.extend_from_slice(&data[start..start + cols]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn portable_execution_contract_cases_are_shared_and_bounded() {
        let cases: Value = serde_json::from_str(include_str!(
            "../tests/parity/fixtures/execution_contract_cases.json"
        ))
        .unwrap();
        for case in cases["invalid"].as_array().unwrap() {
            assert!(
                parse_execution_plan(case).is_err(),
                "accepted {}",
                case["name"]
            );
        }
        for case in cases["valid"].as_array().unwrap() {
            let mut recipe = case.clone();
            recipe.as_object_mut().unwrap().remove("components");
            let plan = parse_execution_plan(&recipe).unwrap();
            assert_eq!(
                serde_json::json!(plan.n_components),
                case["components"],
                "{}",
                case["name"]
            );
        }
    }

    #[test]
    fn exposes_expected_upstream_keys() {
        let keys: Vec<_> = UPSTREAMS.iter().map(|item| item.key).collect();
        assert_eq!(
            keys,
            vec![
                "dag_ml",
                "dag_ml_data",
                "formats",
                "io",
                "datasets",
                "methods"
            ]
        );
    }

    #[test]
    fn resolves_upstream_by_key() {
        assert_eq!(upstream("methods").unwrap().package, "nirs4all-methods");
        assert!(upstream("unknown").is_none());
    }

    #[test]
    fn rust_local_implementation_registry_facade_delegates_to_dag_ml() {
        type CriterionFn = fn(f64, f64) -> f64;

        let loss = rust_loss_reference();
        let metric = rust_metric_reference();
        let mut registry = local_implementation_registry::<CriterionFn>();

        registry
            .register_loss(&loss, |target, prediction| (prediction - target).abs())
            .unwrap();
        registry
            .register_metric(&metric, |target, prediction| prediction - target)
            .unwrap();

        assert_eq!(registry.resolve_loss(&loss).unwrap()(2.0, 5.5), 3.5);
        assert_eq!(registry.resolve_metric(&metric).unwrap()(2.0, 5.5), 3.5);
        assert_eq!(registry.len(), 2);
    }

    fn generated_profiles_fixture() -> Value {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../tests/parity/expected/capability_profiles.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("generated profile fixture {path:?}: {error}"));
        serde_json::from_str(&text).expect("fixture is valid JSON")
    }

    fn profile<'a>(profiles: &'a Value, id: &str) -> &'a Value {
        profiles["profiles"]
            .as_array()
            .expect("profiles array")
            .iter()
            .find(|item| item["id"] == id)
            .unwrap_or_else(|| panic!("profile {id} is declared"))
    }

    const SURFACES: [&str; 4] = ["python", "javascript_wasm", "rust", "matlab_octave"];
    const OPERATIONS: [&str; 12] = [
        "compile",
        "fit",
        "predict",
        "import",
        "export",
        "produce",
        "inspect",
        "calibrate",
        "retrain",
        "read",
        "write",
        "update",
    ];
    const METHODS_PACKAGE: &str = "native-methods-package";
    const CANONICAL: &str = "native-n4a-canonical";
    const STORAGE: &str = "n4a-container";
    const ONNX_LINEAR: &str = "onnx-linear-regression";
    const PACKAGE_SURFACES: [&str; 3] = ["python", "javascript_wasm", "rust"];

    fn expected_surfaces(profile_id: &str) -> &'static [&'static str] {
        if matches!(profile_id, METHODS_PACKAGE | ONNX_LINEAR) {
            &PACKAGE_SURFACES
        } else {
            &SURFACES
        }
    }

    /// Exact operation declaration; statuses follow `SURFACES` order.
    fn expected_statuses(profile_id: &str, operation: &str) -> [&'static str; 4] {
        const S: &str = "supported";
        const U: &str = "unsupported";
        match (profile_id, operation) {
            (ONNX_LINEAR, "write" | "inspect") => [S, S, S, U],
            (ONNX_LINEAR, "predict") => [S, S, U, U],
            (ONNX_LINEAR, _) => [U, U, U, U],
            // Owner-neutral storage executes nothing: only inspect, read, write and update exist.
            (STORAGE, "inspect" | "read" | "write" | "update") => [S, S, S, S],
            (STORAGE, _) => [U, U, U, U],
            // Canonical V1 `.n4a`: only its own actions are declared; calibration is Rust-only.
            (CANONICAL, "compile" | "fit" | "import" | "export" | "read" | "write" | "update") => {
                [U, U, U, U]
            }
            (CANONICAL, "predict" | "produce" | "inspect" | "retrain") => [S, S, S, S],
            (CANONICAL, "calibrate") => [U, U, S, U],
            // Methods Package V2/V3 in the neutral Core V1 container: import, export and predict on
            // Python, JavaScript/WASM and Rust; MATLAB/Octave declares no entrypoint here.
            (METHODS_PACKAGE, "import" | "export" | "predict") => [S, S, S, U],
            (METHODS_PACKAGE, _) => [U, U, U, U],
            // The envelope and Archive V2 profiles declare the canonical and storage actions unsupported.
            (_, "produce" | "inspect" | "calibrate" | "retrain" | "read" | "write" | "update") => {
                [U, U, U, U]
            }
            ("native-workflow", "compile") => [U, U, S, U],
            ("native-conformal", "compile") => [U, U, U, U],
            (_, "import") | (_, "export") => [S, S, U, S],
            (_, "fit") | (_, "predict") => [S, S, S, S],
            other => panic!("unexpected profile/operation {other:?}"),
        }
    }

    #[test]
    fn execution_profiles_equal_the_generated_owner_fixture() {
        let profiles = execution_profiles();
        assert_eq!(profiles, generated_profiles_fixture());
        assert_eq!(profiles["schema"], "nirs4all-core.execution-profiles.v1");
        assert_eq!(profiles["version"], 1);
        assert_eq!(profiles["runtime_surfaces"], serde_json::json!(SURFACES));
        assert_eq!(
            profiles["runtime_surfaces"],
            serde_json::json!(RUNTIME_SURFACES)
        );

        let manifest = capability_manifest();
        let mut keys: Vec<_> = manifest.as_object().unwrap().keys().cloned().collect();
        keys.sort();
        assert_eq!(
            keys,
            vec![
                "aggregate",
                "execution_profiles",
                "runtime_surfaces",
                "schema"
            ]
        );
        assert_eq!(manifest["schema"], "nirs4all-core.capabilities.v1");
        assert_eq!(
            manifest["runtime_surfaces"],
            serde_json::json!(RUNTIME_SURFACES)
        );
        assert_eq!(manifest["execution_profiles"], profiles);
    }

    #[test]
    fn execution_profiles_are_independent_copies() {
        let mut first = execution_profiles();
        first["profiles"][0]["operations"]["fit"]["rust"]["status"] =
            Value::String("unsupported".into());
        first["profiles"][1]["content_types"][0]["schema"] = Value::String("mutated".into());
        first.as_object_mut().unwrap().remove("external_federation");
        assert_eq!(execution_profiles(), generated_profiles_fixture());
    }

    #[test]
    fn exactly_the_native_profiles_are_supported_with_exact_operations() {
        let profiles = execution_profiles();
        let ids: Vec<&str> = profiles["profiles"]
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["id"].as_str().unwrap())
            .collect();
        assert_eq!(
            ids,
            vec![
                "native-workflow",
                "native-conformal",
                METHODS_PACKAGE,
                CANONICAL,
                STORAGE,
                ONNX_LINEAR
            ]
        );

        for id in &ids {
            let profile = profile(&profiles, id);
            assert_eq!(profile["version"], 1);
            assert_eq!(
                profile["surfaces"],
                serde_json::json!(expected_surfaces(id))
            );
            let operations = profile["operations"].as_object().unwrap();
            assert_eq!(operations.keys().collect::<Vec<_>>(), OPERATIONS.to_vec());
            for operation in OPERATIONS {
                let cells = operations[operation].as_object().unwrap();
                assert_eq!(cells.keys().collect::<Vec<_>>(), SURFACES.to_vec());
                let statuses: Vec<&str> = SURFACES
                    .iter()
                    .map(|surface| cells[*surface]["status"].as_str().unwrap())
                    .collect();
                assert_eq!(
                    statuses,
                    expected_statuses(id, operation),
                    "{id}.{operation}"
                );
                for surface in SURFACES {
                    let cell = &cells[surface];
                    if cell["status"] == "unsupported" {
                        assert!(!cell["reason"].as_str().unwrap().is_empty());
                        assert!(cell.get("entrypoints").is_none());
                    } else {
                        assert!(!cell["entrypoints"].as_array().unwrap().is_empty());
                        assert!(cell.get("reason").is_none());
                    }
                }
            }
        }

        for id in &ids {
            let requirements = profile(&profiles, id)["runtime_requirements"]
                .as_object()
                .unwrap();
            // The Methods Package profile declares no MATLAB/Octave entrypoint, hence no requirement.
            let expected_requirements = expected_surfaces(id).to_vec();
            assert_eq!(
                requirements.keys().collect::<Vec<_>>(),
                expected_requirements
            );
            let rust = requirements["rust"].to_string();
            assert!(rust.contains("no CLI"), "{rust}");
            let browser = requirements["javascript_wasm"].to_string();
            assert!(
                browser.contains("WASM builds")
                    && browser.contains("no native library path and no CLI")
            );
        }
        assert_eq!(
            profile(&profiles, "native-workflow")["content_types"],
            serde_json::json!([{
                "schema": "nirs4all.native-pipeline.v1",
                "owner": "nirs4all-core",
                "carried_in": "native pipeline JSON envelope"
            }])
        );
        assert_eq!(
            profile(&profiles, "native-conformal")["content_types"],
            serde_json::json!([{
                "schema": "nirs4all.calibrated.v1",
                "owner": "nirs4all-core",
                "carried_in": "Core calibration wrapper JSON, only on the content_routes that name this schema: the Rust calibrate_archive return value, the CLI fit/load responses and the MATLAB struct. The JS/WASM host object and the Python host object carry no schema id; import/export transfer the native DAG Package V2 (scientific package schema2) carried in the owner-neutral Core V1 container (physical schema1) via native-methods-package@1"
            }])
        );

        assert_eq!(
            profile(&profiles, CANONICAL)["content_types"],
            serde_json::json!([
                {
                    "schema": "nirs4all.n4a.container.v1",
                    "owner": "nirs4all-core",
                    "carried_in": "raw canonical n4a archive bytes (physical profile zip-stored.v1); the owner artifacts and metadata inside stay authoritative and hosts never re-encode them"
                },
                {
                    "schema": "nirs4all.dataset.v1",
                    "owner": "nirs4all-io",
                    "carried_in": "the exact IO dataset record JSON bytes passed unchanged to produce, retrain and predict; only this JSON record route is described here, not general ingestion"
                }
            ])
        );
        assert_eq!(
            profile(&profiles, METHODS_PACKAGE)["content_types"]
                .as_array()
                .unwrap()
                .iter()
                .map(|item| item["schema"].as_str().unwrap())
                .collect::<Vec<_>>(),
            vec![
                "dagml.portable_predictor_package",
                "dagml.portable_refit_package"
            ]
        );
        assert!(profile(&profiles, METHODS_PACKAGE)["content_routes"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(profile(&profiles, CANONICAL)["content_routes"]
            .as_array()
            .unwrap()
            .is_empty());
        assert!(profile(&profiles, STORAGE)["content_routes"]
            .as_array()
            .unwrap()
            .is_empty());
        let storage_limits = profile(&profiles, STORAGE)["limits"].to_string();
        assert!(
            storage_limits.contains("Readable never implies executable")
                && storage_limits.contains("not parity")
        );
        let routes = profile(&profiles, "native-conformal")["content_routes"]
            .as_array()
            .unwrap();
        assert_eq!(routes.len(), 21);
        assert!(profile(&profiles, "native-workflow")["content_routes"]
            .as_array()
            .unwrap()
            .is_empty());
        for route in routes {
            if route["surface"] == "javascript_wasm" || route["route"] == "archive_transfer" {
                assert!(route.get("schema").is_none(), "{route}");
            }
        }
        let text = capability_manifest().to_string();
        for retired in [
            "legacy",
            "wasm-methods-extension",
            "portable_pipeline",
            "runtime_contract",
            "parity-validated",
            "conformal_store",
        ] {
            assert!(!text.contains(retired), "retired term {retired} reachable");
        }
    }

    #[test]
    fn rust_entrypoints_named_by_the_profiles_resolve_in_source() {
        let profiles = execution_profiles();
        let mut checked = 0;
        for profile in profiles["profiles"].as_array().unwrap() {
            for operation in OPERATIONS {
                let cell = &profile["operations"][operation]["rust"];
                if cell["status"] != "supported" {
                    continue;
                }
                for entry in cell["entrypoints"].as_array().unwrap() {
                    let source = entry["source"].as_str().unwrap();
                    assert!(
                        source.starts_with("bindings/rust/nirs4all/src/"),
                        "{source}"
                    );
                    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                        .join("../../..")
                        .join(source);
                    let text = std::fs::read_to_string(&path).unwrap();
                    let symbol = entry["symbol"].as_str().unwrap();
                    assert!(
                        text.contains(&format!("pub fn {symbol}")),
                        "{symbol} in {source}"
                    );
                    checked += 1;
                }
            }
        }
        // workflow: compile, fit, predict; conformal: fit, predict; methods package: predict,
        // import, export; canonical: produce, inspect, predict, calibrate, retrain;
        // storage: inspect, read, write, update. ONNX linear: inspect and write.
        assert_eq!(checked, 19);
    }

    #[test]
    fn canonical_profile_declares_real_actions_without_aliases() {
        let profiles = execution_profiles();
        let canonical = profile(&profiles, CANONICAL);
        let mut symbols = Vec::new();
        for operation in OPERATIONS {
            let cell = &canonical["operations"][operation]["rust"];
            if cell["status"] == "supported" {
                for entry in cell["entrypoints"].as_array().unwrap() {
                    symbols.push((operation, entry["symbol"].as_str().unwrap().to_string()));
                }
            }
        }
        assert_eq!(
            symbols,
            vec![
                ("predict", "predict_n4a_native".to_string()),
                ("produce", "produce_n4a_native".to_string()),
                ("inspect", "inspect_n4a_view_json".to_string()),
                ("calibrate", "calibrate_n4a_native".to_string()),
                ("retrain", "retrain_n4a_native".to_string()),
            ]
        );
        // Source support is not qualification; the profile says so itself.
        let limits = canonical["limits"].to_string();
        assert!(
            limits.contains("not parity") && limits.contains("Inspect is not executable admission")
        );
        for other in ["native-workflow", "native-conformal", METHODS_PACKAGE] {
            for operation in ["produce", "inspect", "calibrate", "retrain"] {
                assert!(
                    profile(&profiles, other)["operations"][operation]
                        .as_object()
                        .unwrap()
                        .values()
                        .all(|cell| cell["status"] == "unsupported"),
                    "{other}.{operation}"
                );
            }
        }
    }

    #[test]
    fn r_is_federated_externally_and_never_a_core_runtime_surface() {
        let profiles = execution_profiles();
        assert!(!RUNTIME_SURFACES.contains(&"r"));
        assert!(!profiles["runtime_surfaces"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item == "r"));
        let federation = profiles["external_federation"].as_array().unwrap();
        assert_eq!(federation.len(), 1);
        assert_eq!(federation[0]["surface"], "r");
        assert_eq!(federation[0]["core_runtime_surface"], false);
        assert_eq!(federation[0]["status"], "externally-federated");
        assert_eq!(
            federation[0]["profiles"],
            serde_json::json!([
                "native-workflow",
                "native-conformal",
                METHODS_PACKAGE,
                CANONICAL,
                STORAGE
            ])
        );
    }

    #[test]
    fn json_and_yaml_pipeline_fixtures_use_same_nirs4all_syntax() {
        let json = include_str!("../tests/parity/fixtures/portable_methods_pipeline.json");
        let yaml = include_str!("../tests/parity/fixtures/portable_methods_pipeline.yaml");
        let json_pipeline = load_pipeline_definition_str(json).unwrap();
        let yaml_pipeline = load_pipeline_definition_str(yaml).unwrap();

        assert_eq!(json_pipeline, yaml_pipeline);
        assert_eq!(
            portable_class_names(&json_pipeline),
            vec![
                "nirs4all.operators.splitters.KennardStoneSplitter",
                "nirs4all.operators.transforms.StandardNormalVariate",
                "nirs4all.operators.transforms.SavitzkyGolay",
                "sklearn.cross_decomposition.PLSRegression",
            ]
        );
        assert_eq!(
            json_pipeline["pipeline"][3]["_range_"],
            serde_json::json!([2, 11, 2])
        );
    }

    #[test]
    fn savgol_default_polyorder_matches_full_python_nirs4all() {
        let definition = serde_json::json!({
            "pipeline": [
                {
                    "class": "nirs4all.operators.transforms.SavitzkyGolay",
                    "params": { "window_length": 11 }
                },
                {
                    "model": {
                        "class": "sklearn.cross_decomposition.PLSRegression",
                        "params": { "n_components": 2 }
                    }
                }
            ]
        });
        let plan = parse_execution_plan(&definition).unwrap();

        assert_eq!(
            plan.preprocessing,
            vec![PortablePreprocessing::SavitzkyGolay(SavitzkyGolayParams {
                window_length: 11,
                polyorder: 3,
                deriv: 0,
                mode: 4,
                cval: 0.0,
            })]
        );
    }

    #[test]
    fn savgol_owner_ids_have_the_methods_defaults() {
        let modes = ["mirror", "constant", "nearest", "wrap", "interp"];
        let completed = |class: &str| {
            let definition = serde_json::json!([
                { "class": class },
                { "model": { "class": "n4m.PLS", "params": { "n_components": 2 } } }
            ]);
            match &parse_execution_plan(&definition).unwrap().preprocessing[..] {
                [PortablePreprocessing::SavitzkyGolay(p)] => {
                    (p.window_length, p.polyorder, modes[p.mode as usize])
                }
                other => panic!("{class}: {other:?}"),
            }
        };
        for class in [
            "n4m.SavitzkyGolay",
            "preprocessing.savgol",
            "preprocessing.derivatives.savitzky_golay",
            "n4m:preprocessing.derivatives.savitzky_golay",
        ] {
            assert_eq!(completed(class), (5, 2, "mirror"), "{class}");
        }
        for class in [
            "nirs4all.operators.transforms.SavitzkyGolay",
            "nirs4all.operators.transforms.nirs.SavitzkyGolay",
        ] {
            assert_eq!(completed(class), (11, 3, "interp"), "{class}");
        }
    }

    #[test]
    fn savgol_mode_and_cval_are_preserved() {
        let definition = serde_json::json!({
            "pipeline": [
                {
                    "class": "nirs4all.operators.transforms.SavitzkyGolay",
                    "params": { "window_length": 11, "mode": "constant", "cval": 7.25 }
                },
                {
                    "model": {
                        "class": "sklearn.cross_decomposition.PLSRegression",
                        "params": { "n_components": 2 }
                    }
                }
            ]
        });
        let plan = parse_execution_plan(&definition).unwrap();

        assert_eq!(
            plan.preprocessing,
            vec![PortablePreprocessing::SavitzkyGolay(SavitzkyGolayParams {
                window_length: 11,
                polyorder: 3,
                deriv: 0,
                mode: 1,
                cval: 7.25,
            })]
        );
    }

    #[test]
    fn execution_plan_rejects_lossy_operator_parameter_coercions() {
        let definition = serde_json::json!({
            "pipeline": [
                {
                    "class": "nirs4all.operators.transforms.SavitzkyGolay",
                    "params": { "window_length": 10.5 }
                },
                {
                    "model": {
                        "class": "sklearn.cross_decomposition.PLSRegression",
                        "params": { "n_components": 2 }
                    }
                }
            ]
        });
        assert!(parse_execution_plan(&definition)
            .unwrap_err()
            .contains("$.pipeline[0].params.window_length: integer in 3..i32::MAX required"));

        let definition = serde_json::json!({
            "pipeline": [
                {
                    "model": {
                        "class": "sklearn.cross_decomposition.PLSRegression",
                        "params": { "n_components": 1.5 }
                    }
                }
            ]
        });
        assert!(parse_execution_plan(&definition)
            .unwrap_err()
            .contains("$.pipeline[0].model.params.n_components: integer in 1..i32::MAX required"));

        let definition = serde_json::json!({
            "pipeline": [
                {
                    "model": { "class": "sklearn.cross_decomposition.PLSRegression" },
                    "param": "n_components",
                    "_range_": [0, 4, 2]
                }
            ]
        });
        assert!(parse_execution_plan(&definition)
            .unwrap_err()
            .contains("$.pipeline[0]: integer in 1..i32::MAX required"));

        let definition = serde_json::json!({
            "pipeline": [
                {
                    "model": { "class": "sklearn.cross_decomposition.PLSRegression" },
                    "param": "n_components",
                    "_range_": [4, 2, 1]
                }
            ]
        });
        assert!(parse_execution_plan(&definition)
            .unwrap_err()
            .contains("$.pipeline[0]: range start exceeds stop"));
    }

    fn rust_loss_reference() -> dag_ml::LossReference {
        let spec = dag_ml::LossSpec::new(
            "example.loss.absolute@1",
            dag_ml::SemanticSpecKind::Custom,
            BTreeSet::from([dag_ml::LearningTaskKind::Regression]),
            BTreeSet::from([dag_ml::PredictionKind::RegressionPoint]),
            dag_ml::LossReduction::Mean,
            BTreeSet::from([
                dag_ml::CriterionInput::Target,
                dag_ml::CriterionInput::Prediction,
            ]),
            BTreeSet::new(),
            serde_json::json!({}),
        )
        .unwrap();
        let implementation = dag_ml::ImplementationDescriptor::new(
            dag_ml::ImplementationSemanticKind::Loss,
            &spec.loss_id,
            &spec.spec_fingerprint,
            "provider:rust-local",
            "binding:rust",
            "1.0.0",
            "2".repeat(64),
            BTreeSet::new(),
            BTreeSet::new(),
            BTreeSet::from([dag_ml::ImplementationCapability::Deterministic]),
            dag_ml::PortabilityClass::HostLocal,
            dag_ml::ReplayabilityClass::RegistryRequired,
            Some("loss:nirs4all-core:rust:absolute".to_string()),
        )
        .unwrap();
        dag_ml::LossReference {
            spec,
            implementation,
        }
    }

    fn rust_metric_reference() -> dag_ml::MetricReference {
        let spec = dag_ml::MetricSpec::new(
            "example.metric.bias@1",
            dag_ml::SemanticSpecKind::Custom,
            BTreeSet::from([dag_ml::LearningTaskKind::Regression]),
            BTreeSet::from([dag_ml::PredictionKind::RegressionPoint]),
            dag_ml::MetricObjective::Minimize,
            BTreeSet::from([dag_ml::PredictionLevel::Sample]),
            dag_ml::MetricDecomposition::Global,
            dag_ml::MetricReduction::Global,
            BTreeSet::from([
                dag_ml::CriterionInput::Target,
                dag_ml::CriterionInput::Prediction,
            ]),
            BTreeSet::new(),
            serde_json::json!({}),
        )
        .unwrap();
        let implementation = dag_ml::ImplementationDescriptor::new(
            dag_ml::ImplementationSemanticKind::Metric,
            &spec.metric_id,
            &spec.spec_fingerprint,
            "provider:rust-local",
            "binding:rust",
            "1.0.0",
            "3".repeat(64),
            BTreeSet::new(),
            BTreeSet::new(),
            BTreeSet::from([dag_ml::ImplementationCapability::Deterministic]),
            dag_ml::PortabilityClass::HostLocal,
            dag_ml::ReplayabilityClass::RegistryRequired,
            Some("metric:nirs4all-core:rust:bias".to_string()),
        )
        .unwrap();
        dag_ml::MetricReference {
            spec,
            implementation,
        }
    }

    #[test]
    fn all_shared_parity_fixtures_keep_json_and_yaml_in_lockstep() {
        let fixtures = [
            (
                include_str!("../tests/parity/fixtures/portable_kennard_stone_snv_pls.json"),
                include_str!("../tests/parity/fixtures/portable_kennard_stone_snv_pls.yaml"),
            ),
            (
                include_str!("../tests/parity/fixtures/portable_methods_pipeline.json"),
                include_str!("../tests/parity/fixtures/portable_methods_pipeline.yaml"),
            ),
            (
                include_str!("../tests/parity/fixtures/portable_savgol_pls.json"),
                include_str!("../tests/parity/fixtures/portable_savgol_pls.yaml"),
            ),
            (
                include_str!("../tests/parity/fixtures/portable_snv_pls.json"),
                include_str!("../tests/parity/fixtures/portable_snv_pls.yaml"),
            ),
        ];

        for (json, yaml) in fixtures {
            let json_pipeline = load_pipeline_definition_str(json).unwrap();
            let yaml_pipeline = load_pipeline_definition_str(yaml).unwrap();
            assert_eq!(json_pipeline, yaml_pipeline);
            assert!(!portable_class_names(&json_pipeline).is_empty());
        }
    }

    #[test]
    fn steps_alias_and_direct_arrays_match_nirs4all_loader_surface() {
        let json = include_str!("../tests/parity/fixtures/portable_methods_pipeline.json");
        let definition = load_pipeline_definition_str(json).unwrap();

        let from_steps = load_pipeline_definition_str(
            &serde_json::json!({ "steps": definition["pipeline"].clone() }).to_string(),
        )
        .unwrap();
        let from_list = load_pipeline_definition_str(&definition["pipeline"].to_string()).unwrap();

        assert_eq!(from_steps["pipeline"], definition["pipeline"]);
        assert_eq!(from_list["pipeline"], definition["pipeline"]);
    }

    #[test]
    fn rust_binding_execution_matches_full_python_nirs4all_oracle() {
        let library_path = std::env::var("NIRS4ALL_METHODS_LIB");
        let library_path = match library_path {
            Ok(path) => path,
            Err(error) => {
                if std::env::var("NIRS4ALL_CORE_REQUIRE_METHODS_PARITY").as_deref() == Ok("1") {
                    panic!("strict Rust parity requires NIRS4ALL_METHODS_LIB: {error}");
                }
                eprintln!("skipping Rust execution parity: NIRS4ALL_METHODS_LIB is not set");
                return;
            }
        };

        let oracle: Value = serde_json::from_str(include_str!(
            "../tests/parity/expected/portable_python_oracle.json"
        ))
        .unwrap();
        let dataset = PortableDataset::from_json_value(&oracle["dataset"]).unwrap();
        let cases = oracle["cases"].as_array().unwrap();
        let tolerances = &oracle["metadata"]["tolerances"];
        let target_tol = tolerances["targets_abs"].as_f64().unwrap();
        let rmse_tol = tolerances["rmse_abs"].as_f64().unwrap();
        let prediction_tol = tolerances["predictions_abs"].as_f64().unwrap();

        assert!(cases.len() >= 4);
        let additional: Vec<Value> = serde_json::from_str(include_str!(
            "../tests/parity/expected/portable_split_order.json"
        ))
        .unwrap();
        assert_eq!(additional.len(), 3);
        for expected in cases.iter().chain(&additional) {
            let name = expected["name"].as_str().unwrap();
            let fixture =
                fixture_for_name(name).unwrap_or_else(|| panic!("missing fixture {name}"));
            let reordered;
            let source = if let Some(position) = expected["prefix_length"].as_u64() {
                let mut definition = load_pipeline_definition_str(fixture).unwrap();
                let steps = definition["pipeline"].as_array_mut().unwrap();
                let splitter = steps.remove(0);
                steps.insert(position as usize, splitter);
                reordered = definition.to_string();
                &reordered
            } else {
                fixture
            };
            let actual =
                run_portable_pipeline_with_library(source, &dataset, &library_path).unwrap();
            let plan = parse_execution_plan_str(source).unwrap();
            assert_eq!(actual.splitter, plan.splitter);
            assert_eq!(
                actual.splitter,
                (expected["split"]["kind"] == "KennardStone").then(|| PortableSplitter {
                    kind: "KennardStone".into(),
                    test_size: 0.3,
                    distance_prefix_length: expected["prefix_length"].as_u64().unwrap_or(0)
                        as usize,
                })
            );
            assert_eq!(
                actual.evaluation_scope(),
                if actual.split.kind == "all" {
                    "training"
                } else {
                    "selection_validation"
                }
            );

            assert_eq!(
                actual.split.kind,
                expected["split"]["kind"].as_str().unwrap()
            );
            assert_eq!(
                actual.split.train_indices,
                value_usize_vec(&expected["split"]["trainIndices"])
            );
            assert_eq!(
                actual.split.test_indices,
                value_usize_vec(&expected["split"]["testIndices"])
            );
            assert!(
                max_abs_diff(&actual.targets, &value_f64_vec(&expected["targets"])) <= target_tol,
                "{name}: target diff exceeded tolerance"
            );
            let expected_variants = expected["variants"].as_array().unwrap();
            assert_eq!(actual.variants.len(), expected_variants.len(), "{name}");
            for (actual_variant, expected_variant) in actual.variants.iter().zip(expected_variants)
            {
                assert_eq!(
                    actual_variant.n_components,
                    expected_variant["n_components"].as_i64().unwrap() as i32,
                    "{name}: component mismatch"
                );
                assert!(
                    (actual_variant.rmse - expected_variant["rmse"].as_f64().unwrap()).abs()
                        <= rmse_tol,
                    "{name}: RMSE diff for n_components={}",
                    actual_variant.n_components
                );
                assert!(
                    max_abs_diff(
                        &actual_variant.predictions,
                        &value_f64_vec(&expected_variant["predictions"])
                    ) <= prediction_tol,
                    "{name}: prediction diff for n_components={}",
                    actual_variant.n_components
                );
            }
            assert_eq!(
                actual.selected.n_components,
                expected["selected"]["n_components"].as_i64().unwrap() as i32,
                "{name}: selected component mismatch"
            );
        }
    }

    fn fixture_for_name(name: &str) -> Option<&'static str> {
        match name {
            "portable_kennard_stone_snv_pls" => Some(include_str!(
                "../tests/parity/fixtures/portable_kennard_stone_snv_pls.json"
            )),
            "portable_methods_pipeline" => Some(include_str!(
                "../tests/parity/fixtures/portable_methods_pipeline.json"
            )),
            "portable_savgol_pls" => Some(include_str!(
                "../tests/parity/fixtures/portable_savgol_pls.json"
            )),
            "portable_snv_pls" => Some(include_str!(
                "../tests/parity/fixtures/portable_snv_pls.json"
            )),
            _ => None,
        }
    }

    fn value_usize_vec(value: &Value) -> Vec<usize> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item.as_u64().unwrap() as usize)
            .collect()
    }

    fn value_f64_vec(value: &Value) -> Vec<f64> {
        value
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item.as_f64().unwrap())
            .collect()
    }

    fn max_abs_diff(actual: &[f64], expected: &[f64]) -> f64 {
        assert_eq!(actual.len(), expected.len());
        actual
            .iter()
            .zip(expected)
            .map(|(left, right)| (left - right).abs())
            .fold(0.0, f64::max)
    }
}

#[cfg(test)]
mod format3_qualification;
