//! Rust surface for the nirs4all-core aggregate distribution.
//!
//! This crate intentionally starts as a registry and namespace layer. Runtime
//! functionality must delegate to the owning upstream crates.

use serde_json::Value;

mod archive_codec;
pub mod archive_command;
pub mod charts;
mod clock;
pub mod conformal;
pub mod conformal_rows;
pub mod dataset_read;
pub mod diagnostics;
mod durability;
pub mod generation;
mod package_training;
pub use n4a_owner_portable::io_package_provider::DatasetPackageMethodsProvider;
pub use nirs4all_io_dagml::DatasetPackage;
pub mod n4a_owner_native;
pub use n4a_owner_native::{
    predict_n4a_model, retrain_n4a_native, ModelPrediction, NativeActionError, NativeActionReceipt,
    NativeActionRequest, NativeRetrainRequest, NativeRetrained, NativeRuntime, RetrainMode,
};
mod methods_library;
pub mod n4a;
pub mod n4a_file;
#[cfg(feature = "onnx-linear")]
mod n4a_onnx;
#[cfg(feature = "onnx-linear")]
pub mod n4a_onnx_linear;
#[cfg(feature = "onnx-linear")]
pub mod n4a_onnx_neural;
#[cfg(all(feature = "onnx-runtime", not(target_arch = "wasm32")))]
pub mod n4a_onnx_neural_runtime;
pub mod n4a_owner;
pub mod n4a_owner_portable;
pub mod n4a_physical;
mod n4m_roles;
pub mod native_pipeline_contract;
#[cfg(not(target_arch = "wasm32"))]
pub mod native_workspace;
pub mod pipeline_robustness;
pub mod pipeline_uncertainty;
pub mod pipeline_workflow;
pub mod procedure_charts;
#[cfg(all(target_os = "linux", target_endian = "little"))]
pub mod sealed_signal;
pub use procedure_charts::{
    open_procedure_chart_results, replay_procedure_charts, reproduce_procedure_chart_results,
    run_procedure_charts, seal_procedure_chart_results, validate_procedure_chart_record,
    ProcedureChartArchive, ProcedureChartError, ProcedureChartInput, ProcedureChartRecipe,
    ProcedureChartRun, ProcedureChartSource, EFFECTIVE_INPUT_PROFILE,
};
mod publication;
pub mod read_run;
pub mod results;
mod results_read;
pub use archive_command::execute_archive_command as command;
#[cfg(not(target_arch = "wasm32"))]
pub use archive_command::project::{
    create_workspace, import_workspace, load_workspace_calibrated_result,
    load_workspace_robustness_report, open_workspace, robustness_page::rows as robustness_rows,
    save_workspace_calibrated_result, save_workspace_robustness_report,
};
pub use charts::{chart_json as chart, compare_preprocessings};
pub use conformal_rows::{apply_calibration, calibrate_predictions};
pub use dataset_read::{
    add_metadata, add_metadata_column, add_samples, add_targets, augment_samples, bands,
    dataset_summary, declare, get_tag, metadata, metadata_numeric, read_dataset as dataset,
    remove_tag, rows, set_folds, set_tag, signal_type, update_metadata, x, x_rows, y,
};
pub use diagnostics::diagnostics;
pub use generation::{
    expand_recipe_json as expand_recipe, generate_variants, generate_variants_json as generate,
    recipe_keywords_json as get_keyword_registry,
};
pub use n4a_owner_native::{recipe_archive as export, recipe_record as load_model};
pub use n4a_owner_portable::inspect_n4a;
#[cfg(not(target_arch = "wasm32"))]
pub use native_workspace::execute as workspace;
pub use pipeline_robustness::{change_spectra, robustness, robustness_report};
pub use pipeline_uncertainty::calibrate;
pub use pipeline_workflow::{
    dsl_cut_target::scoring_targets, dsl_sources::training_columns, explain, pipeline_columns,
    predict, retrain, run, trained_on, transform,
};
pub use read_run::final_model as model;
pub use results::{
    open_experiment_results as open_experiment, save_experiment_results as save_experiment,
};
pub use results_read::read_results as results;
mod run_options;
mod run_result;
pub mod run_states;
mod run_watch;
#[cfg(not(target_arch = "wasm32"))]
mod run_workspace;
pub mod runs;
#[cfg(test)]
mod test_fixture;
mod written_recipe;
pub use crate::methods::{MethodsRuntime, MethodsRuntimeIdentity, MethodsRuntimeLinkage};
pub use methods_library::{
    methods_runtime_attestation, MethodsError, MethodsRuntimeAttestation, METHODS_RUNTIME_LINKAGE,
};
pub use n4m_roles::{
    manifest_role_capabilities, n4m_role_capabilities, resolve_n4m_role, role_inputs, role_steps,
    CalibrationRetention, ClassLabel, ComponentScores, IntegerRowValues, N4mRolePipeline,
    OrderedDraws, RoleEnvelope, RolePredictions, RoleTarget, RowInputs, RowValues, Spectra,
    SpectraFitInputs, SpectralAxisBasis, SpectralAxisStep, TargetDomain, TransformedSpectra,
    N4M_TRAINED_PIPELINE_SCHEMA,
};
pub use publication::publish_directory_noreplace;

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

pub fn upstream(key: &str) -> Option<&'static Upstream> {
    UPSTREAMS.iter().find(|item| item.key == key)
}

mod pipeline_definition;
pub use pipeline_definition::{
    decode_definition, n4m_role_method_id, portable_class_names, N4M_ROLE_PREFIX,
};

/// The original document and the display view. Only execution admits a profile.
pub fn pipeline_document(input: &str) -> Result<(Value, Value), String> {
    pipeline_definition::read(input, |name| resolve_n4m_role(name).map(|_| ()))
}

pub fn load_pipeline_definition_str(input: &str) -> Result<Value, String> {
    pipeline_document(input).map(|(_, view)| view)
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
