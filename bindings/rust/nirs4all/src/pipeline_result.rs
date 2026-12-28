//! Rust results for portable predictors and fixed native operations.
use super::NativePipelineRecipe;
use dag_ml_core::{
    plan::SplitInvocation, runtime::AugmentationMix, FoldId, Phase, PortablePredictorPackage,
    ProcedureOutput, SampleId, StatesBeside, TrainingOutcome,
};
use serde::Serialize;

#[derive(Serialize)]
pub struct PipelineConfig {
    pub source_id: String,
    pub pipeline: NativePipelineRecipe,
}

/// Only a scored training result carries a DAG portable predictor package.
/// A PLAN-only request returns the materialized split and no data blocks.
#[derive(Serialize)]
#[serde(tag = "schema")]
pub enum NativePipelineRun {
    #[serde(rename = "nirs4all.native-pipeline.v1")]
    Predictor {
        schema_version: u32,
        config: PipelineConfig,
        #[serde(serialize_with = "crate::run_states::serialize_part")]
        training_outcome: Box<TrainingOutcome>,
        #[serde(serialize_with = "crate::run_states::serialize_part")]
        package: Box<PortablePredictorPackage>,
        /// The fitted states of both, by their SHA-256.
        #[serde(serialize_with = "crate::run_states::serialize_states")]
        states: StatesBeside,
    },
    #[serde(rename = "nirs4all.native-operation.v1")]
    Operation {
        schema_version: u32,
        config: PipelineConfig,
        split: Option<Box<SplitInvocation>>,
        blocks: Vec<OperationBlock>,
    },
}

#[derive(Serialize)]
pub struct OperationRows {
    pub sample_ids: Vec<SampleId>,
    pub values: Vec<Vec<f64>>,
}

#[derive(Serialize)]
pub struct TrainingMask {
    pub sample_ids: Vec<SampleId>,
    pub keep: Vec<bool>,
}

/// The appended suffix is in parent order. Mixing identifies the second
/// parent and the primary weight for each generated observation.
#[derive(Serialize)]
pub struct GeneratedRows {
    pub parents: Vec<SampleId>,
    pub mixing: Option<Vec<AugmentationMix>>,
    pub targets: Option<Vec<Vec<f64>>>,
    pub target_names: Vec<String>,
    pub observed: Option<Vec<Vec<bool>>>,
}

#[derive(Serialize)]
#[serde(untagged)]
pub enum OperationBlock {
    Data {
        phase: Phase,
        fold_id: Option<FoldId>,
        #[serde(flatten)]
        training: OperationRows,
        feature_ids: Option<Vec<String>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        coordinates: Option<Vec<f64>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        unit: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        held_out: Option<OperationRows>,
        #[serde(skip_serializing_if = "Option::is_none")]
        validation: Option<OperationRows>,
        #[serde(skip_serializing_if = "Option::is_none")]
        mask: Option<TrainingMask>,
        #[serde(flatten)]
        generated: Option<Box<GeneratedRows>>,
    },
    Prediction {
        phase: Phase,
        fold_id: Option<FoldId>,
        #[serde(flatten)]
        prediction: OperationRows,
        prediction_names: Vec<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        classes: Option<Vec<f64>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        probabilities: Option<Vec<Vec<f64>>>,
        /// Methods role-pipeline state for target-free application.
        #[serde(skip_serializing_if = "Option::is_none")]
        fitted: Option<serde_json::Value>,
    },
    Procedure {
        phase: Phase,
        sample_ids: Vec<SampleId>,
        outputs: Vec<ProcedureOutput>,
    },
}
