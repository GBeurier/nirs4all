//! The model of a recipe run, checked and opened once, that predicts any number of batches.
use super::dsl_cut_target::{CUT_POINTS, CUT_TARGETS};
use super::dsl_sources::NewRows;
use super::*;
use crate::methods::{
    configure_methods_runtime_for_source, MethodsCohort, MethodsPredictor, MethodsRuntime,
};
use crate::native_methods_replay::{matrix_cohort, MatrixRows};
use dag_ml_core::{PredictorAnswer, RunId, TrainingReplayOutcome};

/// A stored model whose record was validated, and whose fitted states are loaded.
pub(crate) struct FittedPipeline(MethodsPredictor);

impl FittedPipeline {
    /// Open the record `model` of a run.
    pub(crate) fn open(model: &Value, library: &Path, run_id: &str) -> Result<Self, String> {
        // Methods is loaded once in a process, so the library of the user comes first.
        let runtime = configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
        Self::with_runtime(validate_pipeline(model)?, runtime, run_id)
    }

    /// Open the pipeline of an archive.
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn of_package(
        package: PortablePredictorPackage,
        library: &Path,
        run_id: &str,
    ) -> Result<Self, String> {
        let runtime = configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
        Self::with_runtime(package, runtime, run_id)
    }

    fn with_runtime(
        package: PortablePredictorPackage,
        runtime: MethodsRuntime,
        run_id: &str,
    ) -> Result<Self, String> {
        MethodsPredictor::open(package, runtime, &run(run_id)?)
            .map(Self)
            .map_err(replay_error)
    }

    pub(crate) fn package(&self) -> &PortablePredictorPackage {
        self.0.package()
    }

    pub(crate) fn reads_labels(&self) -> bool {
        self.0.labelled
    }

    pub(crate) fn predict(
        &mut self,
        rows: NewRows,
        run_id: &str,
        masked: Option<&str>,
    ) -> Result<PredictorAnswer, String> {
        let cohort = self.cohort(rows, run_id, false)?;
        self.0
            .predict(cohort, run(run_id)?, masked)
            .map_err(replay_error)
    }

    /// The prediction as a signed record, for a caller that keeps it.
    pub(crate) fn replay(
        &mut self,
        mut rows: NewRows,
        run_id: &str,
    ) -> Result<TrainingReplayOutcome, String> {
        let warnings = std::mem::take(&mut rows.warnings);
        let cohort = self.cohort(rows, run_id, true)?;
        let outcome_id = format!("outcome:{run_id}");
        self.0
            .replay(cohort, run(run_id)?, outcome_id, warnings, BTreeMap::new())
            .map_err(replay_error)
    }

    /// The answer that a host reads: the predictions with their lineage and warnings, the
    /// training of the model, and the names of the classes.
    pub(crate) fn answer(&mut self, mut rows: NewRows, run_id: &str) -> Result<Value, String> {
        let mut warnings = std::mem::take(&mut rows.warnings);
        warnings.extend(self.0.warnings().iter().cloned());
        let predicted = self.predict(rows, run_id, None)?;
        let mut answer = serde_json::json!({
            "phase": dag_ml_core::Phase::Predict,
            "run_id": run_id,
            "source_training_outcome": self.package().training_outcome,
            "outputs": predicted.outputs,
            "lineage": predicted.lineage,
            "warnings": warnings,
        });
        if !predicted.conformal_intervals.is_empty() {
            answer["conformal_intervals"] = serde_json::json!(predicted.conformal_intervals);
        }
        if !predicted.classification_probabilities.is_empty() {
            answer["classification_probabilities"] =
                serde_json::json!(predicted.classification_probabilities);
        }
        let blocks = predicted.outputs.iter().flat_map(|o| &o.predictions);
        let sample_ids = blocks.flat_map(|block| &block.sample_ids);
        let sample_ids: Vec<_> = sample_ids.map(ToString::to_string).collect();
        let labels = &self.package().output_bindings[0].class_labels;
        let names = class_names(&answer, &sample_ids, labels)?;
        answer.as_object_mut().unwrap().extend(names);
        for key in [CUT_POINTS, CUT_TARGETS, UNNAMED_TARGETS] {
            if let Some(value) = self.package().template.campaign.metadata.get(key) {
                answer[key] = value.clone();
            }
        }
        Ok(answer)
    }

    /// `rows` under the data requirements of the model.
    fn cohort(&self, rows: NewRows, run_id: &str, recorded: bool) -> Result<MethodsCohort, String> {
        let mut metadata = rows.metadata;
        if !metadata.is_null() {
            use nirs4all_io_core::public_dataset::{metadata_text, validate_metadata};
            validate_metadata(&metadata, rows.sample_ids.len())?;
            // Groups are texts, as in the training.
            let columns = metadata.as_object_mut().into_iter().flatten();
            for cell in columns
                .filter_map(|(_, cells)| cells.as_array_mut())
                .flatten()
            {
                *cell = serde_json::json!(metadata_text(cell));
            }
        }
        let names = &self.package().template.campaign.metadata;
        let names = names.get("native_pipeline_target_names").cloned();
        let target_names = names.map(serde_json::from_value).transpose();
        let rows = MatrixRows {
            sample_ids: rows.sample_ids,
            units: rows.units,
            groups: rows.groups,
            x: rows.x,
            metadata: Some(&metadata).filter(|metadata| !metadata.is_null()),
            target_names: target_names.map_err(|e| e.to_string())?,
            request_id: format!("predict:{run_id}"),
            recorded,
            numbered_rows: rows.numbered_rows,
        };
        matrix_cohort(self.package(), rows, true).map_err(|e| e.to_string())
    }
}

fn run(run_id: &str) -> Result<RunId, String> {
    RunId::new(run_id).map_err(|e| e.to_string())
}

fn replay_error(error: dag_ml_core::DagMlError) -> String {
    format!("DAG-ML Methods replay failed: {error}")
}
