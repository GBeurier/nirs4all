//! The model of a recipe run, checked and opened once, that predicts any number of batches.
use super::dsl_cut_target::{CUT_POINTS, CUT_TARGETS};
use super::dsl_pipeline::CLASS_VALUES;
use super::dsl_sources::NewRows;
use super::fold_answers::Answering;
use super::*;
use crate::methods::{configure_methods_runtime_for_source, MethodsCohort, MethodsPredictor};
use crate::methods_library::{matrix_cohort, MatrixRows};
use crate::trained::Trained;
#[cfg(test)]
use dag_ml_core::TrainingReplayOutcome;
use dag_ml_core::{PredictorAnswer, RunId};

/// A trained model whose fitted states are loaded.
pub(crate) struct FittedPipeline(MethodsPredictor, Answering);

impl FittedPipeline {
    /// Open the final model of a run.
    pub(crate) fn open(model: &Trained, library: &Path, run_id: &str) -> Result<Self, String> {
        Self::open_for(model, Some("refit"), library, run_id)
    }

    /// Open the models that answer for `predictor`, see [`Answering::of`].
    pub(crate) fn open_for(
        model: &Trained,
        predictor: Option<&str>,
        library: &Path,
        run_id: &str,
    ) -> Result<Self, String> {
        // Methods is loaded once in a process, so the library of the user comes first.
        let runtime = configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
        let package = model.package()?;
        let answering = Answering::of(package, predictor)?;
        // DAG-ML keeps its own package: the fitted states in it are shared.
        let package = PortablePredictorPackage::clone(package);
        let run = run(run_id)?;
        let opened = MethodsPredictor::open(package, runtime, &answering.folds, &run);
        opened
            .map(|opened| Self(opened, answering))
            .map_err(replay_error)
    }

    pub(crate) fn package(&self) -> &PortablePredictorPackage {
        self.0.package()
    }

    /// What the user has to know of the models that answer.
    pub(crate) fn warnings(&self) -> impl Iterator<Item = String> + '_ {
        self.0.warnings().iter().chain(&self.1.told).cloned()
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
        if !self.1.folds.is_empty() {
            let answers = self.0.predict_folds(cohort, run(run_id)?, &self.1.folds);
            return self
                .1
                .join(self.0.package(), answers.map_err(replay_error)?);
        }
        self.0
            .predict(cohort, run(run_id)?, masked)
            .map_err(replay_error)
    }

    /// The prediction as a signed record.
    #[cfg(test)]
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
        warnings.extend(self.warnings());
        let predicted = self.predict(rows, run_id, None)?;
        let mut answer = serde_json::json!({
            "phase": dag_ml_core::Phase::Predict,
            "run_id": run_id,
            "source_training_outcome": self.package().training_outcome,
            "outputs": predicted.outputs,
            "lineage": predicted.lineage,
            "warnings": warnings,
        });
        if let Some(predictor) = &self.1.predictor {
            answer["predictor"] = predictor.as_str().into();
        }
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
        let numbers = self.package().template.campaign.metadata.get(CLASS_VALUES);
        let names = class_names(&answer, &sample_ids, labels, numbers)?;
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
        let names = &self.package().template.campaign.metadata;
        let names = names.get("native_pipeline_target_names").cloned();
        let target_names = names.map(serde_json::from_value).transpose();
        let rows = MatrixRows {
            sample_ids: rows.sample_ids,
            units: rows.units,
            groups: rows.groups,
            x: rows.matrix,
            metadata: rows.metadata,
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
