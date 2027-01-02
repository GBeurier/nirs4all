//! A trained model as the process that trained it, or read its file, holds it. JSON appears when a
//! file is written or read, never between two functions.
use std::sync::Arc;

use dag_ml_core::cv_refit::REFIT_FAILURE;
use dag_ml_core::{NodeId, PortablePredictorPackage, StateBytes, TrainingOutcome, VariantId};
use serde_json::Value;

use crate::run_models::models_of;

/// One trained model. A clone shares it.
#[derive(Clone, Debug)]
pub struct Trained {
    /// The recipe as it was written, and how the run read its dataset: the same fields as in a file.
    pub config: Arc<Value>,
    /// How the training went. A file does not have it: it would name the samples of the training.
    pub outcome: Option<Arc<TrainingOutcome>>,
    /// What predicts new rows. None when nothing was refitted, or when the refit failed.
    pub fitted: Option<Fitted>,
    /// The fingerprint of its dataset, when only the results beside the model say it.
    pub dataset_id: Option<String>,
}

#[derive(Clone, Debug)]
pub enum Fitted {
    Package(Arc<PortablePredictorPackage>),
    /// The `.n4a` of a recipe that has no score.
    File(StateBytes),
}

impl Trained {
    /// The fitted model, or why there is none.
    pub(crate) fn package(&self) -> Result<&Arc<PortablePredictorPackage>, String> {
        match &self.fitted {
            Some(Fitted::Package(package)) => Ok(package),
            Some(Fitted::File(_)) => Err("a run with `prediction_names` has no score: it predicts, and `export` writes its model as a `.n4a` file for the other functions".into()),
            None => Err(self.not_refitted()),
        }
    }

    fn not_refitted(&self) -> String {
        let diagnostics = self.outcome.as_ref().map(|outcome| &outcome.diagnostics);
        let failure = diagnostics.and_then(|all| all.get(REFIT_FAILURE)?.as_str());
        match failure {
            Some(failure) => format!(
                "this run has no fitted model: its refit on all the training rows failed: \
                 {failure}. Its cross-validation is kept"
            ),
            None => "this run has no fitted model: its recipe has `refit: false`. Run the recipe \
                     with `refit: true` to predict with it or to save it"
                .into(),
        }
    }

    /// The name of the model that answers, a join or the base of a stack included. Empty when
    /// nothing is fitted.
    pub(crate) fn name(&self) -> String {
        let name = || {
            let package = self.package().ok()?;
            let node = &package.output_bindings.first()?.node_id;
            let graph = &package.template.graph;
            let own = graph.nodes.iter().filter(|one| one.id == *node);
            let models = models_of(graph, own.map(|one| &one.id), &Value::Null);
            Some(models.into_iter().next()?.model.name)
        };
        name().unwrap_or_default()
    }

    /// The same model with the answer of its model `node`, for new rows and in its file.
    pub(crate) fn with_output(&self, node: &NodeId) -> Result<Self, String> {
        let package = self.package()?.with_output(node);
        let package = package.map_err(|error| error.to_string())?;
        Ok(Self {
            fitted: Some(Fitted::Package(Arc::new(package))),
            ..self.clone()
        })
    }

    /// The variant and the node that the training refitted.
    pub(crate) fn place(&self) -> Option<(&VariantId, &NodeId)> {
        let outcome = self.outcome.as_ref()?;
        let node = &outcome.outputs.first()?.binding.node_id;
        Some((&outcome.selected_variant_id, node))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_without_a_fit_says_why() {
        let bare = Trained {
            config: Arc::default(),
            outcome: None,
            fitted: None,
            dataset_id: None,
        };
        assert!(bare.package().unwrap_err().contains("`refit: false`"));
        assert_eq!(bare.name(), "");
        let file = Trained {
            fitted: Some(Fitted::File(StateBytes::from(b"file".to_vec()))),
            ..bare
        };
        assert!(file.package().unwrap_err().contains("`prediction_names`"));
    }
}
