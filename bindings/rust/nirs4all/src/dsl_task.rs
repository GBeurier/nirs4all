//! The task of a dataset that declares none. DAG-ML asks the models of the recipe. IO reads
//! what the values look like and writes the target that the task learns.
use super::*;
use crate::methods_contracts::{N4mManifest, N4mRole};
use dag_ml_core::{DslTrainingRecipe, RecipeTask, TargetReading, TrainingTask};
use nirs4all_io_core::training_record::UndeclaredTarget;
use std::collections::BTreeSet;

/// The task of a model. None for one that learns numbers or classes.
pub(super) fn model_task(manifest: &N4mManifest, reference: &str) -> Option<TrainingTask> {
    let id = reference.strip_prefix("n4m:").unwrap_or(reference);
    let method = manifest.methods.iter().find(|m| m.method_id == id)?;
    let learns = |role| method.roles.contains(&role);
    match (learns(N4mRole::Regressor), learns(N4mRole::Classifier)) {
        (true, false) => Some(TrainingTask::Regression),
        (false, true) => Some(TrainingTask::Classification),
        _ => None,
    }
}

/// Write the task of the recipe in the dataset, with the target that it learns. `cut` says
/// that a step of the recipe cuts the measured values into classes.
pub(super) fn decide(
    record: &mut Value,
    recipe: &DslTrainingRecipe,
    manifest: &N4mManifest,
    controllers: &[ControllerManifest],
    cut: bool,
    warnings: &mut Vec<String>,
    notices: &mut Vec<String>,
) -> Result<RecipeTask, crate::runs::RunError> {
    let task_of = |reference: &str| model_task(manifest, reference);
    let target = UndeclaredTarget::read(record)?;
    let tasks = target.tasks();
    let classes = !tasks.is_empty() && !tasks.contains(&"regression");
    let reading = TargetReading {
        task: match classes {
            true => TrainingTask::Classification,
            false => TrainingTask::Regression,
        },
        two_classes: tasks == ["binary"],
    };
    let chosen = match cut {
        true => RecipeTask {
            task: TrainingTask::Regression,
            nearest_class: false,
        },
        false => recipe.task(controllers, &task_of, reading)?,
    };
    let learns_numbers = chosen.task == TrainingTask::Regression && target.is_numeric();
    if !cut && classes && (learns_numbers || chosen.nearest_class) {
        let models = recipe.model_references(controllers)?;
        let models = models.iter();
        let models = models.filter(|model| task_of(model) == Some(TrainingTask::Regression));
        let models =
            models.map(|model| format!("`{}`", model.rsplit(['.', ':']).next().unwrap_or(model)));
        let models = models.collect::<BTreeSet<_>>();
        if !models.is_empty() {
            let models = Vec::from_iter(models).join(", ");
            notices.push(match chosen.nearest_class {
                true => format!("{models}: a regressor among classifiers. It learns the numbers 0 and 1 of the two classes, and its prediction is the class of the nearest number. Its scores are those of a classification, and it has no probabilities"),
                false => format!("{models}: a regressor, and the target has a few whole numbers that can be classes. It learns them as quantities, and the scores are errors on these numbers. For a classification, use a classifier: for PLS-DA, PLSDA of n4m.roles"),
            });
        }
    }
    write_task(record, chosen.task, warnings)?;
    Ok(chosen)
}

/// Write `task` in a dataset that declares none, with the target that this task learns.
pub(crate) fn write_task(
    record: &mut Value,
    task: TrainingTask,
    warnings: &mut Vec<String>,
) -> Result<(), String> {
    let target = UndeclaredTarget::read(record)?;
    let classification = task == TrainingTask::Classification;
    if classification && !target.can_be_classes() {
        return Err("the model is a classifier, and the target has measured values, not classes. Cut the target at points that you write: {\"y_processing\": {\"class\": \"n4m:preprocessing.resampling.range_discretizer\", \"params\": {\"edges\": [10, 12]}}}, or use a regressor".into());
    }
    target.declare(record, classification, warnings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn notices(y: Value, model: Value) -> Vec<String> {
        let mut record = json!({"dataset": {"y": {"dtype": "float64", "shape": [4], "values": y}}});
        let manifest = json!({"abi": "2.32", "methods": [
            {"method_id": "models.a", "roles": ["regressor"], "node_kinds": ["model"]},
            {"method_id": "models.b", "roles": ["classifier"], "node_kinds": ["model"]},
        ]});
        let manifest = N4mManifest::from_json(&manifest.to_string()).unwrap();
        let recipe = json!({
            "schema": "dag-ml.pipeline-dsl.v1", "dsl": {"pipeline": [{"model": model}]}
        });
        let recipe = DslTrainingRecipe::from_json(&recipe.to_string()).unwrap();
        let (mut warnings, mut notices) = (Vec::new(), Vec::new());
        let told = (&mut warnings, &mut notices);
        decide(&mut record, &recipe, &manifest, &[], false, told.0, told.1).unwrap();
        notices
    }

    #[test]
    fn a_regressor_on_the_numbers_of_classes_says_what_its_scores_are() {
        let classes = json!([0, 1, 0, 1]);
        let [alone] = notices(classes.clone(), json!("n4m:models.a"))
            .try_into()
            .unwrap();
        assert!(alone.starts_with("`a`: a regressor") && alone.contains("errors on these numbers"));
        let both = json!({"_or_": ["n4m:models.a", "n4m:models.b"]});
        let [among] = notices(classes.clone(), both).try_into().unwrap();
        assert!(among.contains("the class of the nearest number"), "{among}");
        assert!(notices(classes, json!("n4m:models.b")).is_empty());
        assert!(notices(json!([0.5, 1.25, 3.5, 2.75]), json!("n4m:models.a")).is_empty());
    }
}
