//! The task of a dataset that declares none. DAG-ML asks the models of the recipe. IO reads
//! what the values look like and writes the target that the task learns.
use super::*;
use crate::methods_contracts::{N4mManifest, N4mRole};
use dag_ml_core::{DslTrainingRecipe, RecipeTask, TargetReading, TrainingTask};
use nirs4all_io_core::dataset::{CheckedDataset, Task};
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

/// The dataset with the task of the recipe and the target that it learns. `cut` says that a step of the recipe cuts the measured values into classes.
pub(super) fn decide(
    data: &CheckedDataset,
    recipe: &DslTrainingRecipe,
    manifest: &N4mManifest,
    controllers: &[ControllerManifest],
    cut: bool,
    warnings: &mut Vec<String>,
    notices: &mut Vec<String>,
) -> Result<(CheckedDataset, RecipeTask), crate::runs::RunError> {
    let task_of = |reference: &str| model_task(manifest, reference);
    let target = data.undeclared_task().ok_or(NO_TARGET)?;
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
    let made = write_task(data, chosen.task, warnings)?;
    if !cut && chosen.task == TrainingTask::Classification && target.is_numeric() {
        // Nothing but the numbers says that these are classes.
        let seldom = made.classes().columns.iter().find_map(|one| {
            let known = one.numbers.iter().filter(|number| !number.is_nan());
            let known = Vec::from_iter(known.map(|number| number.to_bits()));
            let count = known.iter().collect::<BTreeSet<_>>().len();
            (2 * count > known.len()).then_some((count, known.len()))
        });
        let models = recipe.model_references(controllers)?;
        let open = !models.iter().any(|model| task_of(model).is_some());
        if let Some((count, rows)) = seldom.filter(|_| open) {
            warnings.push(format!("nobody declared the task of the dataset, and its target has {count} different whole numbers in {rows} rows: the run learns them as {count} classes. If they are amounts, declare the task `regression`"));
        }
    }
    Ok((made, chosen))
}

const NO_TARGET: &str = "the targets of the dataset have no values";

/// A dataset that declares no task, with this one and the target that it learns.
pub(crate) fn write_task(
    data: &CheckedDataset,
    task: TrainingTask,
    warnings: &mut Vec<String>,
) -> Result<CheckedDataset, String> {
    let target = data.undeclared_task().ok_or(NO_TARGET)?;
    let task = match task {
        TrainingTask::Regression => Task::Regression,
        TrainingTask::Classification => Task::Classification,
    };
    if task == Task::Classification && !target.can_be_classes() {
        return Err("the model is a classifier, and the target has measured values, not classes. Cut the target at points that you write: {\"y_processing\": {\"class\": \"n4m:preprocessing.resampling.range_discretizer\", \"params\": {\"edges\": [10, 12]}}}, or use a regressor".into());
    }
    data.with_task(task, warnings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline_workflow::dsl_rows::tests::{rows, target};
    use nirs4all_io_core::dataset::{Column, Dataset};
    use serde_json::json;

    fn learning(values: [f64; 4]) -> CheckedDataset {
        let data = Dataset {
            target: target(vec![Column::of_numbers(values.to_vec())]),
            ..rows(&["a", "b", "c", "d"], &["train"; 4])
        };
        data.check().unwrap()
    }

    fn notices(values: [f64; 4], model: Value) -> Vec<String> {
        said(values, model).1
    }

    /// The warnings and the notices.
    fn said(values: [f64; 4], model: Value) -> (Vec<String>, Vec<String>) {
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
        let data = learning(values);
        let (told, noticed) = (&mut warnings, &mut notices);
        let (data, chosen) = decide(&data, &recipe, &manifest, &[], false, told, noticed).unwrap();
        let classes = chosen.task == TrainingTask::Classification;
        assert_eq!(data.task == Some(Task::Classification), classes);
        (warnings, notices)
    }

    #[test]
    fn a_regressor_on_the_numbers_of_classes_says_what_its_scores_are() {
        let classes = [0.0, 1.0, 0.0, 1.0];
        let [alone] = notices(classes, json!("n4m:models.a")).try_into().unwrap();
        assert!(alone.starts_with("`a`: a regressor") && alone.contains("errors on these numbers"));
        let both = json!({"_or_": ["n4m:models.a", "n4m:models.b"]});
        let [among] = notices(classes, both).try_into().unwrap();
        assert!(among.contains("the class of the nearest number"), "{among}");
        assert!(notices(classes, json!("n4m:models.b")).is_empty());
        assert!(notices([0.5, 1.25, 3.5, 2.75], json!("n4m:models.a")).is_empty());
    }

    #[test]
    fn numbers_that_seldom_repeat_become_classes_with_a_warning() {
        let told = |values: [f64; 4], model| said(values, json!(model)).0;
        let [warning] = told([1.0, 2.0, 3.0, 4.0], "r:own").try_into().unwrap();
        assert!(
            warning.contains("4 different whole numbers in 4 rows"),
            "{warning}"
        );
        assert!(told([0.0, 1.0, 0.0, 1.0], "r:own").is_empty());
        assert!(told([1.0, 2.0, 3.0, 4.0], "n4m:models.b").is_empty());
    }

    #[test]
    fn a_classifier_learns_no_measured_values() {
        let data = learning([0.5, 1.25, 3.5, 2.75]);
        let task = TrainingTask::Classification;
        let refused = write_task(&data, task, &mut vec![]).unwrap_err();
        assert!(
            refused.contains("the target has measured values"),
            "{refused}"
        );
        let data = rows(&["a"], &["train"]).check().unwrap();
        assert_eq!(write_task(&data, task, &mut vec![]).unwrap_err(), NO_TARGET);
    }
}
