//! What answers for new rows: the final model, the fitted model of one fold, or the mean of those of
//! the folds, made as the results make it for the test rows.
use super::dsl_pipeline::CLASS_VALUES;
use crate::run_store::{fold_name, most_probable, same_producer, Classes};
use crate::trained::{Fitted, Trained};
use dag_ml_core::runtime::ALL_FOLD_MODELS;
use dag_ml_core::{
    BoundTrainingOutput, ClassificationProbabilityBlock, FoldId, NodeId, PortablePredictorPackage,
    PredictorAnswer,
};
use dag_ml_results::read::mean_of_fits;
use dag_ml_results::store::{Predicted, Probabilities};
use serde::Deserialize;
use std::sync::Arc;

/// The option of `run` that keeps the fitted models of the folds.
pub(crate) const KEEP_ALL: &str = "`keep_models=\"all\"` in `run`";

/// Who answers for the rows of a request.
#[derive(Debug, Default)]
pub(crate) struct Answering {
    /// The word of the request. None for the final model.
    pub predictor: Option<String>,
    /// The folds whose models predict.
    pub folds: Vec<FoldId>,
    /// The weight of each of these folds in a weighted mean.
    weights: Option<Vec<f64>>,
    /// What the user has to know of a choice that the request does not make.
    pub told: Option<String>,
}

/// The fitted models of the folds in a package, by the names that the user reads.
pub(crate) fn folds_of(
    package: &PortablePredictorPackage,
) -> Result<Vec<(String, FoldId)>, String> {
    let kept = package.execution_bundle.all_fold_models();
    if kept.map_err(|error| error.to_string())?.is_none() {
        return Ok(Vec::new());
    }
    let folds = package.effective_plan.fold_set.iter();
    let folds = folds.flat_map(|set| &set.folds);
    let folds = folds.map(|fold| (fold_name(fold.fold_id.as_str()), fold.fold_id.clone()));
    Ok(folds.collect())
}

/// The fold that the user names `name`.
fn fold_of(package: &PortablePredictorPackage, name: &str) -> Result<FoldId, String> {
    let folds = folds_of(package)?;
    if folds.is_empty() {
        return Err(no_fold_models(name));
    }
    let own = folds.iter().position(|(own, _)| own == name);
    // The results in a file that names no sample give a number to the folds of the user.
    let found = own.or_else(|| (0..folds.len()).find(|at| format!("fold{at}") == name));
    found.map(|at| folds[at].1.clone()).ok_or_else(|| {
        let names = folds.iter().map(|(name, _)| format!("`{name}`"));
        let names = names.collect::<Vec<_>>().join(", ");
        format!("this model has no fold `{name}`. Its folds are {names}")
    })
}

fn no_fold_models(asked: &str) -> String {
    format!("`{asked}` needs the fitted models of the folds, and this model does not have them: write {KEEP_ALL}. In a file, the part `folds` of `contents` holds them")
}

/// Whether a model has the fitted models of its folds.
pub(crate) fn keeps_folds(model: &Trained) -> bool {
    let package = model.package();
    package.is_ok_and(|own| own.execution_bundle.metadata.contains_key(ALL_FOLD_MODELS))
}

/// Refuse `what` for a model that has those of its folds only.
pub(crate) fn need_final_model(model: &Trained, what: &str) -> Result<(), String> {
    let final_model = model.package();
    let final_model = final_model.is_ok_and(|own| own.execution_bundle.has_final_model());
    match keeps_folds(model) && !final_model {
        true => Err(no_final_model(what)),
        false => Ok(()),
    }
}

/// A model without those of its folds, which its file does not have by default.
pub(crate) fn without_folds(model: &Trained) -> Result<Trained, String> {
    let package = model.package()?.without_fold_models();
    let package = package.map_err(|error| error.to_string())?;
    Ok(Trained {
        config: model.config.clone(),
        outcome: None,
        fitted: Some(Fitted::Package(Arc::new(package))),
        dataset_id: None,
    })
}

/// Why a model without a refit does not do this.
pub(crate) fn no_final_model(what: &str) -> String {
    format!("`{what}` needs the model fitted on all the training rows, and this run has only the models of its folds: run the recipe with `refit: true`")
}

impl Answering {
    /// `asked` is `refit`, `average`, `weighted_average`, the name of a fold, or nothing.
    pub(crate) fn of(
        package: &PortablePredictorPackage,
        asked: Option<&str>,
    ) -> Result<Self, String> {
        let bundle = &package.execution_bundle;
        let is_final = bundle.has_final_model();
        let word = match asked {
            Some("refit") if !is_final => return Err(no_final_model("refit")),
            None | Some("refit") if is_final => return Ok(Self::default()),
            asked => asked.unwrap_or("average"),
        };
        let (folds, mut weights) = match word {
            "average" | "weighted_average" => {
                let folds = folds_of(package)?;
                if folds.is_empty() {
                    return Err(no_fold_models(word));
                }
                (folds.into_iter().map(|(_, fold)| fold).collect(), None)
            }
            name => (vec![fold_of(package, name)?], None),
        };
        if word == "weighted_average" {
            let node = &package.output_bindings[0].node_id;
            let kept = bundle
                .all_fold_models()
                .map_err(|error| error.to_string())?;
            let kept = kept.into_iter().flatten();
            let own = kept.into_iter().find(|own| own.producer_node == *node);
            let own = own.and_then(|own| {
                let of = |fold| own.weights.get(fold).copied();
                folds.iter().map(of).collect::<Option<Vec<_>>>()
            });
            weights = Some(own.ok_or("the folds of this model have no weight: a fold without a score has none. Ask for `average`")?);
        }
        let told = asked.is_none().then(|| {
            "this run has no refit: the prediction is the mean of the models of its folds \
             (`predictor=\"average\"`)"
                .into()
        });
        Ok(Self {
            predictor: Some(word.into()),
            folds,
            weights,
            told,
        })
    }

    /// One answer from those of the folds, which predict the same rows.
    pub(crate) fn join(
        &self,
        package: &PortablePredictorPackage,
        answers: Vec<PredictorAnswer>,
    ) -> Result<PredictorAnswer, String> {
        let mut answers = answers.into_iter();
        let mut joined = answers.next().ok_or("no fold answers")?;
        let others = answers.collect::<Vec<_>>();
        let mut probabilities = Vec::new();
        for at in 0..joined.outputs.len() {
            let all = std::iter::once(&joined).chain(&others);
            let mut fits = Vec::new();
            let classes = all
                .clone()
                .next()
                .map(|one| classes(package, &one.outputs[at]));
            let classes = classes.transpose()?.flatten();
            let rows = &joined.outputs[at].predictions;
            for one in all {
                fits.push(fit_of(one, at, rows, classes.as_ref())?);
            }
            let size = classes.as_ref().map(Classes::most);
            let width = fits[0].values.width();
            let made = mean_of_fits(width, size, fits, self.weights.as_deref());
            let one_fold = self.folds.len() == 1;
            let block = &mut joined.outputs[at].predictions[0];
            if !one_fold {
                (block.fold_id, block.prediction_id) = (None, None);
            }
            block.values = match &classes {
                Some(classes) => classes.labels(&made.values),
                None => made.values,
            };
            if let (Some(classes), Some(soft)) = (&classes, made.probabilities) {
                probabilities.push(ClassificationProbabilityBlock {
                    producer_node: block.producer_node.clone(),
                    producer_port: block.producer_port.clone(),
                    partition: block.partition.clone(),
                    fold_id: block.fold_id.clone(),
                    sample_ids: block.sample_ids.clone(),
                    class_labels: classes.of_target(0).to_vec(),
                    values: on_all_classes(&soft, classes.of_target(0).len()),
                    point_is_class_label: true,
                });
            }
        }
        joined.classification_probabilities = probabilities;
        joined
            .lineage
            .extend(others.into_iter().flat_map(|one| one.lineage));
        Ok(joined)
    }
}

/// The classes of an output, in the numbers of the results. None for a regression.
fn classes(
    package: &PortablePredictorPackage,
    output: &BoundTrainingOutput,
) -> Result<Option<Classes>, String> {
    let metadata = &package.template.campaign.metadata;
    let Some(values) = metadata.get(CLASS_VALUES) else {
        return Ok(None);
    };
    let values = Vec::<Vec<f64>>::deserialize(values).map_err(|error| error.to_string())?;
    let all = metadata.get("native_pipeline_target_names");
    let all = all.map(Vec::<String>::deserialize).transpose();
    let all = all.map_err(|error| error.to_string())?.unwrap_or_default();
    let binding = &output.binding;
    let of = |(at, name): (usize, &String)| {
        let place = all.iter().position(|one| one == name).unwrap_or(at);
        let names = binding.class_labels.get(at).map_or(0, Vec::len);
        match values.get(place) {
            Some(values) if !values.is_empty() => values.clone(),
            // The values of a target with names are their numbers.
            _ => (0..names).map(|number| number as f64).collect(),
        }
    };
    let found = binding.target_names.iter().enumerate().map(of);
    Ok(Some(Classes(found.collect())))
}

/// What one fold predicts for the output `at`, with class numbers.
fn fit_of(
    answer: &PredictorAnswer,
    at: usize,
    rows: &[dag_ml_core::PredictionBlock],
    classes: Option<&Classes>,
) -> Result<Predicted, String> {
    let output = &answer.outputs[at];
    let ([block], [first]) = (&output.predictions[..], rows) else {
        return Err("the models of the folds predict one value for each row".into());
    };
    if block.sample_ids != first.sample_ids {
        return Err("the folds predict other rows".into());
    }
    let Some(classes) = classes else {
        return Ok(Predicted {
            values: block.values.clone(),
            ..Predicted::default()
        });
    };
    let targets = (0..block.values.width() as u32).collect::<Vec<_>>();
    let mut soft = answer.classification_probabilities.iter();
    let soft = soft.find(|soft| same_producer(soft, block));
    let probabilities = soft.filter(|_| targets.len() == 1).map(|soft| {
        if soft.sample_ids != block.sample_ids {
            return Err("the probabilities are for other rows".to_string());
        }
        Ok(Probabilities {
            classes: classes.numbers(0, &soft.class_labels)?.into(),
            values: soft.values.clone(),
        })
    });
    let probabilities = probabilities.transpose()?;
    let decided = classes.of_labels(&targets, block.values.clone());
    Ok(Predicted {
        values: match (&probabilities, decided) {
            (Some(soft), Err(_)) => most_probable(soft),
            (_, decided) => decided?,
        },
        probabilities,
        ..Predicted::default()
    })
}

/// The probabilities with a column for each class. One that no fold learned has the probability
/// zero.
fn on_all_classes(soft: &Probabilities, count: usize) -> dag_ml_core::Matrix {
    let mut values = vec![0.0; soft.values.len() * count];
    for (to, row) in values.chunks_exact_mut(count).zip(soft.values.iter()) {
        for (class, value) in soft.classes.iter().zip(row) {
            to[*class as usize] = *value;
        }
    }
    dag_ml_core::Matrix::new(values, soft.values.len()).unwrap_or_default()
}

/// The fitted model of `node` in the fold that the user names, or the final one.
pub(crate) fn fold_of_model(
    package: &PortablePredictorPackage,
    fold: Option<&str>,
) -> Result<(NodeId, Option<FoldId>), String> {
    let fold = fold.map(|name| fold_of(package, name)).transpose()?;
    if fold.is_none() && !package.execution_bundle.has_final_model() {
        return Err(format!(
            "{}, or name a fold, such as `fold=\"fold0\"`",
            no_final_model("export_model")
        ));
    }
    Ok((package.output_bindings[0].node_id.clone(), fold))
}

#[cfg(test)]
#[path = "fold_answers_tests.rs"]
pub(crate) mod tests;
