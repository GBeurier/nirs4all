//! A run whose model has outputs that no target scores, as the risk of a survival model:
//! `prediction_names` names them. The run predicts the validation rows of each fold, and keeps
//! the final model as the archive of a fit without folds.
use dag_ml_core as dag;
use dag_ml_core::{NodeKind, NodeResult, PredictionPartition, StateBytes, TrainingRequest};
use serde_json::{json, Value};
use std::path::Path;

use super::{fit_without_folds, prepare_operation, UnscoredRetrain};
use crate::n4a_owner_portable::io_package_provider::DatasetPackageMethodsProvider;
use crate::runs::RunError;

/// The field of a run with the SHA-256 of its archive, which is one of its `states`.
pub(crate) const ARCHIVE: &str = "archive";
/// The signed key with the `prediction_names` of the run, for another fit of its model.
pub(crate) const OUTPUTS: &str = "unscored_outputs";
const REFUSED: &str = "unscored predictions require unique output names and one fixed model";

/// `prediction_names` names the outputs of one model of numbers, with fixed parameters.
pub(super) fn check(
    names: &[String],
    request: &TrainingRequest,
    searches: bool,
) -> Result<(), String> {
    let unique = names.iter().collect::<std::collections::BTreeSet<_>>();
    let nodes = request.graph.nodes.iter();
    let models = nodes.filter(|node| node.kind == NodeKind::Model).count();
    let regression = dag::PredictionKind::RegressionPoint;
    let fixed = models == 1 && !searches && request.campaign.generation.dimensions.is_empty();
    if fixed
        && !names.is_empty()
        && unique.len() == names.len()
        && names.iter().all(|name| !name.trim().is_empty())
        && request.options.outputs[0].prediction_kind == regression
    {
        return Ok(());
    }
    Err(REFUSED.into())
}

/// The predictions of `partition` in the results of the model of `request`.
fn rows(
    results: &[NodeResult],
    request: &TrainingRequest,
    partition: PredictionPartition,
) -> Vec<(Option<dag::FoldId>, Value)> {
    let model = &request.options.outputs[0].node_id;
    let results = results.iter().filter(|result| result.node_id == *model);
    let blocks = results.flat_map(|result| {
        let blocks = result.predictions.iter();
        blocks.map(|block| (result.lineage.fold_id.clone(), block))
    });
    let blocks = blocks.filter(|(_, block)| block.partition == partition);
    let blocks = blocks.map(|(fold, block)| {
        (
            fold,
            json!({"sample_ids": block.sample_ids, "values": block.values}),
        )
    });
    blocks.collect()
}

/// Train each fold of the request, without a score.
fn fold_results(
    request: &mut TrainingRequest,
    provider: &DatasetPackageMethodsProvider,
    names: &[String],
    library: &Path,
    run_id: &str,
) -> Result<Vec<NodeResult>, RunError> {
    let (controllers, store) = prepare_operation(request, provider, library, Some(names.to_vec()))?;
    store
        .bind_rows(&provider.run_relations())
        .map_err(|error| error.to_string())?;
    let fit = || -> dag::Result<Vec<NodeResult>> {
        let mut registry = dag::ControllerRegistry::new();
        for manifest in &request.controller_manifests {
            registry.register(manifest.clone())?;
        }
        let (graph, campaign) = (request.graph.clone(), request.campaign.clone());
        let plan = dag::build_execution_plan(&request.plan_id, graph, campaign, &registry)?;
        let root_seed = request.campaign.root_seed;
        let mut context =
            dag::RunContext::new(dag::RunId::new(format!("{run_id}:folds"))?, root_seed);
        context.variant_id = Some(plan.variants[0].variant_id.clone());
        dag::SequentialScheduler.execute_campaign_phase_with_data_provider_and_artifact_store(
            &plan,
            &controllers,
            provider,
            &mut dag::InMemoryArtifactStore::new(),
            &mut context,
            dag::Phase::FitCv,
        )
    };
    Ok(fit().map_err(|error| error.to_string())?)
}

/// The fields `blocks`, `archive` and `states` of the record of the run. The request has its folds.
pub(super) fn run(
    mut request: TrainingRequest,
    provider: &DatasetPackageMethodsProvider,
    names: &[String],
    recipe: &Value,
    library: &Path,
    run_id: &str,
) -> Result<serde_json::Map<String, Value>, RunError> {
    let mut blocks = Vec::new();
    let results = fold_results(&mut request, provider, names, library, run_id)?;
    for (fold, mut block) in rows(&results, &request, PredictionPartition::Validation) {
        block["fold_id"] = json!(fold);
        blocks.push(block);
    }
    request.campaign.split_invocation = None;
    let keep = UnscoredRetrain::default();
    let outputs = request.clone();
    let fitted = fit_without_folds(request, provider, names.to_vec(), keep, library, run_id)?;
    let own = |partition| {
        rows(&fitted.results, &outputs, partition)
            .pop()
            .map(|(_, block)| block)
    };
    if let Some(mut last) = own(PredictionPartition::Final) {
        last["fold_id"] = json!("final");
        last["held_out"] = own(PredictionPartition::Test).unwrap_or_default();
        blocks.push(last);
    }
    for block in &mut blocks {
        block["prediction_names"] = json!(names);
        block["node"] = json!(outputs.options.outputs[0].node_id);
    }
    let archive = crate::n4a_owner_native::unscored_archive(
        &fitted.package,
        recipe,
        &format!("archive:{run_id}"),
    )
    .map_err(|error| error.to_string())?;
    let archive = StateBytes::from(archive.into_archive_bytes().into_vec());
    let sha256 = archive.sha256().to_owned();
    let mut record = serde_json::Map::new();
    record.insert("blocks".into(), blocks.into());
    record.insert(ARCHIVE.into(), json!(sha256));
    let states = dag::StatesBeside::from([(sha256, archive)]);
    record.insert("states".into(), crate::run_states::write(states));
    Ok(record)
}

/// The archive that is the model of this run, when the run has no score.
pub(crate) fn archive_of(record: &Value) -> Result<Option<Vec<u8>>, String> {
    let Some(sha256) = record[ARCHIVE].as_str() else {
        return Ok(None);
    };
    let mut states = crate::run_states::read(record)?;
    let archive = states
        .remove(sha256)
        .ok_or("the record of this run does not have its model")?;
    Ok(Some(archive.to_vec()))
}
