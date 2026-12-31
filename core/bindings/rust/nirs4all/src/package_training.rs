//! Execute the projection with the Methods registry on the host's runtime.
#[cfg(not(target_arch = "wasm32"))]
use crate::methods::MethodsPlsController;
use crate::native_methods_replay::configure_methods_runtime_for_source;
use crate::DatasetPackageMethodsProvider;
use dag_ml_core::{
    BundleId, InMemoryArtifactStore, RunId, RuntimeControllerRegistry, TrainingExecutionInput,
    TrainingInfluenceManifest, TrainingOutcome, TrainingRequest,
};
use std::collections::BTreeMap;
use std::path::Path;

/// The training of the winner, and the refits of the pipelines ranked second to `top_k`-th
/// and of the best variant of each model that a recipe writes.
pub(crate) fn execute_ranked_training(
    provider: &DatasetPackageMethodsProvider,
    training_request: &TrainingRequest,
    (outcome_id, run_id, bundle_id): (&str, RunId, BundleId),
    methods_library_path: &Path,
    artifacts: &mut InMemoryArtifactStore,
    top_k: usize,
) -> Result<(TrainingOutcome, Vec<dag_ml_core::RankedTraining>), crate::runs::RunError> {
    let projection = training_request
        .project()
        .map_err(|error| error.to_string())?;
    let influence = TrainingInfluenceManifest::derive_for_projection(
        &projection,
        training_request,
        provider.relations(),
    )
    .map_err(|error| error.to_string())?;
    let runtime = configure_methods_runtime_for_source(methods_library_path)
        .map_err(|error| error.to_string())?;
    let mut controllers = RuntimeControllerRegistry::new();
    let operands = training_request
        .campaign
        .data_bindings
        .values()
        .flatten()
        .map(|binding| {
            (
                dag_ml_core::data_binding_requirement_key(&binding.node_id, &binding.input_name),
                provider.operands.clone(),
            )
        })
        .collect();
    let store = crate::methods::register_host_feature_store(
        &mut controllers,
        runtime.clone(),
        operands,
        None,
        None,
        Some(&projection.plan.graph_plan.graph),
    )
    .map_err(|error| error.to_string())?;
    store
        .bind_rows(&provider.run_relations())
        .map_err(|error| error.to_string())?;
    if top_k == 1 {
        store.fit_once(training_request, &projection);
    }
    let shown = provider.shown.clone().unwrap_or_default();
    store.show(&shown);
    #[cfg(not(target_arch = "wasm32"))]
    controllers
        .register(Box::new(MethodsPlsController::new(runtime.clone())))
        .map_err(|error| error.to_string())?;
    controllers
        .register(Box::new(crate::methods::MethodsRidgeController::new(
            runtime.clone(),
        )))
        .map_err(|error| error.to_string())?;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(study) = training_request
        .campaign
        .metadata
        .get("native_hpo_operation")
        .and_then(|operation| operation.get("study"))
    {
        controllers
            .register(Box::new(
                crate::methods::MethodsNativeRegressionController::new(runtime.clone()),
            ))
            .map_err(|error| error.to_string())?;
        let id = study
            .get("controller_id")
            .and_then(serde_json::Value::as_str)
            .ok_or("native HPO study lacks controller_id")?;
        controllers
            .register(Box::new(crate::methods::MethodsHpoController::new(
                dag_ml_core::ControllerId::new(id).map_err(|error| error.to_string())?,
                runtime.clone(),
            )))
            .map_err(|error| error.to_string())?;
    }
    let input = TrainingExecutionInput {
        request: training_request,
        outcome_id: outcome_id.to_string(),
        run_id,
        bundle_id,
        controllers: &controllers,
        data_provider: provider,
        relations: provider.relations(),
        training_influence: &influence,
        artifact_store: artifacts,
        warnings: provider.unused_input_warnings(),
        diagnostics: BTreeMap::new(),
    };
    let study = crate::run_options::study();
    let search = crate::pipeline_workflow::dsl_search::ScopeSearches::new(study);
    let search: Option<&dag_ml_core::ScopeOptimizer> = Some(&search);
    let trained = crate::run_options::supported(training_request, &runtime, |support| {
        dag_ml_core::execute_ranked_training(input, search, top_k, support)
    });
    let (mut outcome, mut ranked) = trained?;
    // The controllers know only after the run which fits had no row of their own.
    let warnings = store.warnings().map_err(|error| error.to_string())?;
    let of_fold = store.fold_models().map_err(|error| error.to_string())?;
    let changed = !warnings.is_empty() || of_fold.is_some();
    if changed {
        let of_fold = of_fold.map(|found| (crate::methods::FINAL_MODEL_OF_FOLD.into(), found));
        outcome.diagnostics.extend(of_fold);
        outcome.warnings.extend(warnings);
        outcome.warnings.sort();
    }
    // Each final model keeps its own choices in the signed outcome.
    let others = ranked.iter_mut().map(|rank| &mut rank.outcome);
    for (index, member) in std::iter::once(&mut outcome).chain(others).enumerate() {
        let choices = shown.choices(member);
        if !choices.is_empty() {
            member.diagnostics.insert("choices".into(), choices.into());
        } else if index != 0 || !changed {
            continue;
        }
        member.outcome_fingerprint = member
            .compute_fingerprint()
            .map_err(|error| error.to_string())?;
        member.validate().map_err(|error| error.to_string())?;
    }
    Ok((outcome, ranked))
}
