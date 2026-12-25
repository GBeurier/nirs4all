//! The `tuning` search of a DSL recipe. DAG-ML runs the trials. This module gives
//! it the Methods optimiser and controllers.
use super::*;
use crate::methods::controllers::hpo::{create_options, create_space};
use crate::methods_contracts::{N4mManifest, N4mManifestMethod};
use dag_ml_core::hpo::{
    HpoCategory, HpoDirection, HpoMetric, HpoOptimizerConfig, HpoParameter, HpoPruner,
    HpoSearchSpace,
};
use dag_ml_core::{
    DagMlError, DslTuningOptions, HostHpoProposalSource, HostHpoStructuralRecipe, MetricObjective,
    RuntimeControllerRegistry, StructureSearch, StructureSearchOutcome, STRUCTURE_PARAMETER,
};
use serde_json::json;

/// Startup trials of the samplers and the pruners, as in the Python SDK.
const STARTUP_TRIALS: i32 = 10;

struct Proposals<'a> {
    optimizer: n4m::Optimizer,
    space: HpoSearchSpace,
    /// Each structure with its Methods model.
    structures: Vec<(HostHpoStructuralRecipe, &'a N4mManifestMethod)>,
    /// The number that the optimiser gave to the trial.
    trial: i64,
}

fn owner(error: impl std::fmt::Display) -> DagMlError {
    DagMlError::RuntimeValidation(format!("Methods optimiser: {error}"))
}

/// Search the structures of `request` and return the request of the winner.
pub(super) fn search(
    request: &TrainingRequest,
    tuning: &DslTuningOptions,
    manifest: &N4mManifest,
    provider: &DatasetPackageMethodsProvider,
    library: &Path,
) -> Result<StructureSearchOutcome, String> {
    let runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let run = || {
        let search = StructureSearch::new(request, tuning)?;
        let mut proposals = Proposals::new(&search, request, tuning, manifest)?;
        let mut controllers = RuntimeControllerRegistry::new();
        let store = crate::methods::register_host_feature_store(
            &mut controllers,
            runtime,
            operand_bindings(request, provider),
            None,
            None,
            Some(&search.plan().graph_plan.graph),
        )?;
        store.bind_rows(&[provider.relations()])?;
        search.run(&mut proposals, &controllers, provider)
    };
    run().map_err(|e: DagMlError| e.to_string())
}

impl<'a> Proposals<'a> {
    fn new(
        search: &StructureSearch<'_>,
        request: &TrainingRequest,
        tuning: &DslTuningOptions,
        manifest: &'a N4mManifest,
    ) -> dag_ml_core::Result<Self> {
        let mut structures = Vec::new();
        for structure in search.structures() {
            let mut nodes = structure.graph.nodes.iter();
            let model = nodes.find(|node| node.id == structure.target_node);
            let id = model.and_then(|node| node.params["method_id"].as_str());
            let mut methods = manifest.methods.iter();
            let method = methods.find(|method| Some(method.method_id.as_str()) == id);
            let method = method.ok_or_else(|| owner("a structure has no Methods model"))?;
            structures.push((structure.clone(), method));
        }

        // The structure is the last parameter: the order is part of the draw.
        let mut space = tuning.search_space()?;
        let ids = structures
            .iter()
            .map(|(one, _)| HpoCategory::String(one.recipe_id.to_string()));
        space.parameters.push(HpoParameter::Categorical {
            name: STRUCTURE_PARAMETER.into(),
            values: ids.collect(),
        });
        let mut native = create_space(&space).map_err(owner)?;
        for path in tuning.space.keys() {
            for (one, _) in &structures {
                if one.parameter_bindings.contains_key(path) {
                    let names = [path.as_str(), STRUCTURE_PARAMETER];
                    let values = [None, Some(one.recipe_id.as_str())];
                    native
                        .add_constraint(n4m::ConstraintKind::ConditionIn, &names, &values)
                        .map_err(owner)?;
                }
            }
        }
        let (sampler, pruner) = tuning.optimizer()?;
        let folds = search
            .plan()
            .fold_set
            .as_ref()
            .map_or(0, |set| set.folds.len());
        let options = create_options(&HpoOptimizerConfig {
            sampler,
            pruner,
            direction: match request.options.selection.metric.objective {
                MetricObjective::Minimize => HpoDirection::Minimize,
                MetricObjective::Maximize => HpoDirection::Maximize,
            },
            // Not read: the direction is explicit.
            metric: HpoMetric::Rmse,
            seed: tuning.seed.unwrap_or(0),
            n_startup_trials: STARTUP_TRIALS,
            max_resource: if pruner == HpoPruner::Hyperband {
                folds as i32
            } else {
                0
            },
            reduction_factor: 0,
        });
        let context = n4m::Context::new().map_err(owner)?;
        Ok(Self {
            optimizer: n4m::Optimizer::new(&context, &native, &options).map_err(owner)?,
            space,
            structures,
            trial: 0,
        })
    }
}

impl HostHpoProposalSource for Proposals<'_> {
    fn ask(&mut self, _: u32) -> dag_ml_core::Result<Option<BTreeMap<String, Value>>> {
        let trial = self.optimizer.ask().map_err(owner)?;
        self.trial = trial.id().map_err(owner)?;
        let choice = |name: &str| trial.category(name).map(|(index, _)| index as usize);
        let (structure, model) = &self.structures[choice(STRUCTURE_PARAMETER).map_err(owner)?];
        let mut proposal =
            BTreeMap::from([(STRUCTURE_PARAMETER.to_string(), json!(structure.recipe_id))]);
        for (path, binding) in &structure.parameter_bindings {
            let parameter = self.space.parameters.iter().find(|one| one.name() == path);
            let value = match parameter {
                Some(HpoParameter::Int { .. }) => json!(trial.int(path).map_err(owner)?),
                Some(HpoParameter::Categorical { values, .. }) => {
                    json!(values[choice(path).map_err(owner)?])
                }
                _ => json!(trial.float(path).map_err(owner)?),
            };
            // `8` and `8.0` are two signed values: write the type of Methods.
            let typed = model.typed_params(&BTreeMap::from([(binding.param_path.clone(), value)]));
            proposal.extend(typed.into_values().map(|value| (path.clone(), value)));
        }
        Ok(Some(proposal))
    }

    fn report_intermediate(&mut self, _: u32, step: u32, score: f64) -> dag_ml_core::Result<bool> {
        self.optimizer
            .tell_intermediate(self.trial, step as i32, score)
            .map_err(owner)
    }

    fn tell(&mut self, _: u32, score: f64) -> dag_ml_core::Result<()> {
        self.optimizer.tell(self.trial, score).map_err(owner)
    }

    fn pruned(&mut self, _: u32) -> dag_ml_core::Result<()> {
        // `tell_intermediate` closed the trial.
        Ok(())
    }

    fn fail(&mut self, _: u32, error: &str) -> dag_ml_core::Result<()> {
        let error = n4m::TrialError {
            code: "HPO_EVALUATION".into(),
            message: error.into(),
            retryable: false,
        };
        self.optimizer
            .tell_result(self.trial, n4m::TrialStatus::Failed, 0.0, Some(&error))
            .map_err(owner)
    }
}
