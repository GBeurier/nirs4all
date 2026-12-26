//! The searches of a DSL recipe, `tuning` and `finetune_params`. DAG-ML runs the
//! trials. This module gives it the Methods optimiser and controllers.
use super::*;
use crate::methods::controllers::hpo::{create_options, create_space};
use crate::methods::host;
use crate::methods_contracts::{N4mManifest, N4mManifestMethod};
use dag_ml_core::hpo::{
    HpoCategory, HpoDirection, HpoMetric, HpoOptimizerConfig, HpoParameter, HpoPruner,
    HpoSearchSpace,
};
use dag_ml_core::{
    DagMlError, DslTuningOptions, ExecutionPlan, HostHpoProposalSource, MetricObjective, NodeId,
    RuntimeControllerRegistry, StructureSearch, StructureSearchOutcome, STRUCTURE_PARAMETER,
};
use serde_json::json;

/// Startup trials of the samplers and the pruners, as in the Python SDK.
const STARTUP_TRIALS: i32 = 10;

/// A model that the proposals change.
struct Candidate {
    /// The name of the structure. None when the search has no choice of structure.
    structure: Option<String>,
    method: N4mManifestMethod,
    /// The searched parameters that the model has: path and name.
    parameters: BTreeMap<String, String>,
}

struct Proposals {
    optimizer: n4m::Optimizer,
    space: HpoSearchSpace,
    candidates: Vec<Candidate>,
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
        let objective = request.options.selection.metric.objective;
        let candidates = search.structures().iter().map(|one| {
            let mut nodes = one.graph.nodes.iter();
            let model = nodes.find(|node| node.id == one.target_node);
            let bindings = one.parameter_bindings.iter();
            Ok(Candidate {
                structure: Some(one.recipe_id.to_string()),
                method: method(manifest, model.map(|node| &node.params))?,
                parameters: bindings
                    .map(|(path, binding)| (path.clone(), binding.param_path.clone()))
                    .collect(),
            })
        });
        let candidates = candidates.collect::<dag_ml_core::Result<_>>()?;
        let mut proposals = Proposals::new(candidates, tuning, objective, search.plan())?;
        let mut controllers = RuntimeControllerRegistry::new();
        let store = crate::methods::register_host_feature_store(
            &mut controllers,
            runtime,
            operand_bindings(request, provider),
            None,
            None,
            Some(&search.plan().graph_plan.graph),
        )?;
        store.bind_rows(&provider.run_relations())?;
        search.run(&mut proposals, &controllers, provider)
    };
    run().map_err(|e: DagMlError| e.to_string())
}

/// One new optimiser for each search of `finetune_params`, on the folds of its plan.
pub(crate) fn scope_optimizer() -> impl FnMut(
    &DslTuningOptions,
    &ExecutionPlan,
    &NodeId,
) -> dag_ml_core::Result<Box<dyn HostHpoProposalSource>> {
    let mut manifest = None;
    move |search, plan, node| {
        if manifest.is_none() {
            let json = n4m::roles::manifest_json().map_err(owner)?;
            manifest = Some(N4mManifest::from_json(&json)?);
        }
        let manifest = manifest.as_ref().expect("read above");
        let model = plan.node_plans.get(node).map(|node| &node.params);
        let paths = search.space.keys();
        let parameters = paths.filter_map(|path| Some((path, path.strip_prefix("model.")?)));
        let candidate = Candidate {
            structure: None,
            method: method(manifest, model)?,
            parameters: parameters
                .map(|(path, name)| (path.clone(), name.to_string()))
                .collect(),
        };
        let objective = search.direction.ok_or_else(|| owner("no direction"))?;
        Ok(Box::new(Proposals::new(
            vec![candidate],
            search,
            objective,
            plan,
        )?))
    }
}

/// The model with these parameters, of Methods or of a host of the session.
fn method(
    manifest: &N4mManifest,
    params: Option<&BTreeMap<String, Value>>,
) -> dag_ml_core::Result<N4mManifestMethod> {
    let id = params.and_then(|params| params.get("method_id")?.as_str());
    let id = id.ok_or_else(|| owner("a structure has no model"))?;
    if let Some(method) = manifest.methods.iter().find(|one| one.method_id == id) {
        return Ok(method.clone());
    }
    let hosted = host::host_session().map(|session| host::host_method(&session, id));
    let hosted = hosted.transpose().map_err(owner)?.flatten();
    hosted.ok_or_else(|| owner(format!("no library has the model `{id}`")))
}

impl Proposals {
    fn new(
        candidates: Vec<Candidate>,
        tuning: &DslTuningOptions,
        objective: MetricObjective,
        plan: &ExecutionPlan,
    ) -> dag_ml_core::Result<Self> {
        let mut space = tuning.search_space()?;
        let ids = candidates.iter().filter_map(|one| one.structure.clone());
        let ids = ids.map(HpoCategory::String).collect::<Vec<_>>();
        if !ids.is_empty() {
            // The structure is the last parameter: the order is part of the draw.
            space.parameters.push(HpoParameter::Categorical {
                name: STRUCTURE_PARAMETER.into(),
                values: ids,
            });
        }
        let mut native = create_space(&space).map_err(owner)?;
        for path in tuning.space.keys() {
            for one in &candidates {
                if let (Some(id), true) = (&one.structure, one.parameters.contains_key(path)) {
                    let names = [path.as_str(), STRUCTURE_PARAMETER];
                    let values = [None, Some(id.as_str())];
                    native
                        .add_constraint(n4m::ConstraintKind::ConditionIn, &names, &values)
                        .map_err(owner)?;
                }
            }
        }
        let (sampler, pruner) = tuning.optimizer()?;
        let folds = plan.fold_set.as_ref().map_or(0, |set| set.folds.len());
        let options = create_options(&HpoOptimizerConfig {
            sampler,
            pruner,
            direction: match objective {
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
            candidates,
            trial: 0,
        })
    }
}

impl HostHpoProposalSource for Proposals {
    fn ask(&mut self, _: u32) -> dag_ml_core::Result<Option<BTreeMap<String, Value>>> {
        let trial = self.optimizer.ask().map_err(owner)?;
        self.trial = trial.id().map_err(owner)?;
        let choice = |name: &str| trial.category(name).map(|(index, _)| index as usize);
        let index = match self.candidates[0].structure {
            Some(_) => choice(STRUCTURE_PARAMETER).map_err(owner)?,
            None => 0,
        };
        let one = &self.candidates[index];
        let structure = one.structure.iter();
        let mut proposal = structure
            .map(|id| (STRUCTURE_PARAMETER.to_string(), json!(id)))
            .collect::<BTreeMap<_, _>>();
        for (path, name) in &one.parameters {
            let parameter = self.space.parameters.iter().find(|one| one.name() == path);
            let value = match parameter {
                Some(HpoParameter::Int { .. }) => json!(trial.int(path).map_err(owner)?),
                Some(HpoParameter::Categorical { values, .. }) => {
                    json!(values[choice(path).map_err(owner)?])
                }
                _ => json!(trial.float(path).map_err(owner)?),
            };
            // `8` and `8.0` are two signed values: write the type of Methods.
            let typed = one
                .method
                .typed_params(&BTreeMap::from([(name.clone(), value)]));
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
