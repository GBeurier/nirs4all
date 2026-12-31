//! Materialize the last native data handle while its scheduler lease is live.
use super::*;
use crate::pipeline_workflow::{GeneratedRows, OperationBlock, OperationRows, TrainingMask};

fn values(matrix: &NumericMatrix) -> Vec<Vec<f64>> {
    matrix
        .values
        .chunks(matrix.cols)
        .map(<[f64]>::to_vec)
        .collect()
}

fn materialize(rows: &NumericView) -> OperationRows {
    OperationRows {
        sample_ids: rows.sample_ids.clone(),
        values: values(&rows.x),
    }
}

/// Live data handles for public non-predictor results. Read each terminal
/// handle before its scheduler run lease expires.
#[derive(Clone)]
pub struct FeatureStore(pub(super) Arc<SharedState>);

impl FeatureStore {
    /// Fitted steps that the next REFIT loads, by node. Those of a model are the steps on
    /// its target.
    pub(crate) fn keep(&self, states: crate::methods::KeptStates) {
        self.0.kept.set(states).expect("a new feature store");
    }

    /// Let the steps note what the charts of the recipe show.
    pub(crate) fn show(&self, shown: &Arc<ShownSteps>) {
        let shown = self.0.shown.set(Arc::clone(shown));
        assert!(shown.is_ok(), "a new feature store");
    }

    /// The terminal input is the authorized REFIT handle, after filters,
    /// feature projection and any training-only augmentation.
    fn procedure(
        &self,
        step: &crate::pipeline_workflow::NativePipelineStep,
        layout: &Layout,
        rows: &NumericView,
    ) -> Result<OperationBlock> {
        let method = self.0.catalog.method(&step.method_id)?.under(&step.params);
        let declared = FitDeclarations::parse(
            &method,
            &step
                .controller_params()
                .map_err(DagMlError::RuntimeValidation)?,
        )?;
        if let Some(domain) = declared
            .target_domain
            .as_ref()
            .and_then(|name| layout.data.domains.get(name))
        {
            method.check_domain_mode(
                &step.params,
                domain.mode == crate::methods::DomainMode::Paired,
            )?;
        }
        let mut rows = Cow::Borrowed(rows);
        if let Some(target) = declared.y.as_ref().or(declared.labels.as_ref()) {
            let index = rows
                .target_names
                .iter()
                .position(|name| name == &target.target)
                .ok_or_else(|| DagMlError::RuntimeValidation("procedure target absent".into()))?;
            rows = Cow::Owned(target_column(&rows, index)?);
        }
        if method
            .inputs
            .get("labels")
            .is_some_and(|usage| usage == "optional")
            && declared.labels.is_none()
        {
            rows.to_mut().y = None;
            rows.to_mut().y_validity_masks = None;
        }
        if method.uses("y") || method.uses("labels") {
            if let Some(masks) = &rows.y_validity_masks {
                let keep = masks
                    .iter()
                    .map(|row| row.iter().all(|v| *v))
                    .collect::<Vec<_>>();
                if !keep.contains(&true) {
                    return Err(DagMlError::RuntimeValidation(
                        "no observed procedure targets".into(),
                    ));
                }
                rows = Cow::Owned(keep_rows(&rows, &keep));
            }
        }
        let ctx = Context::new().map_err(|e| native_error("context_create", e))?;
        let params = method.procedure_params(&ctx, &step.params)?;
        let scope = projection::Scope {
            node_id: "chart:procedure",
            phase: Phase::Refit,
            fold_id: None,
            params: &step.params,
            units: false,
        };
        let result = layout.invoke(&method, &declared, &rows, scope, None, |inputs| {
            operator_clock(|| roles::run_procedure(&ctx, &step.method_id, Some(&params), inputs))
                .map_err(|e| native_error("terminal procedure", e))
        })?;
        let outputs = crate::procedure_charts::procedure_outputs(&result)
            .map_err(|e| DagMlError::RuntimeValidation(e.to_string()))?;
        Ok(OperationBlock::Procedure {
            phase: Phase::Refit,
            sample_ids: rows.sample_ids.clone(),
            outputs,
        })
    }

    pub(crate) fn run_data(
        &self,
        request: &dag_ml_core::TrainingRequest,
        controllers: &RuntimeControllerRegistry,
        provider: &crate::DatasetPackageMethodsProvider,
        run_id: &str,
        recipe: &crate::pipeline_workflow::NativePipelineRecipe,
    ) -> Result<Vec<OperationBlock>> {
        use dag_ml_core as dag;
        use serde_json::json;
        if recipe.graph_steps().is_empty() {
            let Some(step) = recipe.procedure() else {
                return Ok(Vec::new());
            };
            let ids = if let Some(ids) = request
                .campaign
                .split_invocation
                .as_ref()
                .and_then(|s| s.refit_sample_ids())
            {
                ids.iter().map(ToString::to_string).collect::<Vec<_>>()
            } else {
                provider
                    .relations()
                    .records
                    .iter()
                    .map(|r| r.sample_id.to_string())
                    .collect()
            };
            let rows = provider
                .training_view(run_id, &ids, Phase::Refit)
                .map_err(DagMlError::RuntimeValidation)?;
            let layout = Layout::raw(provider.operands.clone(), &rows)?;
            return Ok(vec![self.procedure(step, &layout, &rows)?]);
        }
        let mut registry = dag::ControllerRegistry::new();
        for manifest in &request.controller_manifests {
            registry.register(manifest.clone())?;
        }
        let plan = dag::build_execution_plan(
            &request.plan_id,
            request.graph.clone(),
            request.campaign.clone(),
            &registry,
        )?;
        if let Some(split) = &plan.campaign.split_invocation {
            dag::admit_fold_set(
                plan.fold_set.as_ref().ok_or_else(|| {
                    DagMlError::RuntimeValidation("missing materialized folds".into())
                })?,
                Some(provider.relations()),
                &[&plan.campaign.leakage_policy, &split.leakage_policy],
            )?;
        }
        let last = &request.graph.nodes.last().unwrap().id;
        let mut blocks = Vec::new();
        for phase in [Phase::FitCv, Phase::Refit] {
            if phase == Phase::FitCv && (plan.fold_set.is_none() || recipe.procedure().is_some()) {
                continue;
            }
            if phase == Phase::Refit && recipe.transformations_only() {
                let rows = provider.dataset_rows().records.iter();
                let held = rows.filter(|row| !row.tags.iter().any(|tag| tag == "partition:train"));
                let ids = held
                    .map(|row| row.sample_id.to_string())
                    .collect::<Vec<_>>();
                if !ids.is_empty() {
                    let rows = provider
                        .training_view(run_id, &ids, Phase::Predict)
                        .map_err(DagMlError::RuntimeValidation)?;
                    self.0.held_out.set(rows).expect("one final fit");
                }
            }
            let mut context = dag::RunContext::new(
                RunId::new(format!("{run_id}:{}", phase.as_str()))?,
                plan.campaign.root_seed,
            );
            context.variant_id = Some(plan.variants[0].variant_id.clone());
            let mut artifacts = dag::InMemoryArtifactStore::new();
            let results = dag::SequentialScheduler
                .execute_campaign_phase_with_data_provider_and_artifact_store(
                    &plan,
                    controllers,
                    provider,
                    &mut artifacts,
                    &mut context,
                    phase,
                )?;
            if phase == Phase::Refit {
                let mut failed = results
                    .iter()
                    .flat_map(|step| &step.rows_without_prediction);
                if let Some((id, reason)) = failed.next() {
                    return Err(DagMlError::RuntimeValidation(format!(
                        "cannot transform `{id}`: {reason}"
                    )));
                }
            }
            for result in results.iter().filter(|result| &result.node_id == last) {
                if self.0.prediction_names.is_some() {
                    let partition = if phase == Phase::Refit {
                        PredictionPartition::Final
                    } else {
                        PredictionPartition::Validation
                    };
                    let prediction = result
                        .predictions
                        .iter()
                        .find(|p| p.partition == partition)
                        .ok_or_else(|| {
                            DagMlError::RuntimeValidation("missing prediction surface".into())
                        })?;
                    let prob = result
                        .classification_probabilities
                        .iter()
                        .find(|p| p.partition == partition);
                    let fitted = if phase == Phase::Refit {
                        let payloads = self
                            .0
                            .exported
                            .lock()
                            .map_err(|_| lock_poisoned("N4ME export"))?;
                        let mut steps = Vec::new();
                        let mut states = Vec::new();
                        for node in &request.graph.nodes {
                            let Some(artifact) = results
                                .iter()
                                .find(|r| r.node_id == node.id)
                                .and_then(|r| r.artifacts.first())
                            else {
                                continue;
                            };
                            let info = self
                                .0
                                .catalog
                                .method(node.params["method_id"].as_str().unwrap())?;
                            let params = node
                                .params
                                .iter()
                                .filter(|(k, _)| info.param(k).is_some())
                                .collect::<BTreeMap<_, _>>();
                            steps.push(json!({"class":node.operator,"params":params}));
                            states.push(&*payloads[&artifact.id]);
                        }
                        Some(
                            crate::n4m_roles::N4mRolePipeline::from_refit_states(
                                &json!({"pipeline":steps}),
                                &states,
                            )
                            .map_err(DagMlError::RuntimeValidation)?,
                        )
                    } else {
                        None
                    };
                    blocks.push(OperationBlock::Prediction {
                        phase,
                        fold_id: result.lineage.fold_id.clone(),
                        prediction: OperationRows {
                            sample_ids: prediction.sample_ids.clone(),
                            values: prediction.values.clone(),
                        },
                        prediction_names: prediction.target_names.clone(),
                        classes: prob.map(|p| p.class_labels.clone()),
                        probabilities: prob.map(|p| p.values.clone()),
                        fitted,
                    });
                    continue;
                }
                let handle = &result.outputs["x_out"];
                let features = self
                    .0
                    .features
                    .lock()
                    .map_err(|_| lock_poisoned("feature store"))?
                    .get(&FeatureScope {
                        run_id: result.lineage.run_id.clone(),
                        variant_id: result.lineage.variant_id.clone(),
                    })
                    .and_then(|scope| scope.get(handle))
                    .ok_or_else(|| DagMlError::RuntimeValidation("missing terminal data".into()))?;
                let rows = &features.fit;
                if let Some(step) = recipe.procedure() {
                    blocks.push(self.procedure(step, &features.layout, rows)?);
                    continue;
                }
                let mut mask = None;
                let mut generated = None;
                match &result.lineage.fit_observation {
                    Some(FitObservation::SampleFilter { .. }) => {
                        let population = provider
                            .relations()
                            .records
                            .iter()
                            .map(|r| r.sample_id.clone())
                            .collect::<Vec<_>>();
                        let ids = if let Some(id) = &result.lineage.fold_id {
                            let mut folds = plan.fold_set.iter().flat_map(|set| &set.folds);
                            let fold = folds.find(|fold| &fold.fold_id == id).unwrap();
                            fold.train_sample_ids.clone()
                        } else {
                            plan.refit_sample_ids().unwrap_or(population)
                        };
                        let kept = rows.sample_ids.iter().collect::<BTreeSet<_>>();
                        mask = Some(TrainingMask {
                            keep: ids.iter().map(|id| kept.contains(id)).collect(),
                            sample_ids: ids,
                        });
                    }
                    Some(FitObservation::SampleAugmentation {
                        generated_count,
                        mixing,
                        origins,
                    }) => {
                        let first = || rows.sample_ids[..*generated_count].to_vec();
                        generated = Some(Box::new(GeneratedRows {
                            parents: origins.clone().unwrap_or_else(first),
                            mixing: mixing.clone(),
                            targets: rows.y.as_ref().map(values),
                            target_names: rows.target_names.clone(),
                            observed: rows.y_validity_masks.clone(),
                        }));
                    }
                    None => {}
                }
                let axis = features.layout.source_axis();
                blocks.push(OperationBlock::Data {
                    coordinates: axis.as_ref().map(|axis| axis.1.clone()),
                    unit: axis.as_ref().map(|axis| axis.0.clone()),
                    held_out: features
                        .test
                        .as_ref()
                        .filter(|_| phase == Phase::Refit)
                        .map(materialize),
                    phase,
                    fold_id: result.lineage.fold_id.clone(),
                    training: materialize(rows),
                    feature_ids: features.layout.columns.clone(),
                    validation: features.validation.as_ref().map(materialize),
                    mask,
                    generated,
                });
            }
        }
        Ok(blocks)
    }
}
