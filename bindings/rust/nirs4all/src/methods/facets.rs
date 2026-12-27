use dag_ml_core::artifact_facets::*;
use dag_ml_core::facet_refusal::*;
use dag_ml_core::ArtifactLoadMode;

use std::collections::{BTreeMap, BTreeSet};
/// Explicit optional native inspection. A configured actual MethodsRuntime is
/// required; the existing inspector calls inspect_n4mm and never hydrates.
pub fn inspect_facet_model_states_with_methods(
    proof: &ValidatedOwnerArtifact,
    runtime: &crate::methods::MethodsRuntime,
) -> FacetResult<Vec<FacetModelStateInspection>> {
    runtime
        .ensure_process_binding()
        .map_err(|source| FacetRefusal::RuntimeUnavailable {
            source: Box::new(source),
        })?;
    let mut report = inspect_facet_model_states(proof)?;
    let raw = raw_model_payloads(proof)?;
    for (item, record) in report.iter_mut().zip(facet_model_records(proof)?) {
        if record.artifact.kind != "n4m_model" {
            item.verdict=FacetLinkVerdict::unverified("native facet inspector does not support this owner state family; bytes remain opaque");
            continue;
        }
        let Some(bytes) = raw.get(&record.artifact.id) else {
            item.verdict = FacetLinkVerdict::unverified(
                "native state bytes are unresolved; metadata alone cannot establish state facts",
            );
            continue;
        };
        let descriptor = crate::methods::inspect_methods_native_predictor_descriptor_v1(
            &record.artifact,
            bytes,
        )?;
        if record
            .artifact
            .native_predictor_descriptor
            .as_ref()
            .is_some_and(|declared| declared != &descriptor)
        {
            return Err(mismatch(
                "actual Methods state inspection mismatches supplied descriptor",
            ));
        }
        item.native_descriptor = Some(descriptor);
        item.verdict = FacetLinkVerdict::comparison(
            true,
            "native state facts reported by actual Methods inspect_n4mm through the configured immutable process library (no hydration)",
        );
    }
    Ok(report)
}

/// Configure an actual owner runtime, preserving availability failures as a
/// distinct typed refusal. This does not hydrate or inspect model state.
pub fn configure_facet_methods_runtime(
    path: impl AsRef<std::path::Path>,
) -> FacetResult<crate::methods::MethodsRuntime> {
    crate::methods::MethodsRuntime::configure(path).map_err(|source| {
        FacetRefusal::RuntimeUnavailable {
            source: Box::new(source),
        }
    })
}

mod facet_methods {
    use super::*;
    use dag_ml_core::runtime::{NumericView, RuntimeControllerRegistry};

    /// One trusted owner snapshot projection. Both fields MUST come from the
    /// same actual IO/DMD snapshot, with owner projection/feature order checked
    /// by its Rust adapter. Separate arbitrary maps or declared hashes alone
    /// do not establish this association. Public fields are adapter inputs,
    /// not executable admission; the frozen/admitted types have private fields.
    pub struct MethodsFacetBinding {
        pub envelope: dag_ml_core::ExternalDataPlanEnvelope,
        pub dataset: NumericView,
    }

    /// Consuming trusted Rust owner boundary. Implement this on the actual
    /// IO/DMD snapshot adapter, not on deserialized assertions. The adapter is
    /// responsible for actual numeric projection and identity from ONE snapshot.
    /// Generic DAG cannot authenticate that owner or recompute its IO hashes.
    pub trait MethodsFacetCohortOwner {
        fn into_bindings(self) -> FacetResult<BTreeMap<String, MethodsFacetBinding>>;
    }

    /// Concrete immutable invocation-local numerical cohort. No Clone/serde,
    /// public fields, setters, loose-map constructor, or post-admission provider.
    pub struct FrozenMethodsFacetCohort {
        envelopes: BTreeMap<String, dag_ml_core::ExternalDataPlanEnvelope>,
        datasets: BTreeMap<String, NumericView>,
    }

    impl FacetReplayCohort for FrozenMethodsFacetCohort {
        fn envelopes(&self) -> &BTreeMap<String, dag_ml_core::ExternalDataPlanEnvelope> {
            &self.envelopes
        }
    }

    /// Freeze the owner projection once. Structural checks below complement,
    /// but do not replace, the actual trusted adapter's value/identity binding.
    pub fn freeze_methods_facet_cohort(
        owner: impl MethodsFacetCohortOwner,
    ) -> FacetResult<FrozenMethodsFacetCohort> {
        let bindings = owner.into_bindings()?;
        if bindings.is_empty() {
            return Err(error("empty owner cohort projection"));
        }
        let mut envelopes = BTreeMap::new();
        let mut datasets = BTreeMap::new();
        for (key, binding) in bindings {
            validate_facet_identifier(&key)?;
            binding.envelope.validate()?;
            binding
                .dataset
                .validate("frozen facet owner projection", false)?;
            let cohort = binding.envelope.predict_cohort.as_ref().ok_or_else(|| {
                FacetRefusal::UnverifiedEvidence {
                    detail: "frozen native input requires the actual V2 PREDICT cohort".into(),
                }
            })?;
            if binding.dataset.sample_ids.iter().collect::<BTreeSet<_>>()
                != cohort.physical_sample_ids.iter().collect::<BTreeSet<_>>()
                || binding.dataset.target_names != cohort.target_names
            {
                return Err(mismatch(
                    "actual owner projection sample/target identities differ from cohort",
                ));
            }
            if binding.dataset.y.is_some() && cohort.target_content_fingerprint.is_none() {
                return Err(mismatch(
                    "target-bearing owner projection has no target content identity",
                ));
            }
            envelopes.insert(key.clone(), binding.envelope);
            datasets.insert(key, binding.dataset);
        }
        Ok(FrozenMethodsFacetCohort {
            envelopes,
            datasets,
        })
    }

    #[derive(Debug)]
    pub enum FacetMethodsReplayOutcome {
        Predictor(Box<dag_ml_core::TrainingReplayOutcome>),
        ChildRefit(Box<dag_ml_core::PortableRefitReplayOutcomeV3>),
        /// The outcome, and the class probabilities and warnings that it has no field for.
        InitialRefit(
            Box<dag_ml_core::InitialRefitReplayOutcome>,
            Vec<dag_ml_core::ClassificationProbabilityBlock>,
            Vec<String>,
        ),
    }

    /// Explicit native execution consumes the private admitted value. Runtime
    /// and output labels are the only late arguments: no data, envelopes,
    /// providers, controller callbacks or capability assertions may replace the
    /// concrete frozen cohort. Existing owner schedulers own all mathematics.
    pub fn execute_admitted_methods_facet_replay(
        admitted: AdmittedFacetReplay<FrozenMethodsFacetCohort>,
        runtime: crate::methods::MethodsRuntime,
        outcome_id: String,
        run_id: dag_ml_core::RunId,
        mut warnings: Vec<String>,
    ) -> FacetResult<FacetMethodsReplayOutcome> {
        // Dynamic: n4m's immutable process loader refuses a different path.
        // Linked: the attested mapped image is re-verified; nothing is opened.
        runtime
            .ensure_process_binding()
            .map_err(|source| FacetRefusal::RuntimeUnavailable {
                source: Box::new(source),
            })?;
        let native = crate::methods::methods_native_controller_ids();
        let (root, request, cohort, envelopes) = admitted.into_parts();
        let plan = if let Some(package) = root.predictor_package() {
            if package
                .artifact_bindings
                .iter()
                .any(|binding| binding.load_mode != ArtifactLoadMode::NativePortable)
            {
                return Err(FacetRefusal::MissingTrust);
            }
            // The replay checks the controllers of a predictor.
            None
        } else if let Some(package) = root.refit_package() {
            Some(&package.outcome.effective_plan)
        } else if root.initial_refit_package().is_some() {
            // Checked below, once the controllers of the graph are registered.
            None
        } else {
            return Err(unsupported_payload("native PREDICT root"));
        };
        for node in plan.into_iter().flat_map(|plan| plan.node_plans.values()) {
            if !native.contains(&node.controller_id) {
                return Err(unsupported_payload(format!(
                    "native controller {}",
                    node.controller_id
                )));
            }
        }
        match (
            root.predictor_package(),
            root.refit_package(),
            root.initial_refit_package(),
            &request,
        ) {
            (Some(package), _, _, FacetPredictRequest::Replay(request)) => {
                Ok(FacetMethodsReplayOutcome::Predictor(Box::new(
                    crate::methods::execute_loaded_methods_predictor_replay(
                        crate::methods::MethodsPortablePredictorReplayInput {
                            package,
                            request,
                            data_envelopes: &envelopes,
                            methods_inputs: &cohort.datasets,
                            runtime,
                            outcome_id,
                            run_id,
                            warnings,
                            diagnostics: BTreeMap::new(),
                        },
                    )?,
                )))
            }
            (_, Some(package), _, FacetPredictRequest::Replay(request)) => {
                Ok(FacetMethodsReplayOutcome::ChildRefit(Box::new(
                    crate::methods::execute_loaded_methods_portable_refit_replay_v3(
                        crate::methods::MethodsPortableRefitReplayInputV3 {
                            package,
                            request,
                            data_envelopes: &envelopes,
                            methods_inputs: &cohort.datasets,
                            runtime,
                            outcome_id,
                            run_id,
                            supplemental_controllers: RuntimeControllerRegistry::new(),
                            warnings,
                            diagnostics: BTreeMap::new(),
                        },
                    )?,
                )))
            }
            (_, _, Some(package), FacetPredictRequest::InitialRefit { output_ids }) => {
                let datasets = cohort.datasets.into_iter();
                let provider = crate::methods::MethodsPortableReplayProvider::new(
                    envelopes.clone(),
                    datasets
                        .map(|(key, rows)| (key, std::sync::Arc::new(rows)))
                        .collect(),
                )?
                .with_sources(&crate::methods::SourceColumns::signed(
                    &package.effective_plan.campaign.metadata,
                )?);
                let mut controllers = RuntimeControllerRegistry::new();
                let plan = &package.effective_plan;
                let signed = &plan.campaign.metadata;
                let graph = signed.contains_key(dag_ml_core::DSL_TRAINING_RECIPE_METADATA_KEY);
                let sources = crate::methods::SourceColumns::signed(signed)?;
                let labelled = crate::methods::reads_labels(&plan.graph_plan.graph)?;
                let operands =
                    crate::methods::source_operands(&sources, &envelopes, labelled, false)?;
                let features = crate::methods::register_methods_for_graph(
                    &mut controllers,
                    runtime,
                    operands,
                    graph.then_some(&plan.graph_plan.graph),
                )?;
                let rows = envelopes.values().filter_map(crate::methods::new_relations);
                features.bind_rows(&rows.collect::<Vec<_>>())?;
                let used = plan.node_plans.values().map(|node| &node.controller_id);
                if let Some(missing) = used.into_iter().find(|id| controllers.get(id).is_none()) {
                    return Err(unsupported_payload(format!("native controller {missing}")));
                }
                let states = package.artifacts.iter().map(|artifact| &artifact.record);
                warnings.extend(crate::methods::host::admit_host_states(states)?);
                let store = dag_ml_core::runtime::InMemoryArtifactStore::new();
                let replay = dag_ml_core::execute_initial_full_refit_prediction(
                    dag_ml_core::InitialRefitReplayInput {
                        package,
                        envelope: envelopes.values().next().expect("admitted cohort"),
                        output_ids,
                        run_id,
                        controllers: &controllers,
                        data_provider: &provider,
                        artifact_store: &store,
                    },
                )?;
                let results = replay.results.into_iter();
                Ok(FacetMethodsReplayOutcome::InitialRefit(
                    Box::new(replay.outcome),
                    results
                        .flat_map(|result| result.classification_probabilities)
                        .collect(),
                    warnings,
                ))
            }
            _ => Err(unsupported_payload("admitted native request combination")),
        }
    }
}

pub use facet_methods::*;
