use dag_ml_core::artifact_facets::*;
use dag_ml_core::facet_refusal::*;
use dag_ml_core::ArtifactLoadMode;

use std::collections::{BTreeMap, BTreeSet};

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
        let (root, request, cohort, envelopes) = admitted.into_parts();
        if let Some(package) = root.predictor_package() {
            if package
                .artifact_bindings
                .iter()
                .any(|binding| binding.load_mode != ArtifactLoadMode::NativePortable)
            {
                return Err(FacetRefusal::MissingTrust);
            }
        } else if root.initial_refit_package().is_none() {
            return Err(unsupported_payload("native PREDICT root"));
        }
        match (
            root.predictor_package(),
            root.initial_refit_package(),
            &request,
        ) {
            (Some(package), _, FacetPredictRequest::Replay(request)) => {
                let mut predictor =
                    crate::methods::MethodsPredictor::open(package.clone(), runtime, &[], &run_id)?;
                let inputs = cohort.datasets.into_iter();
                let rows = crate::methods::MethodsCohort {
                    request: request.clone(),
                    envelopes,
                    inputs: inputs
                        .map(|(key, rows)| (key, std::sync::Arc::new(rows)))
                        .collect(),
                    numbered_rows: false,
                };
                let outcome =
                    predictor.replay(rows, run_id, outcome_id, warnings, BTreeMap::new())?;
                predictor.close()?;
                Ok(FacetMethodsReplayOutcome::Predictor(Box::new(outcome)))
            }
            (_, Some(package), FacetPredictRequest::InitialRefit { output_ids }) => {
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
                let sources = crate::methods::SourceColumns::signed(signed)?;
                let labelled = crate::methods::reads_labels(&plan.graph_plan.graph)?;
                let operands =
                    crate::methods::source_operands(&sources, &envelopes, labelled, false)?;
                let features = crate::methods::register_host_feature_store(
                    &mut controllers,
                    runtime,
                    operands,
                    None,
                    None,
                    Some(&plan.graph_plan.graph),
                )?;
                let rows = envelopes.values().filter_map(crate::methods::new_relations);
                let rows = rows.map(|rows| &**rows);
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
