mod fixtures;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use dag_ml_core::*;
use dag_ml_data::{
    CoordinatorDataMaterializationRequest, DataView, MixedColumnValues, NdTensorDType,
    SampleId as DmdSampleId, SourceId,
};
use dag_ml_data_provider::DagMlDataProvider;
use nirs4all_io::core::materialize::loaders::TabularReadLimits;
use nirs4all_io::core::multimodal_import::file_manifest::FileManifest;
use nirs4all_io::multimodal_import::load_file_manifest;
use nirs4all_io_dagml::SourceProvider;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

const MODEL: &str = "model:witness";
const CONTROLLER: &str = "controller:io-witness";
const ORDER: [&str; 3] = ["001", "002", "010"];
const FAMILIES: [&str; 6] = ["weather", "packed", "rgb", "cube", "markers", "table"];

fn failure(error: impl std::fmt::Display) -> DagMlError {
    DagMlError::RuntimeValidation(error.to_string())
}

fn digest(value: Value) -> String {
    format!("{:x}", Sha256::digest(serde_json::to_vec(&value).unwrap()))
}

fn assert_ids(ids: &[DmdSampleId]) {
    assert!(ids.iter().map(DmdSampleId::as_str).eq(ORDER));
}

struct Host {
    sources: BTreeMap<String, SourceProvider>,
    handles: Mutex<Vec<(String, u64, HandleKind)>>,
}

impl Host {
    fn register(&self, source: &str, handle: u64, kind: HandleKind) -> HandleRef {
        let mut handles = self.handles.lock().unwrap();
        handles.push((source.into(), handle, kind.clone()));
        HandleRef {
            handle: handles.len() as u64,
            kind,
            owner_controller: ControllerId::new("controller:io-data").unwrap(),
        }
    }

    fn lookup(&self, handle: &HandleRef) -> (String, u64) {
        let handles = self.handles.lock().unwrap();
        let (source, raw, kind) = &handles[handle.handle as usize - 1];
        assert_eq!(&handle.kind, kind);
        (source.clone(), *raw)
    }

    fn typed_projection(&self, source: &str, raw: u64) -> Result<Value> {
        let provider = &self.sources[source];
        match source {
            "table" => {
                let table = provider.mixed_table_block(raw).map_err(failure)?;
                assert_ids(&table.sample_ids);
                let column = &table.columns[0];
                assert_eq!(column.name, "count");
                assert_eq!(
                    column.validity.as_deref(),
                    Some([true, true, false].as_slice())
                );
                let MixedColumnValues::Integer { values } = &column.data else {
                    panic!("IO must retain integer storage");
                };
                assert_eq!([values[0], values[1]], [i64::MIN, 9_007_199_254_740_993]);
                let MixedColumnValues::Categorical { vocabulary, codes } = &table.columns[1].data
                else {
                    panic!("IO must retain categorical storage");
                };
                assert_eq!(vocabulary, &["wetland", "prairie"]);
                assert_eq!([codes[0], codes[1]], [0, 1]);
                Ok(json!(table))
            }
            "packed" => {
                let series = provider.packed_series_block(raw).map_err(failure)?;
                assert_ids(&series.sample_ids);
                assert_eq!(series.data.presence, [true, true, false]);
                assert_eq!(series.data.offsets, [0, 3, 4, 4]);
                assert_eq!(
                    series.data.time.as_deref(),
                    Some([0.25, 4.5, 11.0, 3.25].as_slice())
                );
                assert_eq!(series.data.time_unit.as_deref(), Some("min"));
                assert_eq!(
                    series.data.values,
                    [40.0, 0.0, 50.0, 0.0, 60.0, 8.0, 80.0, 2.0]
                );
                assert_eq!(
                    series.data.validity.as_deref(),
                    Some([true, false, true, true, true, true, true, true].as_slice())
                );
                Ok(json!(series))
            }
            _ => {
                let (features, mask) = provider.tensor_blocks(raw).map_err(failure)?;
                assert_ids(&features.sample_ids);
                assert_eq!(features.sample_ids, mask.sample_ids);
                assert_eq!(features.observation_ids, mask.observation_ids);
                assert_eq!(features.shape, mask.shape);
                assert_eq!(mask.dtype, NdTensorDType::Bool);
                assert_eq!(mask.data.len(), features.shape.iter().product::<usize>());
                let description = &provider.envelope().metadata["io.dataset_schema"]["sources"][0];
                let axes = &description["native_representation"]["axes"];
                match source {
                    "weather" => {
                        assert_eq!(features.dtype, NdTensorDType::F64);
                        assert_eq!(features.shape, [3, 2, 2]);
                        assert_eq!(axes[1]["unit"], "day");
                        assert_eq!(description["schema"]["io.variable_units"]["rain"], "mm");
                        assert_eq!(mask.data, [1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1]);
                        assert_eq!(
                            features.data,
                            [
                                0.0_f64, 30.0, 0.0, 31.0, 0.0, 42.0, 4.0, 43.0, 20.0, 23.0, 21.0,
                                24.0
                            ]
                            .into_iter()
                            .flat_map(f64::to_le_bytes)
                            .collect::<Vec<_>>()
                        );
                    }
                    "rgb" => {
                        assert_eq!(features.dtype, NdTensorDType::U8);
                        assert_eq!(features.shape, [3, 1, 2, 3]);
                        assert_eq!(
                            axes[3]["coordinate"]["values"]["values"],
                            json!(["R", "G", "B"])
                        );
                        assert_eq!(
                            features.data,
                            [1, 2, 3, 4, 5, 6, 13, 14, 15, 16, 17, 18, 7, 8, 9, 10, 11, 12]
                        );
                    }
                    "cube" => {
                        assert_eq!(features.dtype, NdTensorDType::F32);
                        assert_eq!(features.shape, [3, 1, 2, 2]);
                        assert_eq!(
                            features.row_presence.as_deref(),
                            Some([true, true, false].as_slice())
                        );
                        assert_eq!(axes[3]["unit"], "nm");
                        assert_eq!(
                            axes[3]["coordinate"]["values"]["values"],
                            json!([710.0, 700.0])
                        );
                        assert_eq!(mask.data, [1, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0]);
                        assert_eq!(
                            features.data,
                            [0.0_f32, 0.0, -0.0, 2.5, 5.0, 6.0, 7.0, 8.0, 0.0, 0.0, 0.0, 0.0]
                                .into_iter()
                                .flat_map(f32::to_le_bytes)
                                .collect::<Vec<_>>()
                        );
                    }
                    "markers" => {
                        assert_eq!(features.dtype, NdTensorDType::F32);
                        assert_eq!(features.shape, [3, 2]);
                        assert_eq!(
                            axes[1]["coordinate"]["values"]["values"],
                            json!(["1:10:A:C", "1:20:G:T"])
                        );
                        assert_eq!(mask.data, [1, 0, 1, 1, 1, 1]);
                        assert_eq!(
                            features.data,
                            [0.0_f32, 0.0, 1.0, 2.0, 2.0, 0.0]
                                .into_iter()
                                .flat_map(f32::to_le_bytes)
                                .collect::<Vec<_>>()
                        );
                    }
                    unknown => panic!("unknown fixture source {unknown}"),
                }
                Ok(json!([features, mask, description]))
            }
        }
    }

    fn release_all(&self) {
        let mut handles = self.handles.lock().unwrap();
        for (source, raw, kind) in handles.drain(..).rev() {
            if kind == HandleKind::Data {
                assert!(self.sources[&source].release(raw));
            } else if kind == HandleKind::DataView {
                // Refused views may already have been discarded by DAG-ML.
                self.sources[&source].release(raw);
            }
        }
    }
}

impl RuntimeDataProvider for &Host {
    fn materialize(&self, request: &DataMaterializationRequest) -> Result<HandleRef> {
        assert_eq!(request.phase, Phase::Predict);
        let cohort = request
            .predict_cohort
            .as_ref()
            .expect("signed DAG inference scope");
        assert!(cohort.target_content_fingerprint.is_none());
        assert!(cohort
            .physical_sample_ids
            .iter()
            .map(SampleId::as_str)
            .eq(ORDER));
        let source = &request.binding.source_ids[0];
        let provider = &self.sources[source];
        let envelope = provider.envelope();
        let owner_request = CoordinatorDataMaterializationRequest {
            run_id: request.run_id.to_string(),
            node_id: request.node_id.to_string(),
            input_name: request.input_name.clone(),
            phase: request.phase.as_str().into(),
            variant_id: request.variant_id.as_ref().map(ToString::to_string),
            fold_id: request.fold_id.as_ref().map(ToString::to_string),
            request_id: request.binding.request_id.clone(),
            schema_fingerprint: request.binding.schema_fingerprint.clone(),
            plan_fingerprint: request.binding.plan_fingerprint.clone(),
            relation_fingerprint: request.binding.relation_fingerprint.clone(),
            output_representation: envelope.plan.output_representation.clone(),
            source_ids: vec![provider.source_id().clone()],
            require_relations: true,
            // IO's static provider has its original V1 envelope. It admits the
            // runtime-selected IDs through make_view over that exact identity.
            predict_cohort: None,
        };
        let raw = provider
            .materialize(&owner_request)
            .map_err(failure)?
            .handle
            .handle;
        Ok(self.register(source, raw, HandleKind::Data))
    }

    fn make_view(&self, request: &DataViewRequest) -> Result<HandleRef> {
        let (source, data) = self.lookup(&request.data_handle);
        let ids = request
            .view
            .sample_ids
            .as_ref()
            .ok_or_else(|| failure("missing DAG IDs"))?;
        let ids = ids
            .iter()
            .map(|id| DmdSampleId::new(id.as_str()))
            .collect::<dag_ml_data::Result<Vec<_>>>()
            .map_err(failure)?;
        assert_ids(&ids);
        let raw = self.sources[&source]
            .make_view(
                data,
                &DataView {
                    sample_ids: Some(ids),
                    ..DataView::default()
                },
            )
            .map_err(failure)?
            .handle
            .handle;
        Ok(self.register(&source, raw, HandleKind::DataView))
    }

    fn generated_views_enabled(&self) -> bool {
        true
    }

    fn make_view_attested(&self, request: &DataViewRequest) -> Result<AttestedDataView> {
        let handle = self.make_view(request)?;
        let (source, raw) = self.lookup(&handle);
        let provider = &self.sources[&source];
        let records = provider.view_identity(raw).map_err(failure)?.records;
        assert!(records.iter().map(|row| row.sample_id.as_str()).eq(ORDER));
        assert!(records
            .iter()
            .map(|row| row.group_id.as_ref().unwrap().as_str())
            .eq(["g1", "g1", "g2"]));
        assert!(records
            .iter()
            .map(|row| row.metadata["input_origin_id"].as_str().unwrap())
            .eq(["scan-base", "scan-base", "second"]));
        let sample_ids = records
            .iter()
            .map(|row| SampleId::new(row.sample_id.as_str()))
            .collect::<Result<Vec<_>>>()?;
        let content_fingerprint = digest(self.typed_projection(&source, raw)?);
        Ok(AttestedDataView {
            receipt: Some(DataViewReceipt {
                handle: handle.clone(),
                view_key: request.view_key.clone(),
                sample_ids,
                schema_fingerprint: provider.envelope().schema_fingerprint.clone(),
                content_fingerprint,
            }),
            handle,
        })
    }

    fn discard_view(&self, handle: &HandleRef) -> Result<()> {
        let (source, raw) = self.lookup(handle);
        assert!(self.sources[&source].release(raw));
        Ok(())
    }
}

struct InspectingController {
    id: ControllerId,
    host: Arc<Host>,
}

impl RuntimeController for InspectingController {
    fn controller_id(&self) -> &ControllerId {
        &self.id
    }

    fn invoke(&self, task: &NodeTask) -> Result<NodeResult> {
        assert_eq!(task.phase, Phase::Predict);
        assert_eq!(task.data_view_receipts.len(), self.host.sources.len());
        let mut consumption = BTreeMap::new();
        for (key, receipt) in &task.data_view_receipts {
            let (source, raw) = self.host.lookup(&task.input_handles[key]);
            assert_eq!(task.input_handles[key], receipt.handle);
            assert!(receipt.sample_ids.iter().map(SampleId::as_str).eq(ORDER));
            let projection = self.host.typed_projection(&source, raw)?;
            assert_eq!(digest(projection), receipt.content_fingerprint);
            consumption.insert(
                key.clone(),
                DataViewConsumption {
                    receipt: receipt.clone(),
                    read_batches: vec![receipt.sample_ids.clone()],
                    model_calls: vec![ModelInputCall {
                        operation: ModelInputOperation::Predict,
                        sample_ids: receipt.sample_ids.clone(),
                        input_fingerprint: receipt.content_fingerprint.clone(),
                        target_fingerprint: None,
                    }],
                },
            );
        }
        serde_json::from_value(json!({
            "node_id":task.node_plan.node_id, "outputs":{}, "consumed_data_views":consumption,
            "predictions":[{"producer_node":task.node_plan.node_id, "partition":"final",
                "fold_id":task.fold_id, "sample_ids":ORDER, "values":[[1.0],[2.0],[10.0]],
                "target_names":["protein"]}],
            "lineage":{"record_id":"lineage:io-witness", "run_id":task.run_id,
                "node_id":task.node_plan.node_id, "phase":task.phase,
                "controller_id":task.node_plan.controller_id,
                "controller_version":task.node_plan.controller_version, "variant_id":task.variant_id,
                "fold_id":task.fold_id, "params_fingerprint":task.node_plan.params_fingerprint,
                "seed":task.seed}
        })).map_err(failure)
    }
}

fn plan(host: &Host) -> (ExecutionPlan, BTreeMap<String, ExternalDataPlanEnvelope>) {
    let ports: Vec<_> = host.sources.iter().map(|(name, provider)| {
        let source = &provider.envelope().metadata["io.dataset_schema"]["sources"][0];
        let representation = &source["native_representation"];
        assert_eq!(representation["id"], json!(provider.envelope().plan.output_representation));
        json!({"name":name,"accepted_representations":[representation["id"]],
            "accepted_types":[representation["type_id"]],"metadata":{"source_id":name,"opaque":true}})
    }).collect();
    let dsl: PipelineDslSpec = serde_json::from_value(json!({
        "id":"dsl:io-owner-witness", "root_seed":5,
        "steps":[{"kind":"model","id":MODEL,"operator":{"type":"ExternalIoWitness"},
            "model_input":{"ports":ports}}]
    }))
    .unwrap();
    let mut compiled = compile_pipeline_dsl_with_generation(&dsl).unwrap();
    let node = &compiled.graph.nodes[0];
    let mut controller = HostControllerSpec::new(CONTROLLER, "1", NodeKind::Model);
    controller.input_ports = Some(node.ports.inputs.clone());
    controller.output_ports = Some(node.ports.outputs.clone());
    controller.data_requirements = Some(node.metadata[DSL_MODEL_INPUT_METADATA_KEY].clone());
    let mut controllers = ControllerRegistry::new();
    controllers.register(controller.derive().unwrap()).unwrap();

    let mut bindings = Vec::new();
    let mut envelopes = BTreeMap::new();
    for (name, provider) in &host.sources {
        let source = provider.envelope();
        let relations: SampleRelationSet =
            serde_json::from_value(json!(source.coordinator_relations.as_ref().unwrap())).unwrap();
        let content = source.data_content_fingerprint.clone().unwrap();
        let cohort = PredictCohort::from_relations(
            PredictCohortRole::Inference,
            relations.clone(),
            vec!["protein".into()],
            content.clone(),
            None,
        )
        .unwrap();
        let binding = DataBinding {
            node_id: node.id.clone(),
            input_name: name.clone(),
            request_id: format!("read-{name}"),
            schema_fingerprint: source.schema_fingerprint.clone(),
            plan_fingerprint: source.plan_fingerprint.clone(),
            relation_fingerprint: source.relation_fingerprint.clone(),
            output_representation: source.plan.output_representation.to_string(),
            feature_set_id: None,
            source_ids: vec![name.clone()],
            require_relations: true,
            view_policy: DataViewPolicy::default(),
            metadata: BTreeMap::new(),
        };
        envelopes.insert(
            data_binding_requirement_key(&binding.node_id, &binding.input_name),
            ExternalDataPlanEnvelope {
                schema_version: 2,
                schema_fingerprint: binding.schema_fingerprint.clone(),
                plan_fingerprint: binding.plan_fingerprint.clone(),
                relation_fingerprint: binding.relation_fingerprint.clone(),
                data_content_fingerprint: Some(content),
                target_content_fingerprint: None,
                coordinator_relations: Some(relations),
                predict_cohort: Some(cohort),
            },
        );
        bindings.push(binding);
    }
    compiled
        .campaign_template
        .data_bindings
        .insert(node.id.clone(), bindings);
    let plan = build_execution_plan(
        "plan:io-owner-witness",
        compiled.graph,
        compiled.campaign_template,
        &controllers,
    )
    .unwrap();
    (plan, envelopes)
}

fn main() {
    let fixture_path = std::env::args_os()
        .nth(1)
        .expect("pass tagged IO bridge fixture root");
    let fixtures = Path::new(&fixture_path);
    let manifest = FileManifest::from_json(
        &std::fs::read_to_string(fixtures.join("file-manifest-v2/manifest.json")).unwrap(),
    )
    .unwrap();
    let files = fixtures::read_files(fixtures);
    let limits = TabularReadLimits::new(2048, 1024, 100, 100, 16_384);
    let dataset = load_file_manifest(&manifest, &files, limits, 64 * 1024).unwrap();
    let names = FAMILIES;
    for selection in names
        .iter()
        .map(std::slice::from_ref)
        .chain(std::iter::once(names.as_slice()))
    {
        let host = Arc::new(Host {
            sources: selection
                .iter()
                .map(|name| {
                    (
                        (*name).to_owned(),
                        SourceProvider::from_file_dataset(&dataset, &SourceId::new(*name).unwrap())
                            .unwrap(),
                    )
                })
                .collect(),
            handles: Mutex::default(),
        });
        let (plan, envelopes) = plan(&host);
        let bindings = || plan.campaign.data_bindings.values().flatten().cloned();
        let mut bad = envelopes.clone();
        bad.values_mut().next().unwrap().schema_fingerprint = "0".repeat(64);
        assert!(EnvelopeAttestedRuntimeDataProvider::new(host.as_ref(), bindings(), bad).is_err());
        assert!(host.handles.lock().unwrap().is_empty());
        let provider =
            EnvelopeAttestedRuntimeDataProvider::new(host.as_ref(), bindings(), envelopes).unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        controllers
            .register(Box::new(InspectingController {
                id: ControllerId::new(CONTROLLER).unwrap(),
                host: host.clone(),
            }))
            .unwrap();
        let mut ctx = RunContext::new(RunId::new("run:io-witness").unwrap(), Some(5));
        let result = SequentialScheduler.execute_phase_with_data_provider(
            &plan,
            &controllers,
            &provider,
            &mut ctx,
            Phase::Predict,
        );
        host.release_all();
        let result = result.unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(
            result[0].predictions[0].values,
            [vec![1.0], vec![2.0], vec![10.0]]
        );
        println!("DAG task consumed released IO/DMD sources {selection:?} in order {ORDER:?}");
    }
}
