#[path = "support/methods.rs"]
mod test_runtime;
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    use serde_json::json;

    use dag_ml_core::controller_adapter::derive_host_controller_registry;
    use dag_ml_core::data::{DataBinding, ExternalDataPlanEnvelope};
    use dag_ml_core::runtime::{
        DataMaterializationRequest, DataViewRequest, HandleKind, HandleRef, NumericMatrix,
        NumericView, NumericViewData, NumericViewRequest,
    };
    use dag_ml_core::training::TrainingDataIdentity;
    use dag_ml_core::ControllerId;
    use dag_ml_core::*;
    use nirs4all::methods::MethodsRuntime;
    use nirs4all::methods::{
        methods_estimator_host_controller_specs, register_methods_estimator_controllers,
    };
    use std::collections::{BTreeMap, BTreeSet};

    const ENVELOPE: &str =
        include_str!("fixtures/methods/package/data/coordinator_data_plan_envelope_sample12.json");

    fn runtime() -> MethodsRuntime {
        let library = std::env::var_os("NIRS4ALL_METHODS_LIB")
            .expect("native Methods tests require NIRS4ALL_METHODS_LIB");
        MethodsRuntime::configure(library).unwrap()
    }

    fn sample(index: usize) -> SampleId {
        SampleId::new(format!("sample:{index:02}")).unwrap()
    }

    /// Fold, fit sample IDs and prediction sample IDs of one requested view.
    type View = (Option<FoldId>, Vec<SampleId>, Vec<SampleId>);

    /// Provider-owned rows; every requested view is recorded.
    struct Provider {
        rows: BTreeMap<SampleId, (Vec<f64>, f64)>,
        /// A sample whose reference is transported as 0 with a false mask.
        masked: Option<SampleId>,
        /// Coordinator relations attested for the binding, if any.
        relations: Option<dag_ml_core::SampleRelationSet>,
        views: Mutex<Vec<View>>,
        next: AtomicU64,
    }

    impl Provider {
        fn dataset(&self, ids: &[SampleId]) -> NumericView {
            let rows = ids.iter().map(|id| &self.rows[id]).collect::<Vec<_>>();
            let masks = self
                .masked
                .as_ref()
                .map(|masked| ids.iter().map(|id| vec![id != masked]).collect::<Vec<_>>());
            NumericView {
                y_validity_masks: masks,
                sample_ids: ids.to_vec(),
                x: NumericMatrix {
                    values: rows.iter().flat_map(|(x, _)| x.clone()).collect(),
                    rows: rows.len(),
                    cols: rows[0].0.len(),
                },
                y: Some(NumericMatrix {
                    values: ids
                        .iter()
                        .zip(&rows)
                        .map(|(id, (_, y))| {
                            if Some(id) == self.masked.as_ref() {
                                0.0
                            } else {
                                *y
                            }
                        })
                        .collect(),
                    rows: rows.len(),
                    cols: 1,
                }),
                target_names: vec!["y".into()],
            }
        }
    }

    impl RuntimeDataProvider for Provider {
        fn materialize(&self, _: &DataMaterializationRequest) -> Result<HandleRef> {
            Ok(HandleRef {
                handle: self.next.fetch_add(1, Ordering::SeqCst) + 1,
                kind: HandleKind::Data,
                owner_controller: ControllerId::new("controller:data.provider")?,
            })
        }

        fn make_view(&self, _: &DataViewRequest) -> Result<HandleRef> {
            Ok(HandleRef {
                handle: self.next.fetch_add(1, Ordering::SeqCst) + 1,
                kind: HandleKind::DataView,
                owner_controller: ControllerId::new("controller:data.provider")?,
            })
        }

        fn training_data_identity(
            &self,
            binding: &DataBinding,
        ) -> Result<Option<TrainingDataIdentity>> {
            let mut identity = TrainingDataIdentity {
                requirement_key: dag_ml_core::data::data_binding_requirement_key(
                    &binding.node_id,
                    &binding.input_name,
                ),
                schema_fingerprint: "a".repeat(64),
                plan_fingerprint: "b".repeat(64),
                relation_fingerprint: "c".repeat(64),
                data_content_fingerprint: "d".repeat(64),
                target_content_fingerprint: "e".repeat(64),
                identity_fingerprint: String::new(),
            };
            identity.identity_fingerprint = identity.compute_fingerprint()?;
            Ok(Some(identity))
        }

        fn numeric_view_capability(&self) -> Result<()> {
            Ok(())
        }

        fn coordinator_relations(
            &self,
            _binding: &DataBinding,
        ) -> Result<Option<dag_ml_core::SampleRelationSet>> {
            Ok(self.relations.clone())
        }

        fn numeric_view(&self, request: &NumericViewRequest) -> Result<NumericViewData> {
            let fit = request.fit_view.sample_ids.clone().unwrap();
            let predict = request
                .prediction_view
                .as_ref()
                .and_then(|v| v.sample_ids.clone())
                .unwrap_or_default();
            self.views.lock().unwrap().push((
                request.fold_id.clone(),
                fit.clone(),
                predict.clone(),
            ));
            Ok(NumericViewData {
                fit: self.dataset(&fit),
                prediction: (!predict.is_empty()).then(|| self.dataset(&predict)),
            })
        }
    }

    /// 30 samples in 10 groups of 3, two latent directions plus small noise.
    fn provider(shift_samples: &[usize]) -> Provider {
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut next = move || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 11) as f64 / (1u64 << 53) as f64) - 0.5
        };
        let rows = (0..30)
            .map(|i| {
                let (a, b) = (next(), next());
                let x = (0..6)
                    .map(|j| a * (j as f64 + 1.0) + b * (6.0 - j as f64) + 0.01 * next())
                    .collect::<Vec<_>>();
                let mut y = 2.0 * a - b + 0.01 * next();
                if shift_samples.contains(&i) {
                    y += 100.0;
                }
                (sample(i), (x, y))
            })
            .collect();
        Provider {
            rows,
            masked: None,
            relations: None,
            views: Mutex::default(),
            next: AtomicU64::new(0),
        }
    }

    fn request() -> NestedSelectionRequest {
        let envelope: ExternalDataPlanEnvelope = serde_json::from_str(ENVELOPE).unwrap();
        let graph: GraphSpec = serde_json::from_value(json!({
            "id": "graph:probe", "interface": {"inputs": [], "outputs": []},
            "nodes": [{
                "id": "model:probe", "kind": "model",
                "operator": "n4m:models.pls.pls_regression",
                "params": {"method_id": "models.pls.pls_regression", "center_x": true,
                           "scale_x": false, "center_y": true, "scale_y": false},
                "ports": {
                    "inputs": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""}],
                    "outputs": [{"name": "y_hat", "kind": "prediction", "representation": null, "cardinality": "one", "description": ""}]
                },
                "metadata": {}, "seed_label": null
            }],
            "edges": [], "search_space_fingerprint": null, "metadata": {}
        }))
        .unwrap();
        let campaign: CampaignSpec = serde_json::from_value(json!({
            "id": "campaign:probe", "root_seed": 7,
            "data_bindings": {"model:probe": [{
                "node_id": "model:probe", "input_name": "x", "request_id": "probe-x",
                "schema_fingerprint": envelope.schema_fingerprint,
                "plan_fingerprint": envelope.plan_fingerprint,
                "relation_fingerprint": envelope.relation_fingerprint,
                "output_representation": "tabular_numeric", "feature_set_id": "x",
                "source_ids": ["nir"], "require_relations": false
            }]}
        }))
        .unwrap();
        NestedSelectionRequest {
            id: "probe".into(),
            graph,
            campaign,
            target_node: NodeId::new("model:probe").unwrap(),
            candidates: (1..=3)
                .map(|k| NestedSelectionCandidate {
                    candidate_id: format!("n_components:{k:03}"),
                    params: BTreeMap::from([("n_components".into(), json!(k))]),
                })
                .collect(),
            sample_groups: (0..30)
                .map(|i| (sample(i), GroupId::new(format!("group:{}", i / 3)).unwrap()))
                .collect(),
            target_missing_sample_ids: BTreeSet::new(),
            outer: GroupKFoldSpec { n_splits: 5 },
            inner: GroupKFoldSpec { n_splits: 3 },
            selection_metric: RegressionMetricKind::Rmse,
        }
    }

    fn run(provider: &Provider) -> NestedSelectionOutcome {
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();
        execute_nested_selection(&request(), &registry, &controllers, provider).unwrap()
    }

    #[test]
    fn explicit_stack_branch_partition_and_full_fit_select_multiple_native_pls_parameters() {
        if !super::test_runtime::available() {
            return;
        }
        native_stack(false);
    }

    #[test]
    fn native_linear_stack_selects_two_affine_views_and_meta_strength() {
        if !super::test_runtime::available() {
            return;
        }
        native_stack(true);
    }

    fn native_stack(linear_ridge: bool) {
        let mut request = request();
        let data = provider(&[]);
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();
        let samples = request.sample_groups.keys().cloned().collect::<Vec<_>>();
        let mut folds = request
            .outer
            .split_with_target_missing(
                "declared-stack-folds",
                &samples,
                &request.sample_groups,
                &request.target_missing_sample_ids,
            )
            .unwrap();
        // This is a declared partition, not a row-order convention.
        folds.sample_ids.reverse();
        let mut ridge_request = request.clone();
        ridge_request.id = "probe-ridge".into();
        ridge_request.graph.nodes[0].operator =
            serde_json::from_value(json!("n4m:models.regularized.ridge")).unwrap();
        ridge_request.graph.nodes[0].params = BTreeMap::from([
            ("method_id".into(), json!("models.regularized.ridge")),
            ("center_x".into(), json!(true)),
            ("scale_x".into(), json!(false)),
            ("center_y".into(), json!(true)),
        ]);
        ridge_request.candidates = [0.03, 0.3, 3.0]
            .into_iter()
            .enumerate()
            .map(|(i, alpha)| NestedSelectionCandidate {
                candidate_id: format!("ridge:{i}"),
                params: BTreeMap::from([("alpha".into(), json!(alpha))]),
            })
            .collect();
        if linear_ridge {
            request.graph.nodes[0] = ridge_request.graph.nodes[0].clone();
            request.candidates = ridge_request.candidates.clone();
            let detrend_id = NodeId::new("transform:detrend").unwrap();
            request.graph.nodes.push(serde_json::from_value(json!({
                "id": detrend_id, "kind": "transform", "operator": "n4m:preprocessing.baselines.detrend",
                "params": {"method_id": "preprocessing.baselines.detrend", "polyorder": 1},
                "ports": {
                    "inputs": [{"name": "x", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"}],
                    "outputs": [{"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one"}]
                }
            })).unwrap());
            request.graph.edges.push(serde_json::from_value(json!({
                "source": {"node_id": detrend_id, "port_name": "x_out"},
                "target": {"node_id": request.target_node, "port_name": "x"},
                "contract": {"kind": "data", "representation": "tabular_numeric", "requires_oof": false,
                    "requires_fold_alignment": true, "propagates_lineage": true}
            })).unwrap());
            let mut bindings = request
                .campaign
                .data_bindings
                .remove(&request.target_node)
                .unwrap();
            bindings[0].node_id = detrend_id.clone();
            request.campaign.data_bindings.insert(detrend_id, bindings);
        }
        let pls_id = request.target_node.clone();
        let ridge_id = NodeId::new("base:ridge").unwrap();
        ridge_request.target_node = ridge_id.clone();
        ridge_request.graph.nodes[0].id = ridge_id.clone();
        let mut bindings = ridge_request
            .campaign
            .data_bindings
            .remove(&pls_id)
            .unwrap();
        bindings[0].node_id = ridge_id.clone();
        ridge_request
            .campaign
            .data_bindings
            .insert(ridge_id.clone(), bindings);
        let scope_overrides: BTreeMap<_, _> = if linear_ridge {
            folds
                .folds
                .iter()
                .enumerate()
                .map(|(index, fold)| {
                    let folds = folds
                        .nested_fold_set(&NestedCvSpec::GroupKFold(request.inner.clone()), fold)
                        .unwrap();
                    let candidates = ridge_request
                        .candidates
                        .iter()
                        .map(|candidate| {
                            let mut candidate = candidate.clone();
                            let alpha = candidate.params["alpha"].as_f64().unwrap();
                            candidate
                                .params
                                .insert("alpha".into(), json!(alpha * (index + 1) as f64));
                            candidate
                        })
                        .collect();
                    (
                        fold.fold_id.clone(),
                        NestedStackScope {
                            folds,
                            candidates: BTreeMap::from([(ridge_id.clone(), candidates)]),
                        },
                    )
                })
                .collect()
        } else {
            BTreeMap::new()
        };
        let meta = NodeId::new("meta:ridge").unwrap();
        let stack_request = NestedStackSelectionRequest {
            meta_node: meta.clone(),
            target_name: "y".into(),
            scope_overrides: scope_overrides.clone(),
            full_fit_folds: BTreeMap::new(),
            outer_folds: folds.clone(),
            branches: vec![ridge_request.clone(), request.clone()],
        };
        if linear_ridge {
            let mut invalid = stack_request.clone();
            let scope = invalid.scope_overrides.values_mut().next().unwrap();
            scope.folds.parent_outer_fold_id = FoldId::new("unrelated-parent").unwrap();
            let error = execute_nested_stack_selection(
                &invalid,
                &registry,
                &controllers,
                &data,
                &BuiltinNestedSelectionMetrics,
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("does not match outer fold"),
                "{error}"
            );
        }
        let result = execute_nested_stack_selection(
            &stack_request,
            &registry,
            &controllers,
            &data,
            &BuiltinNestedSelectionMetrics,
        )
        .unwrap();
        let outcome = &result.branches[&pls_id].outer;
        let ridge_outcome = &result.branches[&ridge_id].outer;
        let expected = &result.calibration;
        assert_eq!(outcome.outer_fold_set, folds);
        assert!(outcome
            .oof
            .windows(2)
            .all(|rows| rows[0].sample_id < rows[1].sample_id));
        for scope in &outcome.scopes {
            let outer = folds
                .folds
                .iter()
                .find(|f| f.fold_id == scope.outer_fold_id)
                .unwrap();
            scope.inner_fold_set.validate_for_outer(outer).unwrap();
            assert_eq!(scope.candidates.len(), request.candidates.len());
        }
        assert_eq!(expected.features.sample_ids, folds.sample_ids);
        assert_eq!(
            expected.features.columns,
            ["base:ridge__y", "model:probe__y"]
        );
        for (i, id) in folds.sample_ids.iter().enumerate() {
            let pls_row = outcome.oof.iter().find(|row| row.sample_id == *id).unwrap();
            let ridge_row = ridge_outcome
                .oof
                .iter()
                .find(|row| row.sample_id == *id)
                .unwrap();
            assert_eq!(
                expected.features.values[i],
                [ridge_row.prediction, pls_row.prediction]
            );
            assert_eq!(expected.targets.values[i], [pls_row.y_true]);
        }
        let mut wrong = ridge_outcome.clone();
        wrong.oof[0].outer_fold_id = FoldId::new("wrong_fold").unwrap();
        assert!(join_nested_selection_branches(
            meta,
            "y",
            &[(&ridge_id, &wrong), (&pls_id, outcome)],
            &folds.sample_ids,
        )
        .is_err());
        let full = &result.branches[&pls_id].full_fit;
        let ridge_full = &result.branches[&ridge_id].full_fit;
        assert_eq!(full.n_fits, folds.folds.len() * request.candidates.len());
        assert_eq!(
            ridge_full.n_fits,
            folds.folds.len() * ridge_request.candidates.len()
        );
        if !linear_ridge {
            assert_eq!(full.decision.selected_candidate_id, "n_components:003");
        }
        let context = n4m::Context::new().unwrap();
        let fit_native = |selection: &NestedSelectionRequest,
                          selected: &FitOnlySelectionOutcome| {
            let model_id = selection.graph.nodes[0].params["method_id"]
                .as_str()
                .unwrap();
            let candidate = selection
                .candidates
                .iter()
                .find(|candidate| candidate.candidate_id == selected.decision.selected_candidate_id)
                .unwrap();
            let mut params = n4m::roles::Params::new(&context, model_id).unwrap();
            for (name, value) in selection.graph.nodes[0]
                .params
                .iter()
                .filter(|(name, _)| name.as_str() != "method_id")
                .chain(candidate.params.iter())
            {
                let value = if let Some(value) = value.as_bool() {
                    n4m::roles::ParamValue::Bool(value)
                } else if let Some(value) = value.as_i64() {
                    n4m::roles::ParamValue::Int(value)
                } else {
                    n4m::roles::ParamValue::Double(value.as_f64().unwrap())
                };
                params.set(name, &value).unwrap();
            }
            let mut steps = Vec::new();
            if selection.graph.nodes.len() > 1 {
                steps.push(("preprocessing.baselines.detrend", None));
            }
            steps.push((model_id, Some(&params)));
            let mut model = n4m::roles::RolePipeline::new(&context, &steps).unwrap();
            let n_rows = folds.sample_ids.len();
            let spectra = folds
                .sample_ids
                .iter()
                .flat_map(|id| data.rows[id].0.iter().copied())
                .collect::<Vec<_>>();
            let targets = folds
                .sample_ids
                .iter()
                .map(|id| data.rows[id].1)
                .collect::<Vec<_>>();
            let x = n4m::MatrixRef::row_major(&spectra, n_rows, 6).unwrap();
            let y = n4m::MatrixRef::row_major(&targets, n_rows, 1).unwrap();
            model
                .fit(&context, &n4m::roles::FitInputs::new(x).y(y))
                .unwrap();
            model
        };
        let pls = fit_native(&request, full);
        let ridge = fit_native(&ridge_request, ridge_full);
        let mut meta_alpha = 0.01;
        let mut meta_selection = None;
        if linear_ridge {
            let mut meta_request = ridge_request.clone();
            meta_request.id = "probe-meta".into();
            meta_request.candidates = [0.001, 0.01, 0.1]
                .into_iter()
                .enumerate()
                .map(|(i, alpha)| NestedSelectionCandidate {
                    candidate_id: format!("meta:{i}"),
                    params: BTreeMap::from([("alpha".into(), json!(alpha))]),
                })
                .collect();
            let meta_data = Provider {
                rows: expected
                    .features
                    .sample_ids
                    .iter()
                    .enumerate()
                    .map(|(i, id)| {
                        (
                            id.clone(),
                            (
                                expected.features.values[i].clone(),
                                expected.targets.values[i][0],
                            ),
                        )
                    })
                    .collect(),
                masked: None,
                relations: None,
                views: Mutex::default(),
                next: AtomicU64::new(0),
            };
            let selected = select_parameters_for_full_fit(
                &meta_request,
                &folds,
                &registry,
                &controllers,
                &meta_data,
                &BuiltinNestedSelectionMetrics,
            )
            .unwrap();
            meta_alpha = meta_request
                .candidates
                .iter()
                .find(|candidate| candidate.candidate_id == selected.decision.selected_candidate_id)
                .unwrap()
                .params["alpha"]
                .as_f64()
                .unwrap();
            meta_selection = Some(selected.decision);
        }
        let mut meta_params =
            n4m::roles::Params::new(&context, "models.regularized.ridge").unwrap();
        meta_params
            .set("alpha", &n4m::roles::ParamValue::Double(meta_alpha))
            .unwrap();
        meta_params
            .set("scale_x", &n4m::roles::ParamValue::Bool(false))
            .unwrap();
        let mut meta =
            n4m::roles::Estimator::new(&context, "models.regularized.ridge", Some(&meta_params))
                .unwrap();
        let oof = expected
            .features
            .values
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let target = expected
            .targets
            .values
            .iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        let oof = n4m::MatrixRef::row_major(&oof, folds.sample_ids.len(), 2).unwrap();
        let target = n4m::MatrixRef::row_major(&target, folds.sample_ids.len(), 1).unwrap();
        meta.fit(&context, &n4m::roles::FitInputs::new(oof).y(target))
            .unwrap();
        let raw_query = [0.2, 0.1, 0.3, 0.5, 0.9, 1.2, -0.5, 0.4, 0.8, 1.1, 1.2, 1.6];
        let query = n4m::MatrixRef::row_major(&raw_query, 2, 6).unwrap();
        let left = pls.predict(&context, query, None).unwrap();
        let right = ridge.predict(&context, query, None).unwrap();
        let meta_query = [right.data[0], left.data[0], right.data[1], left.data[1]];
        let meta_query = n4m::MatrixRef::row_major(&meta_query, 2, 2).unwrap();
        let prediction = meta.predict(&context, meta_query).unwrap();
        assert_eq!((prediction.rows, prediction.cols), (2, 1));
        assert!(prediction.data.iter().all(|value| value.is_finite()));
        let mut evidence = serde_json::json!({
            "calibration": expected,
            "folds": folds,
            "pls_scopes": outcome.scopes,
            "ridge_scopes": ridge_outcome.scopes,
            "pls_final": full.decision,
            "ridge_final": ridge_full.decision,
            "q_raw": raw_query,
            "q_prediction": prediction.data,
            "x_train": folds.sample_ids.iter().map(|id| &data.rows[id].0).collect::<Vec<_>>(),
        });
        if linear_ridge {
            evidence["model"] = json!("linear_ridge_stack");
            let scope = evidence
                .as_object_mut()
                .unwrap()
                .remove("pls_scopes")
                .unwrap();
            let decision = evidence
                .as_object_mut()
                .unwrap()
                .remove("pls_final")
                .unwrap();
            evidence["detrend_scopes"] = scope;
            evidence["detrend_final"] = decision;
            evidence["meta_selection"] = json!(meta_selection);
            evidence["ridge_scope_candidates"] = json!(scope_overrides
                .iter()
                .map(|(id, scope)| { (id, &scope.candidates[&ridge_id]) })
                .collect::<BTreeMap<_, _>>());
        }
        println!("STACK_PORTABLE_NATIVE {evidence}");
        let mut unrelated = folds.clone();
        unrelated.sample_groups = BTreeMap::new();
        assert!(select_parameters_for_full_fit(
            &request,
            &unrelated,
            &registry,
            &controllers,
            &data,
            &BuiltinNestedSelectionMetrics,
        )
        .is_err());
    }

    #[test]
    fn nested_selection_owns_grouped_loops_without_leaking_outer_rows() {
        if !super::test_runtime::available() {
            return;
        }
        let provider = provider(&[]);
        let outcome = run(&provider);
        assert_eq!(outcome.scopes.len(), 5);
        assert_eq!(outcome.oof.len(), 30);
        // 5 outer folds x (3 candidates x 3 inner folds + 1 selected fit).
        assert_eq!(outcome.n_fits, 50);
        let groups = &request().sample_groups;
        for fold in &outcome.outer_fold_set.folds {
            let validation_groups = fold
                .validation_sample_ids
                .iter()
                .map(|id| &groups[id])
                .collect::<BTreeSet<_>>();
            assert!(fold
                .train_sample_ids
                .iter()
                .all(|id| !validation_groups.contains(&groups[id])));
        }
        for (fold_id, fit, predict) in provider.views.lock().unwrap().iter() {
            let fold_id = fold_id.as_ref().unwrap();
            assert!(fit.iter().all(|id| !predict.contains(id)));
            if let Some((outer, _)) = fold_id.as_str().split_once(".inner.") {
                let outer = outcome
                    .outer_fold_set
                    .folds
                    .iter()
                    .find(|f| f.fold_id.as_str() == outer)
                    .unwrap();
                assert!(fit
                    .iter()
                    .chain(predict)
                    .all(|id| outer.train_sample_ids.contains(id)));
            }
        }
        for (scope, fold) in outcome.scopes.iter().zip(&outcome.outer_fold_set.folds) {
            assert_eq!(scope.outer_fold_id, fold.fold_id);
            for row in outcome
                .oof
                .iter()
                .filter(|r| r.outer_fold_id == fold.fold_id)
            {
                assert_eq!(row.y_true, provider.rows[&row.sample_id].1);
            }
            // Two latent directions: one component is not enough.
            assert_ne!(scope.decision.selected_candidate_id, "n_components:001");
        }
        assert!(outcome.model_metrics["rmse"] < 0.05);
    }

    #[test]
    fn derived_selection_folds_take_their_groups_from_the_relations() {
        if !super::test_runtime::available() {
            return;
        }
        let groups = request().sample_groups;
        let relations = |moved: Option<usize>| dag_ml_core::SampleRelationSet {
            records: groups
                .iter()
                .enumerate()
                .map(|(index, (id, group))| {
                    let mut record = dag_ml_core::SampleRelation::new(
                        dag_ml_core::ObservationId::new(format!("obs:{index:02}")).unwrap(),
                        id.clone(),
                    );
                    record.group_id = Some(if moved == Some(index) {
                        GroupId::new("group:moved").unwrap()
                    } else {
                        group.clone()
                    });
                    record
                })
                .collect(),
        };
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();

        let mut agreeing = provider(&[]);
        agreeing.relations = Some(relations(None));
        execute_nested_selection(&request(), &registry, &controllers, &agreeing).unwrap();

        // The declared groups disagree with the attested relation group of
        // one sample: every derived FoldSet is refused before any fit.
        let mut disagreeing = provider(&[]);
        disagreeing.relations = Some(relations(Some(4)));
        let error = execute_nested_selection(&request(), &registry, &controllers, &disagreeing)
            .expect_err("derived folds must follow the relation groups");
        assert!(error.to_string().contains("in relations but"), "{error}");
        assert!(disagreeing.views.lock().unwrap().is_empty());
    }

    /// Delegates to one native registration (whose controllers share their
    /// feature store) and records every node result it returns.
    struct Recording {
        id: ControllerId,
        inner: std::sync::Arc<RuntimeControllerRegistry>,
        results: std::sync::Arc<Mutex<Vec<dag_ml_core::runtime::NodeResult>>>,
    }

    impl Recording {
        fn inner(&self) -> &dyn dag_ml_core::runtime::RuntimeController {
            self.inner.get(&self.id).unwrap()
        }

        fn record(
            &self,
            result: Result<dag_ml_core::runtime::NodeResult>,
        ) -> Result<dag_ml_core::runtime::NodeResult> {
            if let Ok(result) = &result {
                self.results.lock().unwrap().push(result.clone());
            }
            result
        }
    }

    impl dag_ml_core::runtime::RuntimeController for Recording {
        fn controller_id(&self) -> &ControllerId {
            &self.id
        }

        fn invoke(
            &self,
            task: &dag_ml_core::runtime::NodeTask,
        ) -> Result<dag_ml_core::runtime::NodeResult> {
            self.record(self.inner().invoke(task))
        }

        fn retain_run_resources(
            &self,
            run_id: &dag_ml_core::RunId,
            variant_id: Option<&dag_ml_core::VariantId>,
        ) -> Result<Option<std::sync::Arc<dyn std::fmt::Debug + Send + Sync>>> {
            self.inner().retain_run_resources(run_id, variant_id)
        }

        fn requires_refit_target(&self, node: &dag_ml_core::NodePlan) -> Result<bool> {
            self.inner().requires_refit_target(node)
        }

        fn take_fitted_class_domain(
            &self,
            node_id: &NodeId,
            phase: dag_ml_core::Phase,
            fold_id: Option<&FoldId>,
        ) -> Result<Option<Vec<i64>>> {
            self.inner()
                .take_fitted_class_domain(node_id, phase, fold_id)
        }

        fn invoke_with_data_provider_and_prediction_ports(
            &self,
            task: &dag_ml_core::runtime::NodeTask,
            data_provider: &dyn RuntimeDataProvider,
            prediction_ports: &[String],
        ) -> Result<dag_ml_core::runtime::NodeResult> {
            self.record(self.inner().invoke_with_data_provider_and_prediction_ports(
                task,
                data_provider,
                prediction_ports,
            ))
        }
    }

    #[test]
    fn mixup_parents_share_their_group_safe_fit_scope_in_nested_selection() {
        if !super::test_runtime::available() {
            return;
        }
        let mut request = request();
        let augmenter = NodeId::new("augmentation:mixup").unwrap();
        let mut graph = serde_json::to_value(&request.graph).unwrap();
        let mut model = graph["nodes"][0].clone();
        let mut mixup = model.clone();
        mixup["id"] = json!(augmenter);
        mixup["kind"] = json!("augmentation");
        mixup["operator"] = json!("n4m:augmentation.mixup.mixup");
        mixup["params"] = json!({"method_id": "augmentation.mixup.mixup", "alpha": 0.4, "seed": 3, "per_batch": false});
        mixup["ports"]["outputs"] = json!([{"name": "x_out", "kind": "data", "representation": "tabular_numeric", "cardinality": "one", "description": ""}]);
        model["ports"]["inputs"][0]["name"] = json!("x");
        graph["nodes"] = json!([mixup, model]);
        graph["edges"] = json!([{
            "source": {"node_id": augmenter, "port_name": "x_out"},
            "target": {"node_id": "model:probe", "port_name": "x"},
            "contract": {"kind": "data", "representation": "tabular_numeric", "requires_oof": false, "requires_fold_alignment": true, "propagates_lineage": true}
        }]);
        request.graph = serde_json::from_value(graph).unwrap();
        let mut binding = request
            .campaign
            .data_bindings
            .remove(&request.target_node)
            .unwrap();
        binding[0].node_id = augmenter.clone();
        request
            .campaign
            .data_bindings
            .insert(augmenter.clone(), binding);
        request.campaign.shape_plans.insert(
            augmenter.clone(),
            serde_json::from_value(json!({"node_id": augmenter,
                "augmentation_policy": {"sample_scope": "train_only", "feature_scope": "none"}}))
            .unwrap(),
        );

        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut native = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut native, runtime).unwrap();
        let native = std::sync::Arc::new(native);
        let results = std::sync::Arc::new(Mutex::new(Vec::new()));
        let mut controllers = RuntimeControllerRegistry::new();
        for id in ["controller:n4m.augmenter", "controller:n4m.regressor"] {
            controllers
                .register(Box::new(Recording {
                    id: ControllerId::new(id).unwrap(),
                    inner: native.clone(),
                    results: results.clone(),
                }))
                .unwrap();
        }
        let provider = provider(&[]);
        let outcome =
            execute_nested_selection(&request, &registry, &controllers, &provider).unwrap();
        assert_eq!(outcome.oof.len(), 30);

        let groups = &request.sample_groups;
        let views = provider.views.lock().unwrap();
        let mut checked = 0;
        for result in results
            .lock()
            .unwrap()
            .iter()
            .filter(|r| r.node_id == augmenter)
        {
            let Some(dag_ml_core::runtime::FitObservation::SampleAugmentation {
                mixing: Some(mixing),
                ..
            }) = &result.lineage.fit_observation
            else {
                panic!("missing Mixup lineage")
            };
            let fold_id = result.lineage.fold_id.as_ref().unwrap();
            let (_, fit, predict) = views
                .iter()
                .find(|(view_fold, _, _)| view_fold.as_ref() == Some(fold_id))
                .unwrap();
            let validation_groups = predict
                .iter()
                .map(|id| &groups[id])
                .collect::<BTreeSet<_>>();
            assert_eq!(mixing.len(), fit.len());
            for mix in mixing {
                // Origin and partner: the same fit scope, no validation group.
                assert!(fit.contains(&mix.partner), "{fold_id}");
                assert!(
                    !validation_groups.contains(&groups[&mix.partner]),
                    "{fold_id}"
                );
            }
            if let Some((outer, _)) = fold_id.as_str().split_once(".inner.") {
                let outer = outcome
                    .outer_fold_set
                    .folds
                    .iter()
                    .find(|f| f.fold_id.as_str() == outer)
                    .unwrap();
                assert!(mixing
                    .iter()
                    .all(|mix| outer.train_sample_ids.contains(&mix.partner)));
            }
            checked += 1;
        }
        // 5 outer folds x (3 candidates x 3 inner folds + 1 selected fit).
        assert_eq!(checked, 50);
    }

    #[test]
    fn outer_validation_targets_never_reach_their_inner_selection() {
        if !super::test_runtime::available() {
            return;
        }
        let base = run(&provider(&[]));
        let fold = &base.outer_fold_set.folds[0];
        let shifted = fold
            .validation_sample_ids
            .iter()
            .map(|id| id.as_str()[7..].parse::<usize>().unwrap())
            .collect::<Vec<_>>();
        let changed = run(&provider(&shifted));
        assert_eq!(base.scopes[0].candidates, changed.scopes[0].candidates);
        assert_eq!(base.scopes[0].decision, changed.scopes[0].decision);
        let prediction = |o: &NestedSelectionOutcome, id: &SampleId| {
            o.oof
                .iter()
                .find(|r| &r.sample_id == id)
                .unwrap()
                .prediction
        };
        for id in &fold.validation_sample_ids {
            assert_eq!(prediction(&base, id), prediction(&changed, id));
        }
    }

    #[test]
    fn target_missing_samples_never_reach_nested_fits_or_outer_oof() {
        if !super::test_runtime::available() {
            return;
        }
        let provider = provider(&[]);
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();
        let mut request = request();
        let missing = BTreeSet::from([sample(4), sample(17)]);
        request.target_missing_sample_ids = missing.clone();
        let outcome =
            execute_nested_selection(&request, &registry, &controllers, &provider).unwrap();
        let declared = missing.iter().cloned().collect::<Vec<_>>();
        assert_eq!(outcome.outer_fold_set.target_missing_sample_ids, declared);
        assert_eq!(outcome.oof.len(), 28);
        assert!(outcome
            .oof
            .iter()
            .all(|row| !missing.contains(&row.sample_id)));
        for scope in &outcome.scopes {
            assert_eq!(
                scope
                    .inner_fold_set
                    .inner_fold_set
                    .target_missing_sample_ids,
                declared
            );
        }
        let views = provider.views.lock().unwrap();
        assert!(!views.is_empty());
        for (_, fit, predict) in views.iter() {
            assert!(fit.iter().chain(predict).all(|id| !missing.contains(id)));
        }
    }

    #[test]
    fn refuses_more_outer_folds_than_groups_before_any_fit() {
        if !super::test_runtime::available() {
            return;
        }
        let provider = provider(&[]);
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();
        let mut request = request();
        request.outer = GroupKFoldSpec { n_splits: 11 };
        assert!(execute_nested_selection(&request, &registry, &controllers, &provider).is_err());
        request.outer = GroupKFoldSpec { n_splits: 5 };
        request.inner = GroupKFoldSpec { n_splits: 9 };
        assert!(execute_nested_selection(&request, &registry, &controllers, &provider).is_err());
        assert!(provider.views.lock().unwrap().is_empty());
    }

    #[test]
    fn masked_references_are_refused_rather_than_read_as_values() {
        if !super::test_runtime::available() {
            return;
        }
        let mut provider = provider(&[]);
        provider.masked = Some(sample(4));
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();
        let error = execute_nested_selection(&request(), &registry, &controllers, &provider)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("unsupported for nested selection"),
            "{error}"
        );
        assert!(
            error.contains("outer fold `fold0` candidate `n_components:001`"),
            "{error}"
        );
    }

    /// Host metrics that count their calls and score every candidate alike.
    struct Constant(Mutex<usize>);

    impl NestedSelectionMetrics for Constant {
        fn regression_metric(
            &self,
            _: RegressionMetricKind,
            y_true: &[f64],
            y_pred: &[f64],
        ) -> Result<f64> {
            assert_eq!(y_true.len(), y_pred.len());
            *self.0.lock().unwrap() += 1;
            Ok(1.0)
        }
    }

    #[test]
    fn host_metrics_decide_while_dag_ml_keeps_the_tie_rule() {
        if !super::test_runtime::available() {
            return;
        }
        let provider = provider(&[]);
        let runtime = runtime();
        let registry = derive_host_controller_registry(
            &methods_estimator_host_controller_specs(&runtime).unwrap(),
        )
        .unwrap();
        let mut controllers = RuntimeControllerRegistry::new();
        register_methods_estimator_controllers(&mut controllers, runtime).unwrap();
        let metrics = Constant(Mutex::new(0));
        let outcome = execute_nested_selection_with_metrics(
            &request(),
            &registry,
            &controllers,
            &provider,
            &metrics,
        )
        .unwrap();
        // 5 outer folds x 3 candidates, then mse, rmse and mae of the OOF.
        assert_eq!(*metrics.0.lock().unwrap(), 5 * 3 + 3);
        for scope in &outcome.scopes {
            assert!(scope.candidates.iter().all(|c| c.score == 1.0));
            assert_eq!(scope.decision.selected_candidate_id, "n_components:001");
        }
        assert_eq!(outcome.model_metrics["rmse"], 1.0);
        // The default provider selects two components on the same data.
        let builtin = run(&provider);
        assert!(builtin
            .scopes
            .iter()
            .all(|s| s.decision.selected_candidate_id != "n_components:001"));
    }
}
