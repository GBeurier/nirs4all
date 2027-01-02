//! Steps on the target (`y_processing`). A target node passes on its operator only. The
//! model that reads it fits the operators, first one first, on the targets that it learns
//! from, after the filters and the augmenters before it, and gives its predictions in the
//! original unit. The fitted operators are states of the model, beside its own one.

use super::*;
use crate::methods::host::HostRows;
use dag_ml_core::{ControllerManifest, PortCardinality, PortKind, PortSpec};

/// Let the native regressor read a transformed target.
pub(crate) fn admit_target_steps(controllers: &mut Vec<ControllerManifest>) {
    let regressor = n4m_controller_id(N4mRole::Regressor);
    for manifest in controllers {
        if Some(manifest.controller_id.as_str()) == regressor {
            manifest.input_ports.push(PortSpec {
                name: "y".into(),
                kind: PortKind::Target,
                representation: None,
                cardinality: PortCardinality::Optional,
                unit_level: None,
                alignment_key: None,
                target_level: None,
                description: String::new(),
            });
        }
    }
}

/// The operators before a model, first one first.
pub(super) type TargetSteps = Vec<Arc<NodeMethod>>;

fn part(step: usize) -> String {
    format!(":target:{step:02}")
}

/// The number of the step on the target that this state of a model belongs to.
pub(crate) fn target_state_index(artifact: &ArtifactRef) -> Option<usize> {
    let id = artifact.id.as_str();
    let id = id
        .strip_suffix(":refit")
        .or_else(|| Some(id.rsplit_once(":fold:")?.0))?;
    let Some(descriptor) = &artifact.native_estimator_descriptor else {
        return id.rsplit_once(":target:")?.1.parse().ok();
    };
    let owner = n4m_role_from_controller_id(artifact.controller_id.as_str())?;
    let (_, step) = id.rsplit_once(':')?;
    (!descriptor.roles.contains(&owner)).then(|| step.parse().ok())?
}

impl NodeMethod {
    /// Fit a step on the target: its columns are the features of the operator.
    fn fit_target(
        &self,
        context: &Context,
        y: &NumericMatrix,
        weights: Option<Vec<f64>>,
    ) -> Result<Fitted> {
        if let Some(host) = &self.host {
            let rows = HostRows {
                x: Some(y),
                sample_weight: weights,
                ..HostRows::default()
            };
            return host.fit(rows, None);
        }
        let mut estimator = self.estimator(context)?;
        let mut inputs = FitInputs::new(matrix(y)?);
        if let Some(weights) = &weights {
            inputs = inputs.sample_weight(weights);
        }
        operator_clock(|| estimator.fit(context, &inputs))
            .map_err(|error| operator_error("fit on the target", error))?;
        Ok(Fitted::Native(estimator))
    }
}

/// The fitted operators, first one first.
pub(super) struct FittedTarget(pub(super) Vec<Fitted>);

/// The offset and scale of one output under the fitted affine target steps.
/// The intercept changes with the origin, but slopes are differences.
pub(crate) fn target_unit(
    context: &Context,
    steps: BTreeMap<usize, Estimator>,
    cols: usize,
    output: usize,
) -> Result<(f64, f64)> {
    if steps.is_empty() {
        return Ok((0., 1.));
    }
    let target = FittedTarget(steps.into_values().map(Fitted::Native).collect());
    let mut values = vec![0.; 2 * cols];
    values[cols + output] = 1.;
    let y = target.original_unit(
        context,
        NumericMatrix {
            rows: 2,
            cols,
            values: values.into(),
        },
    )?;
    let origin = y.values[output];
    Ok((origin, y.values[cols + output] - origin))
}

impl FittedTarget {
    /// Fit the operators on the observed targets, or load those of a transfer. The rows
    /// hold the targets that the model learns.
    pub(super) fn fit(
        context: &Context,
        steps: &TargetSteps,
        (rows, layout): (&NumericView, &Layout),
        kept: &[StateBytes],
    ) -> Result<(Option<NumericView>, Self)> {
        let mut fitted = Self(Vec::new());
        let Some(y) = rows.y.as_ref().filter(|_| !steps.is_empty()) else {
            return Ok((None, fitted));
        };
        let mut learned = y.clone();
        let complete = rows.y_validity_masks.as_ref().map(|masks| {
            let all = |row: &Vec<bool>| row.iter().all(|cell| *cell);
            keep_rows(rows, &masks.iter().map(all).collect::<Vec<_>>())
        });
        let complete = complete.as_ref().unwrap_or(rows);
        let mut observed = complete.y.clone().expect("the rows have targets");
        for (at, step) in steps.iter().enumerate() {
            let estimator = match kept.get(at) {
                Some(state) => step.import(context, state)?,
                None => {
                    let weights = step.declared.sample_weight.as_ref();
                    let weights = weights.map(|spec| layout.numbers(spec, complete, true));
                    step.fit_target(context, &observed, weights.transpose()?)?
                }
            };
            for values in [&mut observed, &mut learned] {
                *values = estimator.transform(context, values, &[])?;
            }
            fitted.0.push(estimator);
        }
        let mut rows = rows.clone();
        rows.y = Some(learned);
        Ok((Some(rows), fitted))
    }

    pub(super) fn original_unit(
        &self,
        context: &Context,
        mut values: NumericMatrix,
    ) -> Result<NumericMatrix> {
        for estimator in self.0.iter().rev() {
            values = estimator.inverse_transform(context, &values)?;
        }
        Ok(values)
    }
}

impl MethodsEstimatorController {
    /// The steps on the target before this node.
    pub(super) fn target_steps(&self, task: &NodeTask) -> Result<TargetSteps> {
        let mut handles = task.input_handles.values();
        let handle = handles.find(|h| h.owner_controller.as_str() == N4M_TARGET_CONTROLLER);
        // The learner of a residual model learns a difference of predictions, which are
        // in the original unit.
        let Some(handle) = handle.filter(|_| super::super::residual::feature_port(task) == "x")
        else {
            return Ok(Vec::new());
        };
        if self.role == N4mRole::Classifier {
            return Err(DagMlError::RuntimeValidation(format!(
                "classifier `{}` cannot learn a transformed target",
                task.node_plan.node_id
            )));
        }
        let store = self.shared.features.lock();
        let store = store.map_err(|_| lock_poisoned("feature store"))?;
        store
            .get(&FeatureScope::from_task(task))
            .and_then(|scope| scope.targets.get(&handle.handle).cloned())
            .ok_or_else(|| {
                DagMlError::RuntimeValidation(format!(
                    "`{}` reads an unknown target handle",
                    task.node_plan.node_id
                ))
            })
    }

    pub(super) fn target_step(&self, task: &NodeTask, method: NodeMethod) -> Result<NodeResult> {
        let method = Arc::new(method);
        let mut steps = self.target_steps(task)?;
        steps.push(Arc::clone(&method));
        let handle = self.handle(HandleKind::Data);
        self.shared
            .features
            .lock()
            .map_err(|_| lock_poisoned("feature store"))?
            .entry(FeatureScope::from_task(task))
            .or_default()
            .targets
            .insert(handle.handle, steps);
        let outputs = BTreeMap::from([("y_out".to_string(), handle)]);
        self.result(task, &method, outputs, Scores::default(), None)
    }

    pub(super) fn target_artifacts(
        &self,
        task: &NodeTask,
        context: &Context,
        steps: &TargetSteps,
        target: &FittedTarget,
    ) -> Result<Vec<(ArtifactRef, HandleRef)>> {
        let states = target.0.iter().zip(steps).enumerate();
        states
            .map(|(step, (estimator, method))| {
                self.refit_state(task, context, estimator, method, &part(step))
            })
            .collect()
    }

    /// The stored operators. A model never predicts without one of them.
    pub(super) fn hydrated_target(
        &self,
        task: &NodeTask,
        context: &Context,
        steps: &TargetSteps,
    ) -> Result<FittedTarget> {
        let states = task.artifact_inputs.values();
        let stored = states.filter(|input| target_state_index(&input.artifact).is_some());
        if stored.count() != steps.len() {
            return Err(DagMlError::RuntimeValidation(format!(
                "the states of `{}` differ from the steps on its target",
                task.node_plan.node_id
            )));
        }
        let steps = steps.iter().enumerate();
        steps
            .map(|(step, method)| self.hydrated_state(task, context, method, Some(step)))
            .collect::<Result<_>>()
            .map(FittedTarget)
    }
}
