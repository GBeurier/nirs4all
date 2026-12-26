//! Steps that learn on some rows and are applied to others, outside of a graph.
use super::*;
use crate::methods::host::HostRows;

/// Fit each of `steps`, written `{"class", "params"}`, on `fitted`, one after the other,
/// and give the two matrices after them.
pub(crate) fn apply_steps(
    steps: &[serde_json::Value],
    fitted: &NumericMatrix,
    applied: &NumericMatrix,
) -> Result<(NumericMatrix, NumericMatrix)> {
    let catalog = NativeCatalog::live()?;
    let context = Context::new().map_err(|error| native_error("context_create", error))?;
    let mut rows = [fitted.clone(), applied.clone()];
    for step in steps {
        let class = step["class"].as_str().unwrap_or_default();
        let node = dag_ml_core::NodeId::new("transform:candidate")?;
        let params = step["params"].as_object().into_iter().flatten();
        let mut params = params
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect::<BTreeMap<_, _>>();
        let method_id = class.strip_prefix("n4m:").unwrap_or(class);
        params.insert(ESTIMATOR_METHOD_PARAM.into(), method_id.into());
        let role = N4mRole::Transformer;
        let method = NodeMethod::from_params(&params, &node, role, &catalog, false)?;
        if method.supervised() {
            return Err(DagMlError::RuntimeValidation(format!(
                "`{class}` learns from the target, which is not read here"
            )));
        }
        let task = HostTask {
            node_id: node.to_string(),
            phase: Phase::Plan.as_str().into(),
            variant_id: None,
            fold_id: None,
            role: Some(role.as_str()),
            seed: Some(dag_ml_core::DEFAULT_ROOT_SEED),
        };
        let state = match HostNode::new(&method.info, &params, task)? {
            Some(host) => {
                let rows = HostRows {
                    x: Some(&rows[0]),
                    ..HostRows::default()
                };
                host.fit(rows, None)?
            }
            None => {
                let mut estimator = method.estimator(&context)?;
                refuse_missing(&method.info, &Layout::default(), &rows[0])?;
                let inputs = FitInputs::new(matrix(&rows[0])?);
                operator_clock(|| estimator.fit(&context, &inputs))
                    .map_err(|error| operator_error("fit", error))?;
                Fitted::Native(estimator)
            }
        };
        for values in &mut rows {
            *values = state.transform(&context, values, &[])?;
        }
    }
    let [fitted, applied] = rows;
    Ok((fitted, applied))
}
