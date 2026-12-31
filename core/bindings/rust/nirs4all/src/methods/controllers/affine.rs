//! Whether a fitted pipeline is one affine map of its columns.
use super::*;
use dag_ml_core::PortablePredictorPackage;

/// What keeps the prediction of `package` from being `x B + c`, or nothing. Each operator
/// says it of its method: Methods in its manifest, a host in its description.
pub(crate) fn not_affine(package: &PortablePredictorPackage) -> Result<Option<String>> {
    let nodes = &package.effective_plan.graph_plan.graph.nodes;
    let separates =
        |node: &dag_ml_core::NodeSpec| node.metadata.contains_key("dsl_branch_view_plan");
    if let Some(node) = nodes.iter().find(|node| separates(node)) {
        return Ok(Some(format!(
            "the branch of `{}` reads a part of the rows",
            node.id
        )));
    }
    let catalog = NativeCatalog::live()?;
    for record in &package.execution_bundle.refit_artifacts {
        let artifact = &record.artifact;
        let role = n4m_role_from_controller_id(artifact.controller_id.as_str());
        let capability = match role {
            // They change the training rows only.
            Some(N4mRole::SampleFilter | N4mRole::Augmenter) => continue,
            Some(N4mRole::Regressor) if target_state_index(artifact).is_none() => "affine",
            Some(N4mRole::Classifier) => {
                return Ok(Some(format!("`{}` is a classifier", record.node_id)))
            }
            _ => "affine_transform",
        };
        let id = fitted_method_id(artifact).unwrap_or_default();
        if !catalog.method(id)?.capabilities.contains(capability) {
            return Ok(Some(format!("`{id}` at step `{}`", record.node_id)));
        }
    }
    Ok(None)
}
