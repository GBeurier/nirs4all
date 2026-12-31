//! Project keyed columns before sending structured inputs to Methods JS.
use super::*;
pub(super) fn execute(
    ids: &[String],
    operation: &NumericalOperation,
    x: MatrixRef<'_>,
) -> Result<Value> {
    use NumericalOperation::*;
    let mut op = json!(operation);
    match operation {
        Fanova {
            validation_scores,
            evaluation,
            ..
        } => {
            op["validation_scores"] = json!(response(ids, validation_scores)?);
            if let Some(e) = evaluation {
                e.source.validate()?;
                op["evaluation"]["response"] = json!(evaluation_response(ids, e)?);
            }
        }
        MixedEffects {
            response: target,
            group_columns,
            ..
        } => {
            op["response"] = json!(response(ids, target)?);
            op["group_columns"] = json!(group_matrix(ids, group_columns)?);
        }
        Linear {
            model: LinearModel::Pipeline { background, .. },
            ..
        }
        | Agnostic { background, .. } => background.validate()?,
        Qualification { kernel } => match kernel {
            super::Qualification::LocalContrast {
                neighbors, groups, ..
            } => {
                op["kernel"]["neighbors"] = json!(neighbor_indices(ids, x.cols, neighbors)?.0);
                op["kernel"]["groups"] =
                    json!(groups.as_ref().map(|g| column(ids, g)).transpose()?);
            }
            super::Qualification::WithinTolerance { groups, .. } => {
                op["kernel"]["groups"] =
                    json!(groups.as_ref().map(|g| column(ids, g)).transpose()?);
            }
            super::Qualification::NearestNeighbors {
                groups, reference, ..
            }
            | super::Qualification::AcrossTolerance {
                groups, reference, ..
            } => {
                reference.validate()?;
                if let Some(g) = groups {
                    op["kernel"]["groups"] = json!({"query":column(ids,&g.query)?,"reference":column(&reference.sample_ids,&g.reference)?});
                }
            }
            _ => {}
        },
        _ => {}
    }
    crate::bridge::call("analysis", &[op.to_string().into(), x.into()])
        .and_then(crate::bridge::decode)
        .map_err(owner)
}
