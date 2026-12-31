//! `procedure-charts-run` on a page: the request of the program, with the matrix and the recipe in it.
use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;
use serde_json::{json, Value};

use crate::procedure_charts::{
    run_procedure, run_procedure_charts_with_references, ProcedureChartPairedSource,
    ProcedureChartRecipe, ProcedureChartReferenceInputs, ProcedureChartRoleInputs,
    ProcedureChartSource, ProcedureChartTargets, ProcedureOperation,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    #[serde(default)]
    sample_ids: Vec<String>,
    /// Row after row. `null` is a value that is no number.
    x: Vec<Option<f64>>,
    cols: usize,
    axis: Option<Vec<f64>>,
    package_id: String,
    operation: Option<ProcedureOperation>,
    recipe: Option<Value>,
    training_envelope: Option<Value>,
    targets: Option<ProcedureChartTargets>,
    #[serde(default)]
    paired: BTreeMap<String, ProcedureChartPairedSource>,
    #[serde(default)]
    references: BTreeMap<String, ProcedureChartSource>,
    #[serde(default)]
    independent_operators: BTreeSet<String>,
    procedure_references: Option<Value>,
}

pub(crate) fn run(request: &str) -> Result<Value, Box<dyn std::error::Error>> {
    let request: Request = serde_json::from_str(request)?;
    let source = ProcedureChartSource {
        sample_ids: request.sample_ids,
        x: request
            .x
            .into_iter()
            .map(|v| v.unwrap_or(f64::NAN))
            .collect(),
        cols: request.cols,
        axis: request.axis,
    };
    let result = match (request.operation, request.recipe, request.training_envelope) {
        (Some(operation), None, None) => run_procedure(&source, &operation, &request.package_id)?,
        (None, Some(recipe), Some(envelope)) => run_procedure_charts_with_references(
            ProcedureChartRecipe {
                dsl_json: &recipe.to_string(),
                training_envelope_json: &envelope.to_string(),
                training_sample_ids: &source.sample_ids,
                package_id: &request.package_id,
            },
            &source,
            ProcedureChartRoleInputs {
                procedure_references_json: &(request.procedure_references)
                    .unwrap_or_else(|| json!({}))
                    .to_string(),
                targets: request.targets.as_ref(),
                paired: &request.paired,
            },
            ProcedureChartReferenceInputs {
                sources: &request.references,
                operators: &request.independent_operators,
            },
        )?,
        _ => return Err("give `operation`, or `recipe` with its `training_envelope`".into()),
    };
    Ok(json!({
        "record_json": result.record_json,
        "package_json": result.package_json,
        "effective_input": result.effective_input,
        "runtime": result.runtime,
        "calls": result.calls,
    }))
}
