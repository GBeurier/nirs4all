//! Lower one public procedure operation to the existing DAG-ML chart grammar.
use std::borrow::Cow;

use super::*;
use crate::methods::{DomainMode, RecordedDraws};

/// Explicit recipe values and named row sources for a single procedure.
/// Domains are either disjoint populations or paired in the input identity space.
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ProcedureOperation {
    pub method_id: String,
    pub sample_ids: Option<Vec<String>>,
    #[serde(default)]
    pub params: BTreeMap<String, Value>,
    pub y: Option<ProcedureChartTargets>,
    pub labels: Option<ProcedureChartPairedSource>,
    pub groups: Option<ProcedureChartPairedSource>,
    pub fold_ids: Option<ProcedureChartPairedSource>,
    /// A matrix to compare, paired when the method requests it.
    pub target: Option<ProcedureChartSource>,
    pub target_domain: Option<(DomainMode, ProcedureChartSource)>,
    pub draws: Option<RecordedDraws>,
}

fn binding(
    port: &str,
    representation: &str,
    ids: &[String],
    content: String,
    target: Option<&str>,
) -> Result<(Value, Value)> {
    let relations = dag::SampleRelationSet {
        records: ids
            .iter()
            .map(|id| {
                Ok(dag::SampleRelation::new(
                    dag::ObservationId::new(id)?,
                    dag::SampleId::new(id)?,
                ))
            })
            .collect::<dag::Result<_>>()
            .map_err(owner)?,
    };
    let relation = relations.fingerprint().map_err(owner)?;
    let schema = sha256_hex(representation.as_bytes());
    let plan = sha256_hex(format!("procedure.v1:{port}:{representation}").as_bytes());
    let envelope = json!({"schema_version":1,"schema_fingerprint":schema,"plan_fingerprint":plan,"relation_fingerprint":relation,"coordinator_relations":relations,"data_content_fingerprint":content,"target_content_fingerprint":target});
    let binding = json!({"node_id":"chart:procedure","input_name":port,"request_id":format!("procedure.{port}"),"schema_fingerprint":schema,"plan_fingerprint":plan,"relation_fingerprint":relation,"output_representation":representation,"feature_set_id":port,"source_ids":[port],"require_relations":true});
    Ok((binding, envelope))
}

fn named<'a>(source: &'a ProcedureChartSource, prefix: &str) -> Cow<'a, ProcedureChartSource> {
    if !source.sample_ids.is_empty() || source.cols == 0 {
        return Cow::Borrowed(source);
    }
    let mut source = source.clone();
    source.sample_ids = (0..source.x.len() / source.cols)
        .map(|row| format!("{prefix}:{row}"))
        .collect();
    Cow::Owned(source)
}

/// Apply a generic analytical operation to raw rows or an explicitly
/// selected terminal data block. No predictor or test-selection semantics.
pub fn run_procedure(
    source: &ProcedureChartSource,
    operation: &ProcedureOperation,
    package_id: &str,
) -> Result<ProcedureChartRun> {
    let reference = match (&operation.target, &operation.target_domain) {
        (Some(_), Some(_)) => return input("give either target or target_domain"),
        (Some(target), None) => Some((
            operation.params.get("paired") == Some(&Value::Bool(true)),
            target,
        )),
        (None, explicit) => explicit
            .as_ref()
            .map(|(mode, target)| (*mode == DomainMode::Paired, target)),
    };
    if matches!(reference, Some((true, target)) if source.sample_ids.is_empty() || target.sample_ids.is_empty())
    {
        return input("paired samples need `sample_ids` and `target_ids`");
    }
    let source = named(source, "source");
    let ids = operation.sample_ids.as_ref().unwrap_or(&source.sample_ids);
    let operator = format!("n4m:{}", operation.method_id);
    let mut params = operation.params.clone();
    if params.contains_key(crate::methods::METHODS_ESTIMATOR_FIT_INPUTS_PARAM) {
        return input("declare procedure inputs outside native params");
    }
    if let Some(draws) = &operation.draws {
        params.insert(
            crate::methods::METHODS_ESTIMATOR_FIT_INPUTS_PARAM.into(),
            json!({"draws":draws}),
        );
    }
    let mut roles = BTreeMap::new();
    if source.axis.is_some() {
        roles.insert("axis", "x".to_string());
    }
    let target = operation.y.as_ref().map(|y| {
        roles.insert("y", "x".to_string());
        effective_input_digest(&y.sample_ids, &y.y, y.cols, None, &[])
    });
    let (data, envelope) = binding(
        "x",
        "tabular_numeric",
        ids,
        source.effective_input_fingerprint(ids)?,
        target.as_deref(),
    )?;
    let mut bindings = vec![data];
    let mut references = BTreeMap::new();
    let mut paired = BTreeMap::new();
    for (role, values) in [
        ("labels", &operation.labels),
        ("groups", &operation.groups),
        ("fold_ids", &operation.fold_ids),
    ] {
        if let Some(values) = values {
            let port = format!("x_{role}");
            let (data, envelope) = binding(
                &port,
                "sample_metadata",
                ids,
                sha256_hex(&serde_json::to_vec(values).map_err(owner)?),
                None,
            )?;
            bindings.push(data);
            references.insert(
                format!("chart:procedure.{port}"),
                json!({"envelope":envelope,"sample_ids":ids}),
            );
            roles.insert(role, port.clone());
            paired.insert(port, values.clone());
        }
    }
    let mut domains = BTreeMap::new();
    let mut independent = BTreeSet::new();
    if let Some((paired, reference)) = reference {
        let reference = named(reference, "target");
        if !paired {
            let population = source.sample_ids.iter().collect::<BTreeSet<_>>();
            if reference
                .sample_ids
                .iter()
                .any(|id| population.contains(id))
            {
                return input("independent reference overlaps the source population");
            }
        }
        let reference_ids = if paired { ids } else { &reference.sample_ids };
        let (data, envelope) = binding(
            "reference",
            "tabular_numeric",
            reference_ids,
            reference.effective_input_fingerprint(reference_ids)?,
            None,
        )?;
        bindings.push(data);
        references.insert(
            "chart:procedure.reference".into(),
            json!({"envelope":envelope,"sample_ids":reference_ids}),
        );
        roles.insert(
            if paired {
                "paired_target_domain"
            } else {
                "target_domain"
            },
            "reference".into(),
        );
        if !paired {
            independent.insert(operator.clone());
        }
        domains.insert("reference".into(), reference.into_owned());
    }
    // Draws contribute to the effective input even without a paired role port.
    let uses_roles = !roles.is_empty() || operation.draws.is_some();
    let dsl=json!({"id":"dsl:procedure","input":{"name":"x","representation":"tabular_numeric"},"root_seed":0,"data_bindings":bindings,
        "steps":[{"kind":"chart","id":"chart:procedure","operator":{"type":"MethodsDiagnosticChart"},"metadata":{"controller_id":METHODS_PROCEDURE_CHART_CONTROLLER_ID},
        "terminal_procedures":[{"name":"result","operator":operator,"input_port":"x","params":params,"role_inputs":roles}]}]}).to_string();
    let recipe = ProcedureChartRecipe {
        dsl_json: &dsl,
        training_envelope_json: &envelope.to_string(),
        training_sample_ids: ids,
        package_id,
    };
    if !uses_roles {
        return run_procedure_charts(recipe, &source);
    }
    let inputs = ProcedureChartRoleInputs {
        procedure_references_json: &json!(references).to_string(),
        targets: operation.y.as_ref(),
        paired: &paired,
    };
    if domains.is_empty() {
        run_procedure_charts_with_roles(recipe, &source, inputs)
    } else {
        run_procedure_charts_with_references(
            recipe,
            &source,
            inputs,
            ProcedureChartReferenceInputs {
                sources: &domains,
                operators: &independent,
            },
        )
    }
}
