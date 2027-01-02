//! The steps of a stored model: what they are, and what they make of new rows. A prediction runs
//! them, and each step notes the rows that it gives, so nothing here computes a value.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use dag_ml_core::{ExecutionPlan, GraphSpec, NodeId, NodeKind, NodeSpec, DSL_SOURCES_METADATA_KEY};
use serde::Deserialize;
use serde_json::{json, Value};

use super::{read_rows, runtime_for_series, FittedPipeline};
use crate::methods::{ReadColumns, ShownSteps, StepRows};
use crate::run_result::{described, RANDOM_STATE};

/// The answer of [`transform`].
pub const STEP_ROWS_SCHEMA: &str = "nirs4all.step-rows.v1";

/// The pipeline of a stored model, with what its signed metadata say.
pub(crate) struct StoredSteps<'a> {
    pub graph: &'a GraphSpec,
    pub metadata: &'a BTreeMap<String, Value>,
}

impl<'a> StoredSteps<'a> {
    pub(crate) fn of(plan: &'a ExecutionPlan) -> Self {
        Self {
            graph: &plan.graph_plan.graph,
            metadata: &plan.campaign.metadata,
        }
    }

    /// The steps before the models, in the order of the recipe: `node`, `kind`, `name`,
    /// `operator`, `params`, `seed`, and the `branch` and the `sources` of a step that has them.
    /// A `y_transform` step is on the target.
    pub(crate) fn describe(&self) -> Vec<Value> {
        let steps = self.graph.nodes.iter();
        let steps = steps.filter(|node| node.kind != NodeKind::Model);
        steps.filter_map(|node| self.step(node)).collect()
    }

    fn step(&self, node: &NodeSpec) -> Option<Value> {
        let seeds = self.metadata.get(RANDOM_STATE).map(|state| &state["steps"]);
        let seed = seeds.map_or(&Value::Null, |seeds| &seeds[node.id.as_str()]);
        let mut step = described(node, seed)?;
        step["node"] = json!(node.id);
        step["kind"] = json!(node.kind);
        step["branch"] = json!(dag_ml_core::branch_name(&node.metadata));
        step["sources"] = json!(node.metadata.get(DSL_SOURCES_METADATA_KEY));
        Some(step)
    }

    /// The nodes that the user asks for: the steps with this name, one in each branch or for each
    /// source, or the one step with this identifier. Without a name, the models, which show the
    /// rows that they read.
    fn asked(&self, step: Option<&str>) -> Result<Vec<&NodeSpec>, String> {
        let Some(asked) = step else {
            let models = self.graph.nodes.iter();
            return Ok(models.filter(|node| node.kind == NodeKind::Model).collect());
        };
        let name = |node: &NodeSpec| Some(described(node, &Value::Null)?["name"].take());
        let steps = self.graph.nodes.iter();
        let steps = steps.filter(|node| {
            !matches!(node.kind, NodeKind::Model | NodeKind::YTransform) && name(node).is_some()
        });
        let steps = steps.collect::<Vec<_>>();
        if let Some(one) = steps.iter().find(|node| node.id.as_str() == asked) {
            return Ok(vec![one]);
        }
        let own = steps.iter().filter(|node| name(node) == Some(json!(asked)));
        let own = own.copied().collect::<Vec<_>>();
        let known = |steps: &[&NodeSpec]| {
            let texts = steps.iter().map(|node| {
                let name = name(node).unwrap_or_default();
                format!("`{}` ({})", name.as_str().unwrap_or_default(), node.id)
            });
            texts.collect::<Vec<_>>().join(", ")
        };
        if own.is_empty() {
            return Err(match steps.is_empty() {
                true => "`step`: this model has no step before it".into(),
                false => format!(
                    "`step`: this model has no step `{asked}` on the columns. Its steps are {}",
                    known(&steps)
                ),
            });
        }
        let follows = own
            .iter()
            .any(|node| own.iter().any(|other| self.leads(&node.id, &other.id)));
        if follows {
            return Err(format!(
                "`step`: `{asked}` names steps that follow each other: {}. Give the identifier, in brackets, of the one to show",
                known(&own)
            ));
        }
        Ok(own)
    }

    /// Whether the rows of `from` go to `to` through other nodes.
    fn leads(&self, from: &NodeId, to: &NodeId) -> bool {
        let mut open = vec![from];
        let mut seen = BTreeSet::new();
        while let Some(node) = open.pop() {
            for edge in &self.graph.edges {
                let next = &edge.target.node_id;
                if edge.source.node_id == *node && seen.insert(next) {
                    open.push(next);
                }
            }
        }
        seen.contains(to)
    }

    /// The rows after the asked steps in the prediction that `predict` makes, with its warnings.
    /// `order` has the names of the rows as the caller gave them.
    pub(crate) fn rows(
        &self,
        step: Option<&str>,
        order: &[String],
        predict: impl FnOnce() -> Result<Value, String>,
    ) -> Result<Value, String> {
        let asked = self.asked(step)?;
        let ids = asked.iter().map(|node| node.id.clone()).collect();
        let columns = ReadColumns::signed(self.metadata);
        let (answer, shown) = ShownSteps::in_prediction(ids, columns, predict);
        let answer = answer?;
        let tables = asked.iter().filter_map(|node| {
            // The columns of the predictions of other models are from no source.
            let mut models = self.graph.nodes.iter();
            let predicts = models
                .any(|other| other.kind == NodeKind::Model && self.leads(&other.id, &node.id));
            let rows = shown.predicted(&node.id, !predicts)?;
            let mut table = table(rows, order);
            table["node"] = json!(node.id);
            table["name"] =
                described(node, &Value::Null).map_or(Value::Null, |own| own["name"].clone());
            table["branch"] = json!(dag_ml_core::branch_name(&node.metadata));
            Some(table)
        });
        let tables = tables.collect::<Vec<_>>();
        if tables.is_empty() {
            return Err("this model shows no rows of its steps: only the pipeline of a recipe in the DAG-ML DSL does".into());
        }
        Ok(json!({"schema": STEP_ROWS_SCHEMA, "tables": tables, "warnings": answer["warnings"]}))
    }
}

/// The matrix `values`, the names of its rows, and the columns that each source has in it, side
/// by side. `null` is a missing value, or a name that the column has no more.
fn table(rows: StepRows, order: &[String]) -> Value {
    let places = order.iter().enumerate();
    let places = places.map(|(at, id)| (id.as_str(), at));
    let places = places.collect::<BTreeMap<_, _>>();
    let mut lines = Vec::from_iter(rows.ids.iter().zip(rows.x.chunks(rows.columns.max(1))));
    lines.sort_by_key(|(id, _)| places.get(id.as_str()));
    let mut names = rows.names.into_iter().flatten();
    let sources = rows.sources.iter().map(|source| {
        let own = names.by_ref().take(source.columns).collect::<Vec<_>>();
        let axis = source.axis.as_deref();
        json!({
            "name": Some(&source.name).filter(|name| !name.is_empty()),
            "columns": source.columns,
            "feature_names": Some(own).filter(|own| own.iter().any(Option::is_some)),
            "unit": axis.map(|axis| &axis.0).filter(|unit| !unit.is_empty()),
            "coordinates": axis.map(|axis| &axis.1),
        })
    });
    let sources = sources.collect::<Vec<_>>();
    json!({
        "sample_ids": lines.iter().map(|(id, _)| id).collect::<Vec<_>>(),
        "values": lines.iter().map(|(_, line)| line).collect::<Vec<_>>(),
        "sources": sources,
    })
}

/// The rows that the last step of a recipe without a model gives: the training rows, which its
/// steps learned from, and the others in `held_out`, in the order `given`.
pub(crate) fn fitted_rows(
    shown: &ShownSteps,
    variant: &dag_ml_core::VariantId,
    node: &dag_ml_core::NodeId,
    given: &[String],
) -> Result<Value, String> {
    let rows = shown
        .rows(Some(variant), node)
        .ok_or("the last step gave no rows")?;
    let (trained, columns) = (rows.trained, rows.columns);
    let places = given.iter().enumerate().map(|(at, id)| (id.as_str(), at));
    let places = places.collect::<BTreeMap<_, _>>();
    let values = rows.x[trained * columns..].chunks(columns.max(1));
    let mut held = Vec::from_iter(rows.ids[trained..].iter().zip(values));
    held.sort_by_key(|(id, _)| places.get(id.as_str()));
    let (held, values): (Vec<_>, Vec<_>) = held.into_iter().unzip();
    let held = (!held.is_empty()).then(|| json!({"sample_ids": held, "values": values}));
    let copies = shown.copies();
    let mut fitted = rows.clone();
    fitted.ids.truncate(trained);
    fitted.x.truncate(trained * columns);
    let order = fitted.ids.clone();
    let origins = order
        .iter()
        .filter_map(|id| Some((id, copies.get(id)?.origin.as_str())));
    let origins = origins.collect::<BTreeMap<_, _>>();
    let mut block = table(fitted, &order);
    if let [only] = rows.sources.as_slice() {
        let axis = only.axis.as_deref();
        block["unit"] = json!(axis.map(|axis| &axis.0));
        block["coordinates"] = json!(axis.map(|axis| &axis.1));
    }
    block["node"] = json!(node);
    block["held_out"] = json!(held);
    // The copies of an augmentation, by the name of their original row.
    block["copies"] = json!(origins);
    Ok(block)
}

/// The graph and the signed metadata of the record of a run.
fn stored(model: &Value) -> Result<(GraphSpec, BTreeMap<String, Value>), String> {
    let template = &model["package"]["template"];
    let read = |error: serde_json::Error| format!("`model` is the record of a run: {error}");
    let graph = GraphSpec::deserialize(&template["graph"]).map_err(read)?;
    let metadata = BTreeMap::deserialize(&template["campaign"]["metadata"]).map_err(read)?;
    Ok((graph, metadata))
}

/// The steps of the record of a run: see [`StoredSteps::describe`].
pub(crate) fn pipeline_steps(model: &Value) -> Result<Vec<Value>, String> {
    let (graph, metadata) = stored(model)?;
    let steps = StoredSteps {
        graph: &graph,
        metadata: &metadata,
    };
    Ok(steps.describe())
}

/// New rows through the fitted steps of a stored model: what each of its models reads, or what
/// `step` gives. The request is the one of [`super::predict`] with an optional `step`: the name
/// of a step, which can be in several branches, or its `node`. The answer has one table for each
/// model or step, with the rows in the order of the request.
pub fn transform(record: &Value, library: &Path, run_id: &str) -> Result<Value, String> {
    transform_rows_at_step(record, None, library, run_id)
}

/// [`transform`] for a host that has the rows as a matrix, whatever `x` holds.
pub fn transform_pipeline_matrix(
    record: &Value,
    x: dag_ml_core::NumericMatrix,
    library: &Path,
    run_id: &str,
) -> Result<Value, String> {
    transform_rows_at_step(record, Some(x), library, run_id)
}

fn transform_rows_at_step(
    record: &Value,
    x: Option<dag_ml_core::NumericMatrix>,
    library: &Path,
    run_id: &str,
) -> Result<Value, String> {
    let (graph, metadata) = stored(&record["model"])?;
    let steps = StoredSteps {
        graph: &graph,
        metadata: &metadata,
    };
    let step = asked_step(record.get("step"))?;
    runtime_for_series(record, library)?;
    let rows = read_rows(record, "transform", &["step"], x)?;
    let order = rows.sample_ids.clone();
    steps.rows(step, &order, || {
        FittedPipeline::open(&record["model"], library, run_id)?.answer(rows, run_id)
    })
}

pub(crate) fn asked_step(step: Option<&Value>) -> Result<Option<&str>, String> {
    match step {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(step)) => Ok(Some(step)),
        Some(_) => Err("`step` is the name of a step, or its `node`".into()),
    }
}
