//! The number of columns that each step of a recipe gives, before any fit. Methods answers for
//! its methods and each host for its operators. DAG-ML follows the numbers through the recipe.
use super::*;
use crate::methods::host::{operator_params, HostColumns, HostOperator, HOST_METHOD_KIND};
use crate::methods::SourceColumns;
use crate::methods_contracts::N4mManifest;
use crate::runs::RunError;
use dag_ml_core::{
    node_columns, refused_everywhere, step_columns, ColumnAnswer, ColumnCount, ColumnFacts,
    DslNodeSteps, GraphSpec, NodeColumns, NodeId, NodeKind, NodeSpec, TrainingTask,
    ESTIMATOR_METHOD_PARAM,
};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

/// What the operators of a recipe declare, filled while DAG-ML compiles it.
#[derive(Default)]
pub(super) struct ColumnRules {
    /// The answers of the hosts, by operator and parameters.
    hosts: BTreeMap<String, HostColumns>,
    /// The operators with a parameter that a search changes: its value is not known yet.
    searched: BTreeSet<String>,
}

fn key(operator: &str, params: &BTreeMap<String, Value>) -> String {
    json!([operator, operator_params(params)]).to_string()
}

impl ColumnRules {
    pub(super) fn note(
        &mut self,
        operator: &str,
        params: &BTreeMap<String, Value>,
        searched: bool,
        described: Option<&HostOperator>,
    ) {
        if searched {
            self.searched.insert(operator.into());
        }
        let declared = described.and_then(|step| step.columns);
        let declared = declared.map(|columns| (key(operator, params), columns));
        self.hosts.extend(declared);
    }

    fn answer(&self, node: &NodeSpec, columns: usize, manifest: &N4mManifest) -> ColumnAnswer {
        let operator = node.params.get(ESTIMATOR_METHOD_PARAM);
        let Some(operator) = operator.and_then(Value::as_str) else {
            return Ok(ColumnCount::Unknown);
        };
        // A run refuses an augmentation that changes the columns.
        if node.kind == NodeKind::Augmentation {
            return Ok(ColumnCount::Exact(columns));
        }
        let mut methods = manifest.methods.iter();
        let method = methods.find(|method| method.method_id == operator);
        let Some(method) = method.filter(|_| !self.searched.contains(operator)) else {
            return Ok(ColumnCount::Unknown);
        };
        if method.kind.as_deref() == Some(HOST_METHOD_KIND) {
            let declared = self.hosts.get(&key(operator, &node.params));
            return Ok(declared.map_or(ColumnCount::Unknown, |one| one.of(columns)));
        }
        method.output_columns(&operator_params(&node.params), columns)
    }
}

/// The columns of each node of a recipe.
pub(super) struct RecipeColumns<'a> {
    graph: &'a GraphSpec,
    nodes: BTreeMap<NodeId, NodeColumns>,
}

impl<'a> RecipeColumns<'a> {
    pub(super) fn of(
        graph: &'a GraphSpec,
        rules: &ColumnRules,
        manifest: &N4mManifest,
        facts: &ColumnFacts,
    ) -> Result<Self, String> {
        // The variants of a choice repeat their steps.
        let mut known = BTreeMap::<(String, usize), ColumnAnswer>::new();
        let mut rule = |node: &NodeSpec, columns: usize| {
            let step = json!([node.kind, node.params]).to_string();
            let answer = known.entry((step, columns));
            let ask = || rules.answer(node, columns, manifest);
            answer.or_insert_with(ask).clone()
        };
        let nodes = node_columns(graph, facts, &mut rule).map_err(|e| e.to_string())?;
        Ok(Self { graph, nodes })
    }

    /// Why no pipeline of the recipe can be fitted, with the step that stops it.
    fn refusal(&self) -> Result<Option<String>, String> {
        let stopped = refused_everywhere(self.graph, &self.nodes).map_err(|e| e.to_string())?;
        Ok(stopped.and_then(|(id, node)| {
            let reason = node.refusal.as_ref()?;
            let ColumnCount::Exact(columns) = node.reads else {
                return None;
            };
            let mut nodes = self.graph.nodes.iter();
            let operator = nodes.find(|node| node.id == id)?.params.get(ESTIMATOR_METHOD_PARAM)?;
            let operator = operator.as_str()?;
            Some(format!("no pipeline of the recipe can be fitted: the step `{operator}` receives {columns} columns, and {reason}"))
        }))
    }

    /// Refuse the recipe before its first fit. A call with several recipes goes on.
    pub(super) fn admit(&self) -> Result<(), RunError> {
        match self.refusal()? {
            Some(message) => Err(RunError {
                operator: Some(message.clone()),
                ..RunError::from(message)
            }),
            None => Ok(()),
        }
    }

    /// The answer of the command `pipeline_columns`. `places` has the place of each step in the
    /// recipe, and `variants` the choices of each pipeline.
    pub(super) fn answer(
        &self,
        places: &[usize],
        steps: &DslNodeSteps,
        variants: &Value,
    ) -> Result<Value, String> {
        let steps = step_columns(self.graph, &self.nodes, places, steps);
        Ok(json!({
            "schema": "nirs4all.pipeline-columns.v1",
            "steps": steps,
            "variants": variants,
            "refusal": self.refusal()?,
        }))
    }
}

/// The columns of the dataset and of the predictions of a model. `source` is the one source of
/// a recipe that joins none.
pub(super) fn facts(
    joined: &[SourceColumns],
    source: (&str, usize),
    task: TrainingTask,
    targets: usize,
) -> ColumnFacts {
    let one = |source: &SourceColumns| {
        // A source that lacks samples has one more column, which its steps do not read.
        let columns = match source.presence {
            true => ColumnCount::Unknown,
            false => ColumnCount::Exact(source.columns),
        };
        (source.name.clone(), columns)
    };
    let mut sources = joined.iter().map(one).collect::<Vec<_>>();
    if sources.is_empty() {
        sources.push((source.0.into(), ColumnCount::Exact(source.1)));
    }
    ColumnFacts {
        sources,
        predictions: match task {
            TrainingTask::Regression => ColumnCount::Exact(targets),
            // One column for each class, or the classes alone.
            TrainingTask::Classification => ColumnCount::Unknown,
        },
    }
}

/// The sources of the field `columns`, which is a number, or the number of each source.
pub(super) fn sources_of(columns: &Value) -> Result<Vec<(String, usize)>, String> {
    let refused = || {
        format!("`columns` is a number of columns, or an object with the number of each source, and it is {columns}")
    };
    let one = json!({ "x": columns });
    let sources = columns.as_object().or(one.as_object());
    let sources = sources.filter(|sources| !sources.is_empty());
    let sources = sources.ok_or_else(refused)?.iter().map(|(name, columns)| {
        let columns = columns.as_u64().filter(|columns| *columns > 0);
        Ok((name.clone(), columns.ok_or_else(refused)? as usize))
    });
    sources.collect()
}
