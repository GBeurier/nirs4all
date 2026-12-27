//! The number of columns that each step of a recipe gives, before any fit. Methods answers for
//! its methods and each host for its operators. DAG-ML follows the numbers through the recipe.
use super::*;
use crate::methods::host::{operator_params, HostColumns, HostOperator, HOST_METHOD_KIND};
use crate::methods::SourceColumns;
use crate::methods_contracts::N4mManifest;
use crate::runs::RunError;
use dag_ml_core::{
    node_columns, refused_everywhere, step_columns, ColumnAnswer, ColumnCount, ColumnFacts,
    DslChartPlace, GraphSpec, NodeColumns, NodeId, NodeKind, NodeSpec, TrainingTask,
    DSL_SURVIVORS_METADATA_KEY, ESTIMATOR_METHOD_PARAM,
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
        let declared = described.and_then(HostOperator::declared_columns);
        let declared = declared.map(|columns| (key(operator, params), columns));
        self.hosts.extend(declared);
    }

    fn answer(
        &self,
        node: &NodeSpec,
        columns: usize,
        manifest: &N4mManifest,
        rows: Option<usize>,
    ) -> ColumnAnswer {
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
            // The rows of one group of a branch are not counted here.
            let rows = match node.metadata.contains_key("dsl_branch_view_plan") {
                true => Some(0),
                false => rows,
            };
            let declared = self.hosts.get(&key(operator, &node.params));
            return Ok(declared.map_or(ColumnCount::Unknown, |one| one.of(columns, rows)));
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
    /// `rows` is the number of training rows, when there is a dataset.
    pub(super) fn of(
        graph: &'a GraphSpec,
        rules: &ColumnRules,
        manifest: &N4mManifest,
        facts: &ColumnFacts,
        rows: Option<usize>,
    ) -> Result<Self, String> {
        // The variants of a choice repeat their steps.
        let mut known = BTreeMap::<(String, usize), ColumnAnswer>::new();
        let mut rule = |node: &NodeSpec, columns: usize| {
            let view = node.metadata.contains_key("dsl_branch_view_plan");
            let step = json!([node.kind, node.params, view]).to_string();
            let answer = known.entry((step, columns));
            let ask = || rules.answer(node, columns, manifest, rows);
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

    /// The answer of the command `pipeline-columns`.
    pub(super) fn answer(
        &self,
        steps: &[usize],
        places: &[Vec<DslChartPlace>],
        campaign: &BTreeMap<String, Value>,
    ) -> Result<Value, String> {
        let steps = step_columns(self.graph, &self.nodes, steps, places);
        let survivors = campaign.get(DSL_SURVIVORS_METADATA_KEY);
        Ok(json!({
            "schema": "nirs4all.pipeline-columns.v1",
            "steps": steps,
            "variants": survivors.map(|record| &record["choices"]),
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

/// A dataset with this number of columns, or with these sources, for a recipe that has none.
/// Its two classes are the target of a regressor or of a classifier.
pub(super) fn dataset_of(columns: &Value) -> Result<Value, String> {
    const ROWS: usize = 20;
    let refused = || {
        format!("`columns` is a number of columns, or an object with the number of each source, and it is {columns}")
    };
    let one = json!({ "x": columns });
    let sources = columns.as_object().or(one.as_object());
    let sources = sources.filter(|sources| !sources.is_empty());
    let ids = (0..ROWS).map(|row| format!("row{row}")).collect::<Vec<_>>();
    let sources = sources.ok_or_else(refused)?.iter().map(|(name, columns)| {
        let columns = columns.as_u64().filter(|columns| *columns > 0);
        let columns = columns.ok_or_else(refused)? as usize;
        let values = vec![vec![0.0; columns]; ROWS];
        Ok::<_, String>(json!({
            "name": name, "sample_ids": ids, "representation_id": "tabular_numeric",
            "axes": ["sample", "feature"], "feature_names": null, "axis_units": {},
            "axis_coordinates": {},
            "array": {"dtype": "float64", "shape": [ROWS, columns], "values": values},
        }))
    });
    let sources = sources.collect::<Result<Vec<_>, _>>()?;
    let y = (0..ROWS).map(|row| (row % 2) as f64).collect::<Vec<_>>();
    Ok(json!({
        "schema": "nirs4all.dataset.v1", "schema_version": 1, "origin_ids": ids,
        "fold_ids": vec![Value::Null; ROWS],
        "dataset": {
            "schema": "nirs4all.multimodal-dataset", "schema_version": 1, "name": "columns",
            "sample_ids": ids, "sources": sources, "groups": null,
            "y": {"dtype": "float64", "shape": [ROWS], "values": y},
            "partitions": {"dtype": "<U5", "shape": [ROWS], "values": vec!["train"; ROWS]},
        },
    }))
}
