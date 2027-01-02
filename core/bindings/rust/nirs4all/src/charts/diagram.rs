//! The diagram of a pipeline: the steps, branches, merges and models of the graph that won, with
//! the rows and columns of the final fit and the scores of the models.
use std::collections::HashMap;

use dag_ml_core::{GraphSpec, NodeKind, NodeSpec};
use serde_json::Value;

use super::predictions::Results;
use super::*;
use crate::results_read::node;

fn kind(node: &NodeSpec) -> &'static str {
    match node.kind {
        NodeKind::YTransform => "target",
        NodeKind::Model | NodeKind::Tuner => "model",
        NodeKind::Augmentation => "augmentation",
        NodeKind::Exclude | NodeKind::Tag => "exclusion",
        NodeKind::FeatureJoin
        | NodeKind::PredictionJoin
        | NodeKind::MixedJoin
        | NodeKind::SourceJoin
        | NodeKind::Aggregator => "merge",
        _ => "preprocessing",
    }
}

/// The name of a step: the one of the recipe, or the last part of its operator.
fn title(node: &NodeSpec) -> String {
    let operator = match &node.operator {
        Some(Value::String(name)) => Some(name.as_str()),
        Some(Value::Object(fields)) => fields.get("class").and_then(Value::as_str),
        _ => None,
    };
    let short = operator.and_then(|name| name.rsplit(['.', ':']).next());
    // A trained operator has the name of its file.
    let trained = short == Some(crate::methods::host::TRAINED_OPERATOR);
    let file = node.params.get("name").and_then(Value::as_str);
    let short = file.filter(|_| trained).or(short);
    let given = node.metadata.get("dsl_name").and_then(Value::as_str);
    let name = given.or(short).unwrap_or(match node.kind {
        NodeKind::FeatureJoin | NodeKind::SourceJoin => "join of the columns",
        NodeKind::PredictionJoin => "join of the predictions",
        _ => node.id.as_str(),
    });
    // The column that separates the rows, before the value of this group.
    let columns = node.metadata.get("dsl_branch_selector");
    let columns = columns.and_then(|by| by["metadata"].as_object());
    let column = columns.and_then(|columns| columns.keys().next());
    let column = column.map_or(String::new(), |column| format!("{column} "));
    match dag_ml_core::branch_name(&node.metadata) {
        Some(branch) => format!("{column}{branch}: {name}"),
        None => name.to_owned(),
    }
}

/// The validation score of the folds and the test score of the final model of a node.
fn scores(results: &Results, id: &str, variant: &str, metric: &str) -> Option<String> {
    let rows = &results.view.predictions;
    let own = rows
        .iter()
        .filter(|row| node(row) == Some(id) && row.variant_id == variant);
    let own = Vec::from_iter(own);
    let find = |folds: &[&str], partition: &str| {
        folds.iter().find_map(|fold| {
            let own = own
                .iter()
                .filter(|row| super::predictions::place_of(row).1 == *fold);
            own.filter_map(|row| results.score(row, partition, metric))
                .next()
        })
    };
    let found = [
        ("val", find(&["avg", "0"], "val")),
        ("test", find(&["final"], "test")),
    ];
    let found = found
        .iter()
        .filter_map(|(part, score)| Some(format!("{:.4} [{part}]", (*score)?)));
    let found = found.collect::<Vec<_>>();
    (!found.is_empty()).then(|| format!("{metric} {}", found.join(", ")))
}

pub(super) fn pipeline(results: &Results, result: &Value, o: &ChartOptions) -> Result<Chart> {
    let outcome = &result["training_outcome"];
    let plan = &outcome["effective_plan"];
    let graph = plan["graph_plan"]["graph"].clone();
    let graph: GraphSpec = serde_json::from_value(graph)
        .map_err(|_| "this chart needs the `result` of a run with its pipeline")?;
    let (metric, facts) = (results.metric(o), &results.view.manifest["run"]);
    let variant = outcome["selected_variant_id"].as_str().unwrap_or_default();
    let folds = items(&plan["fold_set"]["folds"]).len();
    let samples = items(&plan["fold_set"]["sample_ids"]).len();
    let mut data = vec![facts["dataset"].as_str().unwrap_or("dataset").to_owned()];
    if let Some(columns) = facts["feature_count"].as_u64() {
        data.push(format!("{samples} rows × {columns} columns"));
    }
    data.push(format!("{folds} folds"));
    let more = |step: &NodeSpec| {
        let shape = &facts["shapes"][step.id.as_str()];
        let shape = shape[0].as_u64().zip(shape[1].as_u64());
        let shape = shape.map(|(rows, columns)| format!("{rows} rows × {columns} columns"));
        let scores = scores(results, step.id.as_str(), variant, &metric);
        shape.into_iter().chain(scores).collect()
    };
    let title = "The pipeline, with its final fit";
    Ok(boxes(&graph, title, data, &more))
}

/// The steps of a recipe before its run.
pub(crate) fn preview(graph: &GraphSpec, rows: usize) -> Chart {
    let data = vec!["dataset".to_owned(), format!("{rows} rows")];
    boxes(graph, "The pipeline, before its run", data, &|_| Vec::new())
}

/// The dataset with its lines `data`, and each step with its name and the lines that `more` gives.
fn boxes(
    graph: &GraphSpec,
    name: &str,
    data: Vec<String>,
    more: &dyn Fn(&NodeSpec) -> Vec<String>,
) -> Chart {
    // Box 0 is the dataset. The steps that read nothing else start from it.
    let at: HashMap<_, _> = graph
        .nodes
        .iter()
        .zip(1..)
        .map(|(n, at)| (&n.id, at))
        .collect();
    let mut links = Vec::new();
    for edge in &graph.edges {
        let link = [at[&edge.source.node_id], at[&edge.target.node_id]];
        if !links.contains(&link) {
            links.push(link);
        }
    }
    let starts = (1..=graph.nodes.len()).filter(|at| links.iter().all(|link| link[1] != *at));
    links.extend(starts.map(|at| [0, at]).collect::<Vec<_>>());
    // Each box is one line under the last box that it reads.
    let mut depth = vec![0_usize; graph.nodes.len() + 1];
    for _ in 0..depth.len() {
        for [from, to] in &links {
            depth[*to] = depth[*to].max(depth[*from] + 1);
        }
    }
    let mut x = vec![0.0; depth.len()];
    let mut order = Vec::from_iter(0..depth.len());
    order.sort_by_key(|at| depth[*at]);
    for line in order.chunk_by(|a, b| depth[*a] == depth[*b]) {
        // Under the middle of what it reads, without a crossing of two chains.
        let middle = |at: usize| {
            let read = links
                .iter()
                .filter(|link| link[1] == at)
                .map(|link| x[link[0]]);
            let read = Vec::from_iter(read);
            read.iter().sum::<f64>() / read.len().max(1) as f64
        };
        let mut line: Vec<(f64, usize)> = line.iter().map(|at| (middle(*at), *at)).collect();
        line.sort_by(|a, b| a.0.total_cmp(&b.0));
        let first = -(line.len() as f64 - 1.0) / 2.0;
        for (place, (_, at)) in line.into_iter().enumerate() {
            x[at] = (first + place as f64) * 1.15;
        }
    }
    let mut texts = vec![data];
    let mut kinds = vec!["data".to_owned()];
    for step in &graph.nodes {
        let mut lines = vec![title(step)];
        lines.extend(more(step));
        texts.push(lines);
        kinds.push(kind(step).to_owned());
    }
    let panel = Panel {
        title: String::new(),
        x: Axis::default(),
        y: Axis {
            reversed: true,
            ..Axis::default()
        },
        color_scale: None,
        series: vec![Series {
            marks: Marks::Boxes {
                x,
                y: depth.into_iter().map(|line| line as f64 * 1.4).collect(),
                texts,
                links,
            },
            color: Color::Categories(kinds),
            names: std::iter::once("dataset".to_owned())
                .chain(graph.nodes.iter().map(|node| node.id.to_string()))
                .collect(),
        }],
    };
    figure(name.into(), 1, vec![panel])
}
