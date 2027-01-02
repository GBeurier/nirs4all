//! The diagram of a pipeline: the steps, branches, merges and models of the graph that won, with
//! the rows and columns of the refit and the scores of the models.
use std::collections::{HashMap, HashSet};

use dag_ml_core::{GraphSpec, NodeId, NodeKind, NodeSpec};
use dag_ml_results::names::ScoreName;
use dag_ml_results::read::Wanted;
use dag_ml_results::store::{Basis, Model, Partition, RunStore};
use serde_json::Value;

use super::of_run::GRAPH;
use super::*;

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

/// The score that ranks the models of a run and the score on the test rows, for one model.
fn scores(store: &RunStore, model: u32) -> Option<String> {
    let name = store.selection.as_ref()?.score.parse::<ScoreName>().ok()?;
    let of = |partition, basis| {
        let wanted = Wanted {
            model,
            partition,
            scans: store.scans(store.unit()),
            ..Wanted::default()
        };
        store
            .score(&wanted, basis, &name.metric, None, None)
            .value
            .ok()
    };
    let mut found = vec![(name.partition, of(name.partition, name.basis))];
    if name.partition != Partition::Test {
        found.push((Partition::Test, of(Partition::Test, Basis::Pooled)));
    }
    let found = found.into_iter();
    let found = found.filter_map(|(part, score)| Some(format!("{:.4} [{part}]", score?)));
    let found = found.collect::<Vec<_>>();
    (!found.is_empty()).then(|| format!("{} {}", name.metric, found.join(", ")))
}

/// The steps of `model`, with the rows and columns that they gave in the refit.
pub(super) fn pipeline(store: &RunStore, model: &Model) -> Result<Chart> {
    let run = &store.run;
    let graph = run.extra.get(GRAPH).cloned().unwrap_or_default();
    let mut graph: GraphSpec = serde_json::from_value(graph)
        .map_err(|_| "this result was saved without its recipe, so it has no diagram")?;
    // The recipe has the steps of every model. Those before this one make its pipeline.
    let mut kept = HashSet::from([model.node.clone()]);
    let mut open = vec![model.node.clone()];
    while let Some(node) = open.pop() {
        let read = graph.edges.iter();
        let read = read.filter(|edge| edge.target.node_id.as_str() == node);
        for edge in read {
            let source = edge.source.node_id.to_string();
            if kept.insert(source.clone()) {
                open.push(source);
            }
        }
    }
    graph.nodes.retain(|node| kept.contains(node.id.as_str()));
    let has = |id: &NodeId| kept.contains(id.as_str());
    graph
        .edges
        .retain(|edge| has(&edge.source.node_id) && has(&edge.target.node_id));
    let mut data = vec![run.dataset.clone()];
    let samples = store.samples.names.len();
    data.push(format!("{samples} rows × {} columns", run.n_features));
    data.push(format!("{} folds", store.folds.len()));
    let shapes = run.extra.get("shapes").cloned().unwrap_or_default();
    let of_variant = store.models.iter().zip(0..);
    let of_variant = of_variant.filter(|(one, _)| one.variant == model.variant);
    let of_variant = of_variant.map(|(one, at)| (one.node.as_str(), at));
    let of_variant = of_variant.collect::<HashMap<_, _>>();
    let more = |step: &NodeSpec| {
        let shape = &shapes[step.id.as_str()];
        let shape = shape[0].as_u64().zip(shape[1].as_u64());
        let shape = shape.map(|(rows, columns)| format!("{rows} rows × {columns} columns"));
        let own = of_variant.get(step.id.as_str());
        let scores = own.and_then(|model| scores(store, *model));
        shape.into_iter().chain(scores).collect()
    };
    Ok(boxes(&graph, "The pipeline, with its refit", data, &more))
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
