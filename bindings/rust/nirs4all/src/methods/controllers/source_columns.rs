//! Several sources in one matrix. DAG-ML names the sources that each node reads
//! ([`DSL_SOURCES_METADATA_KEY`]); the node takes their columns from the data, or from a join
//! of sources, whose layout still knows them.

use super::*;
use crate::methods::SourceColumns;
use dag_ml_core::{GraphSpec, NodeId, PortKind, DSL_SOURCES_METADATA_KEY, DSL_VIEWS_METADATA_KEY};

/// The source that each data input takes, the sources that an augmentation changes one by one,
/// and the names of the views that a join gives to the next steps.
#[derive(Default)]
pub(super) struct NodeSources {
    inputs: BTreeMap<(NodeId, String), String>,
    apart: BTreeMap<NodeId, Vec<String>>,
    views: BTreeMap<NodeId, Vec<String>>,
}

impl NodeSources {
    pub(super) fn of(graph: &GraphSpec) -> Self {
        let mut found = Self::default();
        for node in &graph.nodes {
            let names = |key: &str| {
                let names = node.metadata.get(key).and_then(serde_json::Value::as_array);
                let names = names.into_iter().flatten().filter_map(|name| name.as_str());
                names.map(str::to_owned).collect::<Vec<_>>()
            };
            let views = names(DSL_VIEWS_METADATA_KEY);
            if !views.is_empty() {
                found.views.insert(node.id.clone(), views);
            }
            let names = names(DSL_SOURCES_METADATA_KEY);
            let ports = node.ports.inputs.iter();
            let ports = ports.filter(|port| port.kind == PortKind::Data);
            if ports.clone().count() == names.len() {
                let inputs = ports.zip(names);
                let inputs =
                    inputs.map(|(port, name)| ((node.id.clone(), port.name.clone()), name));
                found.inputs.extend(inputs);
            } else if !names.is_empty() {
                found.apart.insert(node.id.clone(), names);
            }
        }
        found
    }
}

impl SharedState {
    /// The columns that an input of the node reads.
    pub(super) fn take_source(
        &self,
        task: &NodeTask,
        port: &str,
        features: Arc<FeatureSet>,
    ) -> Result<Arc<FeatureSet>> {
        let input = (task.node_plan.node_id.clone(), port.to_string());
        match self.node_sources.inputs.get(&input) {
            Some(name) => one_source(&features, name),
            None => Ok(features),
        }
    }

    /// Name the views of a join, so that the next steps can read each one alone.
    pub(super) fn name_views(
        &self,
        node: &NodeId,
        branches: &[Arc<FeatureSet>],
        joined: &mut Layout,
    ) {
        if let Some(names) = self.node_sources.views.get(node) {
            let views = names.iter().map(String::as_str).zip(branches);
            joined.sources = joined_as(
                views.map(|(name, branch)| (name, branch.fit.x.cols, branch.layout.source_axis())),
            );
        }
    }

    /// The features of each source that an augmentation changes alone. One entry holds every
    /// column.
    pub(super) fn sources_apart(
        &self,
        node: &NodeId,
        features: &Arc<FeatureSet>,
        whole: bool,
    ) -> Result<Vec<Arc<FeatureSet>>> {
        match self.node_sources.apart.get(node) {
            Some(names) if !whole => names
                .iter()
                .map(|name| one_source(features, name))
                .collect(),
            _ => Ok(vec![Arc::clone(features)]),
        }
    }
}

fn one_source(features: &Arc<FeatureSet>, name: &str) -> Result<Arc<FeatureSet>> {
    let sources = &features.layout.sources;
    if let [only] = sources.as_slice() {
        if only.name == name {
            return Ok(Arc::clone(features));
        }
    }
    let Some(position) = sources.iter().position(|source| source.name == name) else {
        return Err(DagMlError::RuntimeValidation(format!(
            "the source `{name}` is not in the features of this step"
        )));
    };
    let start = sources[..position]
        .iter()
        .map(|source| source.columns)
        .sum::<usize>();
    let range = start..start + sources[position].columns;
    let take = |rows: &NumericView| {
        let lines = rows.x.values.chunks(rows.x.cols);
        with_features(
            rows,
            NumericMatrix {
                values: lines
                    .flat_map(|line| &line[range.clone()])
                    .copied()
                    .collect(),
                rows: rows.x.rows,
                cols: range.len(),
            },
        )
    };
    Ok(Arc::new(FeatureSet {
        layout: features.layout.source(position, range.clone()),
        fit: take(&features.fit),
        validation: features.validation.as_ref().map(take),
        test: features.test.as_ref().map(take),
        fit_scoring: features.fit_scoring.as_ref().map(take),
        mixed_targets: features.mixed_targets,
        rows: features.rows.after_transform(),
    }))
}

/// The sources of joined columns, and the axis when they come from one input. No source when an
/// input holds the columns of several.
pub(super) fn joined(branches: &[Arc<FeatureSet>]) -> Vec<SourceColumns> {
    let mut named = Vec::with_capacity(branches.len());
    for branch in branches {
        let [source] = branch.layout.sources.as_slice() else {
            return Vec::new();
        };
        let axis = branch.layout.derived_axis.clone();
        named.push((source.name.as_str(), branch.fit.x.cols, axis));
    }
    joined_as(named.into_iter())
}

type Axis = Option<Arc<(String, Vec<f64>)>>;

fn joined_as<'a>(inputs: impl Iterator<Item = (&'a str, usize, Axis)>) -> Vec<SourceColumns> {
    let mut sources: Vec<SourceColumns> = Vec::new();
    for (name, columns, axis) in inputs {
        match sources.last_mut().filter(|last| last.name == name) {
            // The views of one source repeat its coordinates.
            Some(last) => {
                last.columns += columns;
                last.axis = None;
            }
            None => sources.push(SourceColumns {
                name: name.to_owned(),
                columns,
                axis,
            }),
        }
    }
    sources
}
