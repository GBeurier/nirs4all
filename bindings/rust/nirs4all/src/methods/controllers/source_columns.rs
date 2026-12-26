//! Several sources in one matrix. DAG-ML names the sources that each node reads
//! ([`DSL_SOURCES_METADATA_KEY`]); the node takes their columns from the data, or from a join
//! of sources, whose layout still knows them.

use super::*;
use crate::methods::SourceColumns;
use dag_ml_core::{GraphSpec, NodeId, NodeKind, PortKind, DSL_SOURCES_METADATA_KEY};

/// The source that each data input takes, and the sources that an augmentation changes one by
/// one.
#[derive(Default)]
pub(super) struct NodeSources {
    inputs: BTreeMap<(NodeId, String), String>,
    apart: BTreeMap<NodeId, Vec<String>>,
}

impl NodeSources {
    pub(super) fn of(graph: &GraphSpec) -> Self {
        let mut found = Self::default();
        for node in &graph.nodes {
            let names = node.metadata.get(DSL_SOURCES_METADATA_KEY);
            let names = names.and_then(serde_json::Value::as_array);
            let names = names.into_iter().flatten().filter_map(|name| name.as_str());
            let names = names.map(str::to_owned).collect::<Vec<_>>();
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
        let features = match self.node_sources.inputs.get(&input) {
            Some(name) => one_source(&features, name)?,
            None => features,
        };
        match task.node_plan.kind {
            NodeKind::Transform | NodeKind::FeatureJoin => Ok(features),
            _ => missing_sources::complete(&task.node_plan.node_id, features),
        }
    }

    /// The features of each source that an augmentation changes alone, without its presence.
    /// One entry holds every column.
    pub(super) fn sources_apart(
        &self,
        node: &NodeId,
        features: &Arc<FeatureSet>,
        whole: bool,
    ) -> Result<Vec<Arc<FeatureSet>>> {
        let names = self.node_sources.apart.get(node);
        let alone = names.into_iter().flatten();
        let alone = alone.map(|name| missing_sources::complete(node, one_source(features, name)?));
        let alone = alone.collect::<Result<Vec<_>>>()?;
        Ok(match alone.is_empty() || whole {
            true => vec![Arc::clone(features)],
            false => alone,
        })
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
    let mut sources: Vec<SourceColumns> = Vec::new();
    for branch in branches {
        let [source] = branch.layout.sources.as_slice() else {
            return Vec::new();
        };
        let columns = branch.fit.x.cols;
        match sources.last_mut().filter(|last| last.name == source.name) {
            // The views of one source repeat its coordinates.
            Some(last) => {
                last.columns += columns;
                last.presence |= source.presence;
                last.axis = None;
                last.form = last.form.take().or_else(|| source.form.clone());
            }
            None => sources.push(SourceColumns {
                name: source.name.clone(),
                columns,
                axis: branch.layout.derived_axis.clone(),
                presence: source.presence,
                form: source.form.clone(),
            }),
        }
    }
    sources
}
