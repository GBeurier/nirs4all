//! Several sources in one matrix. DAG-ML names the sources that each node reads
//! ([`DSL_SOURCES_METADATA_KEY`]); the node takes their columns from the data, or from a join
//! of sources, whose layout still knows them.

use super::*;
use crate::methods::{SourceColumns, SourceForm};
use dag_ml_core::{
    GraphSpec, NodeId, NodeKind, PortKind, DSL_SOURCES_METADATA_KEY, DSL_STACK_METADATA_KEY,
    DSL_VIEWS_METADATA_KEY,
};

/// The source that each data input takes, the sources that an augmentation changes one by one,
/// and the names of the views that a join gives to the next steps.
#[derive(Default)]
pub(super) struct NodeSources {
    inputs: BTreeMap<(NodeId, String), String>,
    apart: BTreeMap<NodeId, Vec<String>>,
    views: BTreeMap<NodeId, Vec<String>>,
    stacks: BTreeMap<NodeId, String>,
    /// The first models of a stack whose source can lack samples.
    present: BTreeSet<NodeId>,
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
            let stack = names(DSL_STACK_METADATA_KEY).into_iter().next();
            found
                .stacks
                .extend(stack.map(|name| (node.id.clone(), name)));
            let names = names(DSL_SOURCES_METADATA_KEY);
            if node.metadata.contains_key("prediction_availability_source") {
                found.present.insert(node.id.clone());
            }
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
            _ if self.node_sources.present.contains(&input.0) => {
                missing_sources::present_rows(task, features)
            }
            _ => missing_sources::complete(&task.node_plan.node_id, features),
        }
    }

    /// Name the views of a join, so that the next steps can read each one alone.
    pub(super) fn name_views(
        &self,
        node: &NodeId,
        branches: &[Arc<FeatureSet>],
        joined: &mut Layout,
    ) -> Result<()> {
        if let Some(name) = self.node_sources.stacks.get(node) {
            joined.sources = vec![stacked(name, branches)?];
            return Ok(());
        }
        if let Some(names) = self.node_sources.views.get(node) {
            let views = names.iter().map(String::as_str).zip(branches);
            joined.sources = joined_as(views.map(|(name, branch)| SourceColumns {
                view_of: Some(source_of(branch)),
                ..input(name, branch, branch.layout.source_axis())
            }));
        }
        Ok(())
    }

    /// Whether a later step reads a view of this join alone.
    pub(super) fn reads_views(&self, node: &NodeId) -> bool {
        let names = self.node_sources.views.get(node);
        let mut read = self.node_sources.inputs.values();
        names.is_some_and(|names| read.any(|name| names.contains(name)))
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

/// The inputs of a join as one array of inputs x columns for each sample.
fn stacked(name: &str, branches: &[Arc<FeatureSet>]) -> Result<SourceColumns> {
    let refuse = |detail: String| {
        Err(DagMlError::RuntimeValidation(format!(
            "the stack `{name}` {detail}"
        )))
    };
    let widths = branches.iter().map(|branch| branch.fit.x.cols);
    let widths = widths.collect::<Vec<_>>();
    if widths.windows(2).any(|pair| pair[0] != pair[1]) {
        return refuse(format!("needs sources of one width, and theirs are {widths:?}: write the strategy \"concat\", or give them one width in a branch by source"));
    }
    let mut sources = branches.iter().flat_map(|branch| &branch.layout.sources);
    if let Some(source) = sources.find(|source| source.presence || source.form.is_some()) {
        return refuse(format!(
            "needs a row of numbers from each source for every sample, and `{}` has none",
            source.name
        ));
    }
    Ok(SourceColumns {
        name: name.to_owned(),
        columns: widths.iter().sum(),
        axis: None,
        presence: false,
        form: Some(SourceForm::Tensor(vec![widths.len(), widths[0]])),
        view_of: None,
    })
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
        named.push(input(source.name.as_str(), branch, axis));
    }
    joined_as(named)
}

/// The source that the columns of this input come from.
fn source_of(branch: &FeatureSet) -> String {
    let source = match branch.layout.sources.as_slice() {
        [source] => source.view_of.as_ref().unwrap_or(&source.name).as_str(),
        _ => "",
    };
    source.to_owned()
}

/// The columns of one input of a join, under this name.
fn input(name: &str, branch: &FeatureSet, axis: Option<Arc<(String, Vec<f64>)>>) -> SourceColumns {
    let of = match branch.layout.sources.as_slice() {
        [source] => Some(source),
        _ => None,
    };
    SourceColumns {
        name: name.to_owned(),
        columns: branch.fit.x.cols,
        axis,
        presence: of.is_some_and(|source| source.presence),
        form: of.and_then(|source| source.form.clone()),
        view_of: of.and_then(|source| source.view_of.clone()),
    }
}

fn joined_as(inputs: impl IntoIterator<Item = SourceColumns>) -> Vec<SourceColumns> {
    let mut sources: Vec<SourceColumns> = Vec::new();
    for source in inputs {
        match sources.last_mut().filter(|last| last.name == source.name) {
            // The views of one source repeat its coordinates.
            Some(last) => {
                last.columns += source.columns;
                last.presence |= source.presence;
                last.axis = None;
                last.form = last.form.take().or(source.form);
            }
            None => sources.push(source),
        }
    }
    sources
}
