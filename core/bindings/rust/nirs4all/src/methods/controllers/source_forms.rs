//! Sources that are not rows of numbers: images, series and tables with words. The matrix has
//! their cells in one row for each sample ([`SourceForm`]). Only an operator of a host reads
//! them, and the host gives them their form back.

use super::*;
use crate::methods::host::HostSource;
use crate::methods::{SourceColumns, SourceForm};
use dag_ml_core::NodeId;

/// The capability of a host operator that takes several sources apart.
const READS_SOURCES: &str = "reads_sources";

impl NodeMethod {
    /// Tell the host what the columns of `layout` are, or refuse them for this step.
    pub(super) fn reads(&self, node: &NodeId, layout: &Layout) -> Result<()> {
        for method in self.filters() {
            match &method.host {
                Some(host) => host.reads(layout)?,
                None => refuse_forms(node, layout, "is of Methods")?,
            }
        }
        Ok(())
    }
}

impl Layout {
    /// For each source, the numbers of columns of its views. Empty when no source has several.
    pub(super) fn views(&self) -> Vec<Vec<usize>> {
        fn of(source: &SourceColumns) -> &str {
            source.view_of.as_ref().unwrap_or(&source.name)
        }
        let sources = self.sources.chunk_by(|left, right| of(left) == of(right));
        let widths = sources.map(|views| views.iter().map(|view| view.columns).collect());
        let widths = widths.collect::<Vec<Vec<usize>>>();
        match widths.iter().any(|views| views.len() > 1) {
            true => widths,
            false => Vec::new(),
        }
    }
}

/// Refuse a step that reads rows of numbers only.
pub(super) fn refuse_forms(node: &NodeId, layout: &Layout, why: &str) -> Result<()> {
    let Some((source, form)) = first_form(layout) else {
        return Ok(());
    };
    let form = match form {
        SourceForm::Tensor(shape) => {
            let shape = shape.iter().map(ToString::to_string);
            format!(
                "an array of {} values",
                shape.collect::<Vec<_>>().join(" x ")
            )
        }
        SourceForm::Table(_) => "a table with words or empty cells".into(),
    };
    Err(DagMlError::RuntimeValidation(format!(
        "the source `{source}` has {form} for each sample, and `{node}` {why}, which reads rows of numbers: in a branch by source, give this source first a step of the host language that makes numbers of it"
    )))
}

fn first_form(layout: &Layout) -> Option<(&str, &SourceForm)> {
    let mut sources = layout.sources.iter();
    sources.find_map(|source| Some((source.name.as_str(), source.form.as_ref()?)))
}

impl HostNode {
    pub(super) fn reads(&self, layout: &Layout) -> Result<()> {
        let _ = self.labels.set(layout.clone());
        let apart = self.info.capabilities.contains(READS_SOURCES);
        if !apart {
            if layout.sources.len() > 1 {
                let node = NodeId::new(&self.task.node_id)?;
                refuse_forms(
                    &node,
                    layout,
                    "takes the columns of several sources as one matrix",
                )?;
            }
            if first_form(layout).is_none() {
                return Ok(());
            }
        }
        let _ = self.read.set(layout.clone());
        Ok(())
    }

    /// The sources of these rows. Empty for a step that reads one matrix.
    pub(super) fn sources<'a>(&'a self, sample_ids: &[SampleId]) -> Vec<HostSource<'a>> {
        let Some(layout) = self.read.get() else {
            return Vec::new();
        };
        let of = |source: &'a SourceColumns| HostSource {
            name: &source.name,
            columns: source.columns,
            presence: source.presence,
            shape: match &source.form {
                Some(SourceForm::Tensor(shape)) => Some(shape),
                _ => None,
            },
            words: match &source.form {
                Some(SourceForm::Table(names)) => Some(
                    names
                        .iter()
                        .map(|name| layout.words(name, sample_ids))
                        .collect(),
                ),
                _ => None,
            },
        };
        layout.sources.iter().map(of).collect()
    }
}
