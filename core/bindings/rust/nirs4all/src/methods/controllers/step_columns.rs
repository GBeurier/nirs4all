//! The columns that the training of a stored model read. A prediction needs only numbers: the
//! names and the coordinates of the columns come back when a user asks for the rows of its steps.
use super::*;
use crate::methods::{FeatureAxis, MethodsDatasetOperands, READ_SOURCES};
use crate::pipeline_workflow::dsl_sources::axis;
use nirs4all_io_core::dataset::SourceSchema;
use serde_json::Value;

/// The identity of a column in the layouts of the steps: its place in the matrix of the model.
const COLUMN: &str = "column:";

/// Unit and coordinates.
type Axis = Arc<(String, Vec<f64>)>;

/// The schemas of the sources that a model read, side by side in its matrix.
pub(crate) struct ReadColumns {
    names: Vec<Option<String>>,
    /// Those of each source.
    axes: Vec<Option<Axis>>,
    /// The only source of the model.
    pub(crate) source: Option<String>,
    operands: OnceLock<Arc<MethodsDatasetOperands>>,
}

impl ReadColumns {
    /// Those that the signed metadata of a pipeline describe.
    pub(crate) fn signed(metadata: &BTreeMap<String, Value>) -> Self {
        let several = metadata.get(READ_SOURCES).map(|read| &read["sources"]);
        let several = several.and_then(Value::as_array).map(Vec::as_slice);
        let one = metadata.get("raw_source_schema").map(std::slice::from_ref);
        let schemas = several.or(one).unwrap_or_default();
        let presence = metadata.get(READ_SOURCES);
        let presence = presence.is_some_and(|read| read["presence"] == true);
        // A schema that does not read says nothing of the columns.
        let schemas = schemas.iter().map(SourceSchema::deserialize);
        let schemas = schemas
            .collect::<serde_json::Result<Vec<_>>>()
            .unwrap_or_default();
        let mut names = Vec::new();
        for schema in &schemas {
            let width = schema.columns().unwrap_or(0);
            let own = schema.features.as_ref();
            let own = own.filter(|own| own.len() == width);
            names.extend((0..width).map(|at| own.map(|own| own[at].to_string())));
            names.extend(presence.then(|| Some("presence".into())));
        }
        let source = match &schemas[..] {
            [only] => Some(only.name.to_string()),
            _ => None,
        };
        Self {
            names,
            axes: schemas.iter().map(axis).collect(),
            source,
            operands: OnceLock::new(),
        }
    }

    /// `data` with these columns, when the matrix has their number.
    pub(super) fn given_to(
        &self,
        data: Arc<MethodsDatasetOperands>,
        width: usize,
    ) -> Arc<MethodsDatasetOperands> {
        if self.names.len() != width {
            return data;
        }
        let made = self.operands.get_or_init(|| {
            let mut made = MethodsDatasetOperands::clone(&data);
            made.feature_ids = (0..width).map(|at| format!("{COLUMN}{at}")).collect();
            if let ([Some(axis)], []) = (&self.axes[..], &made.sources[..]) {
                let ids = made.feature_ids.iter().cloned();
                made.axis = (axis.1.len() == width).then(|| FeatureAxis {
                    unit: axis.0.clone(),
                    coordinates: ids.zip(axis.1.iter().copied()).collect(),
                });
            }
            let numbers = made.sources.iter_mut().zip(&self.axes);
            for (source, axis) in numbers.filter(|(source, _)| source.form.is_none()) {
                source.axis.clone_from(axis);
            }
            Arc::new(made)
        });
        Arc::clone(made)
    }

    /// The names of the columns of a step. `None` for a column that the step made.
    pub(super) fn names(&self, layout: &Layout) -> Option<Vec<Option<String>>> {
        let ids = layout.columns.as_ref()?.iter();
        let place = |id: &String| id.strip_prefix(COLUMN)?.parse::<usize>().ok();
        ids.map(|id| self.names.get(place(id)?).cloned()).collect()
    }
}
