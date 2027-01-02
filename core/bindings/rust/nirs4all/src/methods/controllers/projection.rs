//! Project auxiliary data only after the scheduler, filters and target masks
//! have fixed the fit matrix. Feature handles retain identities, never fold indices.
use super::*;
use crate::methods::host::{HostRows, LABELLED_ROWS, READS_VIEWS};
use crate::methods::{
    metadata_column, word_ranks, AxisRef, Columns, DomainMode, FitDeclarations,
    MethodsDatasetOperands, NotGiven, ReferenceRows, RowOperand, SourceColumns,
};
use crate::methods_contracts::N4mManifestMethod;
use dag_ml_core::SampleId;
use nirs4all_io_core::dataset::{in_unit, undeclared_positions, Column};
use nirs4all_io_core::public_dataset::is_reserved;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::HashMap;

fn invalid(reason: impl Into<String>) -> DagMlError {
    DagMlError::RuntimeValidation(reason.into())
}

/// Identity of one native call, including PLAN and fit-free procedures.
pub(super) struct Scope<'a> {
    pub node_id: &'a str,
    pub phase: Phase,
    pub fold_id: Option<&'a str>,
    pub params: &'a BTreeMap<String, Value>,
    /// Whether each independent unit counts once in this fit.
    pub units: bool,
}
impl<'a> From<&'a NodeTask> for Scope<'a> {
    fn from(task: &'a NodeTask) -> Self {
        Self {
            node_id: task.node_plan.node_id.as_str(),
            phase: task.phase,
            fold_id: task.fold_id.as_ref().map(|id| id.as_str()),
            params: &task.node_plan.params,
            units: !task.fit_influence.row_weights.is_empty(),
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct Layout {
    pub data: Arc<MethodsDatasetOperands>,
    /// The one row whose masks make up this prediction batch.
    pub(super) masked: Option<SampleId>,
    pub(super) columns: Option<Arc<[String]>>,
    // Physical coordinates from the fitted owner are distinct from raw feature IDs.
    pub(super) derived_axis: Option<Arc<(String, Vec<f64>)>>,
    blocks: Option<Vec<i64>>,
    /// The sources that a step can still read alone: those of the data or of a join of
    /// sources, or the only one that these columns come from.
    pub(super) sources: Vec<SourceColumns>,
    /// The row that each copy comes from.
    parents: Arc<HashMap<SampleId, SampleId>>,
    /// The rows of the paired domains and of the partitions, after the same steps.
    paired: BTreeMap<String, ReferenceRows>,
}

/// Whether a step reads the positions of the columns without their unit: its other parameters
/// are then in the unit of these positions. `axis_unit` is what the step gives.
pub(crate) fn reads_positions(method: &N4mManifestMethod, axis_unit: Option<&Value>) -> bool {
    let param = method.param("axis_unit");
    param.is_some_and(|param| param.choices.iter().any(|unit| unit == "unspecified"))
        && axis_unit.is_none_or(|unit| unit.is_null() || unit == "unspecified")
}

/// The lowest and the highest value. Without a value, no comparison with them holds.
fn ends(values: impl Iterator<Item = f64>) -> (f64, f64) {
    values.fold((f64::NAN, f64::NAN), |(low, high), value| {
        (low.min(value), high.max(value))
    })
}

fn missing(id: &SampleId) -> DagMlError {
    invalid(format!("missing requested operand for sample {id}"))
}

impl Layout {
    pub fn raw(data: Arc<MethodsDatasetOperands>, rows: &NumericView) -> Result<Self> {
        let width = rows.x.cols;
        let columns = match data.feature_ids.is_empty() {
            true => (0..width).map(|i| format!("x{i}")).collect::<Arc<[_]>>(),
            false => data.feature_ids.as_slice().into(),
        };
        if columns.len() != width {
            return Err(invalid("feature identity width mismatch"));
        }
        let sources = data.sources.clone();
        let mut blocks = vec![width as i64];
        if !sources.is_empty() {
            blocks = sources.iter().map(|source| source.columns as i64).collect();
            if blocks.iter().sum::<i64>() != width as i64 {
                return Err(invalid("the columns of the sources differ from the matrix"));
            }
        }
        let apart = |name: &String| data.domains[name].mode == DomainMode::Independent;
        let paired = data.references.iter().filter(|(name, _)| !apart(name));
        let paired = paired.map(|(name, rows)| (name.clone(), rows.clone()));
        let paired = paired.collect();
        Ok(Self {
            paired,
            columns: Some(columns),
            blocks: Some(blocks),
            sources,
            data,
            ..Self::default()
        })
    }

    /// The layout of one of the sources, which has the columns `range`.
    pub(super) fn source(&self, position: usize, range: std::ops::Range<usize>) -> Self {
        let source = self.sources[position].clone();
        let mut layout = self.clone();
        let columns = layout.columns;
        layout.columns = columns.map(|columns| Arc::from(&columns[range.clone()]));
        layout.blocks = Some(vec![range.len() as i64]);
        layout.derived_axis = source.axis.clone();
        layout.sources = vec![source];
        for table in layout.paired.values_mut() {
            table.x = pick_columns(&table.x, range.clone());
        }
        layout
    }

    /// The layout of the only source without its last column, which is its presence.
    pub(super) fn without_presence(&self, width: usize) -> Self {
        let mut layout = self.source(0, 0..width);
        layout.derived_axis = self.derived_axis.clone();
        layout.sources[0].presence = false;
        layout.sources[0].columns = width;
        layout
    }

    /// Put the presence of `before` back, after the columns of a step.
    pub(super) fn add_presence(&mut self, before: &Self) {
        let name = before.columns.as_ref().and_then(|columns| columns.last());
        match (&mut self.columns, name) {
            (Some(columns), Some(name)) => {
                *columns = columns.iter().chain([name]).cloned().collect();
            }
            (columns, _) => *columns = None,
        }
        if let Some([.., last]) = self.blocks.as_deref_mut() {
            *last += 1;
        }
        self.sources = before.sources.clone();
        for source in &mut self.sources {
            source.form = None;
        }
    }

    /// After a step on several sources, no column belongs to one of them.
    pub(super) fn stepped(&self) -> Self {
        let mut layout = self.clone();
        layout.sources.truncate(1);
        if self.sources.len() > 1 {
            layout.sources.clear();
        }
        // A step makes numbers.
        for source in &mut layout.sources {
            source.form = None;
        }
        layout
    }

    pub(super) fn host_output(&self, aligned: bool) -> Result<Self> {
        if !self.paired.is_empty() {
            return Err(invalid(
                "a step of the host cannot transform the rows of `target_source` or \
                 `target_partition`: write it with an `n4m:` operator, or after the step that reads them",
            ));
        }
        let mut layout = self.stepped();
        if !aligned {
            layout.columns = None;
            layout.blocks = None;
            layout.derived_axis = None;
        }
        Ok(layout)
    }

    pub fn transformed(
        &self,
        method: &NativeMethod,
        axis: Option<&AxisRef>,
        estimator: &Estimator,
        ctx: &Context,
        fit: &NumericView,
        out_width: usize,
    ) -> Result<Self> {
        let mut layout = self.stepped();
        if method.capabilities.contains("selected_indices") {
            let mut indices = estimator
                .selected_indices()
                .map_err(|e| native_error("selected_indices", e))?;
            // Native metadata keeps rank order. Transform emits ascending source columns.
            indices.sort_unstable();
            if indices.len() != out_width {
                return Err(invalid("selector identity count mismatch"));
            }
            if let Some(previous) = &self.derived_axis {
                let values = indices
                    .iter()
                    .map(|i| {
                        previous
                            .1
                            .get(*i as usize)
                            .copied()
                            .ok_or_else(|| invalid("selector index outside fitted axis"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                layout.derived_axis = Some(Arc::new((previous.0.clone(), values)));
            }
            if let Some(ids) = &self.columns {
                layout.columns = Some(
                    indices
                        .iter()
                        .map(|i| {
                            ids.get(*i as usize)
                                .cloned()
                                .ok_or_else(|| invalid("selector index outside source"))
                        })
                        .collect::<Result<_>>()?,
                );
            }
            layout.blocks = if let Some(blocks) = &self.blocks {
                let labels = blocks
                    .iter()
                    .enumerate()
                    .flat_map(|(i, n)| std::iter::repeat_n(i as i64, *n as usize))
                    .collect::<Vec<_>>();
                let projected = indices
                    .iter()
                    .map(|i| {
                        labels
                            .get(*i as usize)
                            .copied()
                            .ok_or_else(|| invalid("selector index outside blocks"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                contiguous(&projected).ok()
            } else {
                None
            };
        } else if !method.capabilities.contains("column_aligned") || fit.x.cols != out_width {
            layout.columns = None;
            layout.blocks = None;
            layout.derived_axis = None;
        }
        let of_source = AxisRef::Source {
            source: true,
            unit: None,
        };
        let needed = method
            .inputs
            .get("axis")
            .is_some_and(|need| need == "required");
        if let Some(spec) = axis.or(needed.then_some(&of_source)) {
            if let Some((unit, values)) =
                crate::n4m_roles::output_axis(estimator, &method.method_id, fit.x.cols)
                    .map_err(invalid)?
            {
                if values.len() != out_width || !values.iter().all(|v| v.is_finite()) {
                    return Err(invalid("invalid fitted output axis"));
                }
                let unit = match unit {
                    Some(unit) => Some(unit),
                    // A fit always has the source axis. Rows to predict can come
                    // without it; the fitted steps then need no coordinates.
                    None if matches!(spec, AxisRef::Source { .. })
                        && self.derived_axis.is_none()
                        && self.data.axis.is_none() =>
                    {
                        // The next steps can read these positions, whose unit is still not known.
                        reads_positions(method, None).then(String::new)
                    }
                    None => Some(self.axis_values(spec)?.0.to_owned()),
                };
                layout.derived_axis = unit.map(|unit| Arc::new((unit, values)));
            }
        }
        for (name, table) in &mut layout.paired {
            let apart = layout.data.domains[name].mode == DomainMode::Partition;
            let places = |id| layout.data.of_row(&table.places, id).copied();
            let (ids, x) = match apart {
                true => (Arc::clone(&table.places), table.x.clone()),
                false => {
                    let ids = fit.sample_ids.iter();
                    let ids = ids.filter_map(|id| Some((id.to_string(), places(id)?)));
                    let (ids, places): (Vec<_>, Vec<_>) = ids.unzip();
                    let ids = Arc::new(ids.into_iter().zip(0..).collect());
                    (ids, pick_lines(&table.x, &places))
                }
            };
            if x.rows == 0 {
                continue;
            }
            let x = MatrixRef::row_major(&x.values, x.rows, fit.x.cols)
                .map_err(|e| native_error("paired feature space", e))?;
            let result = estimator
                .transform(ctx, x)
                .map_err(|e| native_error("paired transform", e))?;
            if result.cols != out_width {
                return Err(invalid(format!(
                    "paired source {name} has incompatible output width"
                )));
            }
            *table = ReferenceRows {
                places: ids,
                x: owned(result),
            };
        }
        Ok(layout)
    }

    pub fn joined(branches: &[Arc<FeatureSet>]) -> Result<Self> {
        let first = &branches[0].layout;
        let mut names = BTreeSet::new();
        let mut columns = Vec::new();
        let mut aligned = true;
        for branch in branches {
            if !Arc::ptr_eq(&branch.layout.data, &first.data) {
                aligned = false;
            }
            if let Some(ids) = &branch.layout.columns {
                for id in ids.iter() {
                    aligned &= names.insert(id);
                    columns.push(id.clone());
                }
            } else {
                aligned = false;
            }
        }
        let sources = source_columns::joined(branches);
        let derived_axis = match sources.as_slice() {
            [source] => source.axis.clone(),
            _ => None,
        };
        Ok(Self {
            data: first.data.clone(),
            masked: first.masked.clone(),
            columns: aligned.then(|| columns.into()),
            blocks: Some(branches.iter().map(|b| b.fit.x.cols as i64).collect()),
            parents: first.parents.clone(),
            sources,
            derived_axis,
            ..Self::default()
        })
    }

    /// Layout of the rows of two chains put back together. A column keeps its
    /// identity only when both chains give it the same one.
    pub fn rows_joined(kept: &Self, flagged: &Self) -> Result<Self> {
        if !kept.paired.is_empty() {
            return Err(invalid(
                "a branch by filter or by tag cannot transport a paired transfer domain",
            ));
        }
        let mut layout = kept.stepped();
        if kept.columns != flagged.columns || kept.derived_axis != flagged.derived_axis {
            layout.columns = None;
            layout.derived_axis = None;
        }
        if kept.blocks != flagged.blocks {
            layout.blocks = None;
        }
        Ok(layout)
    }

    pub fn append(&mut self, generated: &[SampleId], parents: &[SampleId]) {
        let copies = generated.iter().cloned().zip(parents.iter().cloned());
        Arc::make_mut(&mut self.parents).extend(copies);
    }

    /// The row that a copy of a training row comes from. A mix of two rows has none.
    pub(super) fn copied_row(&self, id: &SampleId) -> Option<&SampleId> {
        self.parents.get(id)
    }

    /// The row of the dataset that a row is, or that it copies.
    pub(super) fn key<'a>(&'a self, id: &'a SampleId) -> &'a SampleId {
        self.copied_row(id).unwrap_or(id)
    }

    fn get<'a, T>(&self, table: &'a BTreeMap<String, T>, id: &SampleId) -> Result<&'a T> {
        let found = self.data.of_row(table, self.key(id));
        found.ok_or_else(|| missing(id))
    }

    /// The words of one column of a table, by sample.
    pub(super) fn words(&self, name: &str, sample_ids: &[SampleId]) -> Vec<Option<&str>> {
        let rows = &self.data.rows;
        let Some(Column::Text(words)) = rows.columns().get(name) else {
            return Vec::new();
        };
        let ids = sample_ids.iter();
        ids.map(|id| words.text(rows.place(self.key(id))?))
            .collect()
    }

    /// The independent unit of a row of the dataset, or of the row that a copy comes from.
    fn unit(&self, key: &SampleId) -> Option<&str> {
        let unit = self.data.cell(key, dag_ml_core::INDEPENDENT_UNIT_KEY);
        unit?.as_str()
    }

    /// Refuse units with different numbers of rows in the fit of a method without weights. With
    /// one number for all of them, each unit already counts as much as another.
    pub(super) fn same_units(&self, method: &str, rows: &NumericView) -> Result<()> {
        let mut counts = BTreeMap::<&str, usize>::new();
        for id in &rows.sample_ids {
            let unit = self.unit(self.key(id)).unwrap_or(id.as_str());
            *counts.entry(unit).or_default() += 1;
        }
        let least = counts.iter().min_by_key(|(_, rows)| **rows);
        let most = counts.iter().max_by_key(|(_, rows)| **rows);
        let (Some((few, least)), Some((many, most))) = (least, most) else {
            return Ok(());
        };
        if least == most {
            return Ok(());
        }
        Err(invalid(format!(
            "`{method}` takes no sample weights, and `independent_unit_ids` gives {most} rows to \
             `{many}` and {least} to `{few}`, which must count the same. Choose one: a method that \
             takes weights, such as `n4m:models.regularized.weighted_pls`; one row for each unit, \
             made before the run as the mean of its rows; `aggregate`, which learns from every row \
             and adds the scores by unit; or the units in `groups` instead of \
             `independent_unit_ids`, which only keeps their rows together in the folds"
        )))
    }

    /// The cells of these rows in a metadata column.
    fn metadata<'a>(&'a self, name: &'a str, ids: &[SampleId]) -> Result<Vec<&'a Value>> {
        if !self.data.metadata.contains_key(name) && self.data.rows.cells(name).next().is_none() {
            return Err(invalid(format!("missing metadata {name}")));
        }
        let cell = |id| self.data.cell(self.key(id), name);
        let cells = ids.iter().map(|id| cell(id).ok_or_else(|| missing(id)));
        cells.collect()
    }

    pub fn numbers(
        &self,
        spec: &RowOperand<f64>,
        rows: &NumericView,
        weight: bool,
    ) -> Result<Vec<f64>> {
        let influence = matches!(spec, RowOperand::Influence(true));
        if weight && self.data.rows.weighted && !influence {
            return Err(invalid("explicit weights conflict with fit influence"));
        }
        if weight && !self.data.rows.weighted && influence {
            // A row without a unit is one by itself.
            let units = rows.sample_ids.iter().map(|id| {
                let unit = self.unit(self.key(id));
                (unit, unit.is_none().then_some(id))
            });
            return Ok(dag_ml_core::equal_unit_weights(&Vec::from_iter(units)));
        }
        let ids = &rows.sample_ids;
        let values = match spec {
            RowOperand::Values(values) => {
                let values = ids.iter().map(|id| self.get(values, id).copied());
                values.collect::<Result<Vec<_>>>()?
            }
            RowOperand::Metadata(name) => {
                let cells = self.metadata(name, ids)?.into_iter().zip(ids);
                let number = |(cell, id): (&Value, &SampleId)| {
                    // The columns of a dataset record hold text.
                    let read = |text: &str| text.trim().parse().ok();
                    let found = cell.as_f64().or_else(|| cell.as_str().and_then(read));
                    found.ok_or_else(|| {
                        invalid(format!("metadata `{name}` of sample {id} is not a number"))
                    })
                };
                cells.map(number).collect::<Result<_>>()?
            }
            RowOperand::Influence(true) if weight => {
                let weight = |id| self.data.rows.row(self.key(id))?.sample_influence_weight;
                let weights = ids.iter().map(|id| weight(id).ok_or_else(|| missing(id)));
                weights.collect::<Result<_>>()?
            }
            _ => return Err(invalid("incompatible numerical operand")),
        };
        match values.iter().all(|value| value.is_finite()) {
            true => Ok(values),
            false => Err(invalid("non-finite operand")),
        }
    }

    fn codes(&self, spec: &RowOperand<i64>, rows: &NumericView, folds: bool) -> Result<Vec<i64>> {
        let ids = &rows.sample_ids;
        let values = match spec {
            RowOperand::Values(values) => ids
                .iter()
                .map(|id| self.get(values, id).copied())
                .collect::<Result<Vec<_>>>()?,
            RowOperand::Relations(true) if !folds => {
                let rank = |id| self.data.rows.group_rank(self.key(id));
                let ranks = ids.iter().map(|id| rank(id).ok_or_else(|| missing(id)));
                ranks.collect::<Result<_>>()?
            }
            RowOperand::InnerCv(spec) if folds => {
                use dag_ml_core::fold::{FoldAssignment, NestedCvSpec};
                let assignment = FoldAssignment {
                    fold_id: dag_ml_core::FoldId::new("effective.fit")?,
                    train_sample_ids: ids.clone(),
                    validation_sample_ids: Vec::new(),
                    metadata: BTreeMap::new(),
                };
                let mut groups = BTreeMap::new();
                for id in ids {
                    let key = self.key(id);
                    let known = &self.data.rows;
                    let unit = known
                        .group(key)
                        .or_else(|| self.unit(key))
                        .or_else(|| known.sample(key))
                        .unwrap_or(key.as_str());
                    groups.insert(id.clone(), dag_ml_core::GroupId::new(unit)?);
                }
                if !matches!(spec, NestedCvSpec::GroupKFold(_))
                    && groups.values().collect::<BTreeSet<_>>().len() == ids.len()
                {
                    groups.clear();
                }
                let inner = spec.build_nested_fold_set(&assignment, &groups)?;
                let table = inner
                    .inner_fold_set
                    .folds
                    .iter()
                    .enumerate()
                    .flat_map(|(i, fold)| {
                        fold.validation_sample_ids
                            .iter()
                            .map(move |id| (id, i as i64))
                    })
                    .collect::<BTreeMap<_, _>>();
                ids.iter()
                    .map(|id| {
                        table
                            .get(id)
                            .copied()
                            .ok_or_else(|| invalid("missing internal validation identity"))
                    })
                    .collect::<Result<_>>()?
            }
            RowOperand::Metadata(name) => {
                let cells = self.metadata(name, ids)?;
                let given = self.data.metadata.get(name).into_iter();
                let all = given.flat_map(BTreeMap::values);
                let all = all.chain(self.data.rows.cells(name));
                let words = all.filter_map(Value::as_str).collect::<BTreeSet<_>>();
                let words = words.into_iter().zip(0..).collect::<BTreeMap<_, i64>>();
                let code = |value: &Value| {
                    if !folds && !words.is_empty() {
                        return value.as_str().map(|s| words[s]).ok_or_else(|| {
                            invalid(format!(
                                "the column `{name}` of groups mixes words and numbers"
                            ))
                        });
                    }
                    value.as_i64().ok_or_else(|| {
                        invalid(format!(
                            "the column `{name}` must hold whole numbers, not {value}"
                        ))
                    })
                };
                cells.into_iter().map(code).collect::<Result<_>>()?
            }
            RowOperand::Folds(parts) if folds => {
                let mut table = BTreeMap::new();
                for (number, part) in parts {
                    for id in part {
                        if table.insert(id.clone(), *number).is_some() {
                            return Err(invalid("duplicate internal fold identity"));
                        }
                    }
                }
                let result = ids
                    .iter()
                    .map(|id| self.get(&table, id).copied())
                    .collect::<Result<Vec<_>>>()?;
                if result.iter().collect::<BTreeSet<_>>().len() != parts.len() {
                    return Err(invalid("restricted partition lost an internal fold"));
                }
                result
            }
            _ => return Err(invalid("invalid group or fold binding")),
        };
        if folds {
            if values.iter().collect::<BTreeSet<_>>().len() < 2 || values.iter().any(|i| *i < 0) {
                return Err(invalid("invalid restricted internal fold partition"));
            }
            let mut units = BTreeMap::new();
            for (id, number) in ids.iter().zip(&values) {
                let (key, known) = (self.key(id), &self.data.rows);
                for unit in [
                    Some(("sample", key.as_str())),
                    known.sample(key).map(|sample| ("sample", sample)),
                    known.group(key).map(|group| ("group", group)),
                    self.unit(key).map(|unit| ("unit", unit)),
                ]
                .into_iter()
                .flatten()
                {
                    if units
                        .insert(unit, *number)
                        .is_some_and(|prev| prev != *number)
                    {
                        return Err(invalid(
                            "internal fold splits a physical sample, a unit or a group",
                        ));
                    }
                }
            }
        }
        Ok(values)
    }

    fn axis_values<'a>(&'a self, spec: &'a AxisRef) -> Result<(&'a str, Vec<f64>)> {
        match spec {
            AxisRef::Explicit(axis) => Ok((&axis.unit, self.features(&axis.coordinates)?)),
            AxisRef::Source { source: true, unit } => {
                let (actual, values) = if let Some(axis) = &self.derived_axis {
                    (axis.0.as_str(), axis.1.clone())
                } else {
                    let axis = self
                        .data
                        .axis
                        .as_ref()
                        .ok_or_else(|| invalid("missing source axis"))?;
                    (axis.unit.as_str(), self.features(&axis.coordinates)?)
                };
                if unit.as_deref().is_some_and(|u| u != actual) {
                    return Err(invalid("incompatible axis unit"));
                }
                Ok((actual, values))
            }
            _ => Err(invalid("invalid axis source")),
        }
    }

    /// The unit and the coordinates of the columns, when they still have them.
    pub(super) fn source_axis(&self) -> Option<Arc<(String, Vec<f64>)>> {
        let whole = AxisRef::Source {
            source: true,
            unit: None,
        };
        let axis = self.derived_axis.clone();
        axis.or_else(|| {
            let (unit, values) = self.axis_values(&whole).ok()?;
            Some(Arc::new((unit.to_owned(), values)))
        })
    }

    /// The layout on which an augmenter reads the wavelengths of the spectra, and the place of
    /// each of its columns when they are in another order. The augmenters of Methods read rising
    /// wavelengths in nm; spectra often come in cm-1 or in falling order.
    pub(super) fn for_augmenter(
        &self,
        method: &NativeMethod,
        decl: &FitDeclarations,
    ) -> Option<(Self, Option<Vec<usize>>)> {
        let of_source = AxisRef::Source {
            source: true,
            unit: None,
        };
        let spec = decl.axis.as_ref().unwrap_or(&of_source);
        if !method.uses("axis") || !matches!(spec, AxisRef::Source { unit: None, .. }) {
            return None;
        }
        let (unit, values) = self.axis_values(spec).ok()?;
        let mut values = in_unit(&values, unit, "nm")?;
        let mut layout = self.clone();
        let mut order = (0..values.len()).collect::<Vec<_>>();
        order.sort_by(|one, other| values[*one].total_cmp(&values[*other]));
        let order = (!order.is_sorted()).then_some(order);
        if let Some(order) = &order {
            values = order.iter().map(|place| values[*place]).collect();
            if let Some(columns) = &mut layout.columns {
                *columns = order.iter().map(|place| columns[*place].clone()).collect();
            }
        }
        layout.derived_axis = Some(Arc::new(("nm".into(), values)));
        Some((layout, order))
    }

    fn features<T: Copy>(&self, table: &BTreeMap<String, T>) -> Result<Vec<T>> {
        self.columns
            .as_ref()
            .ok_or_else(|| invalid("feature coordinates invalidated by transform"))?
            .iter()
            .map(|id| {
                table
                    .get(id)
                    .copied()
                    .ok_or_else(|| invalid(format!("missing feature assignment {id}")))
            })
            .collect()
    }
}

fn contiguous(groups: &[i64]) -> Result<Vec<i64>> {
    let mut seen = BTreeSet::new();
    let mut sizes = Vec::new();
    for run in groups.chunk_by(|a, b| a == b) {
        if !seen.insert(run[0]) {
            return Err(invalid("noncontiguous feature blocks"));
        }
        sizes.push(run.len() as i64);
    }
    Ok(sizes)
}

/// Storage borrowed for exactly one ABI call, shared with typed procedure charts.
#[derive(Default)]
pub(crate) struct NativeInputs<'a> {
    pub y: Option<MatrixRef<'a>>,
    pub labels: Option<&'a [i64]>,
    pub groups: Option<&'a [i64]>,
    pub weights: Option<&'a [f64]>,
    pub blocks: Option<&'a [i64]>,
    pub feature_groups: Option<&'a [i64]>,
    pub axis: Option<&'a [f64]>,
    pub target: Option<MatrixRef<'a>>,
    pub folds: Option<&'a [i64]>,
    pub external: Option<&'a [f64]>,
    pub draws: Option<&'a [&'a [f64]]>,
}
impl<'a> NativeInputs<'a> {
    pub fn bind(self, x: MatrixRef<'a>) -> FitInputs<'a> {
        let mut inputs = FitInputs::new(x);
        if let Some(v) = self.y {
            inputs = inputs.y(v);
        }
        if let Some(v) = self.labels {
            inputs = inputs.labels(v);
        }
        if let Some(v) = self.groups {
            inputs = inputs.groups(v);
        }
        if let Some(v) = self.weights {
            inputs = inputs.sample_weight(v);
        }
        if let Some(v) = self.blocks {
            inputs = inputs.blocks(v);
        }
        if let Some(v) = self.feature_groups {
            inputs = inputs.feature_groups(v);
        }
        if let Some(v) = self.axis {
            inputs = inputs.axis(v);
        }
        if let Some(v) = self.target {
            inputs = inputs.x_target(v);
        }
        if let Some(v) = self.folds {
            inputs = inputs.fold_ids(v);
        }
        if let Some(v) = self.external {
            inputs = inputs.external_parameter(v);
        }
        if let Some(v) = self.draws {
            inputs = inputs.draws(v);
        }
        inputs
    }
}

impl Layout {
    /// The targets that a step reads as `y`. A class is its rank, 0 to K-1, so
    /// that its label has no effect. An augmenter returns targets: it keeps labels.
    pub fn targets<'a>(
        &self,
        method: &NativeMethod,
        rows: &'a NumericView,
    ) -> Option<Cow<'a, NumericMatrix>> {
        let mut y = Cow::Borrowed(rows.y.as_ref()?);
        if !method.roles.contains(&N4mRole::Augmenter) {
            for (column, name) in rows.target_names.iter().enumerate() {
                if let Some(labels) = self.data.classes.get(name) {
                    for row in y
                        .to_mut()
                        .values
                        .to_mut()
                        .chunks_mut(rows.target_names.len())
                    {
                        row[column] = labels.partition_point(|v| *v < row[column]) as f64;
                    }
                }
            }
        }
        Some(y)
    }

    /// The metadata columns of the user that have a cell for each of these rows.
    pub fn host_metadata(&self, sample_ids: &[SampleId]) -> BTreeMap<&str, Column> {
        // The names of IO itself say nothing to an operator.
        let is_read = |name: &str| !is_reserved(name) && self.is_given(name, sample_ids);
        let keys = || sample_ids.iter().map(move |id| self.key(id));
        let mut read = BTreeMap::new();
        let places = keys().map(|id| Some(self.data.rows.place(id)? as u32));
        if let Some(places) = places.collect::<Option<Vec<_>>>() {
            let columns = self.data.rows.columns().iter();
            let columns = columns.map(|(name, cells)| (name.as_str(), cells));
            let columns = columns.filter(|(name, _)| is_read(name));
            read.extend(columns.map(|(name, cells)| (name, cells.at(&places))));
        }
        let given = self.data.metadata.keys().map(String::as_str);
        for name in given.filter(|name| is_read(name)) {
            let cells = keys().map(|id| self.data.cell(id, name));
            if let Some(cells) = cells.collect::<Option<Vec<_>>>() {
                read.insert(name, metadata_column(&cells));
            }
        }
        read
    }

    /// Whether the user gave this column of [`NotGiven`] with every one of these rows.
    pub fn is_given(&self, column: &str, sample_ids: &[SampleId]) -> bool {
        let rows = sample_ids.iter().map(|id| self.key(id).as_str());
        self.data.not_given.has(column, rows)
    }

    /// The groups of these rows, when each one has its own.
    pub fn group_names(&self, sample_ids: &[SampleId]) -> Option<Vec<&str>> {
        let groups = self.data.known_groups()?;
        if !self.is_given(NotGiven::GROUPS, sample_ids) {
            return None;
        }
        let names = sample_ids.iter();
        let names = names.map(|id| groups.text(self.data.rows.place(self.key(id))?));
        names
            .collect::<Option<Vec<_>>>()
            .filter(|names| !names.is_empty())
    }

    /// The rows of a fit or of a split for the host, with what the dataset knows of them.
    /// The host selects; only declared weights are weights.
    pub fn host_rows<'a>(
        &'a self,
        method: &NativeMethod,
        decl: &FitDeclarations,
        rows: &'a NumericView,
        split_groups: Option<&[i64]>,
    ) -> Result<HostRows<'a>> {
        let masks = rows.y_validity_masks.iter().flatten().flatten();
        let observed = method.uses("y") && masks.into_iter().all(|observed| *observed);
        let groups = match (&decl.groups, split_groups) {
            _ if !method.uses("groups") => None,
            (Some(spec), _) => Some(self.codes(spec, rows, false)?),
            _ if self.group_names(&rows.sample_ids).is_none() => None,
            (None, Some(groups)) => Some(groups.to_vec()),
            (None, None) => match &self.data.unread_groups {
                Some(groups) => {
                    let ranks = word_ranks(groups);
                    let rank = |id| {
                        let place = self.data.rows.place(self.key(id))?;
                        ranks.get(groups.rows()[place] as usize).copied()
                    };
                    rows.sample_ids.iter().map(rank).collect()
                }
                None => self.codes(&RowOperand::Relations(true), rows, false).ok(),
            },
        };
        let own = groups.is_some() && decl.groups.is_none() && split_groups.is_none();
        let named = own || method.capabilities.contains(LABELLED_ROWS);
        let names = named.then(|| self.group_names(&rows.sample_ids));
        let weights = decl.sample_weight.as_ref();
        let whole_axis = AxisRef::Source {
            source: true,
            unit: None,
        };
        let axis = self.axis_values(decl.axis.as_ref().unwrap_or(&whole_axis));
        Ok(HostRows {
            x: Some(&rows.x),
            y: rows.y.as_ref().filter(|_| observed),
            sample_ids: &rows.sample_ids,
            numbered_rows: !self.is_given(NotGiven::NAMES, &rows.sample_ids),
            target_names: &rows.target_names,
            class_names: self.class_names(&rows.target_names),
            groups,
            group_names: names.flatten(),
            sample_weight: weights
                .map(|spec| self.numbers(spec, rows, true))
                .transpose()?,
            metadata: self.host_metadata(&rows.sample_ids),
            axis: axis.ok().filter(|(unit, _)| !unit.is_empty()).map(
                |(unit, values)| match in_unit(&values, unit, "nm") {
                    Some(values) => ("nm".to_owned(), values),
                    None => (unit.to_owned(), values),
                },
            ),
            sources: Vec::new(),
            views: match method.capabilities.contains(READS_VIEWS) {
                true => self.views(),
                false => Vec::new(),
            },
            watch: None,
        })
    }

    /// The names of the classes of these targets, when every one has some.
    fn class_names(&self, targets: &[String]) -> Vec<&[String]> {
        let names = targets.iter().map(|target| {
            let names = self.data.class_names.get(target);
            names.map(Vec::as_slice)
        });
        names.collect::<Option<_>>().unwrap_or_default()
    }

    /// The rows of a fit that watch its training: `share` of them, by class for a classifier.
    pub(super) fn watching_rows(
        &self,
        rows: &NumericView,
        share: f64,
        classifies: bool,
        seed: u32,
    ) -> Result<Vec<usize>> {
        let labels = rows.sample_ids.iter().map(|id| {
            let (key, known) = (self.key(id), &self.data.rows);
            let origin = known.sample(key).map(|origin| ("sample", origin));
            let group = known.group(key).map(|group| ("group", group));
            let own = Some(("sample", key.as_str()));
            let unit = self.unit(key).map(|unit| ("unit", unit));
            [own, origin, group, unit].into_iter().flatten().collect()
        });
        let classes = rows.y.as_ref().filter(|_| classifies);
        let classes = classes.map(|y| {
            y.values
                .iter()
                .map(|class| *class as i64)
                .collect::<Vec<_>>()
        });
        dag_ml_core::watching_rows(share, &Vec::from_iter(labels), classes.as_deref(), seed)
    }

    /// The rows of a domain for a fit on these samples.
    fn target_domain(&self, name: &str, sample_ids: &[SampleId]) -> Result<NumericMatrix> {
        let apart = self.data.references.get(name);
        let apart = apart.ok_or_else(|| invalid("missing target domain"))?;
        let table = self.paired.get(name);
        match self.data.domains[name].mode {
            DomainMode::Paired => {
                let table = table.ok_or_else(|| invalid("paired feature mapping unavailable"))?;
                let places = sample_ids.iter();
                let places = places.map(|id| self.get(&table.places, id).copied());
                Ok(pick_lines(&table.x, &places.collect::<Result<Vec<_>>>()?))
            }
            DomainMode::Partition => {
                let table = table.ok_or_else(|| {
                    invalid("the rows of `target_partition` do not pass a branch")
                })?;
                Ok(table.x.clone())
            }
            DomainMode::Independent => Ok(apart.x.clone()),
        }
    }

    /// The caller has already restricted supervised rows to observed targets.
    pub fn invoke<T>(
        &self,
        method: &NativeMethod,
        decl: &FitDeclarations,
        rows: &NumericView,
        scope: Scope<'_>,
        split_groups: Option<&[i64]>,
        call: impl FnOnce(&FitInputs<'_>) -> Result<T>,
    ) -> Result<T> {
        refuse_missing(method, self, &rows.x)?;
        for target in [&decl.labels, &decl.y].into_iter().flatten() {
            if rows.target_names.as_slice() != std::slice::from_ref(&target.target) {
                return Err(invalid(
                    "requested target differs from the effective target",
                ));
            }
        }
        let partial = rows
            .y_validity_masks
            .as_ref()
            .is_some_and(|m| m.iter().flatten().any(|b| !*b));
        let y = (method.uses("y") && !partial)
            .then(|| self.targets(method, rows))
            .flatten();
        let y = y.as_deref().map(matrix).transpose()?;
        let labels = (method.uses("labels") && !partial && rows.y.is_some())
            .then(|| class_labels(rows, &method.method_id))
            .transpose()?;
        let weights = decl
            .sample_weight
            .as_ref()
            .map(|spec| self.numbers(spec, rows, true))
            .transpose()?;
        let external = decl
            .external_parameter
            .as_ref()
            .map(|spec| self.numbers(spec, rows, false))
            .transpose()?;
        let groups = decl
            .groups
            .as_ref()
            .map(|spec| self.codes(spec, rows, false))
            .transpose()?;
        if groups.is_some()
            && split_groups.is_some()
            && !matches!(decl.groups, Some(RowOperand::Relations(true)))
        {
            return Err(invalid(
                "splitter group override conflicts with physical grouping",
            ));
        }
        let folds = decl
            .fold_ids
            .as_ref()
            .map(|spec| self.codes(spec, rows, true))
            .transpose()?;
        let feature_groups = match &decl.feature_groups {
            Some(Columns::Sizes(v)) => Some(v.clone()),
            Some(Columns::Source { source: true }) => {
                Some(self.features(&self.data.feature_groups)?)
            }
            Some(Columns::Features { features }) => Some(self.features(features)?),
            Some(_) => return Err(invalid("invalid feature group source")),
            None => None,
        };
        let blocks = match &decl.blocks {
            Some(Columns::Sizes(v)) => Some(v.clone()),
            Some(Columns::Source { source: true }) => {
                let alone = self.sources.len() == 1;
                let joins = method.roles.contains(&N4mRole::Transformer)
                    && method
                        .inputs
                        .get("blocks")
                        .is_some_and(|need| need == "required");
                if alone && joins && self.data.sources.len() > 1 {
                    return Err(invalid(format!(
                        "{} reads the blocks of several sources together, and a step reads each \
                         source alone: write {{\"merge\": {{\"sources\": \"concat\"}}}} before it",
                        method.method_id
                    )));
                }
                // All the columns that come from one source are its block.
                let one = alone.then(|| vec![rows.x.cols as i64]);
                Some(self.blocks.clone().or(one).ok_or_else(|| {
                    invalid(format!(
                        "{} reads one block of columns for each source, and a step before it \
                             made other columns from all of them: apply the step to each source, \
                             or give the number of columns of each block in `blocks`",
                        method.method_id
                    ))
                })?)
            }
            Some(Columns::Features { features }) => Some(contiguous(&self.features(features)?)?),
            Some(_) => return Err(invalid("invalid block source")),
            None => None,
        };
        if let Some(values) = &folds {
            if let Some(cv) = scope
                .params
                .get("cv")
                .or_else(|| method.param("cv").and_then(|p| p.default.as_ref()))
                .and_then(Value::as_u64)
            {
                if values.iter().collect::<BTreeSet<_>>().len() != cv as usize {
                    return Err(invalid("restricted partition does not match requested cv"));
                }
            }
        }
        // An operator that needs the wavelengths reads those of the source. An augmenter that
        // can do without them gives other spectra on channel numbers, so it reads them too.
        let of_source = AxisRef::Source {
            source: true,
            unit: None,
        };
        let known = self.data.axis.is_some() || self.derived_axis.is_some();
        let needed = match method.inputs.get("axis").map(String::as_str) {
            Some("required") => true,
            Some("optional") if method.roles.contains(&N4mRole::Augmenter) => self
                .axis_values(&of_source)
                .is_ok_and(|(unit, _)| unit == "nm"),
            _ => false,
        };
        let without_unit = reads_positions(method, scope.params.get("axis_unit"));
        // The positions in the names of the columns, for a method that needs no unit.
        let named = match decl.axis.as_ref().unwrap_or(&of_source) {
            AxisRef::Source { unit: None, .. } if !known && without_unit => {
                self.columns.as_deref().and_then(undeclared_positions)
            }
            _ => None,
        };
        let axis = decl
            .axis
            .as_ref()
            .or((known && needed).then_some(&of_source))
            .filter(|_| named.is_none())
            .map(|spec| {
                let (unit, values) = self.axis_values(spec)?;
                let from_params = |key: &str| {
                    scope
                        .params
                        .get(key)
                        .or_else(|| method.param(key).and_then(|p| p.default.as_ref()))
                        .and_then(Value::as_str)
                };
                let physical = method.roles.contains(&N4mRole::Augmenter)
                    && method.inputs["axis"] == "required";
                let asked = from_params("axis_unit")
                    .or_else(|| from_params("source_unit"))
                    .filter(|asked| *asked != "unspecified")
                    .or(physical.then_some("nm"));
                match asked {
                    _ if unit.is_empty() && without_unit => Ok(values),
                    Some(asked) if asked != unit => in_unit(&values, unit, asked).ok_or_else(|| {
                        invalid(format!(
                            "{} reads an axis in {asked}, and the axis of the spectra is in `{unit}`",
                            method.method_id
                        ))
                    }),
                    _ if unit.is_empty() => Err(invalid(format!(
                        "{} needs the unit of the axis of the spectra: give it in `axis_units`",
                        method.method_id
                    ))),
                    _ => Ok(values),
                }
            })
            .transpose()?
            .or(named);
        // A grid that lies wholly beside the axis gives a table of the fill value.
        let grid = scope.params.get("target_wavelengths");
        let grid = grid.and_then(Value::as_array).into_iter().flatten();
        let (first, last) = ends(grid.filter_map(Value::as_f64));
        let (low, high) = ends(axis.iter().flatten().copied());
        if last < low || high < first {
            return Err(invalid(format!(
                "{} cannot make spectra from {first} to {last} of an axis from {low} to {high}: when \
                 the grid has another unit than the spectra, give it in `axis_unit`",
                method.method_id
            )));
        }
        let target = decl.target_domain.as_ref();
        let target = target.map(|name| self.target_domain(name, &rows.sample_ids));
        let target = target.transpose()?;
        let draws = decl
            .draws
            .as_ref()
            .map(|sets| {
                let candidate = scope
                    .params
                    .iter()
                    .filter(|(k, _)| method.param(k).is_some())
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect::<BTreeMap<_, _>>();
                // A host may write the double 4.0 as 4.
                let candidate = method.typed_params(&candidate);
                let mut matching = sets.iter().filter(|d| {
                    d.node_id == scope.node_id
                        && d.phase == scope.phase.as_str()
                        && d.fold_id.as_deref() == scope.fold_id
                        && method.typed_params(&d.candidate) == candidate
                        && d.sample_ids
                            .iter()
                            .map(String::as_str)
                            .eq(rows.sample_ids.iter().map(|id| id.as_str()))
                });
                let set = matching
                    .next()
                    .ok_or_else(|| invalid("missing draws for ordered fit scope"))?;
                if matching.next().is_some() || set.records.is_empty() {
                    return Err(invalid("empty or ambiguous recorded draws"));
                }
                Ok(set.records.iter().map(Vec::as_slice).collect::<Vec<_>>())
            })
            .transpose()?;
        let bound = NativeInputs {
            y,
            labels: labels.as_deref(),
            weights: weights.as_deref(),
            groups: split_groups.or(groups.as_deref()),
            folds: folds.as_deref(),
            feature_groups: feature_groups.as_deref(),
            blocks: blocks.as_deref(),
            axis: axis.as_deref(),
            target: target.as_ref().map(matrix).transpose()?,
            external: external.as_deref(),
            draws: draws.as_deref(),
        };
        for (name, usage) in &method.inputs {
            if usage == "required"
                && !match name.as_str() {
                    "x" => true,
                    "y" => bound.y.is_some(),
                    "labels" => bound.labels.is_some(),
                    "groups" => bound.groups.is_some(),
                    "sample_weight" => bound.weights.is_some(),
                    "feature_groups" => bound.feature_groups.is_some(),
                    "blocks" => bound.blocks.is_some(),
                    "axis" => bound.axis.is_some(),
                    "target_domain" => bound.target.is_some(),
                    "fold_ids" => bound.folds.is_some(),
                    "external_parameter" => bound.external.is_some(),
                    "draws" => bound.draws.is_some(),
                    _ => false,
                }
            {
                if name == "axis" {
                    return Err(invalid(format!(
                        "{} needs the wavelengths of the spectra with their unit: give \
                         `header_unit` in the dataset configuration, or `axis_coordinates` and \
                         `axis_units` of the source in a record",
                        method.method_id
                    )));
                }
                return Err(invalid(format!(
                    "{} requires fit input {name}",
                    method.method_id
                )));
            }
        }
        call(&bound.bind(matrix(&rows.x)?)).map_err(|mut error| {
            if let (DagMlError::OperatorFailure { message, .. }, Some([first, .., last])) =
                (&mut error, axis.as_deref())
            {
                *message += &format!(". It received an axis from {first} to {last}");
            }
            error
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use dag_ml_core::{ObservationId, SampleRelation, SampleRelationSet};
    use dag_ml_data_crate::Codes;
    use serde_json::json;

    fn relation(id: &str) -> SampleRelation {
        SampleRelation::new(ObservationId::new(id).unwrap(), SampleId::new(id).unwrap())
    }

    fn layout(rows: &[SampleRelation]) -> Layout {
        let mut data = MethodsDatasetOperands::default();
        let records = rows.to_vec();
        data.prepare(&SampleRelationSet { records }.into()).unwrap();
        Layout {
            data: Arc::new(data),
            ..Layout::default()
        }
    }

    fn view(ids: &[&str]) -> NumericView {
        NumericView {
            sample_ids: ids.iter().map(|s| SampleId::new(*s).unwrap()).collect(),
            x: NumericMatrix {
                rows: ids.len(),
                cols: 1,
                values: vec![0.; ids.len()].into(),
            },
            y: None,
            target_names: vec![],
            y_validity_masks: None,
        }
    }

    #[test]
    fn derived_coordinates_are_not_raw_feature_identities() {
        let layout = Layout {
            derived_axis: Some(Arc::new(("nm".into(), vec![910., 920.]))),
            ..Layout::default()
        };
        let source = AxisRef::Source {
            source: true,
            unit: None,
        };
        assert_eq!(
            layout.axis_values(&source).unwrap(),
            ("nm", vec![910., 920.])
        );
        assert!(layout.features::<f64>(&BTreeMap::new()).is_err());
        assert!(layout
            .axis_values(&AxisRef::Source {
                source: true,
                unit: Some("cm-1".into())
            })
            .is_err());
        assert!(layout
            .host_output(false)
            .unwrap()
            .axis_values(&source)
            .is_err());
        assert!(layout
            .host_output(true)
            .unwrap()
            .axis_values(&source)
            .is_ok());
    }

    #[test]
    fn inner_cv_is_built_by_dag_on_effective_physical_units() {
        let groups = [("a", "lot1"), ("b", "lot1"), ("c", "lot2"), ("d", "lot2")];
        let mut layout = layout(&groups.map(|(id, group)| {
            let group = dag_ml_core::GroupId::new(group).unwrap();
            let mut row = relation(id);
            row.group_id = Some(group);
            row
        }));
        let rows = view(&["c", "a", "b", "d", "generated"]);
        layout.append(&rows.sample_ids[4..], &rows.sample_ids[1..2]);
        let spec = serde_json::from_value(json!({"inner_cv":{"kind":"group_kfold","n_splits":2}}))
            .unwrap();
        let values = layout.codes(&spec, &rows, true).unwrap();
        assert_eq!(values[0], values[3]);
        assert_eq!(values[1], values[2]);
        assert_eq!(values[1], values[4]);
        assert_ne!(values[0], values[1]);
        for invalid in [
            json!({"values":{"a":1,"b":1,"c":1,"d":1}}),
            json!({"values":{"a":1,"b":2,"c":1,"d":2}}),
            json!({"folds":{"7":["a","b"],"13":["c","d"],"19":["outside"]}}),
        ] {
            assert!(layout
                .codes(&serde_json::from_value(invalid).unwrap(), &rows, true)
                .is_err());
        }
        let numbered =
            serde_json::from_value(json!({"folds":{"7":["a","b"],"13":["c","d"]}})).unwrap();
        assert_eq!(
            layout.codes(&numbered, &rows, true).unwrap(),
            vec![13, 7, 7, 13, 7]
        );
        let weights = serde_json::from_value(json!({"values":{"a":3,"b":1,"c":5,"d":9}})).unwrap();
        assert_eq!(
            layout.numbers(&weights, &rows, true).unwrap(),
            vec![5., 3., 1., 9., 3.]
        );
    }

    #[test]
    fn recorded_draws_match_a_double_written_as_an_integer() {
        let method: NativeMethod = serde_json::from_value(json!({
            "method_id": "selection.example", "roles": ["selector"], "inputs": {"draws": "optional"},
            "params": [{"name": "power", "type": "double"}, {"name": "steps", "type": "int"}],
        }))
        .unwrap();
        let rows = view(&["a", "b"]);
        let run = |written: Value, params: Value| {
            let decl: FitDeclarations = serde_json::from_value(json!({"draws": [{
                "node_id": "n", "phase": "REFIT", "fold_id": null, "candidate": written,
                "sample_ids": ["a", "b"], "records": [[1, 0]],
            }]}))
            .unwrap();
            let params = serde_json::from_value(params).unwrap();
            let scope = Scope {
                node_id: "n",
                phase: Phase::Refit,
                fold_id: None,
                params: &params,
                units: false,
            };
            Layout::default().invoke(&method, &decl, &rows, scope, None, |_| Ok(()))
        };
        run(
            json!({"power": 1, "steps": 2}),
            json!({"power": 1.0, "steps": 2}),
        )
        .unwrap();
        run(
            json!({"power": 1.0, "steps": 2.0}),
            json!({"power": 1, "steps": 2}),
        )
        .unwrap();
        assert!(run(
            json!({"power": 1.5, "steps": 2}),
            json!({"power": 1.0, "steps": 2})
        )
        .is_err());
    }

    #[test]
    fn reference_population_excludes_retained_rows_and_origin_aliases() {
        let mut data:MethodsDatasetOperands=serde_json::from_value(json!({"feature_ids":["b","a"],
            "domains":{"library":{"mode":"independent","feature_ids":["a","b"],"rows":{"r":[1,2]},"origins":{"r":"held_out"}}}})).unwrap();
        let relations = SampleRelationSet {
            records: vec![relation("held_out")],
        };
        let relations = relations.into();
        assert!(data.prepare(&relations).is_err());
        data.domains.get_mut("library").unwrap().origins.clear();
        data.prepare(&relations).unwrap();
        let rows = &data.references["library"];
        assert_eq!(rows.x.values[rows.places["r"] * 2..], [2., 1.]);
        assert!(contiguous(&[1, 2, 1]).is_err());
    }

    /// A step removed `b`, and `a+` is a copy of `a`.
    #[test]
    fn the_host_reads_the_cells_of_the_rows_that_a_fit_still_has() {
        let rows = [("a", "1"), ("b", "2"), ("c", "2")].map(|(id, lot)| {
            let mut row = relation(id);
            let cells = [("lot", json!(lot)), ("origin_id", json!(id))];
            let cells = cells.map(|(name, cell)| (name.to_owned(), cell));
            row.metadata = BTreeMap::from(cells);
            row
        });
        let mut layout = layout(&rows);
        let fit = view(&["c", "a", "a+"]);
        layout.append(&fit.sample_ids[2..], &fit.sample_ids[1..2]);
        let data = Arc::make_mut(&mut layout.data);
        let ages = [("a", json!(3)), ("c", json!(1.5))];
        let ages = ages.map(|(id, age)| (id.to_owned(), age));
        data.metadata.insert("age".into(), ages.into());
        // No cell of the user for a row of this fit.
        let short = [("b".to_owned(), json!(0))];
        data.metadata.insert("short".into(), short.into());
        let given = layout.host_metadata(&fit.sample_ids);
        let given = given.iter().map(|(name, cells)| {
            let cells = cells.cells().map(|cell| cell.json());
            (*name, cells.collect::<Vec<_>>())
        });
        let expected = [
            ("age", vec![json!(1.5), json!(3), json!(3)]),
            ("lot", vec![json!("2"), json!("1"), json!("1")]),
        ];
        assert_eq!(Vec::from_iter(given), expected);
        // Each row is its own sample, so no group is known, until the folds leave some unread.
        assert!(layout.group_names(&fit.sample_ids).is_none());
        let data = Arc::make_mut(&mut layout.data);
        data.unread_groups = Some(Codes::of([Some("g2"), Some("g9"), Some("g1")]));
        let names = layout.group_names(&fit.sample_ids).unwrap();
        assert_eq!(names, ["g1", "g2", "g2"]);
    }

    #[test]
    fn the_rows_of_a_domain_are_not_copied_for_a_fit_in_their_order() {
        let mut data: MethodsDatasetOperands = serde_json::from_value(json!({
            "domains": {
                "other": {"mode": "paired", "feature_ids": ["x"], "rows": {"a": [1], "b": [2]}},
                "apart": {"mode": "partition", "feature_ids": ["x"], "rows": {"t": [3]}},
            }
        }))
        .unwrap();
        let records = ["a", "b"].map(relation).to_vec();
        data.prepare(&SampleRelationSet { records }.into()).unwrap();
        let data = Arc::new(data);
        let layout = Layout::raw(data.clone(), &view(&["a", "b"])).unwrap();
        let rows = |domain: &str, ids: &[&str]| {
            let rows = layout.target_domain(domain, &view(ids).sample_ids);
            rows.unwrap().values
        };
        let own = |domain: &str| data.references[domain].x.values.as_ptr();
        assert_eq!(rows("other", &["a", "b"]).as_ptr(), own("other"));
        assert_eq!(rows("other", &["b", "a"])[..], [2., 1.]);
        assert_eq!(rows("apart", &["a"]).as_ptr(), own("apart"));
        assert_eq!(rows("apart", &["a"])[..], [3.]);
    }
}
