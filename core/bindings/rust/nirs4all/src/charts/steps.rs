//! The chart steps of a recipe: each one shows the rows that the step after it receives in the
//! final fit.
use dag_ml_core::runtime::{FitObservation, LineageRecord};
use dag_ml_core::{
    step_text, CombinedFilters, DslChartOptions, DslChartPlace, DslChartStep, FoldSet, NodeId,
    NodeKind, NodeSpec, Phase, TrainingOutcome, VariantId,
};
use dag_ml_results::store::RunStore;
use serde::Deserialize;
use serde_json::{json, Value};

use super::data::{Block, Change, Table};
use super::*;
use crate::methods::{ShownSteps, StepRows};
use crate::pipeline_workflow::dsl_rows::EXCLUDED_ROWS;
use crate::run_models::described;

/// What a run reads: the dataset as the user gave it, the one after its repetitions are joined,
/// and the training rows that an `exclude` step on the metadata removed before the folds.
pub(crate) struct Rows {
    given: Value,
    read: Option<Value>,
    pub(crate) excluded: Vec<(Value, Vec<String>)>,
}

impl Rows {
    pub(crate) fn new(given: &Value, read: Option<&Value>) -> Self {
        Self {
            given: given.clone(),
            read: read.cloned(),
            excluded: Vec::new(),
        }
    }

    /// The targets of every row, where a missing one is NaN.
    pub(crate) fn targets(&self) -> dag_ml_core::NumericMatrix {
        let data = &self.read.as_ref().unwrap_or(&self.given)["dataset"];
        let list = |of: &Value| of.as_array().cloned().unwrap_or_else(|| vec![of.clone()]);
        let [rows, known] = [&data["y"], &data["target_mask"]].map(|of| list(&of["values"]));
        let mut values = Vec::new();
        for (row, cells) in rows.iter().enumerate() {
            let known = known.get(row).map(list).unwrap_or_default();
            for (column, cell) in list(cells).iter().enumerate() {
                let hidden = known.get(column) == Some(&json!(false));
                let cell = cell.as_f64().filter(|_| !hidden);
                values.push(cell.unwrap_or(f64::NAN));
            }
        }
        dag_ml_core::NumericMatrix {
            rows: rows.len(),
            cols: values.len() / rows.len().max(1),
            values: values.into(),
        }
    }
}

/// The charts of a run that has its final fit.
pub(crate) struct StepCharts<'a> {
    pub rows: &'a Rows,
    /// The steps of the recipe, without its charts.
    pub steps: &'a [Value],
    pub graph: &'a dag_ml_core::GraphSpec,
    pub folds: Option<&'a dag_ml_core::FoldSet>,
    pub lineage: &'a [LineageRecord],
    /// The variant that won, or the one of a recipe without a model.
    pub variant: Option<&'a VariantId>,
    /// Whether there was a final fit.
    pub refitted: bool,
    pub shown: &'a ShownSteps,
}

/// The short names of these filters.
fn filter_names<'a>(filters: impl IntoIterator<Item = &'a Value>) -> String {
    let short = |filter: &Value| {
        let name = filter.as_str().or(filter["class"].as_str());
        let name = name.unwrap_or("exclude").rsplit(['.', ':']).next();
        name.unwrap_or_default().to_owned()
    };
    let names = filters.into_iter().map(short);
    names.collect::<Vec<_>>().join(" + ")
}

/// What the nodes of these lineage records changed in the rows of each fit.
fn changes<'a>(
    records: impl Iterator<Item = &'a LineageRecord>,
    folds: Option<&FoldSet>,
) -> BTreeMap<String, Change> {
    let mut changes: BTreeMap<String, Change> = BTreeMap::new();
    for record in records {
        let fold = match (record.phase, &record.fold_id) {
            (Phase::FitCv, Some(fold)) => fold.to_string(),
            (Phase::Refit, _) => String::new(),
            _ => continue,
        };
        let change = changes.entry(fold).or_default();
        match &record.fit_observation {
            Some(FitObservation::SampleFilter { removed_sample_ids }) => {
                let removed = removed_sample_ids.iter().map(ToString::to_string);
                change.removed.extend(removed);
            }
            Some(FitObservation::SampleAugmentation {
                mixing, origins, ..
            }) => {
                // Without a list, each training row that is still there has one copy.
                let trained = || {
                    let own = folds.into_iter().flat_map(|folds| &folds.folds);
                    let own = own.filter(|fold| Some(&fold.fold_id) == record.fold_id.as_ref());
                    let ids = own.flat_map(|fold| &fold.train_sample_ids);
                    ids.map(ToString::to_string).collect::<Vec<_>>()
                };
                let mut origins = match origins {
                    Some(origins) => origins.iter().map(ToString::to_string).collect(),
                    None => trained(),
                };
                origins.retain(|id| !change.removed.contains(id));
                let mut mixing = mixing.iter().flatten();
                let copies = origins.into_iter().map(|origin| {
                    let mix = mixing.next();
                    let mix = mix.map(|mix| (mix.partner.to_string(), mix.primary_weight));
                    (origin, mix)
                });
                change.copies.extend(copies);
            }
            None => {}
        }
    }
    changes
}

impl StepCharts<'_> {
    /// Draw `step`, which stands at `place` of the pipeline that won.
    pub(crate) fn describe(&self, step: &DslChartStep, place: &DslChartPlace) -> Result<Chart> {
        let record = match step.before {
            0 => &self.rows.given,
            _ => self.rows.read.as_ref().unwrap_or(&self.rows.given),
        };
        let mut table = data::read(record, step.column.as_deref(), step.chart)?;
        // A step on the metadata removes its rows before the folds.
        let steps = &self.steps[..step.before.min(self.steps.len())];
        let excluded = self.rows.excluded.iter();
        let excluded = excluded.filter(|(own, _)| steps.contains(own));
        let excluded = excluded.flat_map(|(own, ids)| {
            let filters = &own["exclude"];
            let filters = filters
                .as_array()
                .map_or(std::slice::from_ref(filters), Vec::as_slice);
            let reason = filter_names(filters);
            ids.iter().map(move |id| (id.clone(), reason.clone()))
        });
        let excluded = excluded.collect::<BTreeMap<String, String>>();
        // Before the splitter of the recipe there is no fold yet.
        let splits = |steps: &[Value]| steps.iter().any(|step| step.get("split").is_some());
        let shown_folds = match splits(self.steps) && !splits(steps) {
            true => Value::Null,
            false => json!(self.folds.map(|set| &set.folds)),
        };
        let mut chart = if matches!(step.chart, "folds" | "targets") {
            let own = self.lineage.iter().filter(|record| {
                place.before.contains(&record.node_id)
                    && record
                        .variant_id
                        .as_ref()
                        .is_none_or(|own| Some(own) == self.variant)
            });
            let mut changes = changes(own, self.folds);
            changes
                .entry(String::new())
                .or_default()
                .removed
                .extend(excluded.into_keys());
            if step.include_excluded && !step.highlight_excluded {
                changes
                    .values_mut()
                    .for_each(|change| change.removed.clear());
            }
            table.samples.changes = changes;
            let nodes = self.graph.nodes.iter();
            let own = nodes.filter(|node| node.kind == NodeKind::YTransform);
            let steps = own.filter(|node| place.before.contains(&node.id)).count();
            if step.chart == "targets" && step.column.is_none() && steps > 0 {
                let after = [self.variant, None];
                let mut after = after.iter().map(|own| self.shown.targets(*own, steps));
                table.samples.values = after.find_map(|values| values).ok_or(
                    "it shows the targets of the final fit, and no model of this run gave them",
                )?;
            }
            match step.chart {
                "folds" => data::folds(table.samples, &shown_folds),
                _ => data::targets(table.samples, &shown_folds, step.highlight_excluded),
            }
        } else {
            let marks = step.include_excluded || step.chart == "exclusion_chart";
            let tables = match place.shown.is_empty() {
                true => vec![without(table, &excluded, marks)],
                false => self.after(&table, step, place, marks.then_some(&excluded))?,
            };
            match step.chart {
                "spectra" => data::spectra(&tables, None, step.highlight_excluded),
                "spectral_distribution" => data::spectral_distribution(&tables, &shown_folds),
                "exclusion_chart" => data::exclusion(&tables, &step.options),
                name => data::augmentation(&tables, name == "augment_details_chart", &step.options),
            }
        }?;
        chart.chart = step.chart.into();
        chart.renderer.clone_from(&step.renderer);
        Ok(chart)
    }

    /// The pictures of `charts`, and why the others are not drawn. The run is complete without them.
    pub(crate) fn describe_all<'p>(
        &self,
        charts: &[DslChartStep],
        places: impl Iterator<Item = &'p DslChartPlace>,
    ) -> (Vec<Value>, Vec<String>) {
        let (mut pictures, mut told) = (Vec::new(), Vec::new());
        for (chart, place) in charts.iter().zip(places) {
            match self.describe(chart, place) {
                Ok(picture) => {
                    pictures.push(json!({"keyword": chart.keyword, "description": picture}))
                }
                Err(reason) => told.push(format!("`{}` is not drawn: {reason}", chart.keyword)),
            }
        }
        (pictures, told)
    }

    /// The rows after the nodes of `place`, with those that its filters removed when `removed`
    /// has the ones of the metadata.
    fn after(
        &self,
        table: &Table,
        step: &DslChartStep,
        place: &DslChartPlace,
        removed: Option<&BTreeMap<String, String>>,
    ) -> Result<Vec<Table>> {
        let copies = self.shown.copies();
        let graph = self.graph;
        let mut before = graph
            .nodes
            .iter()
            .filter(|node| place.before.contains(&node.id));
        let transformed = before.any(|node| node.kind == NodeKind::Transform);
        if transformed && removed.is_some_and(|ids| !ids.is_empty()) {
            return Err("the rows that `exclude` removes by their metadata did not go through the steps before it: write this `exclude` first".into());
        }
        let variants = [self.variant, None];
        let find =
            |node: &NodeId, read: &dyn Fn(Option<&VariantId>, &NodeId) -> Option<StepRows>| {
                variants.iter().find_map(|variant| read(*variant, node))
            };
        let mut left_out = Vec::new();
        for node in place.before.iter().filter(|_| removed.is_some()) {
            let rows = find(node, &|variant, node| self.shown.removed(variant, node));
            let Some(rows) = rows else { continue };
            let own = graph.nodes.iter().find(|own| own.id == *node);
            let own = own.expect("a node of the graph");
            let others = CombinedFilters::of(&own.params).map_err(|error| error.to_string())?;
            let others = others.iter().flat_map(|others| &others.filters);
            let filters = own
                .operator
                .iter()
                .chain(others.map(|other| &other.operator));
            left_out.push((rows, filter_names(filters)));
        }
        let mut tables = Vec::new();
        for node in &place.shown {
            let rows = find(node, &|variant, node| self.shown.rows(variant, node));
            let rows = rows.ok_or_else(|| match self.refitted {
                true => format!("the final fit gave no rows at `{node}`"),
                false => {
                    "it shows the rows of the final fit, and the recipe has `refit: false`".into()
                }
            })?;
            let mut made = table_of(table, &rows, &copies);
            let own = graph.nodes.iter().find(|own| own.id == *node);
            if let Some(own) = own {
                // An augmentation adds rows and leaves the measured spectra as they are.
                let name = |node: &NodeSpec| {
                    let transforms = node.kind != NodeKind::Augmentation;
                    let step = transforms.then(|| described(node, &json!(0)))??;
                    Some(step.name)
                };
                let before = step_text(graph, own, &BTreeSet::new(), &name);
                let steps = [Some(before), name(own)].into_iter().flatten();
                let steps = steps.filter(|step: &String| !step.is_empty());
                made.steps = Vec::from_iter(steps).join(">");
            }
            if place.shown.len() > 1 {
                let name = own.and_then(|own| dag_ml_core::branch_name(&own.metadata));
                let name = name.map(str::to_owned);
                made.branch = Some(name.unwrap_or_else(|| format!("branch {}", tables.len() + 1)));
            }
            for (rows, reason) in &left_out {
                add_removed(&mut made, &table_of(table, rows, &copies), |_| reason)?;
            }
            if let Some(ids) = removed.filter(|ids| !ids.is_empty()) {
                add_removed(&mut made, &only(table, ids), |id| &ids[id])?;
            }
            tables.push(made);
        }
        let copied = tables.iter().any(|table| !table.samples.copies.is_empty());
        if step.chart.starts_with("augment") && !copied {
            return Err("no step before it makes copies of the training rows".into());
        }
        Ok(tables)
    }
}

/// The rows of a step. A copy has the target of its original, or the mixed one.
fn table_of(
    base: &Table,
    rows: &StepRows,
    copies: &BTreeMap<String, crate::methods::StepCopy>,
) -> Table {
    let known = base.samples.ids.iter().enumerate();
    let known = known.map(|(row, id)| (id.as_str(), row));
    let known = known.collect::<BTreeMap<_, _>>();
    let mut samples = base.samples.clone();
    samples.values.clear();
    samples.partitions.clear();
    for (row, id) in rows.ids.iter().enumerate() {
        let copy = copies.get(id);
        let origin = copy.map_or(id.as_str(), |copy| &copy.origin);
        let own = known.get(origin).map(|row| base.samples.values[*row]);
        let mixed = rows.mixed.as_ref().and_then(|values| values.get(row));
        let value = mixed.copied().or(own).unwrap_or(f64::NAN);
        samples.values.push(value);
        let part = if row < rows.trained { "train" } else { "test" };
        samples.partitions.push(part.into());
        if let Some(copy) = copy {
            samples.copies.insert(row, copy.operator.clone());
        }
    }
    samples.ids.clone_from(&rows.ids);
    let mut from = 0;
    let mut blocks = Vec::new();
    for source in &rows.sources {
        let width = source.columns - usize::from(source.presence);
        let cells = |line: &[f64]| {
            let own = line[from..from + width].iter();
            own.map(|cell| cell.is_finite().then_some(*cell)).collect()
        };
        let lines = rows.x.chunks(rows.columns.max(1)).map(cells).collect();
        from += source.columns;
        // An image or a table has no line to draw.
        if source.form.is_none() {
            let name = match (source.name.as_str(), &base.blocks[..]) {
                ("", [only]) => only.name.clone(),
                (name, _) => name.to_owned(),
            };
            let axis = source.axis.as_deref();
            let known = axis.map(|axis| axis.1.clone());
            blocks.push(Block::new(
                name,
                axis.map(|axis| axis.0.as_str()),
                known,
                lines,
                width,
            ));
        }
    }
    Table {
        branch: None,
        steps: String::new(),
        samples,
        blocks,
    }
}

/// The rows of `table` with these names.
fn only(table: &Table, ids: &BTreeMap<String, String>) -> Table {
    let samples = &table.samples;
    let rows = (0..samples.ids.len()).filter(|row| ids.contains_key(&samples.ids[*row]));
    let rows = Vec::from_iter(rows);
    let mut own = table.clone();
    own.samples.ids = rows.iter().map(|row| samples.ids[*row].clone()).collect();
    own.samples.values = rows.iter().map(|row| samples.values[*row]).collect();
    own.samples.partitions = vec!["train".into(); rows.len()];
    for (own, block) in own.blocks.iter_mut().zip(&table.blocks) {
        own.rows = rows.iter().map(|row| block.rows[*row].clone()).collect();
    }
    own
}

fn add_removed<'a>(
    table: &mut Table,
    removed: &Table,
    reason: impl Fn(&str) -> &'a String,
) -> Result<()> {
    let widths = |table: &Table| Vec::from_iter(table.blocks.iter().map(|block| block.x.len()));
    if widths(table) != widths(removed) {
        return Err("the removed rows have other columns than the rows at this place".into());
    }
    let first = table.samples.ids.len();
    let samples = &mut table.samples;
    samples.ids.extend_from_slice(&removed.samples.ids);
    samples.values.extend_from_slice(&removed.samples.values);
    samples
        .partitions
        .extend_from_slice(&removed.samples.partitions);
    let reasons = removed.samples.ids.iter().map(|id| reason(id).clone());
    samples.removed.extend((first..).zip(reasons));
    for (block, removed) in table.blocks.iter_mut().zip(&removed.blocks) {
        block.rows.extend_from_slice(&removed.rows);
    }
    Ok(())
}

/// The rows of a dataset after a step that removes `excluded`: marked, or left out.
fn without(mut table: Table, excluded: &BTreeMap<String, String>, marks: bool) -> Table {
    let ids = table.samples.ids.iter().enumerate();
    let removed = ids.filter_map(|(row, id)| Some((row, excluded.get(id)?.clone())));
    let removed = removed.collect::<BTreeMap<_, _>>();
    match marks {
        true => table.samples.removed = removed,
        false => {
            let samples = &mut table.samples;
            samples.partitions.resize(samples.ids.len(), "train".into());
            for row in removed.into_keys() {
                samples.values[row] = f64::NAN;
                samples.partitions[row].clear();
            }
        }
    }
    table
}

/// The rows that the `exclude` steps removed in the refit, and before the folds.
pub(crate) fn removed_rows(outcome: &TrainingOutcome) -> BTreeSet<String> {
    let selected = &outcome.selected_variant_id;
    let own = outcome.lineage.iter().filter(|record| {
        let variant = record.variant_id.as_ref();
        record.phase == Phase::Refit && variant.is_none_or(|own| own == selected)
    });
    let mut removed = changes(own, None).remove("").unwrap_or_default().removed;
    let before = outcome.effective_plan.campaign.metadata.get(EXCLUDED_ROWS);
    let before = before.and_then(Value::as_object);
    removed.extend(before.into_iter().flatten().map(|(id, _)| id.clone()));
    removed
}

/// The rows that a run removed, on the spectra of its dataset.
pub(super) fn exclusion(dataset: &Value, store: &RunStore) -> Result<Chart> {
    let removed = store.run.extra.get(super::of_run::REMOVED_ROWS);
    let removed = removed.and_then(|rows| BTreeSet::<String>::deserialize(rows).ok());
    let removed = removed.unwrap_or_default();
    if removed.is_empty() {
        return Err("no `exclude` step of this run removed a row".into());
    }
    let table = data::read(dataset, None, "exclusion_chart")?;
    let removed = removed.into_iter().map(|id| (id, String::new())).collect();
    data::exclusion(
        &[without(table, &removed, true)],
        &DslChartOptions::default(),
    )
}
