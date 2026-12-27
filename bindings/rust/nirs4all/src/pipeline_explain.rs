//! Explanation of a fitted pipeline: how much each group of columns of a row moves its
//! prediction. The numbers come from Methods (`diagnostics.explain.*`), which asks for
//! predictions of changed rows. The complete stored pipeline gives them, whether its
//! operators belong to Methods or to a host, so every model is explained on the columns
//! that the user knows. No target is read.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use dag_ml_core::{NumericMatrix, PortablePredictorPackage};
use n4m::explain::{
    affine_form, background_rows, default_group_width, groups_by_source, linear_shap,
    model_agnostic_shap, AffineForm, ShapBaseline, ShapMethod, ShapOptions, AFFINE_TOLERANCE,
};
use n4m::{Context, Matrix, MatrixRef};
use nirs4all_io_core::public_dataset as io;
use serde::Deserialize;
use serde_json::{json, Map, Value};

use super::dsl_sources::{Columns, NewRows};
use super::{read_rows, FittedPipeline};
use crate::methods::{n4m_controller_id, N4mRole};

/// Methods enumerates every coalition of at most this many groups.
const EXACT_GROUPS: usize = 16;
/// What stands for a missing cell in Methods, which takes finite numbers. With the rows of the
/// background, Methods only moves cells, so the model gets the missing cell back.
const MISSING: f64 = f64::MAX;

#[derive(Clone, Copy, Debug, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Method {
    /// `linear` for a pipeline whose operators are all affine, else `permutation`.
    #[default]
    Auto,
    Linear,
    Permutation,
    Kernel,
    Exact,
    /// The coefficients of a local ridge model on random masks of the groups.
    Lime,
    /// The change of the prediction when one group is absent.
    Occlusion,
}

impl Method {
    /// The method of Methods that asks for predictions; none for `linear`.
    fn sampled(self) -> Option<ShapMethod> {
        match self {
            Self::Auto | Self::Permutation => Some(ShapMethod::Permutation),
            Self::Linear => None,
            Self::Kernel => Some(ShapMethod::Kernel),
            Self::Exact => Some(ShapMethod::Exact),
            Self::Lime => Some(ShapMethod::Lime),
            Self::Occlusion => Some(ShapMethod::Occlusion),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Baseline {
    #[default]
    Background,
    Mean,
    Interpolate,
}

impl Baseline {
    fn name(self) -> &'static str {
        match self {
            Self::Background => "background",
            Self::Mean => "mean",
            Self::Interpolate => "interpolate",
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum Output {
    Index(usize),
    Name(String),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Options {
    method: Method,
    baseline: Baseline,
    /// Rows of the data to explain, all of them by default.
    sample_indices: Option<Vec<usize>>,
    /// Rows of the data that the background is drawn from, all of them by default.
    background_indices: Option<Vec<usize>>,
    n_background: usize,
    n_permutations: Option<i64>,
    n_coalitions: Option<i64>,
    lime_kernel_width: f64,
    lime_ridge: f64,
    seed: u64,
    group_width: Option<usize>,
    /// Ranges of columns, the end excluded. Each column outside is a group of its own.
    group_ranges: Option<Vec<(usize, usize)>>,
    /// The target or the class that the summary is about, by number or by name.
    output: Option<Output>,
    feature_names: Option<Vec<String>>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            method: Method::Auto,
            baseline: Baseline::Background,
            sample_indices: None,
            background_indices: None,
            n_background: 100,
            n_permutations: None,
            n_coalitions: None,
            lime_kernel_width: ShapOptions::default().lime_kernel_width,
            lime_ridge: ShapOptions::default().lime_ridge,
            seed: dag_ml_core::DEFAULT_ROOT_SEED,
            group_width: None,
            group_ranges: None,
            output: None,
            feature_names: None,
        }
    }
}

impl Options {
    fn permutations(&self) -> i64 {
        let usual = ShapOptions::default().n_permutations;
        self.n_permutations.unwrap_or(usual)
    }
}

/// What the pipeline answers for some rows, in their order.
struct Predicted {
    values: Matrix,
    labels: Vec<Option<String>>,
    space: &'static str,
    /// The values are numbers of classes.
    classes: bool,
}

struct Model<'a> {
    pipeline: FittedPipeline,
    run_id: &'a str,
}

impl Model<'_> {
    /// `metadata` holds one value for each column that a branch reads, the same for all rows.
    fn predict(
        &mut self,
        x: NumericMatrix,
        metadata: &Map<String, Value>,
    ) -> Result<Predicted, String> {
        let count = x.rows;
        let repeated = |(name, value): (&String, &Value)| (name.clone(), json!(vec![value; count]));
        let rows = NewRows {
            sample_ids: (0..count).map(|row| format!("explain:{row}")).collect(),
            numbered_rows: true,
            units: None,
            groups: None,
            x,
            metadata: match metadata.is_empty() {
                true => Value::Null,
                false => Value::Object(metadata.iter().map(repeated).collect()),
            },
            warnings: Vec::new(),
            columns: Columns::default(),
        };
        let outcome = self.pipeline.predict(rows, self.run_id)?;
        let package = self.pipeline.package();
        let names = package.output_bindings[0].class_labels.concat();
        let mut classes = false;
        let (ids, values, labels, space) = if let Some(block) =
            outcome.classification_probabilities.first()
        {
            let label = |class: &f64| match names.get(*class as usize) {
                Some(name) => name.clone(),
                None => class.to_string(),
            };
            let labels = block.class_labels.iter().map(label).map(Some).collect();
            (
                &block.sample_ids,
                &block.values,
                labels,
                "class_probability",
            )
        } else {
            let block = outcome
                .outputs
                .first()
                .and_then(|output| output.predictions.first());
            let block = block.ok_or("the model gives no prediction to explain")?;
            if !names.is_empty() {
                return Err("this classifier gives the name of a class and no probability, so nothing can be explained; end the pipeline with a classifier that has probabilities".into());
            }
            let classifier = n4m_controller_id(N4mRole::Classifier);
            let states = &package.execution_bundle.refit_artifacts;
            classes = states.iter().any(|state| {
                state.node_id == block.producer_node
                    && Some(state.artifact.controller_id.as_str()) == classifier
            });
            let labels = block.target_names.iter().cloned().map(Some).collect();
            (&block.sample_ids, &block.values, labels, "target")
        };
        let width = values.first().map_or(0, Vec::len);
        let mut ordered = vec![None; count];
        for (id, row) in ids.iter().zip(values) {
            let row_of = id
                .as_str()
                .strip_prefix("explain:")
                .and_then(|n| n.parse::<usize>().ok());
            let slot = row_of.and_then(|row| ordered.get_mut(row));
            *slot.ok_or("the model answers for a row that it was not given")? = Some(row);
        }
        let mut data = Vec::with_capacity(count * width);
        for row in ordered {
            data.extend(row.ok_or("the model gives no prediction for a row to explain")?);
        }
        let mut labels: Vec<Option<String>> = labels;
        labels.resize(width, None);
        Ok(Predicted {
            values: Matrix {
                data,
                rows: count,
                cols: width,
            },
            labels,
            space,
            classes,
        })
    }
}

/// The lowest and the highest prediction of each output.
type Range = Vec<(f64, f64)>;

fn widen(range: &mut Range, predicted: &Matrix) {
    range.resize(predicted.cols, (f64::INFINITY, f64::NEG_INFINITY));
    for row in predicted.data.chunks(predicted.cols.max(1)) {
        for ((low, high), value) in range.iter_mut().zip(row) {
            (*low, *high) = (low.min(*value), high.max(*value));
        }
    }
}

/// Hiding a group makes spectra with steps at its ends. A model with a derivative can answer
/// far from every row for them, which gives large values of opposite signs.
fn unlike_rows(changed: (f64, f64), own: (f64, f64)) -> Option<String> {
    let margin = (own.1 - own.0) / 2.0;
    let far = changed.0 < own.0 - margin || changed.1 > own.1 + margin;
    (margin > 0.0 && far).then(|| {
        format!(
            "hiding some columns makes spectra that look like none of your rows: the model predicts from {} to {} for them, and from {} to {} for your rows. Neighbouring groups can have large values of opposite signs: read them together, and compare with wider groups or another `baseline`",
            rounded(changed.0), rounded(changed.1), rounded(own.0), rounded(own.1)
        )
    })
}

/// A number with three digits, for a sentence.
fn rounded(value: f64) -> f64 {
    format!("{value:.2e}").parse().unwrap_or(value)
}

/// The predictions that Methods asks for, whose range goes to `range`, with the reason of a
/// refusal in `refused`: the errors of Methods have a kind of their own.
fn answers<'a, 'm>(
    model: &'a mut Model<'m>,
    metadata: &'a Map<String, Value>,
    range: &'a mut Range,
    refused: &'a mut Option<String>,
) -> impl FnMut(&Matrix) -> Result<Matrix, n4m::Error> + use<'a, 'm> {
    |batch| {
        let cell = |cell: &f64| if *cell == MISSING { f64::NAN } else { *cell };
        let rows = NumericMatrix {
            values: batch.data.iter().map(cell).collect(),
            rows: batch.rows,
            cols: batch.cols,
        };
        let predicted = model.predict(rows, metadata);
        predicted
            .map(|predicted| {
                widen(range, &predicted.values);
                predicted.values
            })
            .map_err(|message| {
                *refused = Some(message.clone());
                refusal(message)
            })
    }
}

/// One group of columns, all of them side by side.
struct Group {
    start: usize,
    end: usize,
    source: &'static str,
}

/// Groups of `width` columns that never join two sources.
fn fixed(
    context: &Context,
    width: usize,
    starts: &[usize],
    columns: usize,
) -> Result<Vec<Group>, String> {
    let (codes, count) = groups_by_source(context, columns, width, starts).map_err(native)?;
    let source = match width {
        1 => "per_feature",
        _ => "fixed_width",
    };
    let group = |code: i64| Group {
        start: codes.partition_point(|own| *own < code),
        end: codes.partition_point(|own| *own <= code),
        source,
    };
    Ok((0..count as i64).map(group).collect())
}

fn ranges(ranges: &[(usize, usize)], columns: usize) -> Result<Vec<Group>, String> {
    if ranges.is_empty() {
        return Err("`group_ranges` is empty: give at least one range, or leave it out".into());
    }
    let mut taken = vec![false; columns];
    let mut groups = Vec::new();
    for &(start, end) in ranges {
        if start >= end || end > columns {
            return Err(format!(
                "`group_ranges`: [{start}, {end}] is not a range of the {columns} columns; the end is not in the group"
            ));
        }
        if taken[start..end].contains(&true) {
            return Err(format!(
                "`group_ranges`: [{start}, {end}] shares columns with another range"
            ));
        }
        taken[start..end].fill(true);
        groups.push(Group {
            start,
            end,
            source: "ranges",
        });
    }
    let alone = (0..columns).filter(|column| !taken[*column]);
    groups.extend(alone.map(|start| Group {
        start,
        end: start + 1,
        source: "remainder",
    }));
    groups.sort_by_key(|group| group.start);
    Ok(groups)
}

fn checked_rows(name: &str, rows: Option<&Vec<usize>>, count: usize) -> Result<Vec<usize>, String> {
    let Some(rows) = rows else {
        return Ok((0..count).collect());
    };
    if let Some(row) = rows.iter().find(|row| **row >= count) {
        return Err(format!(
            "`{name}`: there is no row {row}; the data has {count} rows, from 0"
        ));
    }
    if rows.is_empty() || rows.iter().collect::<BTreeSet<_>>().len() != rows.len() {
        return Err(format!(
            "`{name}` must name at least one row, and each row once"
        ));
    }
    Ok(rows.clone())
}

/// The metadata columns that a branch of the recipe reads.
fn read_metadata(package: &PortablePredictorPackage) -> Result<BTreeSet<String>, String> {
    let nodes = &package.effective_plan.graph_plan.graph.nodes;
    let views = nodes
        .iter()
        .filter_map(|node| node.metadata.get("dsl_branch_view_plan"));
    let mut columns = BTreeSet::new();
    for view in views {
        let view: dag_ml_core::BranchViewPlan =
            serde_json::from_value(view.clone()).map_err(|error| error.to_string())?;
        columns.extend(view.selector.metadata.into_keys());
    }
    Ok(columns)
}

fn numbers(rows: &[Vec<f64>]) -> NumericMatrix {
    NumericMatrix {
        values: rows.concat(),
        rows: rows.len(),
        cols: rows.first().map_or(0, Vec::len),
    }
}

fn table(rows: &[Vec<f64>], columns: usize) -> Matrix {
    Matrix {
        data: rows.concat(),
        rows: rows.len(),
        cols: columns,
    }
}

/// What a method of Methods answers, `[row][group][output]`, row-major.
struct Attributed {
    kind: &'static str,
    attributions: Vec<f64>,
    std_error: Option<Vec<f64>>,
    expected: Matrix,
    prediction: Matrix,
}

#[cfg(not(target_arch = "wasm32"))]
fn native(error: n4m::Error) -> String {
    error.message
}

#[cfg(not(target_arch = "wasm32"))]
fn refusal(message: String) -> n4m::Error {
    n4m::Error {
        kind: n4m::ErrorKind::Unknown,
        status: -1,
        message,
    }
}

/// The errors of Methods are texts on a page.
#[cfg(target_arch = "wasm32")]
use std::convert::{identity as native, identity as refusal};

/// Explain rows with a stored model: `model` and the rows as `predict_pipeline` takes
/// them, and `options`. The answer is a `nirs4all.explanation.v1` record.
pub fn explain_pipeline(record: &Value, library: &Path, run_id: &str) -> Result<Value, String> {
    let options = record.get("options").cloned().unwrap_or(json!({}));
    let options: Options =
        serde_json::from_value(options).map_err(|error| format!("`options`: {error}"))?;
    let sources = record["model"]["config"]["sources"].as_array();
    if let Some(table) = sources.and_then(|all| all.iter().find(|one| io::is_table(one))) {
        return Err(format!(
            "an explanation changes numbers, and the source {} has words or empty cells; give the model a table of numbers to explain it",
            table["name"]
        ));
    }
    let pipeline = FittedPipeline::open(&record["model"], library, run_id)?;
    let package = pipeline.package();
    let joins = package
        .effective_plan
        .joins_rows_of_units(&package.output_bindings[0].node_id);
    if joins.map_err(|error| error.to_string())? {
        return Err("an explanation changes the columns of one row, and the final model of this stack reads one prediction of each source for all the rows of a sample: explain a base model of the stack, which reads one row alone".into());
    }
    let mut model = Model { pipeline, run_id };
    let rows = read_rows(record, "pipeline-explain", &["options"], None)?;
    let columns = rows.x.cols;
    if columns == 0 {
        return Err("give at least one row to explain, and as many columns in every row".into());
    }
    let x = rows.x.values.chunks(columns).map(<[f64]>::to_vec);
    let x = x.collect::<Vec<_>>();
    let mut warnings = rows.warnings.clone();
    let explained = checked_rows("sample_indices", options.sample_indices.as_ref(), x.len())?;
    let population = checked_rows(
        "background_indices",
        options.background_indices.as_ref(),
        x.len(),
    )?;
    let (permutations, coalitions) = (options.n_permutations, options.n_coalitions);
    if options.n_background == 0
        || permutations.is_some_and(|n| n < 1)
        || coalitions.is_some_and(|n| n < 0)
    {
        return Err(
            "`n_background` and `n_permutations` start at 1, and `n_coalitions` at 0".into(),
        );
    }
    if permutations.is_some() && !matches!(options.method, Method::Auto | Method::Permutation) {
        return Err("`n_permutations` is the budget of `permutation`; `kernel` and `lime` have `n_coalitions`".into());
    }
    if coalitions.is_some() && !matches!(options.method, Method::Kernel | Method::Lime) {
        return Err("`n_coalitions` is the budget of `kernel` and `lime`; `permutation` has `n_permutations`".into());
    }
    // JavaScript and R have no exact number above.
    if options.seed >= 1 << 53 {
        return Err("`seed` is a whole number below 2^53".into());
    }
    let context = Context::new().map_err(native)?;
    let background = background_rows(&context, &population, options.n_background, options.seed)
        .map_err(native)?;
    if background.len() == 1 && !matches!(options.baseline, Baseline::Interpolate) {
        warnings
            .push("the background is 1 row, so each value is a difference with this row".into());
    }
    let pick = |rows_of: &[usize]| {
        rows_of
            .iter()
            .map(|row| x[*row].clone())
            .collect::<Vec<_>>()
    };
    let background_x = pick(&background);

    // The rows that a branch reads apart are explained apart: a changed row keeps the
    // metadata of the row that it comes from.
    let reads = read_metadata(model.pipeline.package())?;
    let mut parts: Vec<(Map<String, Value>, Vec<usize>)> = Vec::new();
    for (position, row) in explained.iter().enumerate() {
        let cell =
            |name: &String| Some((name.clone(), rows.metadata.get(name)?.get(*row)?.clone()));
        let metadata: Map<_, _> = reads.iter().filter_map(cell).collect();
        match parts.iter_mut().find(|part| part.0 == metadata) {
            Some(part) => part.1.push(position),
            None => parts.push((metadata, vec![position])),
        }
    }

    let not_affine = crate::methods::not_affine(model.pipeline.package());
    let mut not_affine = not_affine.map_err(|error| error.to_string())?;
    let read = explained.iter().chain(&background);
    let missing = read.flat_map(|row| &x[*row]).any(|cell| cell.is_nan());
    if missing && !matches!(options.baseline, Baseline::Background) {
        return Err(format!(
            "`baseline`: `{}` computes with the cells, and some have no value; use `background`",
            options.baseline.name()
        ));
    }
    if missing {
        not_affine.get_or_insert_with(|| "some cells have no value".into());
    }
    let mut affine: Option<AffineForm> = None;
    if matches!(options.method, Method::Auto | Method::Linear) && not_affine.is_none() {
        let mut refused = None;
        let form = affine_form(
            &context,
            table(&pick(&explained), columns).as_ref(),
            table(&background_x, columns).as_ref(),
            AFFINE_TOLERANCE,
            ShapOptions::default().max_batch_rows,
            answers(&mut model, &parts[0].0, &mut Range::new(), &mut refused),
        );
        affine = form.map_err(|error| refused.unwrap_or_else(|| native(error)))?;
    }
    if options.method == Method::Linear && affine.is_none() {
        let reason = not_affine
            .unwrap_or_else(|| "its predictions do not follow a line on these rows".into());
        return Err(format!(
            "`linear` explains a pipeline of affine steps only, and this one is not: {reason}; use `permutation`, or `auto` that chooses"
        ));
    }
    let method = match options.method {
        Method::Auto if affine.is_some() => Method::Linear,
        Method::Auto => Method::Permutation,
        method => method,
    };
    if method == Method::Linear
        && !matches!(options.baseline, Baseline::Background | Baseline::Mean)
    {
        return Err("`linear` compares with the mean of the background; use `permutation` for the `interpolate` baseline".into());
    }

    let starts = &rows.columns.starts;
    let starts = if starts.is_empty() { &[0][..] } else { starts };
    let groups = match (&options.group_width, &options.group_ranges) {
        (Some(_), Some(_)) => return Err("give `group_width` or `group_ranges`, not both".into()),
        (Some(0), None) => return Err("`group_width` starts at 1".into()),
        (Some(width), None) => fixed(&context, *width, starts, columns)?,
        (None, Some(given)) => ranges(given, columns)?,
        (None, None) => {
            let width = default_group_width(&context, method.sampled(), columns).map_err(native)?;
            if width > 1 {
                warnings.push(format!(
                    "the {columns} columns are explained by groups of {width}; set `group_width` or `group_ranges` for other groups"
                ));
            }
            fixed(&context, width, starts, columns)?
        }
    };
    if method == Method::Exact && groups.len() > EXACT_GROUPS {
        return Err(format!(
            "`exact` tries every combination of at most {EXACT_GROUPS} groups, and there are {}; set a larger `group_width`, or use `permutation`",
            groups.len()
        ));
    }
    let mut codes = vec![0_i64; columns];
    for (code, group) in groups.iter().enumerate() {
        codes[group.start..group.end].fill(code as i64);
    }
    let grouped = (groups.len() < columns).then_some((codes.as_slice(), groups.len()));

    let shown = model.predict(numbers(&pick(&explained[..1])), &parts[0].0)?;
    let outputs = shown.values.cols;
    if shown.classes {
        warnings.push("this classifier has no probabilities: the values explain the number of the predicted class".into());
    }
    let block = groups.len() * outputs;
    let mut attributions = vec![0.0; explained.len() * block];
    let mut errors: Option<Vec<f64>> = None;
    let mut expected = vec![0.0; explained.len() * outputs];
    let mut prediction = expected.clone();
    let mut kind = "";
    let (mut changed, mut own_range) = (Range::new(), Range::new());
    for (metadata, positions) in &parts {
        let own = positions
            .iter()
            .map(|at| x[explained[*at]].clone())
            .collect::<Vec<_>>();
        let own = table(&own, columns);
        let answer = if let Some(form) = &affine {
            let answer = linear_shap(
                &context,
                own.as_ref(),
                form.coefficients.as_ref(),
                &form.reference,
                Some(&form.intercept),
                grouped,
            );
            let answer = answer.map_err(native)?;
            Attributed {
                kind: "linear_shap",
                attributions: answer.attributions,
                std_error: None,
                expected: answer.expected,
                prediction: answer.predictions,
            }
        } else {
            let known = model.predict(numbers(&background_x), metadata)?;
            widen(&mut own_range, &known.values);
            sampled(
                &mut model,
                &context,
                &own,
                &table(&background_x, columns),
                grouped,
                metadata,
                method,
                &options,
                outputs,
                &mut changed,
            )?
        };
        kind = answer.kind;
        widen(&mut own_range, &answer.prediction);
        for (from, to) in positions.iter().enumerate() {
            let copy = |target: &mut [f64], source: &[f64], width: usize| {
                target[to * width..(to + 1) * width]
                    .copy_from_slice(&source[from * width..(from + 1) * width]);
            };
            copy(&mut attributions, &answer.attributions, block);
            copy(&mut expected, &answer.expected.data, outputs);
            copy(&mut prediction, &answer.prediction.data, outputs);
            if let Some(own) = &answer.std_error {
                let every = errors.get_or_insert_with(|| vec![0.0; explained.len() * block]);
                copy(every, own, block);
            }
        }
    }

    let output = match &options.output {
        None => 0,
        Some(Output::Index(index)) if *index < outputs => *index,
        Some(Output::Name(name)) if shown.labels.contains(&Some(name.clone())) => shown
            .labels
            .iter()
            .position(|label| label.as_ref() == Some(name))
            .unwrap_or_default(),
        Some(other) => {
            let other = match other {
                Output::Index(index) => index.to_string(),
                Output::Name(name) => name.clone(),
            };
            return Err(format!(
                "`output`: the model has no output {other}; it has {outputs}, from 0: {}",
                json!(shown.labels)
            ));
        }
    };
    if let Some(changed) = changed.get(output).filter(|_| shown.space == "target") {
        warnings.extend(unlike_rows(*changed, own_range[output]));
    }
    let names = options
        .feature_names
        .as_ref()
        .unwrap_or(&rows.columns.names)
        .clone();
    let names = match names.len() {
        0 => (0..columns).map(|column| format!("x{column}")).collect(),
        count if count == columns => names,
        count => {
            return Err(format!(
                "`feature_names` has {count} names for {columns} columns"
            ))
        }
    };
    let axis = axis(&rows.columns, columns);
    let described = groups.iter().map(|group| {
        let (first, last) = (&names[group.start], &names[group.end - 1]);
        let label = if group.end - group.start == 1 {
            first.clone()
        } else {
            format!("{first}\u{2013}{last}")
        };
        json!({"label": label, "feature_start": group.start, "feature_end": group.end,
            "axis_start": axis["values"][group.start], "axis_end": axis["values"][group.end - 1],
            "source": group.source})
    });
    let gap = (0..explained.len() * outputs).map(|at| {
        let (row, output) = (at / outputs, at % outputs);
        let own = attributions[row * block..(row + 1) * block]
            .iter()
            .skip(output)
            .step_by(outputs);
        (own.sum::<f64>() + expected[at] - prediction[at]).abs()
    });
    let gap = gap.fold(0.0, f64::max);
    let summary = |of: fn(f64) -> f64| {
        let mean = |group: usize| {
            let values = attributions
                .iter()
                .skip(group * outputs + output)
                .step_by(block);
            values.map(|value| of(*value)).sum::<f64>() / explained.len() as f64
        };
        (0..groups.len()).map(mean).collect::<Vec<_>>()
    };
    let nested = |values: &[f64]| {
        let row = |row: &[f64]| row.chunks(outputs).map(<[f64]>::to_vec).collect::<Vec<_>>();
        // A number that is not finite, such as the error of one draw, is null.
        json!(values.chunks(block).map(row).collect::<Vec<_>>())
    };
    let flat = |values: &[f64]| json!(values.chunks(outputs).collect::<Vec<_>>());
    let engine = crate::procedure_charts::procedure_chart_runtime();
    let engine = engine.map_err(|error| error.to_string())?;
    let complete =
        method == Method::Kernel && enumerates(options.n_coalitions.unwrap_or(0), groups.len());
    let exact = complete || matches!(method, Method::Linear | Method::Exact | Method::Occlusion);
    let additive = !matches!(method, Method::Lime | Method::Occlusion);
    let mut settings = BTreeMap::from([
        (
            "baseline",
            json!(if method == Method::Linear {
                "mean"
            } else {
                options.baseline.name()
            }),
        ),
        ("n_background", json!(background.len())),
        ("background_selection", json!("seeded_without_replacement")),
        ("seed", json!(options.seed)),
    ]);
    match method {
        Method::Permutation => settings.insert("n_permutations", json!(options.permutations())),
        Method::Kernel | Method::Lime => {
            settings.insert("n_coalitions", json!(options.n_coalitions.unwrap_or(0)))
        }
        _ => None,
    };
    if method == Method::Lime {
        settings.insert("lime_kernel_width", json!(options.lime_kernel_width));
        settings.insert("lime_ridge", json!(options.lime_ridge));
    }
    if let Some(width) = groups
        .iter()
        .filter(|group| group.source == "fixed_width")
        .map(|g| g.end - g.start)
        .max()
    {
        settings.insert("group_width", json!(width));
    }
    let sample_ids = explained
        .iter()
        .map(|row| &rows.sample_ids[*row])
        .collect::<Vec<_>>();
    Ok(json!({
        "schema": "nirs4all.explanation.v1",
        "kind": kind,
        "engine": {"name": "nirs4all-methods", "version": engine.version, "abi": engine.abi},
        "exactness": if exact { "exact" } else { "sampled" },
        "additive": additive,
        "group_aggregation": match (grouped.is_some(), method) {
            (false, _) => "none",
            (_, Method::Linear) => "sum_of_feature_values",
            _ => "group_game",
        },
        "attribution_space": "raw_input",
        "output": {"index": output, "label": shown.labels[output], "space": shown.space},
        "output_labels": shown.labels,
        "axis": axis,
        "feature_names": names,
        "groups": described.collect::<Vec<_>>(),
        "rows": {"count": explained.len(), "sample_indices": explained, "sample_ids": sample_ids},
        "background": {"sample_indices": background},
        "attributions": nested(&attributions),
        "std_error": errors.as_deref().map(nested),
        "expected_value": flat(&expected),
        "prediction": flat(&prediction),
        "additivity_max_abs_error": additive.then_some(gap),
        "settings": settings,
        "summary": {"output_index": output, "mean_abs": summary(f64::abs), "mean_signed": summary(|value| value)},
        "warnings": warnings,
    }))
}

/// Whether the budget of `kernel` holds every coalition, as Methods documents it.
fn enumerates(coalitions: i64, groups: usize) -> bool {
    let budget = match coalitions {
        0 => 2 * groups as u64 + 2048,
        given => given as u64,
    };
    groups <= 52 && budget >= (1_u64 << groups) - 2
}

/// The recorded wavelengths or wavenumbers, else the numbers of the columns.
fn axis(columns: &Columns, count: usize) -> Value {
    let recorded = columns
        .axis
        .as_deref()
        .filter(|(_, values)| values.len() == count);
    let kind = recorded.and_then(|(unit, _)| match unit.as_str() {
        "nm" => Some("wavelength"),
        "cm-1" => Some("wavenumber"),
        _ => None,
    });
    match (recorded, kind) {
        (Some((unit, values)), Some(kind)) => json!({"values": values, "unit": unit, "kind": kind}),
        _ => {
            json!({"values": (0..count).map(|at| at as f64).collect::<Vec<_>>(), "unit": null, "kind": "feature_index"})
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn sampled(
    model: &mut Model<'_>,
    context: &Context,
    x: &Matrix,
    background: &Matrix,
    grouping: Option<(&[i64], usize)>,
    metadata: &Map<String, Value>,
    method: Method,
    options: &Options,
    outputs: usize,
    range: &mut Range,
) -> Result<Attributed, String> {
    let method = method.sampled().unwrap_or_default();
    let kind = match method {
        ShapMethod::Exact => "exact_shap",
        ShapMethod::Kernel => "kernel_shap",
        ShapMethod::Permutation => "permutation_shap",
        ShapMethod::Lime => "lime",
        ShapMethod::Occlusion => "occlusion",
    };
    let baseline = match options.baseline {
        Baseline::Background => ShapBaseline::Background,
        Baseline::Mean => ShapBaseline::Mean,
        Baseline::Interpolate => ShapBaseline::Interpolate,
    };
    let settings = ShapOptions {
        method,
        baseline,
        n_outputs: outputs,
        n_permutations: options.permutations(),
        n_coalitions: options.n_coalitions.unwrap_or(0),
        lime_kernel_width: options.lime_kernel_width,
        lime_ridge: options.lime_ridge,
        seed: options.seed,
        ..ShapOptions::default()
    };
    let coded = |table: &Matrix| Matrix {
        data: table
            .data
            .iter()
            .map(|cell| if cell.is_nan() { MISSING } else { *cell })
            .collect(),
        ..*table
    };
    let (x, background) = (&coded(x), &coded(background));
    let empty = MatrixRef::row_major(&[], 0, x.cols).map_err(native)?;
    let background = match options.baseline {
        Baseline::Interpolate => empty,
        _ => background.as_ref(),
    };
    let mut refused = None;
    let answer = model_agnostic_shap(
        context,
        x.as_ref(),
        background,
        grouping,
        settings,
        answers(model, metadata, range, &mut refused),
    );
    let answer = answer.map_err(|error| refused.unwrap_or_else(|| native(error)))?;
    Ok(Attributed {
        kind,
        attributions: answer.attributions,
        std_error: answer.std_error,
        expected: answer.expected,
        prediction: answer.predictions,
    })
}
