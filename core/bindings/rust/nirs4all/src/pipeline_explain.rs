//! Methods explains individual predictions by asking the stored pipeline for
//! predictions of changed rows. A fitted profile instead reads the native states
//! and the columns entering the model. Neither explanation reads a target.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use dag_ml_core::NumericMatrix;
use n4m::explain::{
    affine_form, aggregate_profile, background_rows, default_group_width, groups_by_source,
    linear_shap, model_agnostic_shap, Importance, ProfileAggregation, ShapBaseline, ShapMethod,
    ShapOptions, AFFINE_TOLERANCE,
};
use n4m::{Context, Matrix, MatrixRef};
use nirs4all_io_core::dataset::SourceSchema;
use serde::Deserialize;
use serde_json::{json, Value};

use super::dsl_sources::{column, Columns, NewRows};
use super::{read_rows, FittedPipeline};
use crate::charts::explanation;
use crate::methods::host::{host_session, HostAction, HostCall, HostRows, HostTask};
use crate::methods::{n4m_controller_id, N4mRole};
use crate::request::Request;
use crate::trained::Trained;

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
    Vip,
    SelectivityRatio,
    Coefficients,
}

impl Method {
    /// Only the sampled explainers need a prediction callback for masks.
    fn sampled(self) -> Option<ShapMethod> {
        match self {
            Self::Auto | Self::Permutation => Some(ShapMethod::Permutation),
            Self::Linear | Self::Vip | Self::SelectivityRatio | Self::Coefficients => None,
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
    engine: Option<String>,
    include_rows: bool,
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
    random_state: u64,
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
            engine: None,
            include_rows: false,
            method: Method::Auto,
            baseline: Baseline::Background,
            sample_indices: None,
            background_indices: None,
            n_background: 100,
            n_permutations: None,
            n_coalitions: None,
            lime_kernel_width: ShapOptions::default().lime_kernel_width,
            lime_ridge: ShapOptions::default().lime_ridge,
            random_state: dag_ml_core::DEFAULT_ROOT_SEED,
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

/// The labels shared by all the masks of one row, also for a package of the host.
#[derive(Default, serde::Serialize, Deserialize)]
struct Mask {
    sample_id: Option<String>,
    numbered_rows: bool,
    unit: Option<String>,
    group: Option<String>,
    metadata: BTreeMap<String, Value>,
}

impl Model<'_> {
    fn masked(&mut self, x: NumericMatrix, row: &Mask) -> Result<Predicted, String> {
        let count = x.rows;
        let repeat = |value: &String| vec![value.clone(); count];
        let metadata = row.metadata.iter().map(|(name, cell)| {
            let cells = column(std::slice::from_ref(cell))?;
            Ok((name.clone(), cells.at(&vec![0; count])))
        });
        let masks = NewRows {
            sample_ids: (0..count).map(|row| format!("explain:{row}")).collect(),
            numbered_rows: row.numbered_rows,
            units: row.unit.as_ref().map(repeat),
            groups: row.group.as_ref().map(repeat),
            matrix: x,
            metadata: metadata.collect::<Result<_, String>>()?,
            warnings: Vec::new(),
            columns: Columns::default(),
        };
        self.predict(masks, row.sample_id.as_deref())
    }

    fn predict(&mut self, rows: NewRows, masked: Option<&str>) -> Result<Predicted, String> {
        let count = rows.matrix.rows;
        let places = rows
            .sample_ids
            .iter()
            .cloned()
            .zip(0usize..)
            .collect::<BTreeMap<_, _>>();
        let outcome = self.pipeline.predict(rows, self.run_id, masked)?;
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
        let width = values.width();
        let mut ordered = vec![None; count];
        for (id, row) in ids.iter().zip(values) {
            let slot = places.get(id.as_str()).map(|row| &mut ordered[*row]);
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
    row: Mask,
    range: &'a mut Range,
    refused: &'a mut Option<String>,
) -> impl FnMut(&Matrix) -> Result<Matrix, n4m::Error> + use<'a, 'm> {
    move |batch| {
        let cell = |cell: &f64| if *cell == MISSING { f64::NAN } else { *cell };
        let rows = NumericMatrix {
            values: batch.data.iter().map(cell).collect(),
            rows: batch.rows,
            cols: batch.cols,
        };
        let predicted = model.masked(rows, &row);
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

/// The complete affine map, including a change of unit on the target.
fn fitted_form(
    context: &Context,
    model: &mut Model,
    x: &Matrix,
    background: &Matrix,
    row: Mask,
) -> Result<Option<n4m::explain::AffineForm>, String> {
    let mut refused = None;
    let form = affine_form(
        context,
        x.as_ref(),
        background.as_ref(),
        AFFINE_TOLERANCE,
        ShapOptions::default().max_batch_rows,
        answers(model, row, &mut Range::new(), &mut refused),
    );
    form.map_err(|error| refused.unwrap_or_else(|| native(error)))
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

fn ranges(
    ranges: &[(usize, usize)],
    columns: usize,
    starts: &[usize],
    sources: &[Value],
) -> Result<Vec<Group>, String> {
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
        if let Some(i) = starts.iter().position(|&at| start < at && at < end) {
            return Err(format!(
                "`group_ranges`: [{start}, {end}] crosses from source {} to {}. Give a separate range for each source.",
                sources[i - 1]["name"], sources[i]["name"]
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

/// What a method of Methods answers, `[row][group][output]`, row-major.
struct Attributed {
    kind: &'static str,
    attributions: Vec<f64>,
    std_error: Option<Vec<f64>>,
    expected: Matrix,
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

/// Explain rows with a stored model: the rows as `predict` takes them, and `options`. The answer is a
/// `nirs4all.explanation.v1` record.
pub fn explain(
    trained: &Trained,
    request: &Request,
    library: &Path,
    run_id: &str,
) -> Result<Value, String> {
    let fields = &request.fields;
    let mut options = fields.get("options").cloned().unwrap_or(json!({}));
    let given = &fields["options"];
    let engine = given["engine"].as_str().unwrap_or("n4m");
    let package = engine != "n4m";
    let method = given["method"].as_str().unwrap_or("auto");
    let names = options
        .as_object_mut()
        .and_then(|fields| fields.remove("visualizations"));
    let names: Vec<String> = serde_json::from_value(names.unwrap_or(json!([])))
        .map_err(|error| format!("`visualizations`: {error}"))?;
    let layouts = explanation::explanation_figures(engine, method, &names, &mut options)?;
    let mut figures = Vec::new();
    for name in names {
        if matches!(name.as_str(), "force" | "summary") {
            return Err(format!(
                "The `{name}` figure needs the Python package `shap`."
            ));
        }
        let own = crate::charts::ChartOptions::deserialize(&layouts[&name])
            .map_err(|error| format!("`{name}`: {error}"))?;
        figures.push((name, own));
    }
    if package {
        for key in [
            "baseline",
            "group_width",
            "group_ranges",
            "n_coalitions",
            "lime_kernel_width",
            "lime_ridge",
        ] {
            if options.get(key).is_some() {
                return Err(format!(
                    "engine={} does not take `{key}`; use the default engine",
                    options["engine"]
                ));
            }
        }
        options["group_width"] = json!(1);
    }
    let mut options: Options =
        serde_json::from_value(options).map_err(|error| format!("`options`: {error}"))?;
    if package {
        options.method = match (options.engine.as_deref(), options.method) {
            (Some("lime"), Method::Auto) => Method::Lime,
            (Some("lime"), _) => return Err("engine='lime' has one method; leave `method` out.".into()),
            (_, Method::Auto) => Method::Permutation,
            (_, method @ (Method::Permutation | Method::Kernel | Method::Exact)) => method,
            _ => return Err("engine='shap' takes permutation, kernel or exact. The default engine has `linear`.".into()),
        };
    }
    let sources = trained.config["sources"]
        .as_array()
        .map_or(&[][..], Vec::as_slice);
    let has_words = |one: &&Value| SourceSchema::deserialize(*one).is_ok_and(|one| one.words);
    if let Some(table) = sources.iter().find(has_words) {
        return Err(format!(
            "an explanation changes numbers, and the source {} has words or empty cells; give the model a table of numbers to explain it",
            table["name"]
        ));
    }
    let pipeline = FittedPipeline::open(trained, library, run_id)?;
    let package = pipeline.package();
    let joins = package
        .effective_plan
        .joins_rows_of_units(&package.output_bindings[0].node_id);
    if joins.map_err(|error| error.to_string())? {
        return Err("an explanation changes the columns of one row, and the final model of this stack reads one prediction of each source for all the rows of a sample: explain a base model of the stack, which reads one row alone".into());
    }
    let dataset = request.datasets.given(&fields["dataset"])?;
    let rows = read_rows(trained, fields, dataset, "explain", &["options"], None)?;
    let external = options.engine.as_deref().filter(|name| *name != "n4m");
    if let Some(engine) = external {
        if rows.columns.starts.len() > 1 {
            return Err(format!("engine='{engine}' reads one source, and this data has several. Use the default engine."));
        }
    }
    if !figures.is_empty() && rows.columns.starts.len() > 1 {
        return Err("`visualizations` reads one source, and this data has several. Leave it out to have the values of every source.".into());
    }
    let graph = &package.effective_plan.graph_plan.graph;
    let named = pipeline.reads_labels();
    let by_row = named
        || graph
            .nodes
            .iter()
            .any(|node| node.metadata.contains_key("dsl_branch_view_plan"));
    let mut model = Model { pipeline, run_id };
    let columns = rows.matrix.cols;
    if columns == 0 {
        return Err("give at least one row to explain, and as many columns in every row".into());
    }
    let x = rows.matrix.values.chunks(columns).collect::<Vec<_>>();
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
    if options.random_state >= 1 << 53 {
        return Err("`random_state` is a whole number below 2^53".into());
    }
    let context = crate::n4m_roles::context()?;
    if matches!(
        options.method,
        Method::Vip | Method::SelectivityRatio | Method::Coefficients
    ) {
        let mut profile = importance(
            &context,
            model.pipeline.package(),
            &options,
            rows,
            &explained,
            sources,
        )?;
        profile["model_name"] = json!(trained.name());
        draw(&mut profile, figures)?;
        return Ok(profile);
    }
    let background = background_rows(
        &context,
        &population,
        options.n_background,
        options.random_state,
    )
    .map_err(native)?;
    if background.len() == 1 && !matches!(options.baseline, Baseline::Interpolate) {
        warnings
            .push("the background is 1 row, so each value is a difference with this row".into());
    }
    let spectra = |which: &[usize]| Matrix {
        data: which.iter().flat_map(|row| x[*row]).copied().collect(),
        rows: which.len(),
        cols: columns,
    };
    let background_x = spectra(&background);
    let parts = explained.chunks(if by_row { 1 } else { explained.len() });
    let row_of = |part: &[usize]| {
        let at = part[0];
        let value = |column: &Option<Vec<String>>| Some(column.as_ref()?[at].clone());
        let metadata = rows.metadata.iter().filter(|_| by_row);
        Mask {
            numbered_rows: !named || rows.numbered_rows,
            sample_id: named.then(|| rows.sample_ids[at].clone()),
            unit: value(&rows.units).filter(|_| named),
            group: value(&rows.groups).filter(|_| named),
            metadata: metadata
                .map(|(name, cells)| (name.clone(), cells.cell(at).json()))
                .collect(),
        }
    };

    let not_affine = crate::methods::not_affine(model.pipeline.package());
    let mut not_affine = not_affine.map_err(|error| error.to_string())?;
    let read = explained.iter().chain(&background);
    let missing = read.flat_map(|row| x[*row]).any(|cell| cell.is_nan());
    if missing && !matches!(options.baseline, Baseline::Background) {
        return Err(format!(
            "`baseline`: `{}` computes with the cells, and some have no value; use `background`",
            options.baseline.name()
        ));
    }
    if missing {
        not_affine.get_or_insert_with(|| "some cells have no value".into());
    }
    let mut affine = Vec::new();
    if matches!(options.method, Method::Auto | Method::Linear) && not_affine.is_none() {
        for positions in parts.clone() {
            let row = row_of(positions);
            let Some(form) = fitted_form(
                &context,
                &mut model,
                &spectra(positions),
                &background_x,
                row,
            )?
            else {
                affine.clear();
                break;
            };
            affine.push(form);
        }
    }
    if options.method == Method::Linear && affine.is_empty() {
        let reason = not_affine
            .unwrap_or_else(|| "its predictions do not follow a line on these rows".into());
        return Err(format!(
            "`linear` explains a pipeline of affine steps only, and this one is not: {reason}; use `permutation`, or `auto` that chooses"
        ));
    }
    let method = match options.method {
        Method::Auto if !affine.is_empty() => Method::Linear,
        Method::Auto => Method::Permutation,
        method => method,
    };
    if method == Method::Linear
        && !matches!(options.baseline, Baseline::Background | Baseline::Mean)
    {
        return Err("`linear` compares with the mean of the background; use `permutation` for the `interpolate` baseline".into());
    }

    let (groups, codes) = grouping(
        &context,
        &options,
        method,
        &rows.columns,
        sources,
        columns,
        &mut warnings,
    )?;
    let grouped = (groups.len() < columns).then_some((codes.as_slice(), groups.len()));

    let shown = model.predict(rows.clone(), None)?;
    let outputs = shown.values.cols;
    if shown.classes {
        warnings.push("this classifier has no probabilities: the values explain the number of the predicted class".into());
    }
    let block = groups.len() * outputs;
    let mut attributions = Vec::with_capacity(explained.len() * block);
    let mut errors: Option<Vec<f64>> = None;
    let mut expected = Vec::with_capacity(explained.len() * outputs);
    let prediction = explained
        .iter()
        .flat_map(|row| &shown.values.data[row * outputs..(row + 1) * outputs])
        .copied()
        .collect::<Vec<_>>();
    let mut kind = "";
    let mut engine = None;
    let (mut changed, mut own_range) = (Range::new(), Range::new());
    widen(&mut own_range, &shown.values);
    for (part, positions) in parts.enumerate() {
        let own = spectra(positions);
        let answer = if let Some(name) = external {
            let (answer, version) = explain_package(
                name,
                &options,
                own,
                &background_x,
                outputs,
                row_of(positions),
            )?;
            engine = Some(json!({"name":format!("python-{name}"),"version":version}));
            answer
        } else if let Some(form) = affine.get(part) {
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
            }
        } else {
            sampled(
                &mut model,
                &context,
                &own,
                &background_x,
                grouped,
                row_of(positions),
                method,
                &options,
                outputs,
                &mut changed,
            )?
        };
        kind = answer.kind;
        attributions.extend(answer.attributions);
        expected.extend(answer.expected.data);
        if let Some(own) = answer.std_error {
            errors.get_or_insert_with(Vec::new).extend(own);
        }
    }

    let output = select_output(&options.output, &shown.labels)?;
    if let Some(changed) = changed.get(output).filter(|_| shown.space == "target") {
        warnings.extend(unlike_rows(*changed, own_range[output]));
    }
    let (names, axis, described) = describe(&options, &rows.columns, columns, &groups)?;
    let gap = (0..explained.len() * outputs).map(|at| {
        let (row, output) = (at / outputs, at % outputs);
        let own = attributions[row * block..(row + 1) * block]
            .iter()
            .skip(output)
            .step_by(outputs);
        (own.sum::<f64>() + expected[at] - prediction[at]).abs()
    });
    let gap = gap.fold(0.0, f64::max);
    let mut summary = summarize(&attributions, groups.len(), outputs, output);
    let bases = expected
        .iter()
        .skip(output)
        .step_by(outputs)
        .copied()
        .collect::<Vec<_>>();
    let (low, high) = bases
        .iter()
        .fold((bases[0], bases[0]), |(lo, hi), &v| (lo.min(v), hi.max(v)));
    summary["base_value"] = if high - low <= 1e-12 * bases[0].abs().max(1.0) {
        json!(bases[0])
    } else {
        json!(bases)
    };
    let nested = |values: &[f64]| {
        let row = |row: &[f64]| row.chunks(outputs).map(<[f64]>::to_vec).collect::<Vec<_>>();
        // A number that is not finite, such as the error of one draw, is null.
        json!(values.chunks(block).map(row).collect::<Vec<_>>())
    };
    let flat = |values: &[f64]| json!(values.chunks(outputs).collect::<Vec<_>>());
    let engine = match engine {
        Some(engine) => engine,
        None => methods_engine()?,
    };
    let complete = external.is_none()
        && method == Method::Kernel
        && enumerates(options.n_coalitions.unwrap_or(0), groups.len());
    let exact = complete || matches!(method, Method::Linear | Method::Exact | Method::Occlusion);
    let additive = explanation::additive(kind);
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
        ("seed", json!(options.random_state)),
    ]);
    match method {
        Method::Permutation => settings.insert("n_permutations", json!(options.permutations())),
        Method::Kernel | Method::Lime if external.is_none() => {
            settings.insert("n_coalitions", json!(options.n_coalitions.unwrap_or(0)))
        }
        _ => None,
    };
    if external.is_none() && method == Method::Lime {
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
    let mut record = json!({
        "schema": "nirs4all.explanation.v1",
        "model_name": trained.name(),
        "kind": kind,
        "engine": engine,
        "exactness": if exact { "exact" } else if external == Some("lime") { "surrogate" } else { "sampled" },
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
        "groups": described,
        "rows": {"count": explained.len(), "sample_indices": explained, "sample_ids": sample_ids},
        "background": {"sample_indices": background},
        "attributions": nested(&attributions),
        "std_error": errors.as_deref().map(nested),
        "expected_value": flat(&expected),
        "prediction": flat(&prediction),
        "additivity_max_abs_error": additive.then_some(gap),
        "settings": settings,
        "summary": summary,
        "warnings": warnings,
    });
    if options.include_rows || !figures.is_empty() {
        record["input_rows"] = explained.iter().map(|&i| json!(x[i])).collect();
        if grouped.is_some() {
            // A figure draws one measured value for each explained group.
            let row = |&i: &usize| {
                groups
                    .iter()
                    .map(|group| {
                        let values = &x[i][group.start..group.end];
                        n4m::preflight::summary(&context, values, None)
                            .map(|s| s[3])
                            .map_err(native)
                    })
                    .collect::<Result<Vec<_>, _>>()
            };
            record["group_values"] =
                json!(explained.iter().map(row).collect::<Result<Vec<_>, _>>()?);
        }
        draw(&mut record, figures)?;
        if !options.include_rows {
            let fields = record.as_object_mut().unwrap();
            fields.remove("input_rows");
            fields.remove("group_values");
        }
    }
    Ok(record)
}

fn draw(
    record: &mut Value,
    figures: Vec<(String, crate::charts::ChartOptions)>,
) -> Result<(), String> {
    for (name, own) in figures {
        let mut chart = explanation::chart(&name, record, &own)?;
        chart.chart.clone_from(&name);
        record["visualizations"][name] = json!(chart);
    }
    Ok(())
}

fn methods_engine() -> Result<Value, String> {
    let runtime = crate::procedure_charts::procedure_chart_runtime().map_err(|e| e.to_string())?;
    Ok(json!({"name":"nirs4all-methods", "version":runtime.version, "abi":runtime.abi}))
}

fn select_output(choice: &Option<Output>, labels: &[Option<String>]) -> Result<usize, String> {
    let outputs = labels.len();
    let Some(choice) = choice else {
        return Ok(0);
    };
    let (position, name) = match choice {
        Output::Index(index) => ((*index < outputs).then_some(*index), index.to_string()),
        Output::Name(name) => (
            labels.iter().position(|label| label.as_ref() == Some(name)),
            name.clone(),
        ),
    };
    position.ok_or_else(|| {
        format!(
            "`output`: the model has no output {name}; it has {outputs}, from 0: {}",
            json!(labels)
        )
    })
}

fn grouping(
    context: &Context,
    options: &Options,
    method: Method,
    labels: &Columns,
    sources: &[Value],
    columns: usize,
    warnings: &mut Vec<String>,
) -> Result<(Vec<Group>, Vec<i64>), String> {
    let starts = &labels.starts;
    let starts = if starts.is_empty() { &[0][..] } else { starts };
    let groups = match (&options.group_width, &options.group_ranges) {
        (Some(_), Some(_)) => return Err("give `group_width` or `group_ranges`, not both".into()),
        (Some(0), None) => return Err("`group_width` starts at 1".into()),
        (Some(width), None) => fixed(context, *width, starts, columns)?,
        (None, Some(given)) => ranges(given, columns, starts, sources)?,
        (None, None) => {
            let width = default_group_width(context, method.sampled(), columns).map_err(native)?;
            if width > 1 {
                warnings.push(format!(
                    "the {columns} columns are explained by groups of {width}; set `group_width` or `group_ranges` for other groups"
                ));
            }
            fixed(context, width, starts, columns)?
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
    Ok((groups, codes))
}

fn describe(
    options: &Options,
    labels: &Columns,
    columns: usize,
    groups: &[Group],
) -> Result<(Vec<String>, Value, Value), String> {
    let names = options
        .feature_names
        .as_ref()
        .unwrap_or(&labels.names)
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
    let axis = axis(labels, columns);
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
    let described = described.collect();
    Ok((names, axis, described))
}

/// Mean effects and their shares, in column order. Equal effects rank from the last column.
fn summarize(values: &[f64], groups: usize, outputs: usize, output: usize) -> Value {
    let block = groups * outputs;
    let mean = |of: fn(f64) -> f64| {
        let one = |group| {
            let cells = values.iter().skip(group * outputs + output).step_by(block);
            cells.map(|v| of(*v)).sum::<f64>() / (values.len() / block) as f64
        };
        (0..groups).map(one).collect::<Vec<_>>()
    };
    let absolute = mean(f64::abs);
    let total = absolute.iter().sum::<f64>();
    let shares = absolute
        .iter()
        .map(|v| if total > 0. { v / total } else { *v });
    let mut order = (0..groups).rev().collect::<Vec<_>>();
    order.sort_by(|&a, &b| absolute[b].total_cmp(&absolute[a]));
    json!({"output_index":output, "mean_abs": absolute, "mean_signed":mean(|v|v),
           "order":order, "shares":shares.collect::<Vec<_>>()})
}

/// The same summary for a caller that has the values of one output already.
pub(crate) fn explanation_summary(request: &Value) -> Result<Value, String> {
    let rows: Vec<Vec<f64>> =
        Deserialize::deserialize(&request["values"]).map_err(|e| format!("`values`: {e}"))?;
    let groups = rows.first().map_or(0, Vec::len);
    if groups == 0 || rows.iter().any(|row| row.len() != groups) {
        return Err("give a nonempty matrix with one column for each feature".into());
    }
    Ok(summarize(&rows.concat(), groups, 1, 0))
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

fn kind(method: ShapMethod) -> &'static str {
    match method {
        ShapMethod::Exact => "exact_shap",
        ShapMethod::Kernel => "kernel_shap",
        ShapMethod::Permutation => "permutation_shap",
        ShapMethod::Lime => "lime",
        ShapMethod::Occlusion => "occlusion",
    }
}

/// A batch requested by a host explainer.
pub(super) fn predict_masks(
    model: &Trained,
    request: &Value,
    x: NumericMatrix,
    library: &Path,
    run_id: &str,
) -> Result<Value, String> {
    let row = Mask::deserialize(&request["mask"]).map_err(|e| e.to_string())?;
    let pipeline = FittedPipeline::open(model, library, run_id)?;
    let predicted = Model { pipeline, run_id }.masked(x, &row)?;
    Ok(json!({"values": predicted.values.data}))
}

/// The host computes only the effects and the base values, for all outputs.
fn explain_package(
    name: &str,
    options: &Options,
    x: Matrix,
    background: &Matrix,
    outputs: usize,
    row: Mask,
) -> Result<(Attributed, Value), String> {
    let host = host_session()
        .and_then(|session| session.host("explain:package"))
        .ok_or_else(|| format!("engine='{name}' needs the Python SDK"))?;
    let kind = kind(options.method.sampled().unwrap_or_default());
    let params = BTreeMap::from([
        ("mask".into(), json!(row)),
        ("outputs".into(), json!(outputs)),
        ("n_permutations".into(), json!(options.permutations())),
        ("seed".into(), json!(options.random_state)),
    ]);
    let rows = x.rows;
    let width = (x.cols + 1) * outputs;
    let matrix = NumericMatrix {
        rows: x.rows,
        cols: x.cols,
        values: x.data.into(),
    };
    let background = NumericMatrix {
        rows: background.rows,
        cols: background.cols,
        values: background.data.clone().into(),
    };
    let answer = host
        .call(&HostCall {
            action: HostAction::Explain,
            operator: kind.trim_end_matches("_shap"),
            params: &params,
            task: &HostTask::default(),
            handle: None,
            state: None,
            rows: HostRows {
                x: Some(&matrix),
                y: Some(&background),
                ..HostRows::default()
            },
        })
        .map_err(|error| error.message)?;
    let table = answer.values.filter(|v| v.rows==rows && v.cols==width)
        .ok_or("the explainer must give one base and one effect per column for each output of each row")?;
    let mut expected = Matrix {
        rows,
        cols: outputs,
        data: Vec::with_capacity(rows * outputs),
    };
    let mut attributions = Vec::with_capacity(rows * (width - outputs));
    for row in table.values.chunks_exact(width) {
        expected.data.extend_from_slice(&row[..outputs]);
        attributions.extend_from_slice(&row[outputs..]);
    }
    Ok((
        Attributed {
            kind,
            attributions,
            expected,
            std_error: None,
        },
        answer.result.ok_or("the explainer gave no version")?,
    ))
}

#[allow(clippy::too_many_arguments)]
fn sampled(
    model: &mut Model<'_>,
    context: &Context,
    x: &Matrix,
    background: &Matrix,
    grouping: Option<(&[i64], usize)>,
    row: Mask,
    method: Method,
    options: &Options,
    outputs: usize,
    range: &mut Range,
) -> Result<Attributed, String> {
    let method = method.sampled().unwrap_or_default();
    let kind = kind(method);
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
        seed: options.random_state,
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
        answers(model, row, range, &mut refused),
    );
    let answer = answer.map_err(|error| refused.unwrap_or_else(|| native(error)))?;
    Ok(Attributed {
        kind,
        attributions: answer.attributions,
        std_error: answer.std_error,
        expected: answer.expected,
    })
}

/// The state of the model and its input columns, in prediction order. A filter
/// or an augmentation changes training rows only.
fn importance(
    context: &Context,
    package: &dag_ml_core::PortablePredictorPackage,
    options: &Options,
    rows: NewRows,
    explained: &[usize],
    sources: &[Value],
) -> Result<Value, String> {
    use crate::methods::{n4m_role_from_controller_id, target_state_index, N4mManifest};
    use dag_ml_core::NodeKind;
    use n4m::roles::{Estimator, FitInputs, RolePipeline};

    let ids = crate::methods_library::matrix_sample_ids(rows.sample_ids, rows.matrix.rows)
        .map_err(|error| error.to_string())?;
    let plan = &package.effective_plan.graph_plan;
    let nodes = &plan.graph.nodes;
    if nodes.iter().filter(|n| n.kind == NodeKind::Model).count() != 1
        || nodes.iter().any(|n| {
            matches!(
                n.kind,
                NodeKind::FeatureJoin
                    | NodeKind::SourceJoin
                    | NodeKind::PredictionJoin
                    | NodeKind::MixedJoin
            )
        })
    {
        return Err("Fitted importance needs one chain ending in one model. Choose one model of the stack, mean or branches, or use `permutation`.".into());
    }
    let binding = &package.output_bindings[0];
    if binding.prediction_kind != dag_ml_core::PredictionKind::RegressionPoint {
        return Err("A classifier has no regression importance. Use `permutation` for its class probabilities.".into());
    }
    let labels = binding
        .target_names
        .iter()
        .cloned()
        .map(Some)
        .collect::<Vec<_>>();
    let output = select_output(&options.output, &labels)?;
    let bundle = &package.execution_bundle;
    let manifest = N4mManifest::from_json(&n4m::roles::manifest_json().map_err(native)?)
        .map_err(|e| e.to_string())?;
    let mut states = Vec::new();
    let mut params = Vec::new();
    let mut aligned = true;
    let mut affine = true;
    let mut target = BTreeMap::new();
    let mut target_affine = true;
    let mut model = None;
    for id in &plan.topological_order {
        for record in bundle.refit_artifacts.iter().filter(|r| &r.node_id == id) {
            let artifact = &record.artifact;
            let role = n4m_role_from_controller_id(artifact.controller_id.as_str());
            if matches!(role, Some(N4mRole::SampleFilter | N4mRole::Augmenter)) {
                continue;
            }
            let method = crate::methods::fitted_method_id(artifact).unwrap_or_default();
            let info = manifest.methods.iter().find(|m| m.method_id == method);
            let bytes: &[u8] = &bundle.raw_artifact_payloads[&artifact.id];
            if let Some(index) = target_state_index(artifact) {
                if options.method != Method::Coefficients {
                    continue;
                }
                target_affine &= info.is_some_and(|m| m.capabilities.contains("affine_transform"));
                if target_affine {
                    target.insert(index, Estimator::from_n4me(context, bytes).map_err(native)?);
                }
                continue;
            }
            let info = info.ok_or("Fitted importance needs a native Methods model and native preprocessing. Use `permutation` for a host model.")?;
            let estimator = Estimator::from_n4me(context, bytes).map_err(native)?;
            let settings = estimator.params(context).map_err(native)?;
            if role == Some(N4mRole::Regressor) {
                model = Some((method, estimator));
            } else {
                affine &= info.capabilities.contains("affine_transform");
                aligned &= info.capabilities.contains("column_aligned");
            }
            params.push((method, settings));
            states.push(bytes);
        }
    }
    let (method, estimator) = model.ok_or(
        "Fitted importance needs a native Methods regressor. Use `permutation` for this model.",
    )?;
    let steps = params
        .iter()
        .map(|(id, p)| (*id, Some(p)))
        .collect::<Vec<_>>();
    let mut pipeline = RolePipeline::new(context, &steps).map_err(native)?;
    pipeline.import_states(context, &states).map_err(native)?;
    let x = rows
        .matrix
        .values
        .chunks(rows.matrix.cols)
        .collect::<Vec<_>>();
    let selected = || Matrix {
        data: explained.iter().flat_map(|&i| x[i]).copied().collect(),
        rows: explained.len(),
        cols: rows.matrix.cols,
    };
    let mut warnings = rows.warnings;
    let kind = match options.method {
        Method::Vip => "vip",
        Method::SelectivityRatio => "selectivity_ratio",
        Method::Coefficients => "coefficients",
        _ => unreachable!(),
    };
    let raw = options.method == Method::Coefficients && affine;
    let mut settings = json!({});
    let (origin, scale) = if !target_affine {
        warnings.push("These coefficients describe the transformed target. The target steps have no known native affine inverse.".into());
        (0., 1.)
    } else {
        crate::methods::target_unit(context, target, labels.len(), output)
            .map_err(|e| e.to_string())?
    };
    let mut values = if raw {
        let (coef, offsets) = pipeline
            .input_affine_coefficients(context)
            .map_err(|error| format!("`{method}` has no raw coefficients: {}", native(error)))?;
        if coef.rows != rows.matrix.cols {
            return Err(format!(
                "The model needs {} columns, and the data has {}.",
                coef.rows, rows.matrix.cols
            ));
        }
        settings["intercept"] = json!(origin + scale * offsets[output]);
        coef.data
            .into_iter()
            .skip(output)
            .step_by(coef.cols)
            .collect()
    } else {
        let input = pipeline
            .transform_with_inputs(context, &FitInputs::new(selected().as_ref()), None)
            .map_err(native)?;
        let measure = if options.method == Method::Coefficients {
            settings["standardized"] = json!(true);
            warnings.push("The recipe has a non-affine step. These are standardized coefficients on the columns entering the model.".into());
            Importance::StandardizedCoefficients
        } else if options.method == Method::Vip {
            Importance::Vip
        } else {
            Importance::SelectivityRatio
        };
        if options.method == Method::Vip && labels.len() > 1 {
            warnings.push(
                "VIP describes all targets together. Changing `output` does not change it.".into(),
            );
        }
        estimator
            .importance(context, input.as_ref(), measure, output)
            .map_err(|error| {
                format!(
                    "Methods cannot give `{kind}` for `{method}`: {}",
                    native(error)
                )
            })?
    };
    if scale != 1. {
        for value in &mut values {
            *value *= scale;
        }
    }
    let columns = values.len();
    let measured = raw || aligned && columns == rows.matrix.cols;
    let labels_x = if measured {
        &rows.columns
    } else {
        &Columns::default()
    };
    let (groups, codes) = grouping(
        context,
        options,
        options.method,
        labels_x,
        sources,
        columns,
        &mut warnings,
    )?;
    let (names, mut axis, described) = describe(options, labels_x, columns, &groups)?;
    if !measured {
        axis["kind"] = json!("model_feature");
    }
    let grouped = groups.len() < columns;
    if grouped {
        let grouping = (codes.as_slice(), groups.len());
        values = aggregate_profile(context, &values, grouping, ProfileAggregation::MeanAbs)
            .map_err(native)?;
    }
    let mut summary = summarize(&values, groups.len(), 1, 0);
    summary["output_index"] = json!(output);
    // Keep positive infinity on the wire, as for an unbounded interval.
    let mut written = json!(values);
    let mut infinite = 0;
    for (i, value) in values.iter().enumerate() {
        if value.is_infinite() {
            infinite += 1;
            written[i] = json!("Infinity");
            summary["mean_abs"][i] = json!("Infinity");
            summary["mean_signed"][i] = json!("Infinity");
        }
    }
    if infinite > 0 {
        settings["non_finite_values"] = json!(infinite);
        settings["non_finite_meaning"] = json!("An infinite selectivity ratio means that the target component reproduced the column exactly.");
        summary["shares"] = Value::Null;
    }
    let sample_ids = explained.iter().map(|&i| &ids[i]).collect::<Vec<_>>();
    let mut record = json!({
        "schema":"nirs4all.explanation.v1", "kind":kind, "engine":methods_engine()?,
        "exactness":"exact", "additive":false, "scope":"global",
        "attribution_space":if raw {"raw_input"} else {"model_input"},
        "group_aggregation": if grouped {"mean_abs"} else {"none"},
        "output":{"index":output,"label":labels[output],"space":if target_affine {"target"} else {"transformed_target"}}, "output_labels":labels,
        "axis":axis, "feature_names":names, "groups":described,
        "rows":{"count":explained.len(),"sample_indices":explained,"sample_ids":sample_ids},
        "values":written,"summary":summary,"warnings":warnings,"settings":settings
    });
    if options.include_rows {
        record["input_rows"] = explained.iter().map(|&i| json!(x[i])).collect();
    }
    Ok(record)
}
