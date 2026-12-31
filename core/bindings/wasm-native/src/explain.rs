//! `n4m::explain` for the browser: the explanations of Methods, with the types of the crate `n4m`.
//! Methods chooses the changed rows and computes the values; the stored pipeline predicts the rows.
use super::{call, decode, exception, matrix, Context, Matrix, MatrixRef, Transport};
use js_sys::{Array, BigInt64Array, Float64Array, Reflect};
use serde_json::json;
use wasm_bindgen::prelude::*;

pub const AFFINE_TOLERANCE: f64 = 1e-6;
type Grouping<'a> = Option<(&'a [i64], usize)>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ShapMethod {
    Exact,
    #[default]
    Permutation,
    Kernel,
    Lime,
    Occlusion,
}
impl ShapMethod {
    fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact_shap",
            Self::Permutation => "permutation_shap",
            Self::Kernel => "kernel_shap",
            Self::Lime => "lime",
            Self::Occlusion => "occlusion",
        }
    }
}

#[derive(Clone, Copy)]
pub enum ShapBaseline {
    Background,
    Mean,
    Interpolate,
}

pub struct ShapOptions {
    pub method: ShapMethod,
    pub baseline: ShapBaseline,
    pub n_outputs: usize,
    pub n_permutations: i64,
    pub n_coalitions: i64,
    pub lime_kernel_width: f64,
    pub lime_ridge: f64,
    pub max_batch_rows: usize,
    pub seed: u64,
}
impl Default for ShapOptions {
    fn default() -> Self {
        Self {
            method: ShapMethod::Permutation,
            baseline: ShapBaseline::Background,
            n_outputs: 1,
            n_permutations: 10,
            n_coalitions: 0,
            lime_kernel_width: 0.0,
            lime_ridge: 1.0,
            max_batch_rows: 4096,
            seed: 0,
        }
    }
}

/// The values of each row, group and output, row-major.
pub struct Shap {
    pub attributions: Vec<f64>,
    pub expected: Matrix,
    pub predictions: Matrix,
    pub std_error: Option<Vec<f64>>,
}
impl Shap {
    fn read(answer: &JsValue, rows: usize, cols: usize) -> Transport<Self> {
        let list = |name: &str| -> Transport<Option<Vec<f64>>> {
            let value = Reflect::get(answer, &name.into()).map_err(exception)?;
            let value = value.dyn_into::<Float64Array>().ok();
            Ok(value.map(|value| value.to_vec()))
        };
        let given = |name| list(name)?.ok_or_else(|| format!("Methods gives no {name}"));
        let table = |name| given(name).map(|data| Matrix { data, rows, cols });
        Ok(Self {
            attributions: given("attributions")?,
            expected: table("expected")?,
            predictions: table("predictions")?,
            std_error: list("stdError")?,
        })
    }
}

fn grouped(grouping: Grouping) -> [JsValue; 2] {
    let codes = grouping.map(|(codes, _)| BigInt64Array::from(codes));
    [codes.into(), grouping.map(|(_, count)| count as f64).into()]
}

pub fn linear_shap(
    _: &Context,
    x: MatrixRef,
    coefficients: MatrixRef,
    reference: &[f64],
    intercept: Option<&[f64]>,
    grouping: Grouping,
) -> Transport<Shap> {
    let [codes, count] = grouped(grouping);
    let given = [
        x.into(),
        coefficients.into(),
        Float64Array::from(reference).into(),
        intercept.map(Float64Array::from).into(),
        codes,
        count,
    ];
    Shap::read(&call("linearShap", &given)?, x.rows, coefficients.cols)
}

#[wasm_bindgen]
extern "C" {
    type Explainer;
    #[wasm_bindgen(method, catch)]
    fn run(
        this: &Explainer,
        predict: &mut dyn FnMut(Float64Array, usize) -> Result<Float64Array, JsValue>,
    ) -> Result<JsValue, JsValue>;
}

pub fn model_agnostic_shap(
    _: &Context,
    x: MatrixRef,
    background: MatrixRef,
    grouping: Grouping,
    options: ShapOptions,
    mut predict_batch: impl FnMut(&Matrix) -> Transport<Matrix>,
) -> Transport<Shap> {
    let baseline = match options.baseline {
        ShapBaseline::Background => "background",
        ShapBaseline::Mean => "mean",
        ShapBaseline::Interpolate => "interpolate",
    };
    let settings = json!({
        "method": options.method.name(), "baseline": baseline,
        "nPermutations": options.n_permutations, "nCoalitions": options.n_coalitions,
        "limeKernelWidth": options.lime_kernel_width, "limeRidge": options.lime_ridge,
        "maxBatchRows": options.max_batch_rows, "seed": options.seed,
    });
    let [codes, count] = grouped(grouping);
    let given = [
        x.into(),
        background.into(),
        codes,
        count,
        options.n_outputs.into(),
        settings.to_string().into(),
    ];
    let explainer: Explainer = call("explainer", &given)?.unchecked_into();
    let cols = x.cols;
    let mut predict = |rows: Float64Array, count: usize| {
        let data = rows.to_vec();
        let batch = Matrix {
            data,
            rows: count,
            cols,
        };
        let answer = predict_batch(&batch).map_err(JsValue::from)?;
        Ok(Float64Array::from(&answer.data[..]))
    };
    let answer = explainer.run(&mut predict).map_err(exception)?;
    Shap::read(&answer, x.rows, options.n_outputs)
}

pub fn default_group_width(
    _: &Context,
    method: Option<ShapMethod>,
    features: usize,
) -> Transport<usize> {
    let given = [method.map(ShapMethod::name).into(), features.into()];
    decode(call("groupWidth", &given)?)
}

pub fn groups_by_source(
    _: &Context,
    features: usize,
    width: usize,
    source_starts: &[usize],
) -> Transport<(Vec<i64>, usize)> {
    let starts = json!(source_starts).to_string();
    decode(call(
        "groupsBySource",
        &[features.into(), width.into(), starts.into()],
    )?)
}

pub fn background_rows(
    _: &Context,
    rows: &[usize],
    kept: usize,
    seed: u64,
) -> Transport<Vec<usize>> {
    let rows = json!(rows).to_string();
    decode(call(
        "backgroundRows",
        &[rows.into(), kept.into(), seed.into()],
    )?)
}

/// The model `x . coefficients + intercept`, and the mean row of the background.
pub struct AffineForm {
    pub coefficients: Matrix,
    pub intercept: Vec<f64>,
    pub reference: Vec<f64>,
}

/// The affine form of a model that is known by its predictions: those of the rows that Methods
/// asks for, of `x` and of `background`. None when the model does not follow it.
pub fn affine_form(
    _: &Context,
    x: MatrixRef,
    background: MatrixRef,
    tolerance: f64,
    max_batch_rows: usize,
    mut predict_batch: impl FnMut(&Matrix) -> Transport<Matrix>,
) -> Transport<Option<AffineForm>> {
    let cols = x.cols;
    let mut predicted = |rows: usize, batch: &dyn Fn(usize, usize) -> Transport<Matrix>| {
        let mut data = Vec::new();
        for first in (0..rows).step_by(max_batch_rows) {
            data.extend(predict_batch(&batch(first, max_batch_rows.min(rows - first))?)?.data);
        }
        let cols = data.len() / rows;
        Ok::<_, String>(Matrix { data, rows, cols })
    };
    let probes = predicted(cols + 1, &|first, count| {
        let given = [x.into(), background.into(), first.into(), count.into()];
        matrix(call("affineProbes", &given)?)
    })?;
    let mut known = |table: MatrixRef| {
        predicted(table.rows, &|first, rows| {
            let data = table.data[first * cols..(first + rows) * cols].to_vec();
            Ok(Matrix { data, rows, cols })
        })
    };
    let (own, others) = (known(x)?, known(background)?);
    let tables = [
        x,
        background,
        probes.as_ref(),
        own.as_ref(),
        others.as_ref(),
    ];
    let tables: Array = tables.into_iter().map(JsValue::from).collect();
    let form = call("affineForm", &[tables.into(), tolerance.into()])?;
    if form.is_undefined() {
        return Ok(None);
    }
    let [coefficients, intercept, reference] = [0, 1, 2].map(|at| {
        Array::from(&form)
            .get(at)
            .unchecked_into::<Float64Array>()
            .to_vec()
    });
    Ok(Some(AffineForm {
        coefficients: Matrix {
            data: coefficients,
            rows: cols,
            cols: probes.cols,
        },
        intercept,
        reference,
    }))
}

/// What `Estimator::importance` measures.
#[derive(Clone, Copy)]
pub enum Importance {
    Vip,
    SelectivityRatio,
    StandardizedCoefficients,
}
impl Importance {
    pub(super) fn name(self) -> &'static str {
        match self {
            Self::Vip => "vip",
            Self::SelectivityRatio => "selectivity_ratio",
            Self::StandardizedCoefficients => "standardized_coefficients",
        }
    }
}

#[derive(Clone, Copy)]
pub enum ProfileAggregation {
    MeanAbs,
}

pub fn aggregate_profile(
    _: &Context,
    values: &[f64],
    grouping: (&[i64], usize),
    rule: ProfileAggregation,
) -> Transport<Vec<f64>> {
    let [codes, count] = grouped(Some(grouping));
    let ProfileAggregation::MeanAbs = rule;
    let args = [
        Float64Array::from(values).into(),
        codes,
        count,
        "mean_abs".into(),
    ];
    Ok(Float64Array::new(&call("aggregateProfile", &args)?).to_vec())
}
