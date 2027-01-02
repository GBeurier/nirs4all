//! Operations with structured operands outside the generic role grammar.
//! Each request selects an ordered population from a keyed source. The
//! evaluation set of a learned analysis is never appended to its fit.
use super::*;
#[cfg(not(target_arch = "wasm32"))]
use n4m::{component_analysis as analysis, explain, preflight as pf};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct NumericalProcedure {
    pub source: ProcedureChartSource,
    pub sample_ids: Vec<String>,
    pub operation: NumericalOperation,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FeatureGrouping {
    pub codes: Vec<i64>,
    pub count: usize,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct TreeDescriptor {
    pub tree_offsets: Vec<i64>,
    pub feature: Vec<i64>,
    pub threshold: Vec<f64>,
    pub left: Vec<i64>,
    pub right: Vec<i64>,
    pub default_left: Option<Vec<u8>>,
    pub cover: Vec<f64>,
    pub value: Vec<f64>,
    pub n_outputs: usize,
    pub strictly_less: bool,
    pub base_offset: Option<Vec<f64>>,
    pub tree_scale: f64,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ShapAlgorithm {
    Exact,
    Permutation,
    Kernel,
}
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Baseline {
    Background,
    Mean,
    Interpolate,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum LinearModel {
    Affine {
        coefficients: Vec<f64>,
        intercept: Vec<f64>,
        reference: Vec<f64>,
    },
    Pipeline {
        fitted: Value,
        background: ProcedureChartSource,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Evaluation {
    pub source: ProcedureChartSource,
    pub response: ProcedureChartTargets,
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "method_id", deny_unknown_fields)]
pub enum NumericalOperation {
    #[serde(rename = "diagnostics.explain.linear_shap")]
    Linear {
        model: LinearModel,
        groups: Option<FeatureGrouping>,
    },
    #[serde(rename = "diagnostics.explain.tree_shap")]
    Tree {
        ensemble: TreeDescriptor,
        groups: Option<FeatureGrouping>,
    },
    #[serde(rename = "diagnostics.explain.model_agnostic")]
    Agnostic {
        fitted: Value,
        background: ProcedureChartSource,
        groups: Option<FeatureGrouping>,
        method: ShapAlgorithm,
        baseline: Baseline,
        n_permutations: i64,
        n_coalitions: i64,
        max_batch_rows: usize,
        seed: u64,
    },
    #[serde(rename = "model_selection.fanova")]
    Fanova {
        validation_scores: ProcedureChartTargets,
        feature_types: Vec<u32>,
        bounds: Vec<[f64; 2]>,
        evaluation: Option<Evaluation>,
        num_trees: i32,
        max_depth: i32,
        min_samples_leaf: i32,
        max_features: i32,
        seed: u64,
        max_order: i32,
        max_marginal_evaluations: i64,
    },
    #[serde(rename = "model_selection.mixed_effects")]
    MixedEffects {
        response: ProcedureChartTargets,
        group_columns: Vec<ProcedureChartPairedSource>,
        reml: bool,
        max_evaluations: Option<i64>,
        tolerance: Option<f64>,
        rank_tolerance: Option<f64>,
        boundary_tolerance: Option<f64>,
    },
    #[serde(rename = "diagnostics.preflight_qualification")]
    Qualification { kernel: Qualification },
}

#[derive(Deserialize, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum Qualification {
    Summary {
        valid_mask: Option<Vec<u8>>,
    },
    Pca {
        components: i32,
    },
    NearestNeighbors {
        reference: ProcedureChartSource,
        k: i32,
        groups: Option<PairedGroups>,
    },
    LocalContrast {
        neighbors: Vec<Vec<String>>,
        groups: Option<ProcedureChartPairedSource>,
        categorical: bool,
    },
    WithinTolerance {
        groups: Option<ProcedureChartPairedSource>,
        tolerance: f64,
        max_pairs: usize,
    },
    AcrossTolerance {
        reference: ProcedureChartSource,
        groups: Option<PairedGroups>,
        tolerance: f64,
        max_pairs: usize,
    },
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct PairedGroups {
    pub query: ProcedureChartPairedSource,
    pub reference: ProcedureChartPairedSource,
}

fn project<T: Copy>(ids: &[String], keys: &[String], values: &[T], cols: usize) -> Result<Vec<T>> {
    let rows = unique_ids(keys, "operand")?;
    if cols == 0 || keys.len().checked_mul(cols) != Some(values.len()) {
        return input("invalid operand dimensions");
    }
    let mut out = Vec::new();
    for id in ids {
        let i = *rows
            .get(id)
            .ok_or_else(|| ProcedureChartError::Input(format!("missing sample {id}")))?;
        out.extend_from_slice(&values[i * cols..(i + 1) * cols]);
    }
    Ok(out)
}

fn response(ids: &[String], y: &ProcedureChartTargets) -> Result<Vec<f64>> {
    if y.cols != 1 {
        return input("expected one response column");
    }
    project(ids, &y.sample_ids, &y.y, 1)
}
fn column(ids: &[String], c: &ProcedureChartPairedSource) -> Result<Vec<i64>> {
    project(ids, &c.sample_ids, &c.values, 1)
}
fn evaluation_response(ids: &[String], e: &Evaluation) -> Result<Vec<f64>> {
    let fit: BTreeSet<_> = ids.iter().collect();
    if e.source.sample_ids.iter().any(|id| fit.contains(id)) {
        return input("evaluation overlaps fit configurations");
    }
    response(&e.source.sample_ids, &e.response)
}
fn group_matrix(ids: &[String], group_columns: &[ProcedureChartPairedSource]) -> Result<Vec<i64>> {
    let cols = group_columns
        .iter()
        .map(|c| column(ids, c))
        .collect::<Result<Vec<_>>>()?;
    let group_ids = (0..ids.len())
        .flat_map(|i| cols.iter().map(move |c| c[i]))
        .collect::<Vec<_>>();

    Ok(group_ids)
}
fn neighbor_indices(
    ids: &[String],
    width: usize,
    neighbors: &[Vec<String>],
) -> Result<(Vec<i64>, usize)> {
    let index = unique_ids(ids, "targets")?;
    let k = neighbors.first().map_or(0, Vec::len);
    if width != 1 || neighbors.len() != ids.len() || neighbors.iter().any(|v| v.len() != k) {
        return input("expected one target and k neighbors per sample");
    }
    let indices = neighbors
        .iter()
        .flatten()
        .map(|id| {
            index
                .get(id)
                .map(|i| *i as i64)
                .ok_or_else(|| ProcedureChartError::Input("unknown neighbor".into()))
        })
        .collect::<Result<Vec<_>>>()?;

    Ok((indices, k))
}
fn source(s: &ProcedureChartSource) -> Result<MatrixRef<'_>> {
    s.validate()?;
    MatrixRef::row_major(&s.x, s.sample_ids.len(), s.cols).map_err(owner)
}
#[cfg(not(target_arch = "wasm32"))]
fn feature_groups(group: &Option<FeatureGrouping>) -> Option<(&[i64], usize)> {
    group.as_ref().map(|g| (g.codes.as_slice(), g.count))
}
#[cfg(not(target_arch = "wasm32"))]
fn matrix(m: &n4m::Matrix) -> Value {
    json!({"rows":m.rows,"cols":m.cols,"data":m.data})
}

#[cfg(not(target_arch = "wasm32"))]
macro_rules! fields {
    ($result:expr, $($field:ident),+) => {{
        let mut object=serde_json::Map::new();
        $(object.insert(stringify!($field).to_string(),json!($result.$field));)+
        Value::Object(object)
    }};
}

#[cfg(not(target_arch = "wasm32"))]
macro_rules! explanation {
    ($r:ident) => {json!({"attributions":$r.attributions,"n_groups":$r.n_groups,
        "predictions":matrix(&$r.predictions),"expected":matrix(&$r.expected)})};
}

/// Execute against the configured Methods runtime. Non-finite native
/// statistics occupy their original positions as JSON nulls.
pub fn run_numerical_procedure(request: &NumericalProcedure) -> Result<Value> {
    let ids = &request.sample_ids;
    unique_ids(ids, "scope")?;
    let s = &request.source;
    s.validate()?;
    let rows = project(ids, &s.sample_ids, &s.x, s.cols)?;
    let x = MatrixRef::row_major(&rows, ids.len(), s.cols).map_err(owner)?;
    #[cfg(target_arch = "wasm32")]
    let outputs = browser::execute(ids, &request.operation, x)?;
    #[cfg(not(target_arch = "wasm32"))]
    let outputs = execute(ids, &request.operation, x, &rows, s.cols)?;
    Ok(json!({"sample_ids":ids,"outputs":outputs}))
}

#[cfg(not(target_arch = "wasm32"))]
fn execute(
    ids: &[String],
    operation: &NumericalOperation,
    x: MatrixRef<'_>,
    rows: &[f64],
    width: usize,
) -> Result<Value> {
    use NumericalOperation::*;
    let ctx = crate::n4m_roles::context().map_err(owner)?;
    let load =
        |fitted: &Value| crate::N4mRolePipeline::from_json(&fitted.to_string()).map_err(owner);
    let outputs = match operation {
        Linear { model, groups } => {
            let r = match model {
                LinearModel::Affine {
                    coefficients,
                    intercept,
                    reference,
                } => {
                    let coef = MatrixRef::row_major(coefficients, width, intercept.len())
                        .map_err(owner)?;
                    explain::linear_shap(
                        &ctx,
                        x,
                        coef,
                        reference,
                        Some(intercept),
                        feature_groups(groups),
                    )
                }
                LinearModel::Pipeline { fitted, background } => load(fitted)?
                    .pipeline()
                    .explain_linear(x, source(background)?, feature_groups(groups)),
            }
            .map_err(owner)?;
            explanation!(r)
        }
        Tree {
            ensemble: t,
            groups,
        } => {
            let r = explain::tree_shap(
                &ctx,
                x,
                explain::TreeEnsemble {
                    tree_offsets: &t.tree_offsets,
                    feature: &t.feature,
                    threshold: &t.threshold,
                    left: &t.left,
                    right: &t.right,
                    default_left: t.default_left.as_deref(),
                    cover: &t.cover,
                    value: &t.value,
                    n_outputs: t.n_outputs,
                    decision: if t.strictly_less {
                        explain::TreeDecision::StrictlyLess
                    } else {
                        explain::TreeDecision::LessOrEqual
                    },
                    base_offset: t.base_offset.as_deref(),
                    tree_scale: t.tree_scale,
                },
                feature_groups(groups),
            )
            .map_err(owner)?;
            explanation!(r)
        }
        Agnostic {
            fitted,
            background,
            groups,
            method,
            baseline,
            n_permutations,
            n_coalitions,
            max_batch_rows,
            seed,
        } => {
            let model = load(fitted)?;
            let predictor = model.pipeline();
            let options = explain::ShapOptions {
                method: match method {
                    ShapAlgorithm::Exact => explain::ShapMethod::Exact,
                    ShapAlgorithm::Kernel => explain::ShapMethod::Kernel,
                    ShapAlgorithm::Permutation => explain::ShapMethod::Permutation,
                },
                baseline: match baseline {
                    Baseline::Background => explain::ShapBaseline::Background,
                    Baseline::Mean => explain::ShapBaseline::Mean,
                    Baseline::Interpolate => explain::ShapBaseline::Interpolate,
                },
                n_outputs: predictor.n_outputs().map_err(owner)?,
                n_permutations: *n_permutations,
                n_coalitions: *n_coalitions,
                max_batch_rows: *max_batch_rows,
                seed: *seed,
                ..Default::default()
            };
            let r = explain::model_agnostic_shap(
                &ctx,
                x,
                source(background)?,
                feature_groups(groups),
                options,
                |m| predictor.predict(&ctx, MatrixRef::row_major(&m.data, m.rows, m.cols)?, None),
            )
            .map_err(owner)?;
            let mut out = explanation!(r);
            out["std_error"] = json!(r.std_error);
            out
        }
        Fanova {
            validation_scores,
            feature_types,
            bounds,
            evaluation,
            num_trees,
            max_depth,
            min_samples_leaf,
            max_features,
            seed,
            max_order,
            max_marginal_evaluations,
        } => {
            if !analysis::fanova_available().map_err(owner)? {
                return input("fANOVA backend unavailable (N4M_WITH_RFR)");
            }
            let y = response(ids, validation_scores)?;
            let mut options = analysis::FanovaOptions::new().map_err(owner)?;
            options.num_trees = *num_trees;
            options.max_depth = *max_depth;
            options.min_samples_leaf = *min_samples_leaf;
            options.max_features = *max_features;
            options.seed = *seed;
            options.max_order = *max_order;
            options.max_marginal_evaluations = *max_marginal_evaluations;
            let eval_y;
            let validation = if let Some(e) = evaluation {
                eval_y = evaluation_response(ids, e)?;
                Some((
                    source(&e.source)?,
                    MatrixRef::row_major(&eval_y, eval_y.len(), 1).map_err(owner)?,
                ))
            } else {
                None
            };
            let r = analysis::fanova(
                x,
                MatrixRef::row_major(&y, y.len(), 1).map_err(owner)?,
                feature_types,
                MatrixRef::row_major(bounds.as_flattened(), bounds.len(), 2).map_err(owner)?,
                validation,
                &options,
            )
            .map_err(owner)?;
            json!({"main_effects":r.main_effects,"pair_effects":r.pair_effects,
                "diagnostics":fields!(r.diagnostics,fit_state,observations,features,trees,informative_trees,marginal_evaluations,mean_tree_variance,remainder_fraction,train_rmse,validation_rmse)})
        }
        MixedEffects {
            response: target,
            group_columns,
            reml,
            max_evaluations,
            tolerance,
            rank_tolerance,
            boundary_tolerance,
        } => {
            if !analysis::mixed_effects_available().map_err(owner)? {
                return input("mixed-effects backend unavailable (N4M_WITH_MIXEFF)");
            }
            let y = response(ids, target)?;
            let group_ids = group_matrix(ids, group_columns)?;
            let mut options = analysis::MixedEffectsOptions::new().map_err(owner)?;
            options.set_reml(*reml);
            options.max_evaluations = max_evaluations.unwrap_or(options.max_evaluations);
            options.tolerance = tolerance.unwrap_or(options.tolerance);
            options.rank_tolerance = rank_tolerance.unwrap_or(options.rank_tolerance);
            options.boundary_tolerance = boundary_tolerance.unwrap_or(options.boundary_tolerance);
            let r = analysis::mixed_effects(
                x,
                MatrixRef::row_major(&y, y.len(), 1).map_err(owner)?,
                &group_ids,
                group_columns.len(),
                &options,
            )
            .map_err(owner)?;
            json!({"beta":r.beta,"covariance":matrix(&r.covariance),"standard_errors":r.standard_errors,"variances":r.variances,
                "diagnostics":fields!(r.diagnostics,fit_state,reason,converged,singular,boundary,optimizer_status,observations,fixed_effects,group_terms,design_rank,total_group_levels,evaluations,objective,log_likelihood,residual_df,condition_number)})
        }
        Qualification { kernel } => kernel.run(&ctx, x, rows, ids)?,
    };
    Ok(outputs)
}

#[cfg(not(target_arch = "wasm32"))]
impl Qualification {
    fn run(&self, ctx: &Context, x: MatrixRef<'_>, rows: &[f64], ids: &[String]) -> Result<Value> {
        use Qualification::*;
        match self {
            Summary { valid_mask } => {
                Ok(json!({"summary":pf::summary(ctx,rows,valid_mask.as_deref()).map_err(owner)?}))
            }
            Pca { components } => {
                let r = pf::pca(ctx, x, *components).map_err(owner)?;
                Ok(
                    json!({"scores":matrix(&r.scores),"loadings":matrix(&r.loadings),"eigenvalues":r.eigenvalues,
                    "full_moments":r.full_moments,"resolution":r.resolution,"unresolved":r.unresolved}),
                )
            }
            LocalContrast {
                neighbors,
                groups,
                categorical,
            } => {
                let (indices, k) = neighbor_indices(ids, x.cols(), neighbors)?;
                let groups = groups.as_ref().map(|g| column(ids, g)).transpose()?;
                let r = pf::local_contrast(
                    ctx,
                    rows,
                    &indices,
                    k.try_into().map_err(owner)?,
                    groups.as_deref(),
                    *categorical,
                )
                .map_err(owner)?;
                Ok(fields!(
                    r,
                    contrast,
                    fraction_rows_with_neighbors,
                    observed_same_class_fraction,
                    expected_same_class_fraction
                ))
            }
            WithinTolerance {
                groups,
                tolerance,
                max_pairs,
            } => {
                let g = groups.as_ref().map(|g| column(ids, g)).transpose()?;
                let r = pf::tolerance_pairs(
                    ctx,
                    x,
                    pf::PairComparison::Within {
                        groups: g.as_deref(),
                    },
                    *tolerance,
                    *max_pairs,
                )
                .map_err(owner)?;
                Ok(pairs(r))
            }
            NearestNeighbors {
                reference, groups, ..
            }
            | AcrossTolerance {
                reference, groups, ..
            } => {
                let data = groups
                    .as_ref()
                    .map(|g| -> Result<_> {
                        Ok((
                            column(ids, &g.query)?,
                            column(&reference.sample_ids, &g.reference)?,
                        ))
                    })
                    .transpose()?;
                let groups = data.as_ref().map(|(q, r)| (q.as_slice(), r.as_slice()));
                let other = source(reference)?;
                if let NearestNeighbors { k, .. } = self {
                    let r = pf::nearest_neighbors(ctx, x, other, *k, groups).map_err(owner)?;
                    Ok(
                        json!({"indices":r.indices,"distances":matrix(&r.distances),"reference_ids":reference.sample_ids}),
                    )
                } else if let AcrossTolerance {
                    tolerance,
                    max_pairs,
                    ..
                } = self
                {
                    let r = pf::tolerance_pairs(
                        ctx,
                        x,
                        pf::PairComparison::Across {
                            reference: other,
                            groups,
                        },
                        *tolerance,
                        *max_pairs,
                    )
                    .map_err(owner)?;
                    let mut out = pairs(r);
                    out["reference_ids"] = json!(reference.sample_ids);
                    Ok(out)
                } else {
                    unreachable!()
                }
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn pairs(r: pf::TolerancePairs) -> Value {
    fields!(
        r,
        pairs,
        distances,
        query_flags,
        reference_flags,
        total_pairs,
        candidate_pairs
    )
}

#[cfg(target_arch = "wasm32")]
#[path = "../../../wasm-native/src/analysis.rs"]
mod browser;
