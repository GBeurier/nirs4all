//! Direct witnesses independent of Core's joins, option binding and predictor.
use super::*;
use n4m::{component_analysis as ca, explain as e, preflight, roles::RolePipeline};

const BG: [f64; 8] = [0., 0., 0., 1., 1., 0., 1., 1.];
const TARGET: [f64; 4] = [0., 1., 2., 6.];
const RIDGE: &str = "models.regularized.ridge";

fn matrix(m: n4m::Matrix) -> Value {
    json!({"data":m.data,"rows":m.rows,"cols":m.cols})
}

macro_rules! shap {
    ($r:ident)=>{json!({"n_groups":$r.n_groups,"attributions":$r.attributions,"predictions":matrix($r.predictions),"expected":matrix($r.expected)})}
}

pub fn direct_run(case: &Value, data: Direct) -> Output {
    let ctx = Context::new()?;
    let n = data.x.len();
    let flat = data.x.concat();
    let x = MatrixRef::row_major(&flat, n, 2)?;
    let y = MatrixRef::row_major(&data.y, n, 1)?;
    let background = MatrixRef::row_major(&BG, 4, 2)?;
    let y0 = MatrixRef::row_major(&TARGET, 4, 1)?;
    let op = &case["numerical"];
    let result = match op["method_id"].as_str().ok_or("method")? {
        "diagnostics.explain.linear_shap" => {
            let r = e::linear_shap(
                &ctx,
                x,
                MatrixRef::row_major(&[2., -3.], 2, 1)?,
                &[0.5, 0.5],
                Some(&[1.]),
                Some((&[0, 0], 1)),
            )?;
            shap!(r)
        }
        "diagnostics.explain.tree_shap" => {
            let r = e::tree_shap(
                &ctx,
                x,
                e::TreeEnsemble {
                    tree_offsets: &[0, 3],
                    feature: &[0, -1, -1],
                    threshold: &[0.5, 0., 0.],
                    left: &[1, -1, -1],
                    right: &[2, -1, -1],
                    default_left: Some(&[1, 0, 0]),
                    cover: &[8., 2., 6.],
                    value: &[0., 1., 3.],
                    n_outputs: 1,
                    decision: e::TreeDecision::LessOrEqual,
                    base_offset: Some(&[0.25]),
                    tree_scale: 0.5,
                },
                None,
            )?;
            shap!(r)
        }
        "diagnostics.explain.model_agnostic" => {
            let mut predictor = RolePipeline::new(&ctx, &[(RIDGE, None)])?;
            predictor.fit(&ctx, &FitInputs::new(background).y(y0))?;
            let r = e::model_agnostic_shap(
                &ctx,
                x,
                background,
                None,
                e::ShapOptions {
                    n_permutations: 5,
                    max_batch_rows: 7,
                    seed: 93,
                    ..Default::default()
                },
                |batch| {
                    predictor.predict(
                        &ctx,
                        MatrixRef::row_major(&batch.data, batch.rows, batch.cols)?,
                        None,
                    )
                },
            )?;
            let mut out = shap!(r);
            out["std_error"] = json!(r.std_error);
            out
        }
        "diagnostics.preflight_qualification" => {
            let r = preflight::nearest_neighbors(&ctx, x, background, 2, None)?;
            json!({"indices":r.indices,"distances":matrix(r.distances),"reference_ids":["b0","b1","b2","b3"]})
        }
        "model_selection.fanova" => {
            let mut opts = ca::FanovaOptions::new()?;
            opts.num_trees = 12;
            opts.seed = 9_007_199_254_740_993;
            let r = ca::fanova(
                x,
                y,
                &[0, 2],
                MatrixRef::row_major(&[0., 1., 0., 1.], 2, 2)?,
                Some((background, y0)),
                &opts,
            )?;
            let d = r.diagnostics;
            json!({"main_effects":r.main_effects,"pair_effects":r.pair_effects,"diagnostics":{
                "fit_state":d.fit_state,"observations":d.observations,"features":d.features,"trees":d.trees,
                "informative_trees":d.informative_trees,"marginal_evaluations":d.marginal_evaluations,
                "mean_tree_variance":d.mean_tree_variance,"remainder_fraction":d.remainder_fraction,
                "train_rmse":d.train_rmse,"validation_rmse":d.validation_rmse}})
        }
        "model_selection.mixed_effects" => {
            let mut opts = ca::MixedEffectsOptions::new()?;
            opts.set_reml(op["reml"].as_bool().ok_or("REML")?);
            let r = ca::mixed_effects(x, y, &data.groups.ok_or("groups")?, 2, &opts)?;
            let d = r.diagnostics;
            json!({"beta":r.beta,"covariance":matrix(r.covariance),"standard_errors":r.standard_errors,"variances":r.variances,
                "diagnostics":{"fit_state":d.fit_state,"reason":d.reason,"converged":d.converged,"singular":d.singular,
                "boundary":d.boundary,"optimizer_status":d.optimizer_status,"observations":d.observations,"fixed_effects":d.fixed_effects,
                "group_terms":d.group_terms,"design_rank":d.design_rank,"total_group_levels":d.total_group_levels,
                "evaluations":d.evaluations,"objective":d.objective,"log_likelihood":d.log_likelihood,"residual_df":d.residual_df,
                "condition_number":d.condition_number}})
        }
        _ => return Err("unknown dedicated operation".into()),
    };
    Ok(json!({"sample_ids":data.train_ids,"outputs":result}))
}

pub fn sdk(case: &Value) -> Output {
    let mut op = case["numerical"].clone();
    if op["method_id"] == "diagnostics.explain.model_agnostic" {
        let model = nirs4all::N4mRolePipeline::fit_recipe(
            &json!({"pipeline":["n4m:models.regularized.ridge"]}),
            &BG,
            4,
            2,
            None,
            &nirs4all::RoleTarget::Values {
                data: TARGET.to_vec(),
                cols: 1,
            },
        )?;
        op["fitted"] = serde_json::from_str(&model.to_json(false)?)?;
    }
    let input = serde_json::from_value(
        json!({"source":case["source"],"sample_ids":case["sample_ids"],"operation":op}),
    )?;
    Ok(json!([
        nirs4all::procedure_charts::run_numerical_procedure(&input)?
    ]))
}
