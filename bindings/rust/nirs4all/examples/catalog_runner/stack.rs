//! Test-only reconstruction of every held-out meta-feature. The product
//! execution never calls this oracle or supplies it with predictions.
use super::*;

pub fn direct_run(case: &Value, data: Direct) -> Output {
    let bases = case["stack"]["bases"].as_array().ok_or("bases")?;
    let n = data.x.len();
    let mut held = vec![vec![0.; bases.len()]; n];
    let mut full = vec![vec![0.; bases.len()]; data.probe.len()];
    let mut memberships = vec![];
    for fold in 0..=2 {
        let fit: Vec<_> = (0..n).filter(|i| i % 2 != fold).collect();
        let val: Vec<_> = (0..n).filter(|i| i % 2 == fold).collect();
        let mut d = data.clone();
        d.train_ids = fit.iter().map(|&i| data.train_ids[i].clone()).collect();
        d.x = fit.iter().map(|&i| data.x[i].clone()).collect();
        d.y = fit.iter().map(|&i| data.y[i]).collect();
        d.fold_ids = data
            .fold_ids
            .as_ref()
            .map(|f| fit.iter().map(|&i| f[i]).collect());
        if fold != 2 {
            d.sample_ids = val.iter().map(|&i| data.train_ids[i].clone()).collect();
            d.probe = val.iter().map(|&i| data.x[i].clone()).collect();
            memberships.push(json!({"train":d.train_ids,"validation":d.sample_ids}));
        }
        for (j, base) in bases.iter().enumerate() {
            let result = direct(&json!({"pipeline":{"steps":[base]}}), d.clone())?;
            for (i, pred) in result["values"]
                .as_array()
                .ok_or("predictions")?
                .iter()
                .enumerate()
            {
                let row = if fold == 2 {
                    &mut full[i]
                } else {
                    &mut held[val[i]]
                };
                row[j] = pred[0].as_f64().ok_or("scalar base")?;
            }
        }
    }
    let ctx = Context::new()?;
    let features = held.concat();
    let x = MatrixRef::row_major(&features, n, bases.len())?;
    let y = MatrixRef::row_major(&data.y, n, 1)?;
    let model = n4m::Model::fit_ridge(&ctx, &n4m::Config::new()?, x, y, 0.25)?;
    let test = full.concat();
    let pred = model.predict(&ctx, MatrixRef::row_major(&test, full.len(), bases.len())?)?;
    let mut out = json!({"sample_ids":data.sample_ids,"values":pred.data.chunks(1).collect::<Vec<_>>(),"inner":memberships,"base_oof":held,"base_predictions":full});
    if data.sample_ids == data.train_ids {
        out["meta_training_predictions"] =
            json!(model.predict(&ctx, x)?.data.chunks(1).collect::<Vec<_>>());
    }
    Ok(out)
}

pub fn sdk(case: &Value, record: &Value, path: &std::path::Path) -> Output {
    let source = &case["dataset"]["dataset"];
    let replay = nirs4all::pipeline_workflow::predict(
        &json!({"model":record,"sample_ids":source["sample_ids"],"x":source["sources"][0]["array"]["values"]}),
        path,
        "cold",
    )?;
    let deployed = &replay["outputs"][0]["predictions"][0];
    let bytes = nirs4all::pipeline_workflow::export_stack_affine(record, path)?;
    let ctx = Context::new()?;
    let x: Vec<Vec<f64>> = serde_json::from_value(source["sources"][0]["array"]["values"].clone())?;
    let pred = n4m::Model::import_n4mm(&ctx, &bytes)?.predict(
        &ctx,
        MatrixRef::row_major(&x.concat(), x.len(), x[0].len())?,
    )?;
    for (i, p) in pred.data.iter().enumerate() {
        let expected = deployed["values"][i][0]
            .as_f64()
            .ok_or("missing deployed value")?;
        if !p.is_finite() || (p - expected).abs() > 1e-12 * (1. + expected.abs()) {
            return Err("compressed stack prediction differs".into());
        }
    }
    project(record, &replay)
}

// The same projection also accepts records returned by other public SDKs.
// Only DAG-ML knows how to reconstruct the nested FoldSets.
pub fn project(record: &Value, replay: &Value) -> Output {
    let plan: dag_ml_core::ExecutionPlan =
        serde_json::from_value(record["package"]["effective_plan"].clone())?;
    let nested = dag_ml_core::runtime::nested_stacking_campaign_plans(&plan)?;
    let [stack] = nested.as_slice() else {
        return Err("missing nested stacking".into());
    };
    let mut scopes = vec![stack.refit_fold_set.as_ref().ok_or("missing refit folds")?];
    scopes.extend(stack.outer_scopes.iter().map(|f| &f.inner.inner_fold_set));
    let outcome = &record["training_outcome"];
    let final_fit = &outcome["outputs"][0]["predictions"][0];
    let deployed = &replay["outputs"][0]["predictions"][0];
    let averages = outcome["oof_averages"].as_array().ok_or("missing OOF")?;
    let projection = |producer: &str, ids: &[dag_ml_core::SampleId]| -> Output {
        let oof = &averages
            .iter()
            .find(|r| r["predictions"]["producer_node"] == producer)
            .ok_or("missing producer")?["predictions"];
        let order = oof["unit_ids"].as_array().ok_or("OOF keys")?;
        let values = ids
            .iter()
            .map(|id| {
                let j = order
                    .iter()
                    .position(|v| v["id"] == id.as_str())
                    .ok_or("missing validation sample")?;
                Ok(oof["values"][j].clone())
            })
            .collect::<Result<Vec<_>, &str>>()?;
        Ok(json!(values))
    };
    let mut results = vec![];
    for (i, scope) in scopes.iter().enumerate() {
        let membership = scope
            .folds
            .iter()
            .map(|f| json!({"train":f.train_sample_ids,"validation":f.validation_sample_ids}))
            .collect::<Vec<_>>();
        let mut out = json!({"inner":membership});
        if i == 0 {
            if deployed["sample_ids"] != final_fit["sample_ids"] {
                return Err("replay order changed".into());
            }
            out["sample_ids"] = deployed["sample_ids"].clone();
            out["values"] = deployed["values"].clone();
            out["meta_training_predictions"] = final_fit["values"].clone();
        } else {
            let ids =
                &plan.fold_set.as_ref().ok_or("missing outer")?.folds[i - 1].validation_sample_ids;
            out["sample_ids"] = json!(ids);
            out["values"] = projection("model:ridge", ids)?;
            let columns = stack
                .base_node_ids
                .iter()
                .map(|id| projection(id.as_str(), ids))
                .collect::<Result<Vec<_>, _>>()?;
            out["base_predictions"] = json!((0..ids.len())
                .map(|i| columns.iter().map(|col| &col[i][0]).collect::<Vec<_>>())
                .collect::<Vec<_>>());
        }
        results.push(out);
    }
    Ok(json!(results))
}
