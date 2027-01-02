//! One catalog fixture on stdin, independent native and public SDK cells on stdout.
#[path = "catalog_runner/numerical.rs"]
mod numerical;
#[path = "catalog_runner/stack.rs"]
mod stack;
use dag_ml_results::store::{Kept, Predictor, RunStore};
use n4m::{
    roles::{self, Estimator, FitInputs, ParamType, ParamValue, Params},
    Context, MatrixRef,
};
use nirs4all::{n4a_owner_native, request::Request, trained::Fitted};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{error::Error, path::Path};

type Output = Result<Value, Box<dyn Error>>;

// The fixture supplies independent direct binding arguments for each fit.
// No controller, manifest lowering or provider projection is reused here.
#[derive(serde::Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Direct {
    x: Vec<Vec<f64>>,
    train_ids: Vec<String>,
    labels: Option<Vec<i64>>,
    y: Vec<f64>,
    first_uses_y: bool,
    probe: Vec<Vec<f64>>,
    sample_ids: Vec<String>,
    sample_weight: Option<Vec<f64>>,
    groups: Option<Vec<i64>>,
    feature_groups: Option<Vec<i64>>,
    blocks: Option<Vec<i64>>,
    axis: Option<Vec<f64>>,
    target_domain: Option<Vec<Vec<f64>>>,
    fold_ids: Option<Vec<i64>>,
    external_parameter: Option<Vec<f64>>,
    draws: Option<Vec<Vec<f64>>>,
}

fn direct(case: &Value, data: Direct) -> Output {
    if case.get("stack").is_some() {
        return stack::direct_run(case, data);
    }
    if case.get("numerical").is_some() {
        return numerical::direct_run(case, data);
    }
    let Direct {
        mut x,
        y,
        mut probe,
        sample_ids,
        ..
    } = data;
    let labels: Vec<_> = data
        .labels
        .unwrap_or_else(|| y.iter().map(|v| *v as i64).collect());
    let ctx = Context::new()?;
    for (i, step) in case["pipeline"]["steps"]
        .as_array()
        .ok_or("steps")?
        .iter()
        .enumerate()
    {
        let id = step["method_id"].as_str().ok_or("method_id")?;
        let mut params = Params::new(&ctx, id)?;
        let info = roles::method_info(id)?;
        let role = step["role"].as_str().ok_or("role")?;
        let ids = &data.train_ids;
        for (key, value) in step["params"].as_object().ok_or("params")? {
            let field = info
                .params
                .iter()
                .find(|p| p.name == *key)
                .ok_or_else(|| format!("unknown parameter {id}.{key}"))?;
            let param = match field.param_type {
                ParamType::Bool => ParamValue::Bool(bool::deserialize(value)?),
                ParamType::Enum => ParamValue::Enum(String::deserialize(value)?),
                ParamType::Int => ParamValue::Int(i64::deserialize(value)?),
                ParamType::Double => ParamValue::Double(f64::deserialize(value)?),
                ParamType::IntArray => ParamValue::IntArray(Vec::deserialize(value)?),
                ParamType::DoubleArray => ParamValue::DoubleArray(Vec::deserialize(value)?),
            };
            params.set(key, &param)?;
        }
        let flat = x.concat();
        let view = || MatrixRef::row_major(&flat, x.len(), x[0].len());
        let mut inputs = FitInputs::new(view()?);
        if role == "procedure" && case["operation"]["labels"].is_object() {
            inputs = inputs.labels(&labels);
        }
        if step["role"] == "classifier" {
            inputs = inputs.labels(&labels);
        } else if i > 0 || data.first_uses_y {
            inputs = inputs.y(MatrixRef::row_major(&y, x.len(), y.len() / x.len())?);
        }
        let target = data.target_domain.as_ref().map(|rows| rows.concat());
        let draws = data
            .draws
            .as_ref()
            .map(|calls| calls.iter().map(Vec::as_slice).collect::<Vec<_>>());
        if i == 0 {
            if let Some(v) = &data.sample_weight {
                inputs = inputs.sample_weight(v);
            }
            if let Some(v) = &data.groups {
                inputs = inputs.groups(v);
            }
            if let Some(v) = &data.feature_groups {
                inputs = inputs.feature_groups(v);
            }
            if let Some(v) = &data.blocks {
                inputs = inputs.blocks(v);
            }
            if let Some(v) = &data.axis {
                inputs = inputs.axis(v);
            }
            if let (Some(v), Some(rows)) = (&target, &data.target_domain) {
                inputs = inputs.x_target(MatrixRef::row_major(v, rows.len(), rows[0].len())?);
            }
            if let Some(v) = &data.fold_ids {
                inputs = inputs.fold_ids(v);
            }
            if let Some(v) = &data.external_parameter {
                inputs = inputs.external_parameter(v);
            }
            if let Some(v) = &draws {
                inputs = inputs.draws(v);
            }
        }
        if role == "procedure" {
            use dag_ml_core::{ProcedureF64, ProcedureI64};
            use roles::ResultEntryKind::*;
            let result = roles::run_procedure(&ctx, id, Some(&params), &inputs)?;
            let mut entries = Vec::new();
            for entry in result.entries()? {
                let name = entry.name;
                entries.push(match entry.kind{
                    DoubleMatrix=>{let m=result.double_matrix(&name)?;let values=(0..m.rows).map(|i|m.data[i*m.cols..(i+1)*m.cols].iter().copied().map(ProcedureF64).collect::<Vec<_>>()).collect::<Vec<_>>();
                        json!({"kind":"double_matrix","name":name,"rows":m.rows,"cols":m.cols,"values":values})},
                    IntVector=>json!({"kind":"int_vector","name":name,"values":result.int_vector(&name)?}),
                    Int64Vector=>json!({"kind":"int64_vector","name":name,"values":result.int64_vector(&name)?.into_iter().map(ProcedureI64).collect::<Vec<_>>()}),
                    StringVector=>json!({"kind":"string_vector","name":name,"values":result.string_vector(&name)?}),
                    Scalar=>json!({"kind":"scalar","name":name,"value":ProcedureF64(result.scalar(&name)?)}),
                });
            }
            return Ok(json!({"sample_ids":ids,"outputs":entries}));
        }
        if role == "splitter" {
            let folds = roles::run_procedure(&ctx, id, Some(&params), &inputs)?.folds()?;
            return Ok(json!(folds.iter().map(|f|json!({"train_sample_ids":f.train.iter().map(|i|&ids[*i as usize]).collect::<Vec<_>>(),"validation_sample_ids":f.test.iter().map(|i|&ids[*i as usize]).collect::<Vec<_>>()})).collect::<Vec<_>>()));
        }
        if role == "augmenter" {
            if data.first_uses_y {
                params.set_bool("return_lineage", true)?;
            }
            let out = roles::run_procedure(&ctx, id, Some(&params), &inputs)?;
            let matrix = out.double_matrix("X")?;
            let mut result = json!({"parents":ids,"values":matrix.data.chunks(matrix.cols).collect::<Vec<_>>(),"mixing":null,"targets":y.iter().map(|v|vec![v]).collect::<Vec<_>>()});
            if data.first_uses_y {
                let targets = out.double_matrix("Y")?;
                result["targets"] = json!(targets.data.chunks(targets.cols).collect::<Vec<_>>());
                let partners = out.int64_vector("partner_indices")?;
                let weights = out.double_matrix("primary_weights")?;
                result["mixing"] = json!(partners
                    .iter()
                    .zip(weights.data)
                    .map(|(i, w)| json!({"partner":ids[*i as usize],"primary_weight":w}))
                    .collect::<Vec<_>>());
            }
            // DAG owns generated identities. Reconstruct them from the
            // direct native parent indices and weights, independent of Core.
            generated_ids(&mut result)?;
            return Ok(result);
        }
        let probe_data = probe.concat();
        let test = MatrixRef::row_major(&probe_data, probe.len(), probe[0].len())?;
        let mut estimator = Estimator::new(&ctx, id, Some(&params))?;
        estimator.fit(&ctx, &inputs)?;
        if role == "sample_filter" {
            let keep = estimator.apply_mask(
                &ctx,
                view()?,
                if data.first_uses_y {
                    Some(MatrixRef::row_major(&y, x.len(), 1)?)
                } else {
                    None
                },
            )?;
            return Ok(json!({"keep":keep,"sample_ids":ids}));
        }
        if step["role"] == "transformer" || step["role"] == "selector" {
            let scored = estimator.transform(&ctx, test)?;
            probe = scored.data.chunks(scored.cols).map(Vec::from).collect();
            let out = estimator.transform(&ctx, view()?)?;
            x = out.data.chunks(out.cols).map(Vec::from).collect();
            if case["pipeline"]["steps"].as_array().unwrap().len() == i + 1 {
                let mut block = json!({"sample_ids":ids,"values":x,"validation":{"sample_ids":sample_ids,"values":probe}});
                if role == "selector" {
                    let mut columns = estimator.selected_indices()?;
                    columns.sort_unstable();
                    block["feature_ids"] =
                        json!(columns.iter().map(|i| format!("f{i}")).collect::<Vec<_>>());
                }
                return Ok(block);
            }
        } else {
            let values = if step["role"] == "classifier" {
                estimator
                    .predict_labels(&ctx, test)?
                    .into_iter()
                    .map(|v| vec![v as f64])
                    .collect::<Vec<_>>()
            } else {
                let out = estimator.predict(&ctx, test)?;
                out.data.chunks(out.cols).map(Vec::from).collect()
            };
            let mut prediction = json!({"sample_ids":sample_ids,"values":values});
            if case.get("prediction_names").is_some() && role == "classifier" {
                let p = estimator.predict_proba(&ctx, test)?;
                prediction["classes"] = json!(estimator.classes()?);
                prediction["probabilities"] = json!(p.data.chunks(p.cols).collect::<Vec<_>>());
            }
            return Ok(prediction);
        }
    }
    Err("missing model".into())
}

fn generated_ids(result: &mut Value) -> Result<(), Box<dyn Error>> {
    let parents: Vec<dag_ml_core::SampleId> = serde_json::from_value(result["parents"].clone())?;
    let mixing: Option<Vec<dag_ml_core::runtime::AugmentationMix>> =
        serde_json::from_value(result["mixing"].clone())?;
    result["generated_ids"] = json!(dag_ml_core::runtime::generated_sample_ids(
        &dag_ml_core::NodeId::new("transform:0")?,
        &parents,
        mixing.as_deref()
    )?);
    Ok(())
}

/// Run the recipe of a case on its dataset, and give what the catalog compares.
fn recipe_run(case: &Value, replay: bool, library: &Path) -> Output {
    let known = ["dataset", "operands", "pipeline", "prediction_names"];
    let fields = known
        .iter()
        .filter_map(|name| Some((*name, case.get(*name)?)));
    let request = Request::of_json(json!(std::collections::BTreeMap::from_iter(fields)))?;
    let run = nirs4all::pipeline_workflow::run(&request, "spectra", library, "catalog")?;
    if let Some(rows) = &run.runs[0].rows {
        return Ok(json!([rows]));
    }
    let model = run.model(None)?;
    let source = &case["dataset"]["dataset"];
    // The training rows as new ones, for the model that its file gives back.
    let cold = || -> Output {
        let file = n4a_owner_native::recipe_archive(&model, Default::default())?;
        let rows = Request::of_json(json!({
            "sample_ids": source["sample_ids"], "x": source["sources"][0]["array"]["values"],
        }))?;
        let mut answer = n4a_owner_native::predict_rows(&file, &rows, library, "cold")?;
        let output = answer["outputs"][0].take();
        // A fit without folds answers with one block, not with a list.
        let block = output.get("prediction");
        Ok(block.unwrap_or(&output["predictions"][0]).clone())
    };
    let same = |deployed: &Value, fitted: &Value| {
        let names = ["sample_ids", "values"];
        let other = names.iter().find(|name| deployed[**name] != fitted[**name]);
        other.map_or(Ok(()), |name| Err(format!("cold replay differs on {name}")))
    };
    if let Some(names) = case.get("prediction_names") {
        let blocks = unscored(&run.stores[0], names)?;
        if replay {
            same(&cold()?, &blocks[0])?;
        }
        return Ok(json!(blocks));
    }
    let outcome = model.outcome.as_ref().ok_or("missing training")?;
    if case.get("stack").is_some() {
        let Some(Fitted::Package(package)) = &model.fitted else {
            return Err("missing refit".into());
        };
        let record = json!({
            "package": {"effective_plan": package.effective_plan}, "training_outcome": **outcome,
        });
        return stack::project(&record, &json!({"outputs": [{"predictions": [cold()?]}]}));
    }
    let result = &outcome.outputs[0].predictions[0];
    if json!(result.target_names) != source["target_names"] {
        return Err("target identity or order changed".into());
    }
    if result.partition != dag_ml_core::PredictionPartition::Final {
        return Err("missing refit".into());
    }
    let fitted = json!({"sample_ids": result.sample_ids, "values": result.values});
    if replay {
        let deployed = cold()?;
        same(&deployed, &fitted)?;
        if deployed["target_names"] != source["target_names"] {
            return Err("cold replay differs on target_names".into());
        }
    }
    let oof = &outcome
        .oof_averages
        .first()
        .ok_or("missing OOF")?
        .predictions;
    let ids = oof.unit_ids.iter().map(|unit| json!(unit)["id"].take());
    let ids = ids.collect::<Vec<_>>();
    Ok(json!([fitted, {"sample_ids": ids, "values": oof.values}]))
}

/// The predictions of a model whose outputs, the `names`, have no score: the final fit, and then
/// the validation rows of its two folds.
fn unscored(store: &RunStore, names: &Value) -> Result<Vec<Value>, Box<dyn Error>> {
    let targets = store.samples.targets.iter().map(|target| &target.name);
    if json!(targets.collect::<Vec<_>>()) != *names {
        return Err("incorrect prediction names".into());
    }
    let mut blocks = Vec::new();
    for predictor in [Predictor::Refit, Predictor::Fold(0), Predictor::Fold(1)] {
        let mut own = store.evaluations.iter();
        let own = own.find(|own| own.predictor == predictor);
        let own = own.ok_or("expected two folds plus refit")?;
        let Kept::Here(predicted) = &own.predicted else {
            return Err("the run did not keep its predictions".into());
        };
        let ids = own.rows.iter();
        let ids = ids.map(|row| &store.samples.names[*row as usize]);
        blocks.push(json!({
            "sample_ids": ids.collect::<Vec<_>>(), "values": predicted.values,
        }));
    }
    if store.folds.len() != 2 || store.evaluations.len() != 3 {
        return Err("expected two folds plus refit".into());
    }
    Ok(blocks)
}

fn cell(operation: impl FnOnce() -> Output) -> Value {
    let start = std::time::Instant::now();
    let mut cell = match operation() {
        Ok(output) => json!({"status":"pass","output":output}),
        Err(e) => json!({"status":"fail","reason":e.to_string()}),
    };
    cell["elapsed_ns"] = json!(start.elapsed().as_nanos());
    cell
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::path::PathBuf::from(std::env::var("NIRS4ALL_METHODS_LIB")?);
    let runtime = nirs4all::methods::configure_methods_runtime_for_source(&path)?;
    if std::env::args().nth(1).as_deref() == Some("--manifest") {
        let mut manifest: Value = serde_json::from_str(&roles::manifest_json()?)?;
        let identity = runtime.identity()?;
        manifest["build"] = json!({"version":identity.version,"revision":identity.git_revision,"info":identity.build_info,"linkage":identity.linkage});
        println!("{manifest}");
        return Ok(());
    }
    let input: Value = serde_json::from_reader(std::io::stdin())?;
    // Host results are projected without executing a Rust Methods comparator.
    if std::env::args().nth(1).as_deref() == Some("--project") {
        if let Some(record) = input.get("stack") {
            println!("{}", stack::project(record, &input["replay"])?);
        } else {
            let mut rows = input;
            for row in rows.as_array_mut().ok_or("missing augmentation results")? {
                generated_ids(row)?;
            }
            println!("{rows}");
        }
        return Ok(());
    }
    if input["schema_version"] != 1 {
        return Err("unknown runner version".into());
    }
    let case = &input["request"];
    let cli = cell(|| {
        let fits: Vec<Direct> = serde_json::from_value(input["direct"].clone())?;
        let results = fits
            .into_iter()
            .map(|data| direct(case, data))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(json!(results))
    });
    let n4a = cell(|| {
        if case.get("numerical").is_some() {
            return numerical::sdk(case);
        }
        if let Some(operation) = case.get("operation") {
            let run = nirs4all::procedure_charts::run_procedure(
                &serde_json::from_value(case["source"].clone())?,
                &serde_json::from_value(operation.clone())?,
                "catalog:procedure",
            )?;
            let [result] = run.record.procedure_results.as_slice() else {
                return Err("expected one procedure".into());
            };
            return Ok(json!([{"sample_ids":result.sample_ids,"outputs":result.outputs}]));
        }
        recipe_run(case, input["replay"] == true, &path)
    });
    println!(
        "{}",
        json!({"schema_version":1,"fixture":input["fixture"],"cli":cli,"n4a":n4a})
    );
    Ok(())
}
