//! The short names `n4m.<Name>` of a DSL recipe, for every language.

use super::portable_dsl::{method, refuse, selector, terminal_fit_inputs, SPARSE_PLS_DA};
use dag_ml_core::{for_each_named_operator, Result};
use serde_json::{json, Map, Value};

const AT: &str = "$.pipeline";

/// Write `n4m:<method id>` in place of each short name of an operator in a recipe. The names are
/// those of [`method`], and the others of the recipes of 1.10.
pub(crate) fn write_method_ids(recipe: &mut Value) -> Result<()> {
    for_each_named_operator(recipe, &mut write_method_id)
}

fn write_method_id(named: &mut Value) -> Result<()> {
    // The groups of the bands are a parameter of the short name and an input of the method.
    if let Some(Value::Object(inputs)) = terminal_fit_inputs(named, AT)? {
        let given = &mut named["fit_inputs"];
        if given.is_null() {
            *given = json!({});
        }
        if let Value::Object(given) = given {
            given.extend(inputs);
        }
    }
    match named {
        Value::String(name) if is_short(name) => {
            let mut params = Map::new();
            let id = method_id(name, &mut params)?;
            *named = match params.is_empty() {
                true => json!(id),
                false => json!({"class": id, "params": params}),
            };
        }
        Value::Object(fields) => {
            let name = fields.get("class").and_then(Value::as_str);
            if let Some(name) = name.filter(|name| is_short(name)).map(str::to_owned) {
                let params = fields.entry("params").or_insert_with(|| json!({}));
                if let Value::Object(params) = params {
                    let id = method_id(&name, params)?;
                    fields.insert("class".into(), json!(id));
                }
            }
        }
        _ => {}
    }
    Ok(())
}

fn is_short(name: &str) -> bool {
    let name = name.strip_prefix("n4m.");
    name.is_some_and(|name| !name.contains('.'))
}

/// The method of a short name, as `n4m:<method id>`. Its parameters become those of the method.
fn method_id(name: &str, params: &mut Map<String, Value>) -> Result<String> {
    let id = match name {
        "n4m.Selector" => return Ok(format!("n4m:{}", selector(params, AT)?)),
        "n4m.VSN" if params.contains_key("eps") => "preprocessing.scatter.correlation_weighted_snv",
        "n4m.VSN" if params.contains_key("compat") => "preprocessing.scatter.vsn",
        "n4m.VSN" => {
            return Err(refuse(
                AT,
                "`n4m.VSN` named two methods: write `n4m:preprocessing.scatter.vsn` or \
                 `n4m:preprocessing.scatter.correlation_weighted_snv`",
            ))
        }
        "n4m.KennardStone" => "splitters.kennard_stone",
        "n4m.SPXY" => "splitters.spxy",
        "n4m.SparsePLSDA" => SPARSE_PLS_DA,
        "n4m.AomChainScores" => "aom_pop.aom_chain_scores",
        "n4m.LinearRidgeGrid" => "aom_pop.linear_ridge_grid",
        "n4m.ComponentwiseBoosting" => "models.ensembles.componentwise_boosting",
        "n4m.MBPLSStandardizedSIMPLS" => "models.multiblock.mb_pls_standardized_simpls",
        "n4m.KernelRosipalTrejo" => "models.pls.kernel_rosipal_trejo",
        "n4m.AxisUnitConversion" => "preprocessing.resampling.axis_unit_conversion",
        "n4m.FromKubelkaMunk" => "preprocessing.signal_conversion.from_kubelka_munk",
        "n4m.ReflectanceFromReferences" => {
            "preprocessing.signal_conversion.reflectance_from_references"
        }
        "n4m.SpliceCorrection" => "preprocessing.signal_conversion.splice_correction",
        "n4m.EnplsFs" => "selection.enpls_fs",
        "n4m.IntervalSelect" => "selection.interval_select",
        "n4m.SwpaPLS" => "selection.swpa_pls",
        _ => method(name).ok_or_else(|| {
            let library = "is no name of an operator of Methods: write `n4m:<method id>`";
            refuse(AT, format!("`{name}` {library}"))
        })?,
    };
    // This name stands for the Ridge of scikit-learn, which keeps the scale of the bands.
    if name == "n4m.Ridge" {
        params.entry("scale_x").or_insert(json!(false));
    }
    Ok(format!("n4m:{id}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_name_is_an_operator_and_the_same_text_a_value() {
        let written = |recipe: Value| {
            let mut recipe = recipe;
            write_method_ids(&mut recipe).unwrap();
            recipe
        };
        let text = "n4m.SNV";
        let snv = "n4m:preprocessing.scatter.snv";
        let recipe = |step: &str| {
            json!([
                step, {"_or_": [step, {"class": step, "params": {"with_std": true}}]},
                {"split": "n4m:splitters.kfold", "group_by": text},
                {"model": {"class": "python:mine.Model", "params": {"lab": text}},
                 "train_params": {"lab": text},
                 "finetune_params": {"model_params": {"lab": [text, "n4m.Unknown"], "first": [{"class": step}]},
                                     "force_params": {"lab": text}}}
            ])
        };
        let mut found = written(recipe(text));
        // An operator with parameters has an object for them.
        let first = &mut found[3]["finetune_params"]["model_params"]["first"][0];
        assert_eq!(first["params"].take(), json!({}));
        first.as_object_mut().unwrap().remove("params");
        assert_eq!(found, recipe(snv));
        assert!(write_method_ids(&mut json!(["n4m.Unknown"])).is_err());
    }
}
