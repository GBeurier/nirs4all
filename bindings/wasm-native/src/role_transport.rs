//! Translate only the Methods binding surface exercised by Core controllers.
//! A JS object owns each native handle. No pointer crosses the two WASM heaps.
use super::{call, decode, matrix, Context, Matrix, MatrixRef, Transport};
use js_sys::{Array, BigInt64Array, Float64Array, Object, Reflect, Uint8Array};
use serde::Serialize;
use serde_json::Value;
use std::collections::BTreeMap;
use wasm_bindgen::prelude::*;

pub const CAP_TRANSFORM: u64 = 1;
pub const CAP_PREDICT: u64 = 2;
pub const CAP_PREDICT_PROBA: u64 = 4;
pub const CAP_DECISION_FUNCTION: u64 = 8;
pub const CAP_PREDICT_LABELS: u64 = 16;
pub const CAP_SELECTED_INDICES: u64 = 32;
pub const CAP_APPLY_MASK: u64 = 64;
pub const CAP_SERIALIZABLE: u64 = 128;
pub const CAP_AFFINE: u64 = 256;
pub const CAP_RETAINS_TRAINING_ROWS: u64 = 512;
pub fn manifest_json() -> Transport<String> {
    call("manifest", &[])?
        .as_string()
        .ok_or("missing manifest".into())
}

pub fn method_info(id: &str) -> Transport<crate::methods::N4mManifestMethod> {
    decode(call("methodInfo", &[id.into()])?)
}

pub enum ParamType {
    Int,
    Double,
    Enum,
    Bool,
    IntArray,
    DoubleArray,
}
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum ParamValue {
    Int(i64),
    Double(f64),
    Enum(String),
    Bool(bool),
    IntArray(Vec<i64>),
    DoubleArray(Vec<f64>),
}
/// The parameters, and the method that they are for.
#[derive(Default, Clone)]
pub struct Params(pub(super) BTreeMap<String, Value>, pub(super) String);
#[derive(serde::Deserialize)]
#[serde(tag = "form", content = "columns", rename_all = "snake_case")]
pub enum OutputColumns {
    Unknown,
    Exact(usize),
    AtMost(usize),
}
impl Params {
    pub fn new(_: &Context, id: &str) -> Transport<Self> {
        Ok(Self(BTreeMap::new(), id.into()))
    }
    pub fn output_columns(&self, _: &Context, columns: usize) -> Transport<OutputColumns> {
        let id = self.1.as_str().into();
        decode(call("outputColumns", &[id, self.text(), columns.into()])?)
    }
    pub fn set(&mut self, k: &str, v: &ParamValue) -> Transport<()> {
        self.0.insert(
            k.into(),
            serde_json::to_value(v).map_err(|e| e.to_string())?,
        );
        Ok(())
    }
    pub fn set_double(&mut self, key: &str, value: f64) -> Transport<()> {
        self.set(key, &ParamValue::Double(value))
    }
    pub fn set_int(&mut self, key: &str, value: i64) -> Transport<()> {
        self.set(key, &ParamValue::Int(value))
    }
    pub fn set_bool(&mut self, key: &str, value: bool) -> Transport<()> {
        self.set(key, &ParamValue::Bool(value))
    }
    fn text(&self) -> JsValue {
        serde_json::to_string(&self.0).unwrap().into()
    }
}
pub fn procedure_params(
    id: &str,
    values: &BTreeMap<String, Value>,
    draws: bool,
) -> Transport<Params> {
    let manifest =
        crate::methods::N4mManifest::from_json(&manifest_json()?).map_err(|e| e.to_string())?;
    let method = manifest
        .methods
        .iter()
        .find(|m| m.method_id == id && m.kind.as_deref() == Some("procedure"))
        .ok_or("expected procedure")?;
    method.resolve(values).map_err(|e| e.to_string())?;
    if draws && !method.uses("draws") {
        return Err("procedure does not accept recorded draws".into());
    }
    Ok(Params(values.clone(), id.into()))
}
pub struct FitInputs<'a>(pub MatrixRef<'a>, pub Object);
macro_rules! vector {
    ($field:ident,$key:literal,$ty:ty,$array:ident) => {
        pub fn $field(self, v: &[$ty]) -> Self {
            self.with($key, $array::from(v).into())
        }
    };
}
impl<'a> FitInputs<'a> {
    pub fn new(x: MatrixRef<'a>) -> Self {
        Self(x, Object::new())
    }
    fn with(self, key: &str, v: JsValue) -> Self {
        Reflect::set(&self.1, &key.into(), &v).unwrap();
        self
    }
    pub fn y(self, y: MatrixRef) -> Self {
        self.with("y", y.into())
    }
    pub fn x_target(self, x: MatrixRef) -> Self {
        self.with("XTarget", x.into())
    }
    pub fn draws(self, v: &[&[f64]]) -> Self {
        self.with(
            "draws",
            v.iter()
                .map(|r| Float64Array::from(*r))
                .collect::<Array>()
                .into(),
        )
    }
    vector!(groups, "groups", i64, BigInt64Array);
    vector!(labels, "labels", i64, BigInt64Array);
    vector!(blocks, "blocks", i64, BigInt64Array);
    vector!(feature_groups, "featureGroups", i64, BigInt64Array);
    vector!(fold_ids, "foldIds", i64, BigInt64Array);
    vector!(sample_weight, "sampleWeight", f64, Float64Array);
    vector!(external_parameter, "externalParameter", f64, Float64Array);
    vector!(axis, "axis", f64, Float64Array);
}

pub struct Estimator(pub(super) JsValue);
impl Drop for Estimator {
    fn drop(&mut self) {
        let _ = call("dispose", std::slice::from_ref(&self.0));
    }
}
impl Estimator {
    pub fn new(_: &Context, id: &str, p: Option<&Params>) -> Transport<Self> {
        let params = p.cloned().unwrap_or_default();
        Ok(Self(call("create", &[id.into(), params.text()])?))
    }
    pub fn from_n4me(_: &Context, payload: &[u8]) -> Transport<Self> {
        Ok(Self(call("import", &[Uint8Array::from(payload).into()])?))
    }
    pub fn to_n4me(&self, _: &Context, allow: bool) -> Transport<Vec<u8>> {
        Ok(Uint8Array::new(&call("export", &[self.0.clone(), allow.into()])?).to_vec())
    }
    pub fn capabilities(&self) -> Transport<u64> {
        decode(call("capabilities", std::slice::from_ref(&self.0))?)
    }
    pub fn method_id(&self) -> Transport<String> {
        call("id", std::slice::from_ref(&self.0))?
            .as_string()
            .ok_or("missing method id".into())
    }
    pub fn params(&self, _: &Context) -> Transport<Params> {
        let params = decode(call("fittedParams", std::slice::from_ref(&self.0))?)?;
        Ok(Params(params, self.method_id()?))
    }
    pub fn importance(
        &self,
        _: &Context,
        x: MatrixRef,
        kind: super::explain::Importance,
        output: usize,
    ) -> Transport<Vec<f64>> {
        let args = [self.0.clone(), x.into(), kind.name().into(), output.into()];
        Ok(js_sys::Float64Array::new(&call("modelImportance", &args)?).to_vec())
    }
    pub fn check(&self, id: &str, params: &[(String, ParamValue)]) -> Transport<()> {
        call(
            "check",
            &[
                self.0.clone(),
                id.into(),
                serde_json::to_string(params)
                    .map_err(|e| e.to_string())?
                    .into(),
            ],
        )?;
        Ok(())
    }
    pub fn fit(&mut self, _: &Context, inputs: &FitInputs) -> Transport<()> {
        call(
            "fit",
            &[self.0.clone(), inputs.0.into(), inputs.1.clone().into()],
        )?;
        Ok(())
    }
    pub fn selected_indices(&self) -> Transport<Vec<i64>> {
        decode(call("indices", std::slice::from_ref(&self.0))?)
    }
    pub fn classes(&self) -> Transport<Vec<i64>> {
        decode(call("classes", std::slice::from_ref(&self.0))?)
    }
    pub fn fit_result(&self) -> Transport<Option<MethodResult>> {
        let entries = call("fitResult", std::slice::from_ref(&self.0))?;
        Ok((!entries.is_null()).then_some(MethodResult(entries)))
    }
    pub fn apply_mask(
        &self,
        _: &Context,
        x: MatrixRef,
        y: Option<MatrixRef>,
    ) -> Transport<Vec<bool>> {
        decode(call(
            "mask",
            &[
                self.0.clone(),
                x.into(),
                y.map(Into::into).unwrap_or(JsValue::UNDEFINED),
            ],
        )?)
    }
    pub fn transform(&self, _: &Context, x: MatrixRef) -> Transport<Matrix> {
        matrix(call("transform", &[self.0.clone(), x.into()])?)
    }
    pub fn inverse_transform(&self, _: &Context, x: MatrixRef) -> Transport<Matrix> {
        matrix(call("inverse", &[self.0.clone(), x.into()])?)
    }
    pub fn predict(&self, _: &Context, x: MatrixRef) -> Transport<Matrix> {
        matrix(call("predict", &[self.0.clone(), x.into()])?)
    }
    pub fn predict_proba(&self, _: &Context, x: MatrixRef) -> Transport<Matrix> {
        matrix(call("probabilities", &[self.0.clone(), x.into()])?)
    }
    pub fn predict_labels(&self, _: &Context, x: MatrixRef) -> Transport<Vec<i64>> {
        decode(call("labels", &[self.0.clone(), x.into()])?)
    }
}
pub struct RolePipeline {
    model: JsValue,
    recipe: JsValue,
    features: JsValue,
}

fn feature_names(names: Option<&[&str]>) -> JsValue {
    match names {
        Some(names) => names
            .iter()
            .map(|name| JsValue::from_str(name))
            .collect::<Array>()
            .into(),
        None => JsValue::UNDEFINED,
    }
}

impl Drop for RolePipeline {
    fn drop(&mut self) {
        let _ = call("dispose", std::slice::from_ref(&self.model));
    }
}
impl RolePipeline {
    pub fn new(_: &Context, steps: &[(&str, Option<&Params>)]) -> Transport<Self> {
        let steps: Vec<_> = steps.iter().map(|(id, params)| {
            serde_json::json!({"methodId":id,"params":params.cloned().unwrap_or_default().0})
        }).collect();
        let recipe = JsValue::from(serde_json::to_string(&steps).map_err(|e| e.to_string())?);
        // Methods validates the complete declaration even for admission-only calls.
        let model = call("rolePipeline", std::slice::from_ref(&recipe))?;
        Ok(Self {
            model,
            recipe,
            features: JsValue::UNDEFINED,
        })
    }
    pub fn set_feature_names(&mut self, _: &Context, names: &[&str]) -> Transport<()> {
        self.features = feature_names(Some(names));
        Ok(())
    }
    pub fn fit(&mut self, _: &Context, i: &FitInputs) -> Transport<()> {
        call(
            "roleFit",
            &[
                self.model.clone(),
                i.0.into(),
                i.1.clone().into(),
                self.features.clone(),
            ],
        )?;
        Ok(())
    }
    pub fn export_states(&self, _: &Context, allow: bool) -> Transport<Vec<Vec<u8>>> {
        let states = call("roleExport", &[self.model.clone(), allow.into()])?
            .dyn_into::<Array>()
            .map_err(|_| "expected Methods pipeline states")?;
        states
            .iter()
            .map(|state| {
                state
                    .dyn_into::<Uint8Array>()
                    .map(|bytes| bytes.to_vec())
                    .map_err(|_| "expected Methods state bytes".into())
            })
            .collect()
    }
    pub fn import_states(&mut self, _: &Context, states: &[&[u8]]) -> Transport<()> {
        // Only stateful steps emit bytes. Methods owns the step-to-state mapping.
        let states = states
            .iter()
            .map(|state| Uint8Array::from(*state))
            .collect::<Array>();
        let model = call(
            "roleImport",
            &[self.recipe.clone(), states.into(), self.features.clone()],
        )?;
        let old = std::mem::replace(&mut self.model, model);
        call("dispose", &[old]).map(|_| ())
    }
    pub fn predict(&self, _: &Context, x: MatrixRef, names: Option<&[&str]>) -> Transport<Matrix> {
        matrix(call(
            "rolePredict",
            &[self.model.clone(), x.into(), feature_names(names)],
        )?)
    }
    pub fn predict_labels(
        &self,
        _: &Context,
        x: MatrixRef,
        names: Option<&[&str]>,
    ) -> Transport<Vec<i64>> {
        decode(call(
            "roleLabels",
            &[self.model.clone(), x.into(), feature_names(names)],
        )?)
    }
    pub fn classes(&self) -> Transport<Vec<i64>> {
        decode(call("classes", std::slice::from_ref(&self.model))?)
    }
    pub fn input_affine_coefficients(&self, _: &Context) -> Transport<(Matrix, Vec<f64>)> {
        let form: Array =
            call("inputAffineCoefficients", std::slice::from_ref(&self.model))?.unchecked_into();
        Ok((
            matrix(form.get(0))?,
            Float64Array::new(&form.get(1)).to_vec(),
        ))
    }
    pub fn transform_with_inputs(
        &self,
        _: &Context,
        i: &FitInputs,
        names: Option<&[&str]>,
    ) -> Transport<Matrix> {
        matrix(call(
            "rowTransform",
            &[
                self.model.clone(),
                i.0.into(),
                i.1.clone().into(),
                feature_names(names),
            ],
        )?)
    }
}
#[derive(serde::Deserialize)]
pub struct Fold {
    pub train: Vec<i64>,
    pub test: Vec<i64>,
}
pub struct MethodResult(pub JsValue);
impl MethodResult {
    pub fn fit_entries(
        &self,
        keep: impl Fn(&str) -> bool,
    ) -> Transport<serde_json::Map<String, Value>> {
        let entries = Array::new();
        for entry in Array::from(&self.0) {
            let name = Reflect::get(&entry, &"name".into()).map_err(super::exception)?;
            if name.as_string().is_some_and(|s| keep(&s)) {
                entries.push(&entry);
            }
        }
        decode(call("fitEntries", &[entries.into()])?)
    }

    pub fn double_matrix(&self, key: &str) -> Transport<Matrix> {
        matrix(call("entry", &[self.0.clone(), key.into()])?)
    }
    pub fn scalar(&self, key: &str) -> Transport<f64> {
        let value = call("entry", &[self.0.clone(), key.into()])?;
        value
            .as_f64()
            .ok_or_else(|| format!("the Methods result {key} is not one number"))
    }
    pub fn int64_vector(&self, key: &str) -> Transport<Vec<i64>> {
        Ok(BigInt64Array::new(&call("entry", &[self.0.clone(), key.into()])?).to_vec())
    }
    pub fn folds(&self) -> Transport<Vec<Fold>> {
        decode(self.0.clone())
    }
}
pub fn run_procedure(
    _: &Context,
    id: &str,
    p: Option<&Params>,
    i: &FitInputs,
) -> Transport<MethodResult> {
    call(
        "procedure",
        &[
            id.into(),
            p.cloned().unwrap_or_default().text(),
            i.0.into(),
            i.1.clone().into(),
        ],
    )
    .map(MethodResult)
}
