//! The steps of a recipe as Methods runs them, and what the training rows give to them.
use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};

use dag_ml_core::{ExternalDataPlanEnvelope, FoldId, SampleRelationSet, Shared, SplitFoldIndices};

/// One operator of a recipe, with the inputs of its fit beside its parameters.
#[derive(Clone, Debug, Default)]
pub struct MethodStep {
    pub method_id: String,
    pub role: String,
    pub params: BTreeMap<String, Value>,
    pub fit_inputs: BTreeMap<String, Value>,
    pub allow_training_rows_in_artifact: bool,
    pub augmentation_policy: Option<dag_ml_core::policy::AugmentationPolicy>,
}

/// The refusal of a fitted state with training rows that the user did not accept.
pub(crate) fn keeps_training_rows(method_id: &str) -> String {
    format!("{method_id} retains training rows; write `allow_training_rows_in_artifact: true` in its parameters to accept them in the model file")
}

impl MethodStep {
    pub fn bound_params(&self, targets: &[String]) -> Result<BTreeMap<String, Value>, String> {
        let mut params = self.controller_params()?;
        if matches!(self.role.as_str(), "regressor" | "classifier") {
            if let Some(name) = self
                .fit_inputs
                .get("y")
                .or_else(|| self.fit_inputs.get("labels"))
                .and_then(|v| v["target"].as_str())
            {
                let index = targets
                    .iter()
                    .position(|v| v == name)
                    .ok_or_else(|| format!("unknown target {name}"))?;
                if let Some(declared) = params.get("native_target_index") {
                    if *declared != index {
                        return Err("target identity and native_target_index disagree".into());
                    }
                } else if targets.len() > 1 {
                    params.insert("native_target_index".into(), json!(index));
                }
            }
        }
        Ok(params)
    }

    pub fn controller_params(&self) -> Result<BTreeMap<String, Value>, String> {
        let mut params = self.params.clone();
        if params.contains_key("method_id") || params.contains_key("unsafe_flags") {
            return Err(
                "method_id and unsafe_flags cannot be overridden by user parameters".into(),
            );
        }
        if !self.fit_inputs.is_empty()
            && params
                .insert(
                    super::METHODS_ESTIMATOR_FIT_INPUTS_PARAM.into(),
                    json!(self.fit_inputs),
                )
                .is_some()
        {
            return Err("duplicate fit input declarations".into());
        }
        if self.allow_training_rows_in_artifact {
            params.insert(
                "unsafe_flags".into(),
                json!(["allow_training_rows_in_artifact"]),
            );
        }
        params.insert("method_id".into(), json!(self.method_id));
        Ok(params)
    }

    /// Refuse a role, a target or a parameter that `method` does not take, and a required input
    /// that the step leaves out.
    pub fn admit(
        &self,
        method: &std::sync::Arc<super::N4mManifestMethod>,
        targets: &[String],
    ) -> Result<(), String> {
        if (self.role == "augmenter") != self.augmentation_policy.is_some() {
            return Err("only augmenters require an explicit augmentation_policy".into());
        }
        if !method.roles.iter().any(|role| role.as_str() == self.role) {
            return Err(format!(
                "unsupported role {} for {}",
                self.role, self.method_id
            ));
        }
        if method.capabilities.contains("retains_training_rows")
            && !self.allow_training_rows_in_artifact
        {
            return Err(keeps_training_rows(&self.method_id));
        }
        let mut params = self.bound_params(targets)?;
        let declared = super::FitDeclarations::parse(method, &params).map_err(|e| e.to_string())?;
        for target in [declared.y, declared.labels].into_iter().flatten() {
            if targets.iter().filter(|n| **n == target.target).count() != 1 {
                return Err(format!("unknown or ambiguous target {}", target.target));
            }
        }
        let carrier = params
            .remove(super::METHODS_ESTIMATOR_FIT_INPUTS_PARAM)
            .unwrap_or_default();
        for key in ["native_target_index", "method_id", "unsafe_flags"] {
            params.remove(key);
        }
        let resolved = method.resolve(&params).map_err(|e| e.to_string())?;
        for (key, usage) in &method.under(&resolved).inputs {
            if usage != "required" || key == "x" {
                continue;
            }
            let available = match key.as_str() {
                "y" | "labels" => !targets.is_empty(),
                "target_domain" => carrier
                    .get(key)
                    .or_else(|| carrier.get("X_target"))
                    .or_else(|| carrier.get("target_source"))
                    .or_else(|| carrier.get("target_partition"))
                    .is_some(),
                // The source gives its wavelengths; the fit refuses one without them.
                "axis" => true,
                // Those of the dataset; the split refuses rows without them.
                "groups" if self.role == "splitter" => true,
                _ => carrier.get(key).is_some(),
            };
            if !available {
                let how = match key.as_str() {
                    "target_domain" => {
                        ": give `target_source` or `target_partition` in its `fit_inputs`"
                    }
                    _ => "",
                };
                return Err(format!("{} requires fit input {key}{how}", self.method_id));
            }
        }
        Ok(())
    }

    fn fit_input_map(&self) -> Option<Value> {
        let inside = self.params.get(super::METHODS_ESTIMATOR_FIT_INPUTS_PARAM);
        match self.fit_inputs.is_empty() {
            true => inside.cloned(),
            false => Some(json!(self.fit_inputs)),
        }
    }
}

/// The source that the steps fit against, by its position in the record.
/// One pipeline reads one reference.
pub(crate) fn target_source(steps: &[MethodStep]) -> Result<Option<usize>, String> {
    let mut declared = BTreeSet::new();
    for fit_inputs in steps.iter().filter_map(MethodStep::fit_input_map) {
        if let Some(source) = fit_inputs.get("target_source") {
            declared.insert(
                source
                    .as_u64()
                    .filter(|source| *source < 2)
                    .ok_or("target_source must be 0 or 1")? as usize,
            );
        }
    }
    if declared.len() > 1 {
        return Err("every step of a pipeline must name the same target_source".into());
    }
    Ok(declared.pop_first())
}

/// Name the host operands that no step reads. A fit without
/// the caller's weights or groups looks like one that used them.
pub(crate) fn unused_operands(
    steps: &[MethodStep],
    supplied: &super::MethodsDatasetOperands,
) -> Result<Vec<String>, String> {
    use super::{AxisRef, Columns, FitDeclarations, RowOperand};
    fn column<T>(operand: &Option<RowOperand<T>>) -> Option<&str> {
        match operand {
            Some(RowOperand::Metadata(name)) => Some(name),
            _ => None,
        }
    }
    let mut used = BTreeSet::new();
    for fit_inputs in steps.iter().filter_map(MethodStep::fit_input_map) {
        let read: FitDeclarations =
            serde_json::from_value(fit_inputs).map_err(|e| e.to_string())?;
        for name in [
            column(&read.sample_weight),
            column(&read.groups),
            column(&read.fold_ids),
            column(&read.external_parameter),
        ]
        .into_iter()
        .flatten()
        {
            used.insert(format!("metadata.{name}"));
        }
        for name in [&read.target_domain, &read.target_partition]
            .into_iter()
            .flatten()
        {
            used.insert(format!("domains.{name}"));
        }
        if matches!(read.feature_groups, Some(Columns::Source { source: true })) {
            used.insert("feature_groups".into());
        }
        if matches!(read.axis, Some(AxisRef::Source { source: true, .. })) {
            used.insert("axis".into());
        }
    }
    Ok(supplied
        .metadata
        .keys()
        .map(|name| format!("metadata.{name}"))
        .chain(
            supplied
                .domains
                .keys()
                .map(|name| format!("domains.{name}")),
        )
        .chain((!supplied.feature_groups.is_empty()).then(|| "feature_groups".into()))
        .chain(supplied.axis.is_some().then(|| "axis".into()))
        .filter(|name| !used.contains(name))
        .collect())
}

/// IO-owned identities and declared folds for one selected training source.
///
/// The caller must supply the exact converted provider envelope and relations,
/// including any target-mask content identity. The caller retains IO task/role,
/// source and target-mask validation. Relation order is provider order;
/// target order is IO order. No feature or target buffers are carried here.
#[derive(Clone, Debug)]
pub struct TrainingFacts {
    pub envelope: ExternalDataPlanEnvelope,
    pub relations: Shared<SampleRelationSet>,
    pub feature_set_id: String,
    pub source_id: String,
    pub target_names: Vec<String>,
    /// The training classes of each target, when the data names them with text: the
    /// class number is the position in the list. An empty list keeps the numbers.
    pub class_labels: Vec<Vec<String>>,
    /// The training rows in the caller's order, from the first
    /// `input_sample_ids` audit; `None` uses relation order. Declared fold
    /// indices and result rows are numbered by it.
    pub input_sample_ids: Option<Vec<String>>,
    /// The places of the rows of each declared fold, in the order of IO.
    pub declared_folds: Vec<SplitFoldIndices>,
    /// One name per declared fold when the caller lists the folds. These folds
    /// may validate a row several times or never. Empty for IO-declared folds.
    pub declared_fold_ids: Vec<FoldId>,
}
