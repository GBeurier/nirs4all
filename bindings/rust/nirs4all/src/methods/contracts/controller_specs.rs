//! Controller specs derived from the native `nirs4all-methods` manifest.
//!
//! libn4m publishes every catalog method with its generic roles (ABI 2.13
//! `n4m_method_manifest_json`). This module turns that manifest into one
//! [`HostControllerSpec`] per executable role: the role fixes the node kind,
//! and a single operator selector lists the `n4m:<method_id>` references of
//! every method holding that role. A multi-role method (e.g. a PLS that is
//! both a transformer and a regressor) is listed by one controller per role;
//! the planner picks between them by the node kind the DSL position lowered
//! to, never by the operator alone.

use std::collections::{BTreeMap, BTreeSet};

use serde::Deserialize;
use std::sync::Arc;

use dag_ml_core::controller::{ControllerCapability, OperatorSelector, RngPolicy};
use dag_ml_core::controller_adapter::{manifest_kind_template, HostControllerSpec};
use dag_ml_core::error::{DagMlError, Result};
use dag_ml_core::graph::{NodeKind, PortCardinality, PortKind, PortSpec};
use dag_ml_core::terminal_procedure::{
    is_portable_procedure_id, is_procedure_routable_role, ProcedureRoleUsage,
};

/// Operator reference prefix naming one native method: `n4m:<method_id>`.
pub const N4M_OPERATOR_REF_PREFIX: &str = "n4m:";
/// The reference of a method: a host operator has its language in its id.
fn operator_ref(method_id: &str) -> String {
    match method_id.contains(':') {
        true => method_id.into(),
        false => format!("{N4M_OPERATOR_REF_PREFIX}{method_id}"),
    }
}
/// Reserved, fingerprinted operand declarations, separate from numerical parameters.
pub const METHODS_ESTIMATOR_FIT_INPUTS_PARAM: &str = "fit_inputs_v1";
/// Data-only native feature join; available to pure compilation as well.
pub const METHODS_FEATURE_JOIN_CONTROLLER: &str = "controller:n4m.feature_join";

pub use dag_ml_core::estimator_role::EstimatorRole as N4mRole;

/// Stable controller id serving every method of this role.
pub fn n4m_controller_id(role: N4mRole) -> Option<&'static str> {
    match role {
        N4mRole::Transformer => Some("controller:n4m.transformer"),
        N4mRole::Selector => Some("controller:n4m.selector"),
        N4mRole::Regressor => Some("controller:n4m.regressor"),
        N4mRole::Classifier => Some("controller:n4m.classifier"),
        N4mRole::SampleFilter => Some("controller:n4m.sample_filter"),
        N4mRole::Splitter => Some("controller:n4m.splitter"),
        N4mRole::Augmenter => Some("controller:n4m.augmenter"),
        N4mRole::Generic => None,
    }
}

/// Controllers of a sample filter in a `tag` step, which marks rows and removes
/// none. [`N4mManifestMethod::tag_controller_id`] gives the one of a filter.
pub const N4M_TAG_CONTROLLERS: [&str; 3] = [
    "controller:n4m.row_tag",
    "controller:n4m.row_tag_with_y",
    "controller:n4m.row_tag_unstored",
];

/// Controller of a step on the target: a transformer with an exact inverse. The
/// model after it fits and stores the transformer.
pub const N4M_TARGET_CONTROLLER: &str = "controller:n4m.target_transformer";

pub fn n4m_role_from_controller_id(controller_id: &str) -> Option<N4mRole> {
    N4M_GRAPH_ROLES
        .into_iter()
        .find(|role| n4m_controller_id(*role) == Some(controller_id))
        .or_else(|| {
            N4M_TAG_CONTROLLERS
                .contains(&controller_id)
                .then_some(N4mRole::SampleFilter)
        })
}

/// Roles that lower to a graph node, in controller derivation order.
pub const N4M_GRAPH_ROLES: [N4mRole; 7] = [
    N4mRole::Transformer,
    N4mRole::Selector,
    N4mRole::Regressor,
    N4mRole::Classifier,
    N4mRole::SampleFilter,
    N4mRole::Splitter,
    N4mRole::Augmenter,
];

/// Stateful graph roles. Splitters execute during PLAN via `invoke_split`;
/// train-only augmenters are registered separately with the same feature store.
pub const METHODS_ESTIMATOR_EXECUTABLE_ROLES: [N4mRole; 5] = [
    N4mRole::Transformer,
    N4mRole::Selector,
    N4mRole::Regressor,
    N4mRole::Classifier,
    N4mRole::SampleFilter,
];

/// The subset of the native manifest that controller derivation reads.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct N4mManifest {
    pub abi: String,
    pub methods: Vec<N4mManifestMethod>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct N4mManifestMethod {
    pub method_id: String,
    pub roles: Vec<N4mRole>,
    #[serde(default)]
    pub node_kinds: Vec<NodeKind>,
    #[serde(default)]
    pub capabilities: BTreeSet<String>,
    /// What a fit leaves in the state. Empty or `width`: nothing of the rows.
    #[serde(default)]
    pub state_format: String,
    /// Entries of the fit result that describe what this method chose.
    #[serde(default)]
    pub selection_outputs: Vec<String>,
    #[serde(default)]
    pub required_when: Vec<InputCondition>,
    #[serde(default)]
    pub params: Vec<NativeParam>,
    /// `estimator` or `procedure`; absent in manifests before ABI 2.26.
    #[serde(default)]
    pub kind: Option<String>,
    /// Usage (`none`, `optional`, `required`) of each fit input other than X.
    #[serde(default)]
    pub inputs: BTreeMap<String, String>,
    /// Library of an operator of a host, with its version. Absent for a method of Methods.
    #[serde(default)]
    pub library: Option<String>,
    /// A digest of the code of an operator that is in no library.
    #[serde(default)]
    pub code: Option<String>,
}

/// `input` is required when `parameter` takes one of `values` (enum labels,
/// booleans or integers, as the manifest writes them).
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct InputCondition {
    pub input: String,
    pub parameter: String,
    pub values: Vec<serde_json::Value>,
}

#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct NativeParam {
    pub name: String,
    #[serde(default)]
    pub required: bool,
    #[serde(rename = "type")]
    pub param_type: String,
    #[serde(default)]
    pub choices: Vec<String>,
    #[serde(default)]
    pub default: Option<serde_json::Value>,
}

impl N4mManifestMethod {
    /// What wrote a state of this operator: its library, and the digest of the code of the user.
    pub(crate) fn writer(&self) -> Option<String> {
        let code = self.code.iter().map(|code| format!("own code {code}"));
        let parts = Vec::from_iter(self.library.iter().cloned().chain(code));
        (!parts.is_empty()).then(|| parts.join(", "))
    }

    pub(crate) fn check_domain_mode(
        &self,
        params: &BTreeMap<String, serde_json::Value>,
        paired: bool,
    ) -> Result<()> {
        if params
            .get("paired")
            .or_else(|| self.param("paired").and_then(|p| p.default.as_ref()))
            .is_some_and(|p| p.as_bool() != Some(paired))
        {
            return Err(dag_ml_core::DagMlError::RuntimeValidation(
                "domain role conflicts with paired parameter".into(),
            ));
        }
        Ok(())
    }

    /// This method under one node's parameters: each `required_when` input
    /// whose parameter (or, when unset, its declared default) takes a listed
    /// value becomes required, so every input check sees it before routing.
    pub fn under(self: &Arc<Self>, values: &BTreeMap<String, serde_json::Value>) -> Arc<Self> {
        let raised = self
            .required_when
            .iter()
            .filter(|condition| {
                values
                    .get(&condition.parameter)
                    .or_else(|| {
                        self.param(&condition.parameter)
                            .and_then(|param| param.default.as_ref())
                    })
                    .is_some_and(|value| condition.values.contains(value))
            })
            .map(|condition| condition.input.clone())
            .collect::<Vec<_>>();
        if raised.is_empty() {
            return Arc::clone(self);
        }
        let mut method = (**self).clone();
        for input in raised {
            method.inputs.insert(input, "required".into());
        }
        Arc::new(method)
    }

    /// Whether a fit keeps something of the rows: a step that does not is the same after any fit.
    pub fn learns_rows(&self) -> bool {
        !["", "width"].contains(&self.state_format.as_str())
            && !self.capabilities.contains("stateless")
    }

    /// Whether fitting reads the named input (`y`, `labels`, ...).
    pub fn uses(&self, input: &str) -> bool {
        self.inputs
            .get(input)
            .is_some_and(|requirement| requirement != "none")
    }

    /// Whether predictions of its output can come back to the unit of its input.
    pub fn transforms_targets(&self) -> bool {
        self.roles.contains(&N4mRole::Transformer)
            && self.capabilities.contains("inverse_transform")
    }

    /// Whether it gives a target with each row that it makes, as a mix of two rows. A
    /// transformer can learn from the target, and never gives one. The operator of a host
    /// changes the features only.
    pub fn makes_targets(&self) -> bool {
        self.kind.as_deref() == Some("procedure")
            && self.roles.contains(&N4mRole::Augmenter)
            && self.uses("y")
    }

    /// Whether an augmentation can make copies of rows with it: an augmenter, or a transformer
    /// that learns from the spectra alone.
    pub fn augments(&self) -> bool {
        let needs_y = self
            .inputs
            .get("y")
            .is_some_and(|usage| usage == "required");
        self.roles.contains(&N4mRole::Augmenter)
            || (self.roles.contains(&N4mRole::Transformer) && !needs_y)
    }

    /// The `tag` controller of this filter. Only the first one can mark new rows:
    /// from X alone, with a stored state.
    pub fn tag_controller_id(&self) -> &'static str {
        let needs_y = self
            .inputs
            .get("y")
            .is_some_and(|usage| usage == "required");
        let [marks_new_rows, with_y, unstored] = N4M_TAG_CONTROLLERS;
        match needs_y {
            true => with_y,
            // A host keeps the fitted filter, and gives its mask from X alone.
            false if self.capabilities.contains("serializable") || self.method_id.contains(':') => {
                marks_new_rows
            }
            false => unstored,
        }
    }

    pub fn param(&self, name: &str) -> Option<&NativeParam> {
        self.params.iter().find(|param| param.name == name)
    }

    /// Write each declared numeric parameter in its owner-declared JSON type.
    ///
    /// TCV1 fingerprints distinguish `4` from `4.0`, while hosts disagree on
    /// how they write a whole double (R jsonlite and JavaScript emit `4`). A
    /// `double` value therefore becomes a binary64 number and an exactly
    /// integral `int` value an integer, so request identity follows the
    /// Methods parameter type rather than the host encoder. Integers are never
    /// routed through binary64. Other keys and ill-typed values are left for
    /// [`Self::resolve`] to accept or refuse.
    pub fn typed_params(
        &self,
        values: &BTreeMap<String, serde_json::Value>,
    ) -> BTreeMap<String, serde_json::Value> {
        use serde_json::Value;
        let double = |v: &Value| match v.as_f64() {
            Some(x) if v.is_number() => Value::from(x),
            _ => v.clone(),
        };
        let int = |v: &Value| match v.as_f64() {
            Some(x)
                if !v.is_i64() && !v.is_u64() && x.fract() == 0. && x.abs() <= 2f64.powi(53) =>
            {
                Value::from(x as i64)
            }
            _ => v.clone(),
        };
        let each = |v: &Value, f: &dyn Fn(&Value) -> Value| match v {
            Value::Array(items) => Value::Array(items.iter().map(f).collect()),
            _ => v.clone(),
        };
        values
            .iter()
            .map(|(key, value)| {
                let typed = match self.param(key).map(|p| p.param_type.as_str()) {
                    Some("double") => double(value),
                    Some("int") => int(value),
                    Some("double_array") => each(value, &double),
                    Some("int_array") => each(value, &int),
                    _ => value.clone(),
                };
                (key.clone(), typed)
            })
            .collect()
    }

    /// Whether `value` is the default of the parameter `name`, in the type of the parameter.
    pub(crate) fn is_default(&self, name: &str, value: &serde_json::Value) -> bool {
        let typed =
            |value: &serde_json::Value| self.typed_params(&[(name.into(), value.clone())].into());
        let default = self.param(name).and_then(|param| param.default.as_ref());
        default.is_some_and(|default| typed(default) == typed(value))
    }

    /// Bind defaults for admission without materializing omitted optional values
    /// into the recipe, or converting integer seeds through floating point.
    pub fn resolve(
        &self,
        values: &BTreeMap<String, serde_json::Value>,
    ) -> Result<BTreeMap<String, serde_json::Value>> {
        let invalid = |text: String| {
            DagMlError::ControllerValidation(format!("`{}`: {text}", self.method_id))
        };
        let expected = |p: &NativeParam| match p.param_type.as_str() {
            "bool" => "true or false".to_string(),
            "enum" => format!("one of {}", p.choices.join(", ")),
            "int" => "a whole number".to_string(),
            "double" => "a number".to_string(),
            "int_array" => "a list of whole numbers".to_string(),
            _ => "a list of numbers".to_string(),
        };
        if self.kind.as_deref() == Some(crate::methods::host::HOST_METHOD_KIND) {
            // The library of the host checks its own parameters.
            return Ok(values.clone());
        }
        let mut resolved = BTreeMap::new();
        for p in &self.params {
            if let Some(value) = values.get(&p.name).or(p.default.as_ref()) {
                if values.contains_key(&p.name) {
                    let integer = |v: &serde_json::Value| {
                        v.as_i64().is_some()
                            || v.as_f64()
                                .is_some_and(|x| x.fract() == 0. && x.abs() <= 2f64.powi(53))
                    };
                    let valid = match p.param_type.as_str() {
                        "bool" => value.is_boolean(),
                        "enum" => value
                            .as_str()
                            .is_some_and(|s| p.choices.iter().any(|label| label == s)),
                        "int" => integer(value),
                        "double" => value.is_number(),
                        "int_array" => value.as_array().is_some_and(|a| a.iter().all(integer)),
                        "double_array" => value
                            .as_array()
                            .is_some_and(|a| a.iter().all(serde_json::Value::is_number)),
                        _ => false,
                    };
                    if !valid {
                        let expected = expected(p);
                        return Err(invalid(format!(
                            "parameter `{}` must be {expected}",
                            p.name
                        )));
                    }
                }
                resolved.insert(p.name.clone(), value.clone());
            } else if p.required {
                let expected = expected(p);
                return Err(invalid(format!(
                    "write the parameter `{}`: {expected}",
                    p.name
                )));
            }
        }
        if let Some(name) = values.keys().find(|k| self.param(k).is_none()) {
            let known = self.params.iter().map(|p| p.name.as_str());
            let known = known.collect::<Vec<_>>().join(", ");
            return Err(invalid(format!("no parameter `{name}`; it has: {known}")));
        }
        Ok(resolved)
    }
}

impl N4mManifest {
    pub fn from_json(manifest_json: &str) -> Result<Self> {
        let manifest: Self = serde_json::from_str(manifest_json).map_err(|error| {
            DagMlError::ControllerValidation(format!("invalid n4m method manifest: {error}"))
        })?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Rejects an empty ABI, duplicate or blank ids, role-less methods and any
    /// method whose declared node kinds differ from the kinds its roles lower
    /// to, so a manifest drift can never silently re-route a method.
    pub fn validate(&self) -> Result<()> {
        let invalid = |reason: String| {
            Err(DagMlError::ControllerValidation(format!(
                "invalid n4m method manifest: {reason}"
            )))
        };
        if self.abi.trim().is_empty() {
            return invalid("empty abi".to_string());
        }
        let mut seen = BTreeSet::new();
        for method in &self.methods {
            if method.method_id.trim().is_empty() || method.method_id != method.method_id.trim() {
                return invalid(format!("blank method id {:?}", method.method_id));
            }
            if !seen.insert(method.method_id.as_str()) {
                return invalid(format!("duplicate method `{}`", method.method_id));
            }
            if method.roles.is_empty() {
                return invalid(format!("method `{}` has no role", method.method_id));
            }
            let mut expected = Vec::new();
            for kind in method.roles.iter().filter_map(|role| role.node_kind()) {
                if !expected.contains(&kind) {
                    expected.push(kind);
                }
            }
            let declared = &method.node_kinds;
            if declared.len() != expected.len()
                || !expected.iter().all(|kind| declared.contains(kind))
            {
                return invalid(format!(
                    "method `{}` declares node kinds {:?} but its roles {:?} lower to {:?}",
                    method.method_id, declared, method.roles, expected
                ));
            }
        }
        Ok(())
    }

    /// Method ids holding `role`, in manifest order.
    pub fn method_ids(&self, role: N4mRole) -> impl Iterator<Item = &str> {
        self.methods
            .iter()
            .filter(move |method| method.roles.contains(&role))
            .map(|method| method.method_id.as_str())
    }
}

/// Derive one [`HostControllerSpec`] per graph role present in the n4m
/// manifest JSON. Roles without a method are omitted; generic procedures have
/// no node kind and never get a controller.
pub fn n4m_host_controller_specs(manifest_json: &str) -> Result<Vec<HostControllerSpec>> {
    N4mManifest::from_json(manifest_json)?.host_controller_specs()
}
impl N4mManifest {
    pub fn host_controller_specs(&self) -> Result<Vec<HostControllerSpec>> {
        let manifest = self;
        let version = format!("n4m-abi-{}", manifest.abi);
        let mut specs = Vec::new();
        let mut claimed = BTreeMap::<&str, Vec<(NodeKind, N4mRole)>>::new();
        for role in N4M_GRAPH_ROLES {
            let (Some(kind), Some(controller_id)) = (role.node_kind(), n4m_controller_id(role))
            else {
                continue;
            };
            let method_ids = match role {
                N4mRole::Augmenter => {
                    let methods = manifest.methods.iter().filter(|method| method.augments());
                    methods.map(|method| method.method_id.as_str()).collect()
                }
                role => manifest.method_ids(role).collect::<Vec<_>>(),
            };
            if method_ids.is_empty() {
                continue;
            }
            for method_id in &method_ids {
                let claims = claimed.entry(method_id).or_default();
                if let Some((_, other)) = claims
                    .iter()
                    .find(|(claimed_kind, _)| *claimed_kind == kind)
                {
                    return Err(DagMlError::ControllerValidation(format!(
                    "n4m method `{method_id}` is both {} and {}, which lower to the same node kind {kind:?}",
                    other.as_str(),
                    role.as_str()
                )));
                }
                claims.push((kind.clone(), role));
            }
            let mut spec = HostControllerSpec::new(controller_id, version.clone(), kind.clone());
            spec.rng_policy = RngPolicy::ExternallyDeterministic;
            spec.operator_selectors = vec![OperatorSelector {
                refs: method_ids
                    .iter()
                    .map(|method_id| operator_ref(method_id))
                    .collect(),
                ..OperatorSelector::default()
            }];
            if matches!(role, N4mRole::Transformer | N4mRole::Selector) {
                // A fitted transform is replayed from its exported N4ME state.
                spec.added_capabilities = BTreeSet::from([
                    ControllerCapability::Stateful,
                    ControllerCapability::EmitsArtifacts,
                ]);
                let mut outputs = manifest_kind_template(&kind).output_ports;
                outputs.push(PortSpec {
                    name: "model".to_string(),
                    kind: PortKind::Artifact,
                    representation: None,
                    cardinality: PortCardinality::One,
                    unit_level: None,
                    alignment_key: None,
                    target_level: None,
                    description: String::new(),
                });
                spec.output_ports = Some(outputs);
            }
            if role == N4mRole::Augmenter {
                // The policy selects in-place or appended rows (one per origin).
                spec.added_capabilities
                    .insert(ControllerCapability::AppendsSamples);
            }
            if matches!(
                role,
                N4mRole::Transformer | N4mRole::Selector | N4mRole::Regressor | N4mRole::Classifier
            ) {
                // These native roles export their actual REFIT state as N4ME and
                // hydrate it for PREDICT. Train-only filters/augmenters and split
                // controllers do not share that durable-state contract.
                spec.added_capabilities
                    .insert(ControllerCapability::SupportsPortableFullRefit);
            }
            specs.push(spec);
        }
        let mut join = HostControllerSpec::new(
            METHODS_FEATURE_JOIN_CONTROLLER,
            "1.0.0",
            NodeKind::FeatureJoin,
        );
        // Existing host joins keep precedence when their specs are composed with
        // these native roles. The portable graph registers only native specs.
        join.priority = u32::MAX;
        join.rng_policy = RngPolicy::ExternallyDeterministic;
        join.output_ports = Some(manifest_kind_template(&NodeKind::Transform).output_ports);
        specs.push(join);
        Ok(specs)
    }

    /// Spec of the controller of the steps on the target. A request lists it only when
    /// its recipe has such a step.
    pub fn target_controller_spec(&self) -> Option<HostControllerSpec> {
        let methods = self.methods.iter();
        let refs = methods
            .filter(|method| method.transforms_targets())
            .map(|method| operator_ref(&method.method_id))
            .collect::<BTreeSet<_>>();
        let version = format!("n4m-abi-{}", self.abi);
        let mut spec =
            HostControllerSpec::new(N4M_TARGET_CONTROLLER, version, NodeKind::YTransform);
        spec.rng_policy = RngPolicy::ExternallyDeterministic;
        (!refs.is_empty()).then(|| {
            spec.operator_selectors = vec![OperatorSelector {
                refs,
                ..OperatorSelector::default()
            }];
            spec
        })
    }

    /// Specs of the `tag` controllers. They are separate from the role
    /// controllers: a request lists them only when its recipe has a `tag` step.
    pub fn tag_controller_specs(&self) -> Vec<HostControllerSpec> {
        let exclude = manifest_kind_template(&NodeKind::Exclude);
        let version = format!("n4m-abi-{}", self.abi);
        let filters = self.methods.iter();
        let filters = filters.filter(|method| method.roles.contains(&N4mRole::SampleFilter));
        N4M_TAG_CONTROLLERS
            .into_iter()
            .filter_map(|id| {
                let refs = filters
                    .clone()
                    .filter(|method| method.tag_controller_id() == id)
                    .map(|method| operator_ref(&method.method_id))
                    .collect::<BTreeSet<_>>();
                let mut inputs = exclude.input_ports.clone();
                match id == N4M_TAG_CONTROLLERS[1] {
                    true => inputs[1].cardinality = PortCardinality::One,
                    false => inputs.truncate(1),
                }
                let mut spec = HostControllerSpec::new(id, version.clone(), NodeKind::Tag);
                spec.rng_policy = RngPolicy::ExternallyDeterministic;
                spec.input_ports = Some(inputs);
                spec.output_ports = Some(exclude.output_ports.clone());
                if id == N4M_TAG_CONTROLLERS[0] {
                    spec.added_capabilities = BTreeSet::from([
                        ControllerCapability::Stateful,
                        ControllerCapability::EmitsArtifacts,
                        ControllerCapability::SupportsPortableFullRefit,
                    ]);
                }
                (!refs.is_empty()).then(|| {
                    spec.operator_selectors = vec![OperatorSelector {
                        refs,
                        ..OperatorSelector::default()
                    }];
                    spec
                })
            })
            .collect()
    }
}

/// The portable method ID of an `n4m:<method_id>` operator reference.
pub fn n4m_terminal_procedure_method_id(operator: &str) -> Result<&str> {
    operator
        .strip_prefix(N4M_OPERATOR_REF_PREFIX)
        .filter(|method| is_portable_procedure_id(method))
        .ok_or_else(|| {
            DagMlError::GraphValidation(format!(
                "terminal procedure operator `{}` must be `{N4M_OPERATOR_REF_PREFIX}<method_id>` with a portable method ID",
                operator.escape_debug()
            ))
        })
}

/// Role admission of the generic Methods procedures that need, or accept, a
/// routable role ([`PROCEDURE_REFERENCE_ROLES`], [`PROCEDURE_TARGET_ROLES`],
/// [`PROCEDURE_PAIRED_ROLES`]): `n4m:<method_id>` -> role -> usage. A
/// procedure is listed when its kind is `procedure`, its role `generic`, at
/// least one routable role is `required` or `optional`, and every other input
/// is `none` or optional invocation draws. A procedure that also accepts an unroutable operand such as
/// weights, even optionally, is excluded so a
/// host never silently drops an input. [`n4m_terminal_procedure_refs`] keeps listing the X-only procedures,
/// which run without any role.
pub fn n4m_terminal_procedure_role_refs(
    manifest_json: &str,
) -> Result<BTreeMap<String, BTreeMap<String, ProcedureRoleUsage>>> {
    let manifest = N4mManifest::from_json(manifest_json)?;
    let mut refs = BTreeMap::new();
    for method in &manifest.methods {
        if method.kind.as_deref() != Some("procedure") || !method.roles.contains(&N4mRole::Generic)
        {
            continue;
        }
        let mut roles = BTreeMap::new();
        let mut routable = true;
        for (role, usage) in &method.inputs {
            let usage = match usage.as_str() {
                "none" => continue,
                "required" => ProcedureRoleUsage::Required,
                "optional" => ProcedureRoleUsage::Optional,
                _ => {
                    routable = false;
                    break;
                }
            };
            // Draw records belong to the invocation, never a row port.
            if role == "draws" && usage == ProcedureRoleUsage::Optional {
                continue;
            }
            if !is_procedure_routable_role(role) {
                routable = false;
                break;
            }
            roles.insert(role.to_owned(), usage);
        }
        if !routable || roles.is_empty() {
            continue;
        }
        if !is_portable_procedure_id(&method.method_id) {
            return Err(DagMlError::ControllerValidation(format!(
                "n4m generic procedure `{}` violates the portable method ID grammar",
                method.method_id
            )));
        }
        refs.insert(
            format!("{N4M_OPERATOR_REF_PREFIX}{}", method.method_id),
            roles,
        );
    }
    Ok(refs)
}

/// Operator references of the generic Methods procedures that run on the
/// input matrix alone, derived from the native manifest: `kind` `procedure`,
/// role `generic`, and no input other than X `required`. Optional inputs are
/// not sent. A manifest without `kind` or `inputs` admits nothing.
pub fn n4m_terminal_procedure_refs(manifest_json: &str) -> Result<Vec<String>> {
    let manifest = N4mManifest::from_json(manifest_json)?;
    let mut refs = Vec::new();
    for method in &manifest.methods {
        let x_only = !method.inputs.is_empty()
            && method
                .inputs
                .values()
                .all(|usage| matches!(usage.as_str(), "none" | "optional"));
        if method.kind.as_deref() != Some("procedure")
            || !method.roles.contains(&N4mRole::Generic)
            || !x_only
        {
            continue;
        }
        if !is_portable_procedure_id(&method.method_id) {
            return Err(DagMlError::ControllerValidation(format!(
                "n4m generic procedure `{}` violates the portable method ID grammar",
                method.method_id
            )));
        }
        refs.push(format!("{N4M_OPERATOR_REF_PREFIX}{}", method.method_id));
    }
    Ok(refs)
}

/// Controller ids of every callback-free native Methods controller: the
/// Methods models plus the training-only augmenter and one estimator per
/// executable role.
pub fn methods_native_controller_ids() -> Vec<dag_ml_core::ControllerId> {
    [
        super::METHODS_PLS_CONTROLLER_ID,
        super::METHODS_RIDGE_CONTROLLER_ID,
        super::METHODS_NATIVE_REGRESSION_CONTROLLER,
    ]
    .into_iter()
    .chain(
        super::METHODS_ESTIMATOR_EXECUTABLE_ROLES
            .iter()
            .copied()
            .chain([N4mRole::Augmenter])
            .filter_map(n4m_controller_id),
    )
    .map(|id| dag_ml_core::ControllerId::new(id).expect("fixed Methods controller ids are valid"))
    .collect()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use dag_ml_core::controller::ControllerFitScope;
    use dag_ml_core::controller_adapter::derive_host_controller_registry;
    use dag_ml_core::graph::{NodeSpec, PortSchema};
    use dag_ml_core::ids::NodeId;
    use dag_ml_core::phase::Phase;

    #[test]
    fn methods_procedure_requires_its_own_namespace() {
        let operator = "example:utilities.hotelling_t2";
        assert!(dag_ml_core::terminal_procedure_id(operator).is_ok());
        assert!(n4m_terminal_procedure_method_id(operator).is_err());
    }

    #[test]
    fn methods_manifest_admits_only_x_only_generic_procedures() {
        let manifest = json!({"abi": "2.26.0", "methods": [
            {"method_id": "utilities.hotelling_t2", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "none", "target_domain": "none"}},
            {"method_id": "diagnostics.local_density", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "none", "target_domain": "optional"}},
            {"method_id": "diagnostics.regression_metrics", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "required"}},
            {"method_id": "models.pls.pls_regression", "roles": ["regressor"],
             "node_kinds": ["model"], "kind": "estimator", "inputs": {"y": "required"}},
            {"method_id": "splitters.kfold", "roles": ["splitter"], "node_kinds": ["split"],
             "kind": "procedure", "inputs": {"y": "none"}},
            {"method_id": "utilities.future", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "conditional"}}
        ]})
        .to_string();
        assert_eq!(
            n4m_terminal_procedure_refs(&manifest).unwrap(),
            [
                "n4m:utilities.hotelling_t2",
                "n4m:diagnostics.local_density"
            ]
        );
        // A manifest without kinds or inputs (before ABI 2.26) admits nothing.
        let old = json!({"abi": "2.20.0", "methods": [
            {"method_id": "utilities.hotelling_t2", "roles": ["generic"], "node_kinds": []}
        ]})
        .to_string();
        assert!(n4m_terminal_procedure_refs(&old).unwrap().is_empty());
        assert!(n4m_terminal_procedure_role_refs(&old).unwrap().is_empty());
    }

    #[test]
    fn methods_manifest_admits_routable_roles_only_without_other_inputs() {
        let manifest = json!({"abi": "2.26.0", "methods": [
            {"method_id": "diagnostics.local_density", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "none", "target_domain": "optional"}},
            {"method_id": "diagnostics.pca_reference_qc", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"target_domain": "required", "axis": "none"}},
            {"method_id": "diagnostics.pls_monitoring", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "required", "target_domain": "required"}},
            {"method_id": "diagnostics.regression_metrics", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "required", "target_domain": "none"}},
            {"method_id": "model_selection.ranking", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"target_domain": "optional"}},
            {"method_id": "utilities.transfer_metrics", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"target_domain": "required"}},
            {"method_id": "utilities.sweep", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "required", "fold_ids": "optional"}},
            {"method_id": "utilities.signal_type_detector", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"axis": "optional"}},
            {"method_id": "diagnostics.permanova", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"labels": "required", "groups": "optional", "y": "none"}},
            {"method_id": "diagnostics.factor_association_exact", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "required", "labels": "required"}},
            {"method_id": "diagnostics.weighted_groups", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"groups": "required", "sample_weight": "optional"}},
            {"method_id": "utilities.hotelling_t2", "roles": ["generic"], "node_kinds": [],
             "kind": "procedure", "inputs": {"y": "none", "target_domain": "none"}},
            {"method_id": "models.dipls", "roles": ["regressor"], "node_kinds": ["model"],
             "kind": "estimator", "inputs": {"target_domain": "required"}}
        ]})
        .to_string();
        let refs = n4m_terminal_procedure_role_refs(&manifest).unwrap();
        assert_eq!(
            serde_json::to_value(&refs).unwrap(),
            json!({
                "n4m:diagnostics.factor_association_exact": {"labels": "required", "y": "required"},
                "n4m:diagnostics.local_density": {"target_domain": "optional"},
                "n4m:diagnostics.pca_reference_qc": {"target_domain": "required"},
                "n4m:diagnostics.permanova": {"groups": "optional", "labels": "required"},
                "n4m:diagnostics.pls_monitoring": {"target_domain": "required", "y": "required"},
                "n4m:diagnostics.regression_metrics": {"y": "required"},
                "n4m:model_selection.ranking": {"target_domain": "optional"},
                "n4m:utilities.signal_type_detector": {"axis": "optional"},
                "n4m:utilities.transfer_metrics": {"target_domain": "required"},
                "n4m:utilities.sweep": {"fold_ids": "optional", "y": "required"}
            })
        );
    }

    fn method(id: &str, roles: &[&str], node_kinds: &[&str]) -> serde_json::Value {
        json!({
            "method_id": id,
            "fq_name": format!("n4m.{id}"),
            "kind": "estimator",
            "roles": roles,
            "node_kinds": node_kinds,
            "capabilities": [],
            "state_format": "",
            "inputs": {},
            "params": [],
        })
    }

    fn manifest() -> String {
        json!({
            "abi": "2.13.0",
            "methods": [
                method("preprocessing.scatter.snv", &["transformer"], &["transform"]),
                method("models.pls.pls_regression", &["transformer", "regressor"], &["model", "transform"]),
                method("models.pls.cppls", &["regressor"], &["model"]),
                method("filters.variance", &["selector"], &["transform"]),
                method("models.classification.pls_lda", &["classifier"], &["model"]),
                method("filters.y_outlier", &["sample_filter"], &["exclude"]),
                method("splitters.kennard_stone", &["splitter"], &["split"]),
                method("augmentation.drift.linear_drift", &["augmenter"], &["augmentation"]),
                method("diagnostics.model_selection", &["generic"], &[]),
            ],
        })
        .to_string()
    }

    fn node(kind: NodeKind, operator: &str) -> NodeSpec {
        NodeSpec {
            id: NodeId::new("node:n4m").unwrap(),
            kind,
            operator: Some(json!(operator)),
            params: BTreeMap::new(),
            ports: PortSchema::default(),
            metadata: BTreeMap::new(),
            seed_label: None,
        }
    }

    /// ABI 2.14 adds a per-parameter `recorded` flag and publishes optional
    /// seeds with a `null` default; derivation reads roles and node kinds only.
    #[test]
    fn abi_2_14_parameter_keys_do_not_change_derivation() {
        let mut v214: serde_json::Value = serde_json::from_str(&manifest()).unwrap();
        v214["abi"] = json!("2.14.0");
        for method in v214["methods"].as_array_mut().unwrap() {
            method["params"] = json!([
                {"name": "n_components", "type": "int", "required": false, "default": 2,
                 "min": 1, "max": null, "choices": [], "recorded": true},
                {"name": "seed", "type": "int", "required": false, "default": null,
                 "min": 0, "max": null, "choices": [], "recorded": false}
            ]);
        }
        let derived = n4m_host_controller_specs(&v214.to_string()).unwrap();
        let baseline = n4m_host_controller_specs(&manifest()).unwrap();
        assert_eq!(derived.len(), baseline.len());
        for (derived, baseline) in derived.iter().zip(&baseline) {
            assert_eq!(derived.controller_id, baseline.controller_id);
            assert_eq!(derived.operator_selectors, baseline.operator_selectors);
            if derived.controller_id == super::METHODS_FEATURE_JOIN_CONTROLLER {
                assert_eq!(derived.controller_version, "1.0.0");
                assert!(derived.operator_selectors.is_empty());
            } else {
                assert_eq!(derived.controller_version, "n4m-abi-2.14.0");
            }
        }
    }

    #[test]
    fn every_graph_role_gets_one_controller_with_its_methods() {
        let specs = n4m_host_controller_specs(&manifest()).unwrap();
        let by_id = specs
            .iter()
            .map(|spec| (spec.controller_id.as_str(), spec))
            .collect::<BTreeMap<_, _>>();
        assert_eq!(specs.len(), N4M_GRAPH_ROLES.len() + 1);
        let join = by_id[super::METHODS_FEATURE_JOIN_CONTROLLER];
        assert_eq!(join.operator_kind, NodeKind::FeatureJoin);
        assert_eq!(join.controller_version, "1.0.0");
        assert!(join.operator_selectors.is_empty());
        assert!(!join
            .added_capabilities
            .contains(&ControllerCapability::EmitsArtifacts));
        for role in N4M_GRAPH_ROLES {
            let spec = by_id[n4m_controller_id(role).unwrap()];
            assert_eq!(Some(spec.operator_kind.clone()), role.node_kind());
            assert_eq!(spec.controller_version, "n4m-abi-2.13.0");
            assert_eq!(n4m_role_from_controller_id(&spec.controller_id), Some(role));
        }
        let refs = |role: N4mRole| {
            by_id[n4m_controller_id(role).unwrap()].operator_selectors[0]
                .refs
                .iter()
                .cloned()
                .collect::<Vec<_>>()
        };
        assert_eq!(
            refs(N4mRole::Transformer),
            vec![
                "n4m:models.pls.pls_regression",
                "n4m:preprocessing.scatter.snv"
            ]
        );
        assert_eq!(
            refs(N4mRole::Regressor),
            vec!["n4m:models.pls.cppls", "n4m:models.pls.pls_regression"]
        );
        assert_eq!(refs(N4mRole::SampleFilter), vec!["n4m:filters.y_outlier"]);
        assert!(specs.iter().all(|spec| spec
            .operator_selectors
            .iter()
            .all(|selector| !selector.refs.contains("n4m:diagnostics.model_selection"))));
    }

    #[test]
    fn derived_manifests_carry_role_ports_phases_and_state() {
        let manifests = n4m_host_controller_specs(&manifest())
            .unwrap()
            .into_iter()
            .map(|spec| {
                let manifest = spec.derive().unwrap();
                (manifest.controller_id.as_str().to_string(), manifest)
            })
            .collect::<BTreeMap<_, _>>();
        fn ports(ports: &[PortSpec]) -> Vec<(&str, PortKind, PortCardinality)> {
            ports
                .iter()
                .map(|port| {
                    (
                        port.name.as_str(),
                        port.kind.clone(),
                        port.cardinality.clone(),
                    )
                })
                .collect()
        }
        let training = BTreeSet::from([Phase::FitCv, Phase::Refit, Phase::Predict]);

        for id in ["controller:n4m.transformer", "controller:n4m.selector"] {
            let manifest = &manifests[id];
            assert_eq!(manifest.supported_phases, training);
            assert_eq!(
                ports(&manifest.input_ports),
                vec![("x", PortKind::Data, PortCardinality::One)]
            );
            assert_eq!(
                ports(&manifest.output_ports),
                vec![
                    ("x_out", PortKind::Data, PortCardinality::One),
                    ("model", PortKind::Artifact, PortCardinality::One),
                ]
            );
            assert!(manifest
                .capabilities
                .contains(&ControllerCapability::Stateful));
            assert!(manifest
                .capabilities
                .contains(&ControllerCapability::EmitsArtifacts));
        }
        for id in ["controller:n4m.regressor", "controller:n4m.classifier"] {
            let manifest = &manifests[id];
            assert_eq!(manifest.operator_kind, NodeKind::Model);
            assert!(manifest
                .capabilities
                .contains(&ControllerCapability::EmitsPredictions));
            assert!(manifest
                .capabilities
                .contains(&ControllerCapability::Stateful));
        }

        let filter = &manifests["controller:n4m.sample_filter"];
        assert_eq!(filter.operator_kind, NodeKind::Exclude);
        assert_eq!(filter.supported_phases, training);
        assert_eq!(filter.fit_scope, ControllerFitScope::FoldTrain);
        assert_eq!(
            ports(&filter.input_ports),
            vec![
                ("x", PortKind::Data, PortCardinality::One),
                ("y", PortKind::Target, PortCardinality::Optional),
            ]
        );
        assert_eq!(
            ports(&filter.output_ports),
            vec![("x_out", PortKind::Data, PortCardinality::One)]
        );
        assert!(filter
            .capabilities
            .contains(&ControllerCapability::ShapeChanging));
        assert!(!filter
            .capabilities
            .contains(&ControllerCapability::Stateful));
        let filter_input = filter.model_input_spec().unwrap().unwrap();
        assert_eq!(
            filter_input
                .ports
                .iter()
                .map(|port| (port.name.as_str(), port.optional))
                .collect::<Vec<_>>(),
            vec![("x", false), ("y", true)]
        );

        let splitter = &manifests["controller:n4m.splitter"];
        assert_eq!(splitter.operator_kind, NodeKind::Split);
        assert_eq!(splitter.supported_phases, BTreeSet::from([Phase::Plan]));
        assert_eq!(splitter.fit_scope, ControllerFitScope::Stateless);
        assert_eq!(
            ports(&splitter.output_ports),
            vec![("folds", PortKind::Control, PortCardinality::One)]
        );

        let augmenter = &manifests["controller:n4m.augmenter"];
        assert_eq!(augmenter.operator_kind, NodeKind::Augmentation);
        assert_eq!(augmenter.supported_phases, training);
        assert_eq!(
            ports(&augmenter.output_ports),
            vec![("x_out", PortKind::Data, PortCardinality::One)]
        );
        assert!(augmenter
            .capabilities
            .contains(&ControllerCapability::ShapeChanging));
    }

    #[test]
    fn multi_role_method_resolves_by_node_kind_and_refuses_minimal_alias() {
        let registry =
            derive_host_controller_registry(&n4m_host_controller_specs(&manifest()).unwrap())
                .unwrap();
        let resolve = |kind: NodeKind, operator: &str| {
            registry
                .resolve_for_node(&node(kind, operator))
                .unwrap()
                .controller_id
                .as_str()
                .to_string()
        };
        assert_eq!(
            resolve(NodeKind::Model, "n4m:models.pls.pls_regression"),
            "controller:n4m.regressor"
        );
        assert_eq!(
            resolve(NodeKind::Transform, "n4m:models.pls.pls_regression"),
            "controller:n4m.transformer"
        );
        assert_eq!(
            resolve(NodeKind::Transform, "n4m:filters.variance"),
            "controller:n4m.selector"
        );
        assert_eq!(
            resolve(NodeKind::Exclude, "n4m:filters.y_outlier"),
            "controller:n4m.sample_filter"
        );
        assert!(registry
            .resolve_for_node(&node(NodeKind::Model, "n4m:preprocessing.scatter.snv"))
            .is_err());
        assert!(registry
            .infer_operator_kind(&json!("n4m:models.pls.pls_regression"))
            .unwrap_err()
            .to_string()
            .contains("different node kinds"));
        assert_eq!(
            registry
                .infer_operator_kind(&json!({"ref": "n4m:models.pls.cppls"}))
                .unwrap(),
            Some(NodeKind::Model)
        );
    }

    #[test]
    fn manifest_drift_and_same_kind_role_overlap_are_refused() {
        let drift = json!({
            "abi": "2.13.0",
            "methods": [method("preprocessing.scatter.snv", &["transformer"], &["model"])],
        });
        assert!(n4m_host_controller_specs(&drift.to_string())
            .unwrap_err()
            .to_string()
            .contains("lower to"));
        let overlap = json!({
            "abi": "2.13.0",
            "methods": [method("filters.odd", &["transformer", "selector"], &["transform"])],
        });
        assert!(n4m_host_controller_specs(&overlap.to_string())
            .unwrap_err()
            .to_string()
            .contains("same node kind"));
        let duplicate = json!({
            "abi": "2.13.0",
            "methods": [
                method("filters.variance", &["selector"], &["transform"]),
                method("filters.variance", &["selector"], &["transform"]),
            ],
        });
        assert!(n4m_host_controller_specs(&duplicate.to_string())
            .unwrap_err()
            .to_string()
            .contains("duplicate"));
        assert!(n4m_host_controller_specs("{\"abi\": \"\", \"methods\": []}").is_err());
    }
}
