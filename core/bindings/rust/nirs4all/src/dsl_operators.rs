//! The operators of a recipe, as the methods of the library and the hosts run them. DAG-ML asks
//! for each one while it compiles the recipe.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

use dag_ml_core::{
    compile_recipe_graph, joins_models, CellText, ControllerManifest, DagMlError, DslHostNeeds,
    DslOperatorBinding, DslRecipeGraph, DslSearchedParameter, DslTrainingRecipe, DslTuningDomain,
    DslTuningRangeKind, DslTuningValues, GraphSpec, NodeKind, RecipeTask, SampleAugmentation,
    SampleRelation, TargetReading, TrainingRecipeRefusal, TrainingRequest, TrainingTask,
    VariationScope, SPLIT_STEPS_PARAM,
};
use serde_json::{json, Value};

use super::dsl_columns::ColumnRules;
use super::dsl_roles::place_operators;
use crate::methods::host;
use crate::methods_contracts::{
    MethodStep, N4mManifest, N4mManifestMethod, N4mRole, NativeParam, TrainingFacts,
};
use crate::runs::RunError;

/// Fit inputs of one operator, under `params`, as `MethodStep` names them.
const FIT_INPUTS: &str = "fit_inputs";

/// The fit inputs that a metadata column can give.
const COLUMN_INPUTS: [&str; 3] = ["sample_weight", "groups", "external_parameter"];

const ALLOW_TRAINING_ROWS: &str = "allow_training_rows_in_artifact";

/// Parameters of a step that Core writes.
const RESERVED: [&str; 6] = [
    host::HOST_SEED_PARAM,
    dag_ml_core::OPERATOR_SOURCES_PARAM,
    "unsafe_flags",
    "native_target_index",
    crate::methods::NEAREST_CLASS,
    crate::methods_contracts::METHODS_ESTIMATOR_FIT_INPUTS_PARAM,
];

pub(super) struct Catalog {
    pub(super) manifest: N4mManifest,
    pub(super) controllers: Vec<ControllerManifest>,
    pub(super) task: TrainingTask,
    /// A classifier learns from the class probabilities of others.
    pub(super) stacks_classes: bool,
    pub(super) averages_classes: bool,
    /// A regressor predicts one of two classes.
    pub(super) nearest_class: bool,
}

/// The methods of the library of Methods.
pub(super) fn methods_manifest(library: &Path) -> Result<N4mManifest, String> {
    let _runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let json = n4m::roles::manifest_json().map_err(|e| e.to_string())?;
    N4mManifest::from_json(&json).map_err(|e| e.to_string())
}

impl Catalog {
    /// The controllers of the methods, which each have the role of the task.
    pub(super) fn controllers(
        manifest: &mut N4mManifest,
        task: TrainingTask,
    ) -> Result<Vec<ControllerManifest>, String> {
        // A network learns numbers or classes: the task says which.
        let learns = [N4mRole::Regressor, N4mRole::Classifier];
        let other = learns[usize::from(task == TrainingTask::Regression)];
        for method in &mut manifest.methods {
            let hosted = method.kind.as_deref() == Some(host::HOST_METHOD_KIND);
            if hosted && learns.iter().all(|role| method.roles.contains(role)) {
                method.roles.retain(|role| *role != other);
            }
        }
        let mut specs = manifest
            .host_controller_specs()
            .map_err(|e| e.to_string())?;
        specs.extend(manifest.tag_controller_specs());
        specs.extend(manifest.target_controller_spec());
        let specs = specs.iter().map(|spec| spec.derive());
        let mut controllers = specs
            .collect::<dag_ml_core::Result<_>>()
            .map_err(|e| e.to_string())?;
        crate::methods::admit_target_steps(&mut controllers);
        Ok(controllers)
    }

    pub(super) fn live(
        mut manifest: N4mManifest,
        needs: &DslHostNeeds,
        RecipeTask {
            task,
            nearest_class,
        }: RecipeTask,
    ) -> Result<Self, String> {
        let mut controllers = Self::controllers(&mut manifest, task)?;
        crate::methods::admit_prediction_join(&mut controllers).map_err(|e| e.to_string())?;
        // A model that learns from the predictions of others: residuals, or a stack.
        let classes = task == TrainingTask::Classification;
        if needs.stacks || needs.residual {
            let role = [N4mRole::Regressor, N4mRole::Classifier][usize::from(classes)];
            let admitted = crate::methods::admit_stacked_models(&mut controllers, role);
            admitted.map_err(|e| e.to_string())?;
        }
        Ok(Self {
            manifest,
            controllers,
            task,
            stacks_classes: needs.stacks && classes,
            averages_classes: needs.averages && classes,
            nearest_class,
        })
    }

    pub(super) fn method(&self, method_id: &str) -> Result<&N4mManifestMethod, String> {
        self.manifest
            .methods
            .iter()
            .find(|method| method.method_id == method_id)
            .ok_or_else(|| format!("unknown native method {method_id}"))
    }

    /// The seed that a step receives: its own, or the default of its method.
    fn seed(&self, params: &BTreeMap<String, Value>) -> Option<Value> {
        if let Ok(Some(step)) = SampleAugmentation::of(params) {
            return Some(json!(step.seed));
        }
        let given = ["seed", "random_state", "host_seed"];
        given
            .iter()
            .find_map(|name| params.get(*name).cloned())
            .or_else(|| {
                let method = self.method(params.get("method_id")?.as_str()?).ok()?;
                method.param("seed")?.default.clone()
            })
    }

    /// The seed of the run, who set it, and the seed of each step that has one.
    pub(super) fn random_state(&self, request: &TrainingRequest, seeded: bool) -> Value {
        let nodes = request.graph.nodes.iter();
        let steps = nodes.map(|node| (node.id.to_string(), self.seed(&node.params)));
        let split = request.campaign.split_invocation.iter();
        let split = split.map(|split| ("split".into(), self.seed(&split.params)));
        let steps = steps.chain(split).filter(|(_, seed)| seed.is_some());
        json!({
            "seed": request.campaign.root_seed,
            "set_by": if seeded { "user" } else { "core" },
            "steps": steps.collect::<BTreeMap<_, _>>(),
        })
    }

    /// The role of a method where the DSL places it. A method has at most one
    /// role for each kind of node. A `tag` step holds a sample filter, and a step on the
    /// target a transformer.
    fn role(&self, method_id: &str, kind: &NodeKind) -> Result<&'static str, String> {
        let method = self.method(method_id)?;
        method
            .roles
            .iter()
            .find(|role| match kind {
                NodeKind::Tag => role.as_str() == "sample_filter",
                NodeKind::YTransform => method.transforms_targets(),
                NodeKind::Augmentation => method.augments(),
                kind => role.node_kind().as_ref() == Some(kind),
            })
            .map(|role| role.as_str())
            .ok_or_else(|| match kind {
                NodeKind::YTransform => format!(
                    "{method_id} cannot be used in `y_processing`: it has no inverse, so predictions could not come back to the original unit of the target"
                ),
                NodeKind::Tag | NodeKind::Exclude => format!(
                    "`{method_id}` does not mark rows, so it cannot be a `{}` step: write a filter, such as `n4m:filters.x_outlier`",
                    if *kind == NodeKind::Tag { "tag" } else { "exclude" }
                ),
                kind => format!("{method_id} cannot be used as a {kind:?} step"),
            })
    }
}

/// The Methods view of the recipe's operators, filled while DAG-ML compiles it.
pub(super) struct Operators<'a> {
    catalog: &'a Catalog,
    target_names: Vec<String>,
    /// The one target that the models predict, when the recipe names it.
    predicted: Option<String>,
    /// The numbers of the two classes that a regressor chooses from.
    pub(super) classes: Vec<f64>,
    /// Every operator of every generated pipeline. The recipe type checks
    /// parameters, retained rows, fit inputs and operands.
    pub(super) seen: Vec<MethodStep>,
    /// A step on the target came before.
    target_step: bool,
    /// A unit has several training rows and counts once: a step that learns needs weights.
    pub(super) weigh_units: bool,
    /// The dataset has several sources.
    pub(super) several_sources: bool,
    /// The folds come from the spectra of every source.
    pub(super) splits_spectra: bool,
    /// The operators of a host that make folds of their own from the rows of a fit.
    pub(super) inner_folds: BTreeSet<String>,
    /// The operators that were trained before the run.
    pub(super) trained: BTreeSet<String>,
    pub(super) columns: ColumnRules,
}

impl<'a> Operators<'a> {
    pub(super) fn new(
        catalog: &'a Catalog,
        target_names: &[String],
        predicted: Option<String>,
    ) -> Self {
        Self {
            catalog,
            target_names: target_names.to_vec(),
            predicted,
            classes: Vec::new(),
            seen: Vec::new(),
            target_step: false,
            weigh_units: false,
            several_sources: false,
            splits_spectra: false,
            inner_folds: BTreeSet::new(),
            trained: BTreeSet::new(),
            columns: ColumnRules::default(),
        }
    }

    pub(super) fn admit(
        &mut self,
        operator: DslOperatorBinding<'_>,
        shared: bool,
    ) -> dag_ml_core::Result<()> {
        let path = operator.path.to_string();
        self.bind(operator, shared).map_err(|error| {
            if error.unsupported {
                DagMlError::TrainingRecipeRefused(Box::new(TrainingRecipeRefusal {
                    path,
                    key: "class".into(),
                    detail: error.message,
                    unsupported: true,
                }))
            } else {
                DagMlError::ControllerValidation(format!("{path}: {error}"))
            }
        })
    }

    /// Replace the DSL parameters by the controller parameters of the step.
    fn bind(&mut self, operator: DslOperatorBinding<'_>, shared: bool) -> Result<(), RunError> {
        let params = operator.params;
        let hosted = |reference: &str| self.catalog.method(reference).is_ok();
        let method_id = operator
            .operator
            .as_str()
            .and_then(|reference| {
                let hosted = hosted(reference).then_some(reference);
                reference.strip_prefix("n4m:").or(hosted)
            })
            .ok_or_else(|| {
                let reference = operator.operator.as_str();
                let reference = reference.or_else(|| operator.operator["class"].as_str());
                let host = host::host_session();
                let host = host.map(|session| session.refusal(reference.unwrap_or_default()));
                format!(
                    "{} is not a Methods operator `n4m:<method_id>`, and {}",
                    operator.operator,
                    host.as_deref()
                        .unwrap_or("this session has no host for the operators of another library: run it in `with_hosts`")
                )
            })?;
        for reserved in RESERVED {
            if params.contains_key(reserved) {
                return Err(format!("`{reserved}` is written by Core; use `{FIT_INPUTS}`").into());
            }
        }
        super::dsl_sources::take_own_lists(
            self.catalog.method(method_id)?,
            params,
            operator.source,
        )?;
        let role = self.catalog.role(method_id, &operator.kind)?;
        let reads_spectra = || {
            let method = self.catalog.method(method_id)?;
            Ok::<_, String>(method.inputs.get("x").is_none_or(|need| need != "none"))
        };
        let fill = params.remove(dag_ml_core::FILL_MISSING_PARAM);
        let before_split = params.remove(SPLIT_STEPS_PARAM);
        let before_split = match operator.kind == NodeKind::Split && reads_spectra()? {
            true => before_split,
            false => None,
        };
        self.splits_spectra |= operator.kind == NodeKind::Split && reads_spectra()?;
        if operator.split_after_steps && reads_spectra()? {
            return Err(format!(
                "`{method_id}` chooses the folds from the spectra, and the steps before it are no \
                 single chain of transforms: write `split` before the branches, merges and models"
            )
            .into());
        }
        for step in before_split
            .iter()
            .flat_map(|steps| steps.as_array())
            .flatten()
        {
            let id = step["params"]["method_id"].as_str().unwrap_or_default();
            if self
                .catalog
                .method(id)?
                .inputs
                .get("y")
                .is_some_and(|need| need == "required")
            {
                return Err(format!(
                    "`{method_id}` chooses the folds from the spectra, and `{id}` before it learns \
                     from the target of all the rows: write `split` before it"
                )
                .into());
            }
        }
        if operator.kind == NodeKind::YTransform {
            if self.catalog.task == TrainingTask::Classification {
                return Err("`y_processing` needs a regression target: the classes of a classification target have no unit to transform".into());
            }
            if params.contains_key(FIT_INPUTS) {
                return Err(format!("`{FIT_INPUTS}` has no use in `y_processing`: the step learns from the target alone").into());
            }
            self.target_step = true;
        }
        if self
            .catalog
            .method(method_id)?
            .capabilities
            .contains(host::TRAINED)
        {
            let class = method_id.rsplit('.').next().unwrap_or(method_id);
            let name = params.get("name").and_then(Value::as_str);
            self.trained.insert(name.unwrap_or(class).to_owned());
        }
        if operator.warm_start {
            let method = self.catalog.method(method_id)?;
            if !method.capabilities.contains("warm_start") {
                return Err(format!(
                    "`warm_start` starts the final model from the weights of a fold, and \
                     `{method_id}` cannot do it. A neural network can, or a scikit-learn model \
                     that descends a gradient, such as `SGDRegressor` or `MLPRegressor`. For this \
                     model, remove `warm_start` and `warm_start_fold`"
                )
                .into());
            }
        }
        if role == "classifier" && self.target_step {
            return Err(format!(
                "`{method_id}` learns classes, and `y_processing` gives it numbers. Cut the target \
                 into classes, at points that you write: {{\"y_processing\": {{\"class\": \
                 \"n4m:preprocessing.resampling.range_discretizer\", \"params\": {{\"edges\": [10, 12]}}}}}}, \
                 or at points learned from the training rows: {{\"y_processing\": {{\"class\": \
                 \"n4m:preprocessing.resampling.kbins_discretizer\", \"params\": {{\"n_bins\": 3}}}}}}"
            )
            .into());
        }
        // The name of a column stands for its values.
        if let Some(Value::Object(inputs)) = params.get_mut(FIT_INPUTS) {
            for (input, value) in inputs.iter_mut() {
                if value.is_string() && COLUMN_INPUTS.contains(&input.as_str()) {
                    *value = json!({"metadata": value});
                }
            }
        }
        // A model of several blocks reads one block from each source. A network that can do
        // without blocks reads them when there are several sources.
        let method = self.catalog.method(method_id)?;
        let reads_blocks = match method.inputs.get("blocks").map(String::as_str) {
            Some("required") => true,
            Some("optional") => self.several_sources,
            _ => false,
        };
        if reads_blocks {
            let inputs = params.entry(FIT_INPUTS.into()).or_insert_with(|| json!({}));
            if let Value::Object(inputs) = inputs {
                inputs
                    .entry("blocks")
                    .or_insert_with(|| json!({"source": true}));
            }
        }
        let searched = !operator.searched.is_empty();
        let mut tried = Vec::new();
        if searched {
            let method = self.catalog.method(method_id)?;
            // A search continues its trials whether the recipe writes a default or leaves it out.
            params.retain(|name, value| !method.is_default(name, value));
            tried = write_searched(operator.searched, method, params, shared)?;
        }
        // Every operator but the networks receives a table without the option.
        if (self.catalog.method(method_id)?.param("force_layout")).is_none() {
            if let Some(layout) = params
                .remove("force_layout")
                .filter(|layout| *layout != "2d")
            {
                return Err(format!("`force_layout: {layout}` is for a network: `{method_id}` receives one row for each sample and one column for each variable, which is `2d`").into());
            }
        }
        let consent = take::<bool>(params, ALLOW_TRAINING_ROWS)?.unwrap_or_default();
        let method = self.catalog.method(method_id)?;
        if consent && !method.capabilities.contains("retains_training_rows") {
            return Err(format!("`{method_id}` does not read `{ALLOW_TRAINING_ROWS}`: a fitted model of Methods that keeps training rows reads it. Remove it").into());
        }
        let mut step = MethodStep {
            method_id: method_id.into(),
            role: role.into(),
            fit_inputs: take(params, FIT_INPUTS)?.unwrap_or_default(),
            allow_training_rows_in_artifact: consent,
            augmentation_policy: (operator.augmentation_policy)
                .filter(|_| role == "augmenter")
                .cloned(),
            params: std::mem::take(params),
        };
        step.params.remove("method_id");
        if self.weigh_units {
            super::dsl_units::weigh_step(self.catalog.method(method_id)?, &mut step)?;
        }
        let method = Arc::new(self.catalog.method(method_id)?.clone());
        step.params = method.typed_params(&step.params);
        step.admit(&method, &self.target_names)?;
        *params = step.bound_params(&self.target_names)?;
        let described = match host::describe_step(method_id, role, params) {
            // A search may leave values unknown. The assembled steps still name their
            // parameters even when a nested setting could not be applied.
            Err(_) if searched => {
                let mut base = params.clone();
                base.retain(|name, _| !name.contains("__"));
                if base.len() == params.len() {
                    None
                } else {
                    host::describe_step(method_id, role, &base).ok().flatten()
                }
            }
            described => described?,
        };
        if method.kind.as_deref() == Some(host::HOST_METHOD_KIND) {
            let open = method.capabilities.contains("open_params");
            let fixed = host::operator_params(params);
            if !open && !method.params.is_empty() {
                for name in fixed.keys() {
                    let outer = name.split_once("__").map(|(outer, _)| outer);
                    if method
                        .param(name)
                        .or_else(|| method.param(outer?))
                        .is_none()
                    {
                        return Err(unknown_parameter(method_id, name, &method.params).into());
                    }
                }
            } else if let Some(step) = described
                .as_ref()
                .filter(|step| !step.capabilities.contains("open_params"))
            {
                let names = fixed.keys().chain(tried.iter().map(|(name, _)| name));
                for name in names {
                    if step.params.iter().any(|param| param.name == *name) {
                        continue;
                    }
                    // A trial can replace one of the steps of a composition.
                    let outer = name.split_once("__").map(|(outer, _)| outer);
                    let changes = tried.iter().filter(|(key, _)| Some(key.as_str()) == outer);
                    let mut choices = changes.flat_map(|(key, choices)| {
                        choices.iter().flatten().map(move |value| (key, value))
                    });
                    if !choices.any(|(key, value)| {
                        let mut model = params.clone();
                        model.insert(key.clone(), value.clone());
                        let other = host::describe_step(method_id, role, &model).ok().flatten();
                        other
                            .is_some_and(|step| step.params.iter().any(|param| param.name == *name))
                    }) {
                        return Err(unknown_parameter(method_id, name, &step.params).into());
                    }
                }
            }
        }
        self.columns
            .note(method_id, params, searched, described.as_ref());
        if let Some(step) = described {
            self.inner_folds.extend(step.inner_folds);
            let apart = self.catalog.method(method_id)?;
            let apart = self.several_sources && apart.capabilities.contains("reads_sources");
            let sources = match searched {
                true if apart => sources_of_models(method_id, role, params, &tried),
                _ => step.sources,
            };
            if self.several_sources && !sources.is_empty() {
                params.insert(dag_ml_core::OPERATOR_SOURCES_PARAM.into(), json!(sources));
            }
        }

        params.extend(before_split.map(|steps| (SPLIT_STEPS_PARAM.into(), steps)));
        params.extend(fill.map(|value| (dag_ml_core::FILL_MISSING_PARAM.into(), value)));
        if operator.kind == NodeKind::Model && self.target_names.len() > 1 {
            if let Some(name) = &self.predicted {
                let index = self.target_names.iter().position(|other| other == name);
                params
                    .entry("native_target_index".into())
                    .or_insert(json!(index));
            }
        }
        if role == "regressor" && self.catalog.nearest_class {
            params.insert(crate::methods::NEAREST_CLASS.into(), json!(self.classes));
        }
        self.seen.push(step);
        Ok(())
    }

    /// The target named by the models. One recipe predicts all targets or one.
    pub(super) fn named_target(&self) -> Result<Option<String>, String> {
        let mut named = BTreeSet::new();
        for step in &self.seen {
            if matches!(step.role.as_str(), "regressor" | "classifier") {
                for input in ["y", "labels"] {
                    if let Some(name) = step
                        .fit_inputs
                        .get(input)
                        .and_then(|v| v["target"].as_str())
                    {
                        named.insert(name.to_string());
                    }
                }
            }
        }
        if named.len() > 1 {
            return Err("the models of one recipe must predict the same target".into());
        }
        Ok(named.pop_first())
    }
}

fn unknown_parameter(method: &str, name: &str, params: &[NativeParam]) -> String {
    let names = params
        .iter()
        .map(|param| param.name.as_str())
        .collect::<Vec<_>>();
    format!(
        "`{method}` has no parameter `{name}`. Its parameters are {}",
        names.join(", ")
    )
}

/// The values that the models of a search give to one parameter. None: the one of the step.
type Tried = (String, Vec<Option<Value>>);

/// The sources that the models of a search read, from the operator of each one. Empty, which
/// means every source, when one of them does not say it. The operator answers for at most 1000
/// combinations, numbers last. It then answers for each value of the other parameters alone.
fn sources_of_models(
    method_id: &str,
    role: &'static str,
    params: &BTreeMap<String, Value>,
    tried: &[Tried],
) -> Vec<String> {
    let with = |model: &BTreeMap<String, Value>, name: &String, value: &Option<Value>| {
        let mut model = model.clone();
        model.extend(value.clone().map(|value| (name.clone(), value)));
        model
    };
    let numbers = |(_, values): &&Tried| values.iter().flatten().all(Value::is_number);
    let (last, first): (Vec<_>, Vec<_>) = tried.iter().partition(numbers);
    let (mut models, mut alone) = (vec![params.clone()], Vec::new());
    for (name, values) in first.into_iter().chain(last) {
        if !values.is_empty() && models.len() * values.len() > 1000 {
            alone.extend(values.iter().map(|value| with(params, name, value)));
            continue;
        }
        let each = models.iter();
        let each = each.flat_map(|model| values.iter().map(|value| with(model, name, value)));
        models = each.collect();
    }
    if !models.is_empty() {
        models.extend(alone);
    }
    let mut read = BTreeSet::new();
    for model in &models {
        match host::describe_step(method_id, role, model) {
            Ok(Some(step)) if !step.sources.is_empty() => read.extend(step.sources),
            _ => return Vec::new(),
        }
    }
    read.into_iter().collect()
}

/// The values that stand for those of a trial: each one of a list or of a few whole numbers,
/// and the two ends of another range. None for lists of numbers.
fn values_of_trials(values: &DslTuningValues) -> Vec<Value> {
    let few = |all: &Vec<Value>| values.choices().is_some() || all.len() <= 8;
    let ends = || match &values.domain {
        DslTuningDomain::Range(range) => {
            let end = |end: f64| match range.kind {
                DslTuningRangeKind::Int => json!(end as i64),
                DslTuningRangeKind::Float => json!(end),
            };
            vec![end(range.low), end(range.high)]
        }
        _ => Vec::new(),
    };
    values.grid().ok().filter(few).unwrap_or_else(ends)
}

/// Write the default of each searched parameter that the operator has, and the searched
/// values in its type. The request then names each parameter that the trials or the final
/// model replace.
fn write_searched(
    searched: Vec<(&str, DslSearchedParameter<'_>)>,
    method: &N4mManifestMethod,
    params: &mut BTreeMap<String, Value>,
    shared: bool,
) -> Result<Vec<Tried>, String> {
    let mut tried = Vec::new();
    for (name, values) in searched {
        // `verbose` beside a model is the text of a network that trains by epochs. Another
        // model has it among its own parameters only.
        if name == "verbose"
            && matches!(values, DslSearchedParameter::Value(_))
            && !method.capabilities.contains(host::WATCHED_TRAINING)
        {
            continue;
        }
        if RESERVED.contains(&name) {
            return Err(format!(
                "`{name}` is written by Core; a search cannot change it"
            ));
        }
        // `<outer>__<inner>` is in the value of the parameter `<outer>`.
        let outer = name.split_once("__").map(|(outer, _)| outer);
        let own = method.param(name);
        let open = method.capabilities.contains("open_params");
        let open = open.then(|| NativeParam {
            name: name.into(),
            required: false,
            param_type: "any".into(),
            choices: Vec::new(),
            default: None,
        });
        let listed = own.or_else(|| method.param(outer?));
        let Some(param) = listed.or(open.as_ref()) else {
            // A pipeline search can name a parameter of another choice of model.
            if !shared && method.kind.as_deref() == Some(host::HOST_METHOD_KIND) {
                return Err(unknown_parameter(&method.method_id, name, &method.params));
            }
            continue;
        };
        let fits = |value: &Value| {
            let number = value.as_f64();
            match param.param_type.as_str() {
                "any" => true,
                "double" => number.is_some(),
                "int" => number.is_some_and(|number| number.fract() == 0.0),
                "bool" => value.is_boolean(),
                "enum" => param.choices.iter().any(|choice| value == choice),
                "double_array" | "int_array" => value.is_array(),
                _ => false,
            }
        };
        let refused = |value: &dyn std::fmt::Display| {
            let kind = &param.param_type;
            Err(format!(
                "`{name}` has the type `{kind}`, and the search has {value}"
            ))
        };
        let write = |value: &mut Value| {
            if !fits(value) {
                return refused(value);
            }
            let typed = BTreeMap::from([(name.to_string(), value.take())]);
            *value = method.typed_params(&typed).remove(name).unwrap_or_default();
            Ok(())
        };
        // Some models keep the value of the step.
        let mut models = vec![None];
        match values {
            DslSearchedParameter::Value(value) => {
                write(value)?;
                models.push(Some(value.clone()));
            }
            DslSearchedParameter::Values(values) => {
                match &mut values.domain {
                    DslTuningDomain::Choices { values, .. } => {
                        values.iter_mut().try_for_each(write)?;
                    }
                    DslTuningDomain::Range(range) => {
                        let whole = range.kind == DslTuningRangeKind::Int;
                        let kind = param.param_type.as_str();
                        if !matches!((kind, whole), ("any" | "double", _) | ("int", true)) {
                            refused(&"a range of numbers")?;
                        }
                    }
                    DslTuningDomain::SortedTuple { .. } if !fits(&json!([])) => {
                        refused(&"lists of numbers")?
                    }
                    DslTuningDomain::SortedTuple { .. } => {}
                }
                models.truncate(usize::from(values.when.is_some()));
                models.extend(values_of_trials(values).into_iter().map(Some));
            }
        }
        tried.push((name.to_owned(), models));
        if !params.contains_key(&param.name) {
            // The operator of a host has its own default, as `max_depth` in scikit-learn.
            let nothing = (param.param_type == "any").then(crate::methods::host::not_given);
            let default = param.default.clone().or(nothing).ok_or_else(|| {
                format!("`{name}` has no default; write a value, which the search replaces")
            })?;
            params.insert(param.name.clone(), default);
        }
    }
    Ok(tried)
}

pub(super) const COPIES_TRAIN: &str = "A copy trains where its row trains, and no score counts it";

/// Refuse, before any fit, copies that the data or the next steps do not allow, and count the
/// others for the user.
pub(super) fn check_augmentations(
    graph: &GraphSpec,
    catalog: &Catalog,
    facts: &TrainingFacts,
    weigh_units: bool,
    notices: &mut Vec<String>,
) -> Result<Vec<String>, RunError> {
    let mut warnings = Vec::new();
    let rows = facts.relations.records.len();
    for node in &graph.nodes {
        let step = SampleAugmentation::of(&node.params).map_err(|e| e.to_string())?;
        let Some(step) = step else { continue };
        let refused = |detail: &str| {
            let step = step.step + 1;
            format!("sample_augmentation, step {step}: {detail}")
        };
        let others = step.augmenters.iter().map(|other| &other.params);
        for (at, params) in std::iter::once(&node.params).chain(others).enumerate() {
            let id = params["method_id"].as_str().unwrap_or_default();
            let method = catalog.method(id)?;
            let alone = step.augmenters.is_empty() && step.balance.is_none();
            if !alone && method.makes_targets() {
                return Err(refused(&format!("`{id}` mixes the targets of two rows; use it alone in its step and without `balance`")).into());
            }
            if method.makes_targets() && step.scope(at) == Some(VariationScope::Sample) {
                return Err(refused(&format!("`{id}` mixes two rows, so it needs all of them in one call; leave `variation_scope: sample` out")).into());
            }
            if weigh_units && method.makes_targets() {
                return Err(refused(&format!("`{id}` mixes the targets of two rows, which can be of two independent units, and each unit counts once: use an augmenter that changes the spectra only")).into());
            }
        }
        if weigh_units && step.balance.is_some() {
            return Err(refused("`balance` makes copies so that some rows count more, and each independent unit counts once, whatever its copies: use `count`, or leave `independent_unit_ids` out").into());
        }
        let copies = match (&step.balance, step.count.unwrap_or(1)) {
            (Some(by), _) => format!("copies that balance `{by}`"),
            (None, 1) => format!("1 copy of each of the {rows} training rows"),
            (None, count) => format!("{count} copies of each of the {rows} training rows"),
        };
        notices.push(format!(
            "sample_augmentation, step {}: adds {copies}. {COPIES_TRAIN}",
            step.step + 1
        ));
        let regression = catalog.task == TrainingTask::Regression;
        match step.balance.as_deref() {
            Some("y") if facts.target_names.len() != 1 => {
                return Err(refused("`balance: y` needs one target column; the data has several. Balance by a metadata column, or use `count`").into());
            }
            Some("y") if !regression && step.intervals.is_some() => {
                let step = step.step + 1;
                warnings.push(format!("sample_augmentation, step {step}: the intervals of the target have no effect: this task has classes"));
            }
            Some(column) if column != "y" => {
                let rows = &facts.relations.records;
                let text = |row: &SampleRelation| row.metadata.get(column)?.cell_text();
                if rows.iter().any(|row| text(row).is_none()) {
                    return Err(refused(&format!("`balance: {column}` needs this metadata column, with one value for each row")).into());
                }
            }
            _ => {}
        }
        let mixes = catalog.method(node.params["method_id"].as_str().unwrap_or_default())?;
        let in_rows =
            |node: &dag_ml_core::NodeSpec| node.metadata.contains_key("dsl_branch_view_plan");
        let in_group = in_rows(node);
        let mut next = Vec::from_iter(mixes.makes_targets().then_some(&node.id));
        while let Some(id) = next.pop() {
            let edges = graph.edges.iter().filter(|edge| &edge.source.node_id == id);
            next.extend(edges.map(|edge| &edge.target.node_id));
            let node = graph.nodes.iter().find(|node| &node.id == id);
            // In the list of a group, both rows of a mix are rows of the group.
            let separates = |node: &dag_ml_core::NodeSpec| {
                node.kind == NodeKind::Exclude || (!in_group && in_rows(node))
            };
            if node.is_some_and(separates) {
                return Err(RunError::unsupported(refused(
                    "a mix of two rows follows neither of them in `exclude` or in a branch by filter, tag or metadata; write the augmentation after them",
                )));
            }
        }
    }
    Ok(warnings)
}

fn take<T: serde::de::DeserializeOwned>(
    params: &mut BTreeMap<String, Value>,
    key: &str,
) -> Result<Option<T>, String> {
    params
        .remove(key)
        .map(|value| serde_json::from_value(value).map_err(|e| format!("{key}: {e}")))
        .transpose()
}

/// The graph of a recipe without charts for sources that have only their names, with the rules
/// of the columns of its operators and the methods of its task.
pub(super) fn graph_for_sources(
    recipe: &DslTrainingRecipe,
    manifest: N4mManifest,
    needs: &DslHostNeeds,
    sources: &[String],
) -> Result<(DslRecipeGraph, ColumnRules, N4mManifest), RunError> {
    let refused = |e: DagMlError| RunError::from(e);
    let controllers = Catalog::controllers(&mut manifest.clone(), TrainingTask::Regression)?;
    let reading = TargetReading {
        task: TrainingTask::Classification,
        two_classes: true,
    };
    let task_of = |model: &str| super::dsl_task::model_task(&manifest, model);
    let chosen = recipe
        .task(&controllers, &task_of, reading)
        .map_err(refused)?;
    let catalog = Catalog::live(manifest, needs, chosen)?;
    let target = ["y".to_string()];
    let mut operators = Operators::new(&catalog, &target, None);
    operators.several_sources = sources.len() > 1;
    let read = compile_recipe_graph(
        recipe,
        &catalog.controllers,
        sources,
        chosen.task,
        &mut |operator| {
            // A step can name its target, and nobody gave the names.
            if let Some(Value::Object(inputs)) = operator.params.get_mut(FIT_INPUTS) {
                inputs.retain(|input, _| !["y", "labels"].contains(&input.as_str()));
            }
            operators.admit(operator, recipe.tuning.is_some())
        },
    )
    .map_err(refused)?;
    let columns = operators.columns;
    Ok((read, columns, catalog.manifest))
}

/// The sources that the results of `recipe` read, whatever its folds, before anything is computed
/// from them. Every one when there is no choice, and for a recipe without a graph, whose run says
/// what is wrong.
pub(super) fn sources_before_run(
    recipe: &DslTrainingRecipe,
    manifest: &N4mManifest,
    sources: &[String],
) -> BTreeSet<String> {
    let read = || {
        if sources.len() == 1 {
            return None;
        }
        let mut recipe = recipe.clone().without_charts();
        if recipe.host_needs().ok()?.transfer.is_some() {
            recipe = recipe.with_transfer_steps(&[]).ok()?;
        }
        crate::generation::seed_draws(&mut recipe).ok()?;
        let needs = recipe.host_needs().ok()?;
        let (graph, ..) = graph_for_sources(&recipe, manifest.clone(), &needs, sources).ok()?;
        let read = dag_ml_core::sources_read(&graph.graph, sources);
        Some(read.into_iter().map(str::to_owned).collect())
    };
    read().unwrap_or_else(|| sources.iter().cloned().collect())
}

/// Whether the recipe names a splitter that reads the spectra, which are those of every source.
pub(super) fn splits_spectra(
    recipe: &DslTrainingRecipe,
    manifest: &N4mManifest,
) -> Result<bool, String> {
    let recipe = serde_json::to_string(recipe).map_err(|e| e.to_string())?;
    let mut splitters = manifest.methods.iter().filter(|method| {
        let splits = method.roles.iter().any(|role| role.as_str() == "splitter");
        splits && method.inputs.get("x").is_none_or(|need| need != "none")
    });
    Ok(splitters.any(|method| {
        let id = &method.method_id;
        [format!("\"n4m:{id}\""), format!("\"{id}\"")]
            .iter()
            .any(|name| recipe.contains(name))
    }))
}

/// Only a search over a whole step can introduce another operator.
fn operator_choices<'a>(
    dsl: &'a Value,
    space: Option<&'a mut Value>,
) -> impl Iterator<Item = &'a mut Value> {
    let steps = dag_ml_core::DslStepNames::of(dsl);
    space
        .and_then(Value::as_object_mut)
        .into_iter()
        .flatten()
        .filter_map(move |(name, choices)| steps.is_step(name).then_some(choices))
}

/// Name the language and write the step of each operator of a recipe, and give those of the
/// hosts.
pub(super) fn read_operators(
    pipeline: &mut Value,
    methods: &N4mManifest,
) -> Result<BTreeMap<String, N4mManifestMethod>, String> {
    let mut hosted = BTreeMap::new();
    let session = host::host_session();
    crate::methods::host_metric::bind(pipeline, session.as_deref())?;
    let mut bind =
        |value: &mut Value| host::bind_references(value, session.as_deref(), &mut hosted);
    let Some(dsl) = pipeline.get_mut("dsl") else {
        return Ok(hosted);
    };
    bind(dsl)?;
    let written = dsl.clone();
    for choices in operator_choices(&written, pipeline.pointer_mut("/tuning/space")) {
        bind(choices)?;
    }
    let roles = |reference: &str| {
        let native = reference.strip_prefix("n4m:");
        let mut methods = methods.methods.iter();
        let native = methods.find(|method| Some(method.method_id.as_str()) == native);
        native
            .or_else(|| hosted.get(reference))
            .map(|method| &method.roles[..])
    };
    place_operators(&mut pipeline["dsl"], &roles);
    Ok(hosted)
}

/// The names of the splitters of this step, when none of them reads groups.
pub(super) fn splitters_without_groups<'a>(
    split: Option<&Value>,
    manifest: &'a N4mManifest,
) -> Option<Vec<&'a str>> {
    let split = split?.to_string();
    let methods = manifest.methods.iter();
    let used = methods.filter(|method| {
        let hosted = method.kind.as_deref() == Some(host::HOST_METHOD_KIND);
        let owner = if hosted { "" } else { "n4m:" };
        let name = json!(format!("{owner}{}", method.method_id));
        method.roles.contains(&N4mRole::Splitter) && split.contains(&name.to_string())
    });
    let used = used.collect::<Vec<_>>();
    let grouped = used.iter().any(|method| method.uses("groups"));
    let names = used
        .iter()
        .filter_map(|method| method.method_id.rsplit('.').next());
    (!used.is_empty() && !grouped).then(|| names.collect())
}

/// The final model of classifiers learns from their class probabilities, and their mean reads them.
pub(super) fn check_probabilities(
    request: &TrainingRequest,
    catalog: &Catalog,
) -> Result<(), String> {
    let models = request.graph.nodes.iter();
    let models = models.filter(|node| node.kind == NodeKind::Model);
    for node in models.filter(|node| node.metadata.contains_key("auxiliary_prediction_ports")) {
        let id = &node.params[dag_ml_core::ESTIMATOR_METHOD_PARAM];
        let id = id.as_str().unwrap_or_default();
        if !catalog.method(id)?.capabilities.contains("predict_proba") {
            return Err(format!(
                "`{id}` gives no class probabilities; a stack or a mean of classifiers needs them"
            ));
        }
    }
    Ok(())
}

/// Every generated pipeline ends in a model of the dataset's task.
pub(super) fn check_terminal_role(
    request: &TrainingRequest,
    chosen: RecipeTask,
) -> Result<(), String> {
    let (expected, other) = match chosen.task {
        TrainingTask::Classification => ("controller:n4m.classifier", "controller:n4m.regressor"),
        TrainingTask::Regression => ("controller:n4m.regressor", "controller:n4m.classifier"),
    };
    // The models that a merge joins end the pipeline together, before it.
    let nodes = request.graph.nodes.iter();
    let joins = nodes.filter(|node| joins_models(node));
    let joins = joins.map(|node| &node.id).collect::<BTreeSet<_>>();
    let edges = request.graph.edges.iter();
    let read = edges
        .filter(|edge| !joins.contains(&edge.target.node_id))
        .map(|edge| &edge.source.node_id)
        .collect::<BTreeSet<_>>();
    for node in &request.graph.nodes {
        let reference = node.operator.as_ref().and_then(Value::as_str);
        let runs = |controller: &str| {
            let mut manifests = request.controller_manifests.iter();
            let manifest = manifests.find(|one| one.controller_id.as_str() == controller);
            let selectors = manifest.map(|manifest| &manifest.operator_selectors);
            let mut selectors = selectors.into_iter().flatten();
            reference.is_some_and(|name| selectors.any(|one| one.refs.contains(name)))
        };
        // A residual model ends in the fusion of two regressors.
        let ends = !read.contains(&node.id)
            && !joins.contains(&node.id)
            && !node.metadata.contains_key("residual_fusion_for");
        let fits = runs(expected) || chosen.nearest_class && runs(other);
        if ends && !fits {
            let name = reference.unwrap_or(node.id.as_str());
            let (learns, task) = match chosen.task {
                TrainingTask::Classification => ("numbers", "classification"),
                TrainingTask::Regression => ("classes", "regression"),
            };
            return Err(match runs(other) {
                true => format!(
                    "`{name}` learns {learns}, and the dataset declares a {task}: change the model, \
                     or declare no `task_type` and the model decides"
                ),
                false => format!("the pipeline ends with `{name}`, which is not a model: write a model step after it"),
            });
        }
    }
    Ok(())
}
