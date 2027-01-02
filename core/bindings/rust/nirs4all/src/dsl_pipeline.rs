//! Native pipelines written in the DAG-ML DSL. DAG-ML expands the recipe,
//! assembles the graph and signs the request. This module supplies the Methods
//! catalog, the dataset facts and the native parameters of each operator.
use super::*;
use dag_ml_core::plan::RefitScope;
use dag_ml_core::training::CvArtifactRetention;
use dag_ml_core::{
    compile_recipe_graph, compile_training_request_with_places, inner_folds_warning, joins_models,
    CellText, ColumnCount, ColumnFacts, DagMlError, DslDatasetRule, DslHostNeeds,
    DslOperatorBinding, DslRecipeGraph, DslSearchedParameter, DslTrainingRecipe, DslTuningDomain,
    DslTuningRangeKind, DslTuningValues, GraphSpec, NodeKind, PortKind, RecipeTask,
    SampleAugmentation, SampleId, SampleRelation, TargetReading,
    TrainingDataFacts, TrainingRecipeRefusal, TrainingTargetFacts, TrainingTask, UnplacedRows,
    VariationScope, DSL_SURVIVORS_METADATA_KEY, DSL_TRAINING_RECIPE_METADATA_KEY,
    SPLIT_STEPS_PARAM, TARGET_UNITS_LEFT_OUT, TEST_SPLIT_UNUSED,
};
use nirs4all_io_core::fold_rows::{
    declare_split_groups, groups_to_metadata, join_unnamed_samples, take_groups,
};
use serde::Deserialize;
use serde_json::{json, Map};

use super::dsl_aggregation::Aggregate;
use super::dsl_columns::{self, ColumnRules, RecipeColumns};
use super::dsl_cut_target::{Cut, CUT_POINTS, CUT_TARGETS};
use super::dsl_metadata_filter::{excluded_rows, REASON};
use super::dsl_repetitions::{applied_step, one_row_per_sample};
use super::dsl_roles::place_operators;
use super::dsl_rows::{
    first_rows, group_of_rows, hold_out_fold, hold_out_split, listed_folds_of, read_validation,
    recipe_for_rows, rows_of, unplaced_rows, EXCLUDED_ROWS,
};
use super::dsl_series::{has_series, summarized};
use super::dsl_sources::{paired_sources, Features, LACKED, REFERENCE};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use crate::methods::{host, NotGiven, ShownSteps};
use crate::methods_contracts::{
    unused_operands, MethodStep, N4mManifest, N4mManifestMethod, N4mRole, NativeParam,
    TrainingFacts,
};
use crate::native_pipeline_contract::DSL_PIPELINE_SCHEMA;
use crate::run_output::RunOutput;
use crate::runs::RunError;
use dag_ml_results::store::{KeepPredictions, RunStore};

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

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    pipeline: DslTrainingRecipe,
    operands: Option<crate::methods::MethodsDatasetOperands>,
    folds: Option<Value>,
    /// `holdout_train`: the final model does not learn from the validation rows of the only fold.
    refit_scope: Option<RefitScope>,
    /// The file of the finished trials of `tuning` or `finetune_params`. See `dsl_search::trials_file`.
    search_checkpoint: Option<Value>,
    /// Scores by sample beside the scores by row.
    aggregate: Option<Aggregate>,
    /// The metadata column with the sample of each row, whose names are the `origin_ids`. The
    /// training rows without a name stay in one part of each fold.
    repetition: Option<String>,
    /// Whether the results name the charts of the recipe, which the host draws.
    #[serde(default)]
    charts: bool,
    /// The name of the dataset in the results, when it is not its own.
    dataset_name: Option<String>,
    /// The outputs of a model that no target scores. See `dsl_unscored`.
    prediction_names: Option<Vec<String>>,
    /// The numbers that the rows have in the results, when the user left rows out of the record.
    row_numbers: Option<Vec<usize>>,
    /// `default`, `all` (also the training rows of each fold) or `scores`.
    #[serde(default)]
    keep_predictions: KeepPredictions,
    #[serde(default)]
    keep_models: KeepModels,
}

/// The fitted models that a run keeps.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
enum KeepModels {
    /// Those that learned from all the training rows.
    #[default]
    Refits,
    /// Also those of the folds of each refitted model, or of the best one without a refit.
    All,
}

/// Where the results say that the run keeps the models of its folds.
pub(crate) const KEEP_MODELS: &str = "keep_models";

/// The rows that trained a recipe before, as the fold set of its run.
const FIRST_ROWS: &str = "first_rows";
/// The task of a dataset that declares none, as the models of the recipe decided it.
pub(crate) const LEARNED_TASK: &str = "learned_task";
/// The classes of each target that the training rows have, when they are numbers. The names of
/// other classes are in the output of the model.
pub(crate) const CLASS_VALUES: &str = "class_values";

struct Catalog {
    manifest: N4mManifest,
    controllers: Vec<ControllerManifest>,
    task: TrainingTask,
    /// A classifier learns from the class probabilities of others.
    stacks_classes: bool,
    averages_classes: bool,
    /// A regressor predicts one of two classes.
    nearest_class: bool,
}

/// The methods of the library of Methods.
fn methods_manifest(library: &Path) -> Result<N4mManifest, String> {
    let _runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let json = n4m::roles::manifest_json().map_err(|e| e.to_string())?;
    N4mManifest::from_json(&json).map_err(|e| e.to_string())
}

impl Catalog {
    /// The controllers of the methods, which each have the role of the task.
    fn controllers(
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

    fn live(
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

    fn method(&self, method_id: &str) -> Result<&N4mManifestMethod, String> {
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
    fn random_state(&self, request: &TrainingRequest, seeded: bool) -> Value {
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
struct Operators<'a> {
    catalog: &'a Catalog,
    target_names: &'a [String],
    /// The one target that the models predict, when the recipe names it.
    predicted: Option<String>,
    /// The numbers of the two classes that a regressor chooses from.
    classes: Vec<f64>,
    /// Every operator of every generated pipeline. The recipe type checks
    /// parameters, retained rows, fit inputs and operands.
    seen: Vec<MethodStep>,
    /// A step on the target came before.
    target_step: bool,
    /// A unit has several training rows and counts once: a step that learns needs weights.
    weigh_units: bool,
    /// The dataset has several sources.
    several_sources: bool,
    /// The folds come from the spectra of every source.
    splits_spectra: bool,
    /// The operators of a host that make folds of their own from the rows of a fit.
    inner_folds: BTreeSet<String>,
    /// The operators that were trained before the run.
    trained: BTreeSet<String>,
    columns: ColumnRules,
}

impl<'a> Operators<'a> {
    fn new(catalog: &'a Catalog, target_names: &'a [String], predicted: Option<String>) -> Self {
        Self {
            catalog,
            target_names,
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

    fn admit(&mut self, operator: DslOperatorBinding<'_>, shared: bool) -> dag_ml_core::Result<()> {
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
        let method = std::sync::Arc::new(self.catalog.method(method_id)?.clone());
        step.params = method.typed_params(&step.params);
        step.admit(&method, self.target_names)?;
        *params = step.bound_params(self.target_names)?;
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
    fn named_target(&self) -> Result<Option<String>, String> {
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

const COPIES_TRAIN: &str = "A copy trains where its row trains, and no score counts it";

/// Refuse, before any fit, copies that the data or the next steps do not allow, and count the
/// others for the user.
fn check_augmentations(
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

fn data_facts(
    facts: &TrainingFacts,
    task: TrainingTask,
    targets: &[String],
) -> Result<TrainingDataFacts, String> {
    Ok(TrainingDataFacts {
        envelope: facts.envelope.clone(),
        relations: facts.relations.clone(),
        feature_set_id: facts.feature_set_id.clone(),
        source_ids: vec![facts.source_id.clone()],
        joined_sources: Vec::new(),
        presence_columns: false,
        absent_samples: BTreeMap::new(),
        copied_rows: false,
        repetition_step: None,
        targets: facts
            .target_names
            .iter()
            .zip(&facts.class_labels)
            .filter(|(name, _)| targets.contains(name))
            .map(|(name, class_labels)| TrainingTargetFacts {
                name: name.clone(),
                unit: None,
                class_labels: class_labels.clone(),
            })
            .collect(),
        task,
        input_sample_ids: facts
            .input_sample_ids
            .as_ref()
            .map(|ids| ids.iter().map(SampleId::new).collect())
            .transpose()
            .map_err(|e: dag_ml_data_crate::DataError| e.to_string())?,
        declared_folds: facts.declared_folds.clone(),
        declared_fold_ids: facts.declared_fold_ids.clone(),
        refit_scope: RefitScope::FullTrain,
        sample_classes: BTreeMap::new(),
        applied_steps: Vec::new(),
    })
}

/// The names of all the rows of the dataset, in its order. `numbers` gives the places of the rows of
/// the record `written`, when the run leaves some of the dataset out. Repetitions joined in one
/// `joined` row have the names of the provider.
fn dataset_names<'a>(
    written: &'a Value,
    numbers: Option<&[usize]>,
    provider: &'a DatasetPackageMethodsProvider,
    joined: bool,
) -> Vec<&'a str> {
    let named = written["dataset"]["sample_ids"].as_array();
    let named = named.filter(|_| !joined).into_iter().flatten();
    let mut sample_ids = named.filter_map(Value::as_str).collect::<Vec<_>>();
    if let Some(numbers) = numbers.filter(|_| !sample_ids.is_empty()) {
        // The rows of `score_data` and `test_data` follow those of the dataset.
        let next = numbers.iter().max().map_or(0, |last| last + 1);
        let more = sample_ids.len().saturating_sub(numbers.len());
        let named = std::mem::replace(&mut sample_ids, vec![""; next + more]);
        for (number, name) in numbers.iter().copied().chain(next..).zip(named) {
            sample_ids[number] = name;
        }
    }
    if sample_ids.is_empty() {
        let rows = provider.dataset_rows().records.iter();
        sample_ids.extend(rows.map(|row| row.sample_id.as_str()));
    }
    sample_ids
}

/// Train a DSL recipe with CV/OOF selection and refit.
pub(super) fn run_dsl_pipeline(
    record: &Value,
    source_id: &str,
    library: &Path,
    run_id: &str,
) -> Result<RunOutput, RunError> {
    let (dataset, mut fields) = split_record(record)?;
    let written = crate::written_recipe::read(&record["pipeline"], record)?;
    crate::written_recipe::place(written, &mut fields)?;
    let first = &record["retrain_of"];
    let plan = &first["package"]["effective_plan"];
    if let Some(folds) = plan.get("fold_set") {
        let known = &plan["campaign"]["metadata"];
        let first = first_rows(folds, known, dataset);
        fields.insert(FIRST_ROWS.into(), first);
    }
    run_dsl_fields(dataset, fields.into(), source_id, library, run_id)
}

/// The dataset of a record, and the other fields. The numbers are read where they are: a
/// copy can take longer than a fit.
fn split_record(record: &Value) -> Result<(&Value, Map<String, Value>), String> {
    let dataset = record
        .get("dataset")
        .ok_or("run with a DSL recipe: missing field `dataset`")?;
    let fields = record.as_object().into_iter().flatten();
    let fields = fields.filter(|(name, _)| {
        !["dataset", "retrain_of"].contains(&name.as_str())
            && !crate::run_options::RUN_OPTIONS.contains(&name.as_str())
    });
    let fields = fields.map(|(name, value)| (name.clone(), value.clone()));
    Ok((dataset, fields.collect()))
}

/// Run the recipe of these fields on this dataset.
pub(crate) fn run_dsl_fields(
    dataset: &Value,
    recipe: Value,
    source_id: &str,
    library: &Path,
    run_id: &str,
) -> Result<RunOutput, RunError> {
    let (started, name) = (crate::clock::now(), recipe["pipeline"]["dsl"]["id"].clone());
    #[cfg(not(target_arch = "wasm32"))]
    let dataset_name = match &recipe["dataset_name"] {
        Value::Null => dataset["dataset"]["name"].clone(),
        name => name.clone(),
    };
    let named = name.as_str().unwrap_or_default().to_owned();
    let run = || match fit_dsl_fields(dataset, recipe, source_id, library, run_id, Purpose::Run)? {
        DslFit::Scored(mut run) => {
            run.1.run.name = named;
            run.1.run.started = started;
            run.1.run.completed = crate::clock::now();
            Ok::<_, RunError>(DslFit::Scored(run))
        }
        fit => Ok(fit),
    };
    #[cfg(not(target_arch = "wasm32"))]
    let run = || crate::run_workspace::kept(run_id, &name, &dataset_name, run);
    let (record, stores) = match run()? {
        DslFit::Scored(run) => (run.0, vec![Arc::new(run.1)]),
        DslFit::Steps(record) => (record, Vec::new()),
        _ => unreachable!("the purpose is a run"),
    };
    Ok(RunOutput { record, stores })
}

pub(crate) type ScoredRun = (Value, RunStore);

pub(crate) enum DslFit {
    /// The record of a run.
    Scored(Box<ScoredRun>),
    /// One fit on every training row, its recipe, and what it did not use.
    Unscored(
        Box<dag_ml_core::InitialFullRefitPackage>,
        Box<DslTrainingRecipe>,
        Vec<String>,
    ),
    /// The rows after the steps of a recipe without a model.
    Steps(Value),
    /// The folds of the splitter, before any model.
    Split(dag_ml_core::FoldSet),
    Chart(Box<crate::charts::Chart>),
    /// The columns of each step, before any fit.
    Columns(Value),
}

/// What the recipe is read for.
#[derive(Clone, Copy)]
enum Purpose<'a> {
    Run,
    Retrain(KeepSteps<'a>),
    /// The folds of its splitter alone.
    Split,
    FoldChart,
    Diagram,
    /// The columns of its steps alone.
    Columns,
}

/// The states that a fit without folds loads, for the graph of its recipe.
pub(crate) type KeepSteps<'a> = &'a dyn Fn(&GraphSpec) -> Result<UnscoredRetrain, String>;

/// Train a DSL recipe with CV/OOF selection and refit, or fit it once without folds when
/// `keep` is there. Variant `i` of the outcome is pipeline `i` of the ordered expansion.
pub(crate) fn fit_dsl_pipeline(
    record: &Value,
    source_id: &str,
    library: &Path,
    run_id: &str,
    keep: Option<KeepSteps<'_>>,
) -> Result<DslFit, RunError> {
    let (dataset, fields) = split_record(record)?;
    let purpose = keep.map_or(Purpose::Run, Purpose::Retrain);
    fit_dsl_fields(dataset, fields.into(), source_id, library, run_id, purpose)
}

/// The folds or the steps of a recipe, before its run.
pub(super) fn recipe_chart(
    folds: bool,
    item: &Value,
    written: crate::written_recipe::WrittenRecipe,
    library: &Path,
) -> Result<crate::charts::Chart, RunError> {
    let (dataset, mut fields) = if item.get("schema").is_some() {
        (item, Map::new())
    } else {
        split_record(item)?
    };
    crate::written_recipe::place(written, &mut fields)?;
    match fit_dsl_fields(
        dataset,
        fields.into(),
        "",
        library,
        "chart",
        if folds {
            Purpose::FoldChart
        } else {
            Purpose::Diagram
        },
    )? {
        DslFit::Chart(chart) => Ok(*chart),
        _ => unreachable!("the purpose is a chart"),
    }
}

/// The columns that each step of a recipe gives, without a fit. The record is the one of a run,
/// or it has `columns` in place of `dataset`: a number, or the number of each source.
pub fn pipeline_columns(
    record: &Value,
    source_id: &str,
    library: &Path,
) -> Result<Value, RunError> {
    let written = crate::written_recipe::read(&record["pipeline"], record)?;
    if let Some(columns) = record.get("columns") {
        if record.get("dataset").is_some() {
            return Err("pipeline_columns reads `dataset` or `columns`, not both".into());
        }
        let sources = dsl_columns::sources_of(columns)?;
        return columns_of_widths(sources, written.record, source_id, library);
    }
    let (dataset, mut fields) = split_record(record)?;
    crate::written_recipe::place(written, &mut fields)?;
    match fit_dsl_fields(
        dataset,
        fields.into(),
        source_id,
        library,
        "columns",
        Purpose::Columns,
    )? {
        DslFit::Columns(answer) => Ok(answer),
        _ => unreachable!("the purpose is the columns"),
    }
}

/// The answer for these numbers of columns alone. Nobody knows the rows, the targets or the
/// classes then, and nothing is said of them.
fn columns_of_widths(
    mut sources: Vec<(String, usize)>,
    mut recipe: Value,
    source_id: &str,
    library: &Path,
) -> Result<Value, RunError> {
    let refused = |e: DagMlError| RunError::from(e);
    let mut manifest = methods_manifest(library)?;
    let hosted = read_operators(&mut recipe, &manifest)?;
    let recipe: DslTrainingRecipe = Deserialize::deserialize(&recipe)
        .map_err(|e: serde_json::Error| format!("pipeline_columns with a DSL recipe: {e}"))?;
    let places = recipe.step_places().map_err(refused)?;
    let mut recipe = recipe.without_charts();
    crate::generation::seed_draws(&mut recipe)?;
    let needs = recipe.host_needs().map_err(refused)?;
    manifest.methods.extend(hosted.into_values());
    // The steps read the source beside the one that they fit against.
    let reference = needs.target_source.as_ref().and_then(Value::as_u64);
    if let (Some(at @ 0..=1), 2, "") = (reference, sources.len(), source_id) {
        sources.remove(at as usize);
    }
    if !source_id.is_empty() {
        sources.retain(|(name, _)| name == source_id);
    }
    if sources.is_empty() {
        return Err(format!("`columns` has no source `{source_id}`").into());
    }
    let names = sources.iter().map(|(name, _)| name.clone());
    let names = names.collect::<Vec<_>>();
    let (read, rules, manifest) = graph_for_sources(&recipe, manifest, &needs, &names)?;
    let presence = sources.len() > 1 && needs.fills_missing_sources;
    let sources = sources.into_iter().map(|(name, columns)| match presence {
        // A source that lacks samples has one more column.
        true => (name, ColumnCount::Unknown),
        false => (name, ColumnCount::Exact(columns)),
    });
    let facts = ColumnFacts {
        sources: sources.collect(),
        predictions: ColumnCount::Unknown,
    };
    let _runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let columns = RecipeColumns::of(&read.graph, &rules, &manifest, &facts)?;
    Ok(columns.answer(&places, &read.steps, &json!(read.choices))?)
}

/// The graph of a recipe without charts for sources that have only their names, with the rules
/// of the columns of its operators and the methods of its task.
fn graph_for_sources(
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
fn sources_before_run(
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
fn splits_spectra(recipe: &DslTrainingRecipe, manifest: &N4mManifest) -> Result<bool, String> {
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
pub(crate) fn operator_choices<'a>(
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
fn read_operators(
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

fn fit_dsl_fields(
    dataset: &Value,
    mut recipe: Value,
    source_id: &str,
    library: &Path,
    run_id: &str,
    purpose: Purpose<'_>,
) -> Result<DslFit, RunError> {
    let mut warnings = Vec::new();
    let parent = RowIdentity::parent_of(dataset);
    let own_rows = parent.as_ref().map(super::training_dataset::parent);
    let (mut joined, mut not_given) =
        super::dsl_more_rows::join(dataset, parent, &mut recipe, &mut warnings)?;
    let unlabelled = &joined.as_ref().unwrap_or(dataset)["dataset"];
    if let Some((groups, warning)) = nirs4all_io_core::dataset_rows::complete_groups(unlabelled) {
        warnings.extend(warning);
        joined.get_or_insert_with(|| dataset.clone())["dataset"]["groups"] = groups;
    }
    if let Some(named) = rows_alone_as_train(joined.as_ref().unwrap_or(dataset)) {
        joined = Some(named);
    }
    let dataset = joined.as_ref().unwrap_or(dataset);
    let first = recipe
        .as_object_mut()
        .and_then(|recipe| recipe.shift_remove(FIRST_ROWS));
    if let Some(first) = first {
        let (kept, warning) = recipe_for_rows(&recipe["pipeline"], dataset, Some(&first))?;
        recipe["pipeline"] = kept;
        warnings.extend(warning);
    }
    let written = dataset;
    let asked = recipe.clone();
    let mut manifest = methods_manifest(library)?;
    let hosted = read_operators(&mut recipe["pipeline"], &manifest)?;
    manifest.methods.extend(hosted.into_values());
    let mut input: Input = Deserialize::deserialize(&recipe).map_err(|e: serde_json::Error| {
        let message = format!("run with a DSL recipe: {e}");
        if e.to_string().starts_with("unknown field") {
            RunError::unsupported(message)
        } else {
            RunError::from(message)
        }
    })?;
    crate::methods::host_metric::keep(&input.pipeline)?;
    let step_places = input.pipeline.step_places()?;
    let charts = match input.charts {
        true => input.pipeline.charts()?,
        false => Vec::new(),
    };
    let columns = &dataset["dataset"]["metadata"];
    let mut colours = charts.iter().filter_map(|chart| chart.column.as_ref());
    if let Some(name) = colours.find(|name| columns.get(name.as_str()).is_none()) {
        return Err(format!(
            "`fold_{name}` shows the folds with the colours of the metadata column `{name}`, \
             which this dataset does not have"
        )
        .into());
    }
    input.pipeline = input.pipeline.without_charts();
    input.pipeline.charts = charts;
    let mut as_written = None;
    let series = if has_series(dataset, source_id) {
        let _runtime = crate::methods::configure_methods_runtime_for_source(library)
            .map_err(|e| e.to_string())?;
        let dsl = serde_json::to_value(&input.pipeline.dsl).map_err(|e| e.to_string())?;
        summarized(dataset, &dsl, source_id)?
    } else {
        None
    };
    if let Some((record, left, without_step)) = &series {
        let left = Deserialize::deserialize(left).map_err(|e: serde_json::Error| e.to_string())?;
        as_written = Some(std::mem::replace(&mut input.pipeline.dsl, left));
        let names = record["dataset"]["sources"]
            .as_array()
            .into_iter()
            .flatten();
        let names = names.filter_map(|source| source["name"].as_str().map(str::to_owned));
        let names = names.collect::<Vec<_>>();
        let every = without_step.is_empty() || splits_spectra(&input.pipeline, &manifest)?;
        let read = (!every).then(|| sources_before_run(&input.pipeline, &manifest, &names));
        let is_read = |name: &String| read.as_ref().is_none_or(|read| read.contains(name));
        if let Some((_, refusal)) = without_step.iter().find(|(name, _)| is_read(name)) {
            return Err(refusal.clone().into());
        }
    }
    let dataset = series.as_ref().map_or(dataset, |(record, ..)| record);
    let mut needs = input.pipeline.host_needs().map_err(|e| e.to_string())?;
    if cfg!(target_arch = "wasm32") && input.search_checkpoint.is_some() {
        return Err(RunError::unsupported(
            "a page has no file for the trials of a search: leave out `storage`, or use \
             Node.js",
        ));
    }
    let finetuned = input.pipeline.tuning.is_none()
        && crate::written_recipe::has_finetune_params(&recipe["pipeline"]["dsl"]);
    if input.search_checkpoint.is_some() && input.pipeline.tuning.is_none() && !finetuned {
        return Err(
            "`search_checkpoint` keeps the trials of `tuning` or `finetune_params`, and this recipe has none".into(),
        );
    }
    if input.pipeline.tuning.is_some()
        && input.search_checkpoint.is_none()
        && crate::run_options::has_checkpoint()
    {
        return Err(
            "`checkpoint` keeps the folds of the winner of `tuning`, and not the trials before it: \
             give `search_checkpoint` another file for them"
                .into(),
        );
    }
    let paired = needs.target_source.as_ref();
    let paired = paired.and_then(|position| paired_sources(dataset, position));
    let source_id = match paired {
        Some((read, _)) if source_id.is_empty() => read,
        _ => source_id,
    };

    let mut given = Cow::Borrowed(dataset);
    let (mut applied_steps, mut notices) = (Vec::new(), Vec::new());
    let (mut transfer, mut groups, mut fold_file) = (None, Vec::new(), None);
    let undeclared = nirs4all_io_core::training_record::is_task_undeclared(dataset);
    let mut chosen = RecipeTask {
        task: TrainingTask::Regression,
        nearest_class: false,
    };
    let mut folds = listed_folds(input.folds.as_ref())?;
    let mut dsl = Value::Null;
    let (mut repetitions, mut unplaced) = (None, UnplacedRows::default());
    let (mut excluded, mut cut_points) = (BTreeMap::new(), None);
    let mut cut_names = Value::Null;
    let mut drawn_rows = None;
    let mut unread_groups = BTreeMap::new();
    // DAG-ML gives the order, and each rule reads the dataset that the one before leaves.
    for rule in needs.dataset_rules() {
        match rule {
            DslDatasetRule::ValidationRows => {
                let scope = &mut input.refit_scope;
                given = read_validation(&needs, dataset, &mut folds, scope, &mut warnings)?;
            }
            DslDatasetRule::TestSplit => {
                applied_steps.extend(needs.test_split.clone());
                if rows_of(&given, &[]).has_test_rows() {
                    warnings.push(TEST_SPLIT_UNUSED.into());
                    continue;
                }
                let first = input.pipeline.clone().without_fold_split();
                let mut recipe = recipe.clone();
                recipe["pipeline"] = json!(first.map_err(|e| e.to_string())?);
                let split = Purpose::Split;
                let fit = fit_dsl_fields(&given, recipe, source_id, library, run_id, split)?;
                let DslFit::Split(folds) = fit else {
                    unreachable!("the purpose is a split");
                };
                notices.extend(hold_out_split(given.to_mut(), &folds)?);
            }
            DslDatasetRule::Transfer => {
                let step = needs.transfer.as_ref();
                let read =
                    |sources: &[String]| sources_before_run(&input.pipeline, &manifest, sources);
                let choice =
                    step.map(|step| dsl_transfer::choose(step, &given, source_id, library, &read));
                transfer = choice.transpose()?;
                if let Some(choice) = &transfer {
                    let chosen = input.pipeline.with_transfer_steps(&choice.steps);
                    input.pipeline = chosen.map_err(|e| e.to_string())?;
                }
            }
            DslDatasetRule::Groups => {
                groups = input.pipeline.split_groups().map_err(|e| e.to_string())?;
                crate::generation::seed_draws(&mut input.pipeline)?;
                if !groups.is_empty() {
                    let declared = declare_split_groups(given.to_mut(), &groups);
                    warnings.extend(declared.map_err(|reason| format!("`group_by`: {reason}"))?);
                } else if let Some(name) = &input.repetition {
                    let ungrouped = given["dataset"]["groups"].is_null();
                    let unnamed = join_unnamed_samples(&mut given, name);
                    let unnamed = unnamed.map_err(|reason| format!("`repetition`: {reason}"))?;
                    if ungrouped && unnamed.is_some() {
                        groups = vec![name.clone()];
                    }
                    warnings.extend(unnamed);
                }
                warnings.extend(transfer.iter().flat_map(|choice| choice.warnings.clone()));
                needs = input.pipeline.host_needs().map_err(|e| e.to_string())?;
            }
            DslDatasetRule::ListedFolds => {
                let (listed, unknown) = listed_folds_of(needs.split.as_ref(), &given)?.unzip();
                fold_file = listed;
                warnings.extend(unknown.flatten());
                let rows = rows_of(&given, &groups);
                let listed = match &mut fold_file {
                    Some(folds) => {
                        warnings.extend(folds.keep_known_rows(&rows)?);
                        folds.named(&rows, None).map_err(|e| e.to_string())?
                    }
                    None => folds.clone().unwrap_or_default(),
                };
                if let Some(warning) = rows.separated_groups(&listed) {
                    unread_groups = group_of_rows(&given);
                    groups_to_metadata(given.to_mut());
                    warnings.push(warning);
                }
                applied_steps.extend(needs.split.iter().filter(|_| fold_file.is_some()).cloned());
                let compares = needs.compares || !input.pipeline.refit.refits();
                let tests = !compares && !rows_of(&given, &[]).has_test_rows();
                if let ([fold], true, true) = (&listed[..], fold_file.is_some(), tests) {
                    notices.extend(hold_out_fold(given.to_mut(), fold)?);
                    fold_file = None;
                }
            }
            DslDatasetRule::SplitterGroups => {
                let unread = splitters_without_groups(needs.split.as_ref(), &manifest);
                let unread =
                    unread.and_then(|names| rows_of(&given, &groups).unread_groups(&names));
                if let Some(warning) = unread {
                    unread_groups = group_of_rows(&given);
                    groups_to_metadata(given.to_mut());
                    warnings.push(warning);
                }
                let joined = rows_of(&given, &groups).joined_groups();
                if let Some((rows, warning)) = joined {
                    take_groups(given.to_mut(), &rows);
                    warnings.push(warning);
                }
            }
            DslDatasetRule::Task => {
                let cut = needs.target.as_ref();
                let cut = cut.and_then(|(step, by)| Cut::of(step, by, &manifest));
                if undeclared {
                    let controllers = Catalog::controllers(&mut manifest.clone(), chosen.task)?;
                    chosen = super::dsl_task::decide(
                        given.to_mut(),
                        &input.pipeline,
                        &manifest,
                        &controllers,
                        cut.is_some(),
                        &mut warnings,
                        &mut notices,
                    )?;
                }
                if given["dataset"]["task_type"] == "classification" && cut.is_none() {
                    let left = input.pipeline.without_target_units();
                    if let Some(left) = left.map_err(|e| e.to_string())? {
                        let before = std::mem::replace(&mut input.pipeline, left).dsl;
                        as_written.get_or_insert(before);
                        warnings.push(TARGET_UNITS_LEFT_OUT.into());
                    }
                }
                dsl = serde_json::to_value(&input.pipeline.dsl).map_err(|e| e.to_string())?;
            }
            DslDatasetRule::Repetitions => {
                repetitions = one_row_per_sample(&given, &dsl, source_id, None)?;
                warnings.extend(repetitions.iter().flat_map(|made| made.warnings.clone()));
                let made = repetitions.as_ref().map(|made| &made.record);
                unplaced = unplaced_rows(made.unwrap_or(&given), &input.pipeline, &excluded)?;
                if !input.pipeline.charts.is_empty() {
                    drawn_rows = Some(crate::charts::Rows::new(&given, made));
                }
            }
            DslDatasetRule::Excludes => {
                let made = repetitions.as_ref().map(|made| &made.record);
                for (step, rows) in excluded_rows(
                    &needs.excludes,
                    made.unwrap_or(&given),
                    input.pipeline.tuning.as_ref(),
                )? {
                    let reasons = rows.iter().map(|id| (id.clone(), REASON.to_owned()));
                    excluded.extend(reasons);
                    if let Some(drawn) = &mut drawn_rows {
                        drawn
                            .excluded
                            .push((step.clone(), rows.into_iter().collect()));
                    }
                    applied_steps.push(step);
                }
                unplaced = unplaced_rows(made.unwrap_or(&given), &input.pipeline, &excluded)?;
            }
            DslDatasetRule::CutTarget => {
                let cut = needs.target.as_ref();
                let cut = cut.and_then(|(step, by)| Some((step, Cut::of(step, by, &manifest)?)));
                let Some((step, cut)) = cut else {
                    continue;
                };
                let _runtime = crate::methods::configure_methods_runtime_for_source(library)
                    .map_err(|e| e.to_string())?;
                let record = match &mut repetitions {
                    Some(repetitions) => &mut repetitions.record,
                    None => given.to_mut(),
                };
                let once = input.aggregate.is_none();
                let (points, told) = cut.points(record, &unplaced.training, once)?;
                let (labels, width) =
                    nirs4all_io_core::training_record::target_labels(&record["dataset"]);
                nirs4all_io_core::training_record::cut_targets(
                    record,
                    &points,
                    &labels,
                    &mut notices,
                )?;
                if !labels.is_empty() && points.len() == width {
                    cut_names = record["dataset"]["target_names"].clone();
                }
                cut_points = Some(points);
                notices.extend(told);
                applied_steps.push(step.clone());
            }
        }
    }
    let read = if repetitions.is_some() { "" } else { source_id };
    let dataset = repetitions.as_ref().map_or(&*given, |made| &made.record);
    let features = Features::of(dataset, read, needs.fills_missing_sources)?;
    warnings.extend(features.warnings.clone());
    if !features.columns.is_empty() && needs.target_source.is_some() {
        return Err("`target_source` is the position, 0 or 1, of the source that a step fits against, in a dataset with exactly two sources; the steps read the other source".into());
    }
    let asked_source_id = source_id;
    let source_id = features.source_id.as_str();
    let joined = features.columns.iter().map(|source| source.name.clone());
    let joined = joined.collect::<Vec<_>>();
    let mut dataset =
        nirs4all_io_core::public_dataset::run_dataset_package(&features.dataset, source_id)?;
    if let Some(name) = input.dataset_name {
        dataset.name = name;
    }
    let mut records = [&given, &features.dataset].into_iter();
    let unchanged = records.all(|record| matches!(record, Cow::Borrowed(_)));
    let known = dataset.audits.first();
    let known = known.filter(|_| unchanged && repetitions.is_none() && series.is_none());
    let known = known.and_then(|audit| audit.get("dataset_content_identity"));
    let identity = super::training_dataset::identity(written, known);
    let unnamed = unnamed_rows(&features.dataset);
    let row_samples = super::training_dataset::row_samples(&features.dataset, &unnamed);
    let names = NotGiven::NAMES.to_owned();
    not_given.0.insert(names, unnamed.clone());
    let scans = input.aggregate.map(|by| by.scans(&features.dataset));
    let scans = scans.transpose()?;
    warnings.extend(scans.as_ref().and_then(super::dsl_aggregation::unnamed));
    chosen.task = match dataset.task_type.as_str() {
        "classification" => TrainingTask::Classification,
        _ => TrainingTask::Regression,
    };
    let task = chosen.task;
    let taught = !features.dataset["dataset"]["y"].is_null();
    let open = |operands| {
        let provider = DatasetPackageMethodsProvider::for_operation(
            &dataset,
            source_id,
            // Steps without a model can run on the spectra alone.
            taught.then_some(task == TrainingTask::Classification),
            true,
            operands,
        )?;
        let provider = provider.without_rows(&dataset, &unplaced.training)?;
        let from_file = fold_file.as_ref().map(|folds| {
            let trained = provider.relations().records.iter();
            let trained = trained.map(|row| row.sample_id.as_str()).collect();
            folds.named(&rows_of(&features.dataset, &[]), Some(&trained))
        });
        let from_file = from_file.transpose().map_err(|e| e.to_string())?;
        let provider = provider
            .with_folds(from_file.or_else(|| folds.clone()))?
            .with_test_rows(&unplaced.test)?
            .with_sources(&features.columns, &features.absent)
            .with_known_rows(&not_given, &unread_groups);
        let facts = crate::n4a_owner_portable::training_facts(&dataset, &provider)?;
        Ok::<_, String>((provider, facts))
    };
    let catalog = Catalog::live(manifest, &needs, chosen)?;
    let compile = |operators: &mut Operators<'_>,
                   provider: &DatasetPackageMethodsProvider,
                   facts: &_,
                   targets: &[String]| {
        if let (true, [target]) = (chosen.nearest_class, targets) {
            operators.classes = provider.class_numbers(target);
        }
        operators.several_sources = joined.len() > 1;
        operators.weigh_units = scans.is_none() && super::dsl_units::weigh_fits(provider);
        let mut data = data_facts(facts, task, targets)?;
        if joined.len() > 1 {
            data.joined_sources.clone_from(&joined);
        }
        data.copied_rows = !provider.operands.copies.is_empty();
        data.presence_columns = features.columns.iter().any(|source| source.presence);
        if data.presence_columns && !data.joined_sources.is_empty() {
            data.absent_samples = provider.absent_training_samples();
        }
        data.repetition_step = applied_step(&dsl);
        data.applied_steps.clone_from(&applied_steps);
        // A fit without folds has cut its rows already.
        if !data.declared_folds.is_empty() {
            data.refit_scope = input.refit_scope.unwrap_or_default();
        }
        if let (true, [target]) = (catalog.stacks_classes, targets) {
            data.sample_classes = provider.classes(target)?;
        } else if let (true, [target]) = (catalog.averages_classes, targets) {
            // A mean trains without the rows that have no class.
            data.sample_classes = provider.classes(target).unwrap_or_default();
        }
        compile_training_request_with_places(
            &input.pipeline,
            &catalog.controllers,
            &data,
            &mut |operator| operators.admit(operator, input.pipeline.tuning.is_some()),
        )
        .map_err(|error| match error.to_string() {
            message if !taught && message.contains("requires fit input y") => {
                RunError::from(format!(
                    "{message}. {}",
                    crate::n4a_owner_portable::io_package_provider::NO_TARGET
                ))
            }
            _ => RunError::from(error),
        })
    };

    // The operators name the target that they predict and the operands that
    // they read. Both are part of the signed data identity, so a recipe that
    // uses them is compiled again with them.
    let (mut provider, mut facts) = open(None)?;
    let names = facts.target_names.clone();
    let (mut predicted, mut targets) = (None, Vec::from_iter(names.first().cloned()));
    let mut operators = Operators::new(&catalog, &names, None);
    let (mut request, mut places) = compile(&mut operators, &provider, &facts, &targets)?;
    if let Some(supplied) = &mut input.operands {
        let mut unused = unused_operands(&operators.seen, supplied)?;
        supplied.domains.retain(|name, domain| {
            let read = !unused.contains(&format!("domains.{name}"));
            if read || domain.mode != crate::methods::DomainMode::Partition {
                return true;
            }
            unused.retain(|unread| *unread != format!("domains.{name}"));
            warnings.push(format!(
                "The {} rows of the partition `{name}` are not used: a transfer method reads them \
                 with `\"fit_inputs\": {{\"target_partition\": \"{name}\"}}`.",
                domain.rows.len()
            ));
            false
        });
        if !unused.is_empty() {
            return Err(
                format!("no pipeline step reads the operands {}", unused.join(", ")).into(),
            );
        }
    }
    let operands = bind_reference_source(
        &dataset,
        &features.dataset,
        source_id,
        &operators.seen,
        input.operands,
    )?;
    if operands.is_some() || names.len() > 1 {
        predicted = operators.named_target()?;
        targets = predicted
            .clone()
            .map_or_else(|| names.clone(), |name| vec![name]);
        (provider, facts) = open(operands)?;
        operators = Operators::new(&catalog, &names, predicted.clone());
        (request, places) = compile(&mut operators, &provider, &facts, &targets)?;
    }
    if let Purpose::Retrain(_) = purpose {
        provider = with_learned_rows(provider, &mut facts, Ok(request), library)?;
        operators = Operators::new(&catalog, &names, predicted);
        (request, places) = compile(&mut operators, &provider, &facts, &targets)?;
    }
    let alone = !dag_ml_core::dsl::has_model(&request.graph);
    if alone {
        if let Some(renamed) = validation_rows_as_test(written) {
            // No model is validated: these rows are only transformed, as those of the test.
            return fit_dsl_fields(&renamed, asked, source_id, library, run_id, purpose);
        }
    } else {
        check_terminal_role(&request, chosen)?;
    }
    let read = match operators.splits_spectra {
        true => joined.iter().map(String::as_str).collect(),
        false => dag_ml_core::sources_read(&request.graph, &joined),
    };
    features.check_read(&read)?;
    warnings.extend(inner_folds_warning(
        &operators.inner_folds,
        provider.relations(),
    ));
    for name in &operators.trained {
        warnings.push(format!("`{name}` was trained before this run, and the run uses it as it is. If it saw rows of this dataset, the validation and test scores are too good"));
    }
    let gives_probabilities = |step: &MethodStep| {
        let method = catalog.method(&step.method_id);
        step.role == "classifier"
            && method.is_ok_and(|method| method.capabilities.contains("predict_proba"))
    };
    if names.len() > 1
        && operators.named_target()?.is_none()
        && operators.seen.iter().any(gives_probabilities)
    {
        warnings.push("No class probabilities are kept for a target of several columns, which have no common classes: the results have the classes, and no metric of probabilities".into());
    }
    if let Some(as_written) = as_written {
        // The run keeps the recipe as written, which a new training needs.
        input.pipeline.dsl = as_written;
        let recipe = input.pipeline.signed_value().map_err(|e| e.to_string())?;
        let metadata = &mut request.campaign.metadata;
        metadata.insert(DSL_TRAINING_RECIPE_METADATA_KEY.into(), recipe);
    }
    if task == TrainingTask::Classification {
        let named = provider.class_labels().into_iter();
        let named = named.map(|labels| !labels.is_empty());
        let values = names.iter().zip(named).map(|(name, named)| match named {
            true => json!([]),
            false => json!(provider.class_numbers(name)),
        });
        let metadata = &mut request.campaign.metadata;
        metadata.insert(CLASS_VALUES.into(), values.collect());
    }
    for (name, classes) in names.iter().zip(provider.class_labels()) {
        if let (TrainingTask::Classification, [only]) = (task, classes.as_slice()) {
            warnings.push(format!("The training rows have one class of `{name}`, `{only}`: the model predicts it for every row, and the scores compare nothing"));
        }
    }
    warnings.extend(check_augmentations(
        &request.graph,
        &catalog,
        &facts,
        operators.weigh_units,
        &mut notices,
    )?);
    let copies = provider.operands.copies.len();
    if copies > 0 {
        let what = ["copies of training rows", "copy of a training row"][usize::from(copies == 1)];
        notices.push(format!("the dataset has {copies} {what}. {COPIES_TRAIN}"));
    }
    // IO takes this column for the names of the samples, also when nobody declared it.
    if input.repetition.as_deref() == Some("sample_id") {
        let of_rows = rows_of(&given, &[]).samples;
        let rows = of_rows.len() - copies;
        let samples = of_rows.into_iter().collect::<BTreeSet<_>>().len();
        notices.push(format!("the metadata column `sample_id` names {samples} samples for {rows} rows: the rows of one sample stay in one part of each fold"));
    }
    check_probabilities(&request, &catalog)?;
    notices.extend(super::dsl_sources::positions_without_unit(
        &request.graph,
        |id| catalog.method(id).ok(),
        &features,
    ));
    // `aggregate` asks for the scores by unit beside a training that counts every row.
    let scans = match scans {
        Some(scans) => Some(scans),
        None => match super::dsl_units::count_once(&mut request, &provider)? {
            true => Some(super::dsl_units::units(&features.dataset, task)?),
            false => None,
        },
    };
    // A recipe without one of these steps keeps its request and its fingerprint.
    for kind in [
        NodeKind::Tag,
        NodeKind::YTransform,
        NodeKind::PredictionJoin,
    ] {
        if !request.graph.nodes.iter().any(|node| node.kind == kind) {
            request
                .controller_manifests
                .retain(|manifest| manifest.operator_kind != kind);
            if kind == NodeKind::YTransform {
                for manifest in &mut request.controller_manifests {
                    manifest
                        .input_ports
                        .retain(|port| port.kind != PortKind::Target);
                }
            }
        }
    }
    request
        .campaign
        .metadata
        .insert("native_pipeline_target_names".into(), json!(names));
    // New rows must have the variables of the training data: a `.n4a` file checks them.
    let schema = crate::n4a_owner_portable::raw_source_schema(&dataset, source_id)?;
    let metadata = &mut request.campaign.metadata;
    metadata.insert("raw_source_schema".into(), schema);
    metadata.extend(identity);
    metadata.extend(own_rows);
    metadata.extend(row_samples);
    metadata.insert(NUMBERED.into(), json!(unnamed));
    if unnamed_targets(&features.dataset["dataset"]) {
        metadata.insert(UNNAMED_TARGETS.into(), json!(true));
    }
    if undeclared {
        metadata.insert(LEARNED_TASK.into(), json!(task));
    }
    if let Some(points) = cut_points {
        metadata.insert(CUT_POINTS.into(), json!(points));
        if cut_names.is_array() {
            metadata.insert(CUT_TARGETS.into(), cut_names);
        }
    }
    if !excluded.is_empty() {
        metadata.insert(EXCLUDED_ROWS.into(), json!(excluded));
    }
    let random_state = catalog.random_state(&request, needs.seeded);
    let metadata = &mut request.campaign.metadata;
    metadata.insert(crate::run_store::RANDOM_STATE.into(), random_state);
    if let Some(transfer) = transfer {
        notices.push(format!(
            "`auto_transfer_preproc` chose {} from the spectra of the training rows and of the {} test rows, without any target",
            transfer.chosen, transfer.record["n_test"]
        ));
        metadata.insert(crate::run_store::TRANSFER_CHOICE.into(), transfer.record);
    }
    // What new rows must have. The model file keeps it beside the recipe.
    let mut read = json!({"source_id": source_id});
    if !joined.is_empty() {
        read = json!({"source_id": "", "sources": features.schemas});
        if needs.fills_missing_sources {
            read["presence"] = json!(true);
            read[LACKED] = json!(features.lacked);
        }
    }
    if let Some(made) = &repetitions {
        read["source_id"] = json!(asked_source_id);
        read["repetitions"] = json!(made.count);
        if joined.is_empty() {
            use nirs4all_io_core::public_dataset::{normalize_dataset, public_source_schema};
            let schema = public_source_schema(&normalize_dataset(&made.record)?, source_id)?;
            read["sources"] = json!([schema]);
        }
    }
    if let Some((_, reference)) = paired {
        read[REFERENCE] = json!(reference);
    }
    if read.get("sources").is_some() || paired.is_some() {
        let metadata = &mut request.campaign.metadata;
        metadata.insert(crate::methods::READ_SOURCES.into(), read.clone());
    }
    let seed = request.campaign.root_seed.unwrap_or_default();
    if let Some(session) = host::host_session() {
        let _ = session.run_seed.set((seed, needs.seeded));
    }
    if let Purpose::Diagram = purpose {
        let rows = features.dataset["dataset"]["sample_ids"]
            .as_array()
            .map_or(0, Vec::len);
        let chart = crate::charts::recipe_diagram(&request.graph, rows);
        return Ok(DslFit::Chart(Box::new(chart)));
    }
    if let Some(names) = &input.prediction_names {
        let metadata = &mut request.campaign.metadata;
        metadata.insert(super::dsl_unscored::OUTPUTS.into(), json!(names));
    }
    if let Purpose::Retrain(keep) = purpose {
        request.campaign.split_invocation = None;
        let names = request.options.outputs[0].target_names.clone();
        let retrain = keep(&request.graph)?;
        let names = input.prediction_names.unwrap_or(names);
        let fitted = fit_without_folds(request, &provider, names, retrain, library, run_id)?;
        let package = fitted.package;
        warnings.extend(provider.unused_input_warnings());
        let recipe = Box::new(input.pipeline);
        return Ok(DslFit::Unscored(Box::new(package), recipe, warnings));
    }
    if let Purpose::Run | Purpose::Columns | Purpose::FoldChart = purpose {
        let source = (source_id, provider.feature_count());
        let facts = dsl_columns::facts(&features.columns, source, task, targets.len());
        let rules = &operators.columns;
        let _runtime = crate::methods::configure_methods_runtime_for_source(library)
            .map_err(|e| e.to_string())?;
        let columns = RecipeColumns::of(&request.graph, rules, &catalog.manifest, &facts)?;
        if let Purpose::Columns = purpose {
            let survivors = &request.campaign.metadata[DSL_SURVIVORS_METADATA_KEY];
            let answer = columns.answer(&step_places, &places.steps, &survivors["choices"])?;
            return Ok(DslFit::Columns(answer));
        }
        columns.admit()?;
    }
    let charts = std::mem::take(&mut input.pipeline.charts);
    let nodes = places.charts.iter().flatten();
    let nodes = nodes.flat_map(|place| place.shown.iter().cloned());
    let last = alone.then(|| request.options.outputs[0].node_id.clone());
    let nodes = nodes.chain(last.clone());
    let mut steps = request.graph.nodes.iter();
    let scaled = steps.any(|node| node.kind == NodeKind::YTransform);
    let scaled = scaled && charts.iter().any(|chart| chart.chart == "targets");
    let targets = drawn_rows.as_ref().filter(|_| scaled);
    let targets = targets.map(crate::charts::Rows::targets);
    let shown = Arc::new(ShownSteps::of(nodes.collect(), targets));
    provider.shown = Some(Arc::clone(&shown));
    let keeps_folds = input.keep_models == KeepModels::All;
    if let Some(last) = last {
        if keeps_folds {
            return Err("`keep_models` is `all`, and the recipe has no model: leave it out".into());
        }
        if !matches!(purpose, Purpose::Run) {
            return Err("the recipe has no model, and this needs one".into());
        }
        let (variant, lineage) = fit_steps(&mut request, &provider, library, run_id)?;
        warnings.extend(provider.unused_input_warnings());
        let mut record = json!({
            "schema": STEPS_SCHEMA, "run_id": run_id, "config": {"source_id": source_id, "pipeline": input.pipeline},
            "blocks": [crate::pipeline_workflow::pipeline_steps::fitted_rows(&shown, &variant, &last, &provider.given_order())?],
        });
        if let Some(rows) = &drawn_rows {
            let own = crate::charts::StepCharts {
                rows,
                steps: dsl["pipeline"]
                    .as_array()
                    .or(dsl["steps"].as_array())
                    .or(dsl.as_array())
                    .map_or(&[], Vec::as_slice),
                graph: &request.graph,
                folds: None,
                lineage: &lineage,
                variant: Some(&variant),
                refitted: true,
                shown: &shown,
            };
            let places = places.charts.first().into_iter().flatten();
            let (pictures, told) = own.describe_all(&charts, places);
            notices.extend(told);
            record["steps"] = json!(charts);
            record["charts"] = json!(pictures);
        }
        record["warnings"] = json!(warnings);
        record["notices"] = json!(notices);
        return Ok(DslFit::Steps(record));
    }
    split_rows(&mut request, &provider, library)?;
    if let Purpose::Split | Purpose::FoldChart = purpose {
        let split = request.campaign.into_value().split_invocation;
        let folds = split.and_then(|split| split.fold_set);
        let folds = folds.ok_or("the splitter makes no folds")?.into_value();
        if let Purpose::FoldChart = purpose {
            let chart = crate::charts::preview(&features.dataset, folds, &unplaced.test)?;
            return Ok(DslFit::Chart(Box::new(chart)));
        }
        return Ok(DslFit::Split(folds));
    }
    if let Some(names) = &input.prediction_names {
        if keeps_folds {
            return Err("a run with `prediction_names` has no score and keeps its final model only: leave `keep_models` out".into());
        }
        super::dsl_unscored::check(names, &request, needs.searches)?;
        let recipe = json!(input.pipeline);
        let split = request.campaign.split_invocation.as_ref();
        let folds = split.and_then(|split| split.fold_set.clone());
        let (graph, metadata) = (request.graph.clone(), request.campaign.metadata.clone());
        let made = super::dsl_unscored::run(request, &provider, names, &recipe, library, run_id)?;
        let (made, blocks) = made;
        warnings.extend(provider.unused_input_warnings());
        let runtime = crate::methods::configure_methods_runtime_for_source(library)
            .map_err(|e| e.to_string())?;
        let mut results = crate::run_store::unscored_store(
            &blocks,
            folds.as_deref(),
            (run_id, &metadata, warnings.into_iter().collect()),
            &crate::run_store::RunFacts {
                dataset: &dataset.name,
                dataset_id: super::training_dataset::written(&metadata).unwrap_or_default(),
                recipe: &recipe,
                task: dag_ml_results::store::Task::Regression,
                graph: &graph,
                sample_ids: dataset_names(
                    written,
                    input.row_numbers.as_deref(),
                    &provider,
                    repetitions.is_some(),
                ),
                rows: provider.dataset_rows(),
                metadata: &features.dataset["dataset"]["metadata"],
                feature_count: provider.feature_count(),
                others: &[],
                targets: names.iter().map(|name| (name.as_str(), None)).collect(),
                class_names: Vec::new(),
                scans: None,
                scan_column: input.repetition.as_deref(),
                joins_scans: None,
                widths: shown.widths(),
                exclusions: shown.exclusions(),
                versions: crate::run_options::versions(&graph, &runtime)
                    .map_err(|e| e.to_string())?,
                seed_notice: host::host_session().and_then(|session| session.notice()),
                notices,
            },
        )?;
        let mut record = json!({
            "run_id": run_id, "config": {"source_id": source_id, "pipeline": recipe},
        });
        record.as_object_mut().unwrap().extend(made);
        results.run.keep_predictions = input.keep_predictions;
        results.seal_with(&crate::methods::host_metric::kept());
        return Ok(DslFit::Scored(Box::new((record, results))));
    }
    if keeps_folds {
        request.options.artifacts.cv_artifacts = CvArtifactRetention::Retain;
    }
    request.request_fingerprint = request.compute_fingerprint().map_err(|e| e.to_string())?;
    request.validate().map_err(|e| e.to_string())?;
    let study = input.search_checkpoint.as_ref();
    let study = study.map(dsl_search::KeptStudy::open).transpose()?;
    let (study, told) = study.unzip();
    notices.extend(told.flatten());
    let search = input
        .pipeline
        .tuning
        .as_ref()
        .map(|_| {
            let file = study.as_ref().map(dsl_search::KeptStudy::trials_file);
            let file = file.transpose()?;
            let (recipe, manifest) = (&input.pipeline, &catalog.manifest);
            dsl_search::search(
                &request,
                recipe,
                manifest,
                &provider,
                library,
                file.as_deref(),
            )
        })
        .transpose()?;
    let request = search
        .as_ref()
        .map_or(request, |search| search.request.clone());
    let survivors = request.campaign.metadata.get(DSL_SURVIVORS_METADATA_KEY);
    let unmatched = survivors.and_then(|record| record["warnings"].as_array());
    let unmatched = unmatched.into_iter().flatten();
    warnings.extend(unmatched.filter_map(Value::as_str).map(String::from));
    let refit = input.pipeline.refit.criteria()?;
    let study = study.filter(|_| finetuned);
    let (mut training, others) = crate::run_options::with_study(study, || {
        execute_ranked_training(&provider, library, run_id, &request, &refit)
    })?;
    let ranks = others
        .iter()
        .map(|member| member.request.options.selection.requested_rank);
    let mut ranks = Vec::from_iter(ranks.map(Option::unwrap_or_default));
    let mut others = Vec::from_iter(others.into_iter().map(|member| member.outcome));
    // The first pipeline of the record predicts. When its refit failed, it is the next one that has a refit.
    let refitted = others.iter().position(|other| other.refit.requested);
    let refitted = refitted.filter(|_| request.options.refit && !training.refit.requested);
    let replaced = refitted.map(|at| {
        let next = others.remove(at);
        others.push(std::mem::replace(&mut training, next));
        ranks.push(0);
        ranks.remove(at)
    });
    if let Some(search) = search {
        training = search.describe(training).map_err(|e| e.to_string())?;
    }
    if let Some(scans) = &scans {
        let tested = provider.run_relations().into_iter().skip(1);
        let tested = tested.flat_map(|rows| &rows.records);
        let folds = training.effective_plan.fold_set.as_deref();
        warnings.extend(scans.notices(folds, tested.map(|row| &row.sample_id)));
    }
    if !warnings.is_empty() || !unplaced.test.is_empty() {
        for (id, reason) in unplaced.test {
            let id = SampleId::new(id).map_err(|e| e.to_string())?;
            training.test_rows_without_prediction.insert(id, reason);
        }
        training.warnings.extend(warnings);
        training.warnings.sort();
        training.outcome_fingerprint = training.compute_fingerprint().map_err(|e| e.to_string())?;
    }
    let target_names = training.outputs.first();
    let target_names = target_names.map(|output| output.binding.target_names.clone());
    let target_names = target_names.unwrap_or_default();
    let class_names = target_names.iter();
    let class_names = class_names.map(|name| provider.categories(name).unwrap_or_default());
    notices.extend(crate::run_options::checkpoint_notice());
    let sample_ids = dataset_names(
        written,
        input.row_numbers.as_deref(),
        &provider,
        repetitions.is_some(),
    );
    let sample_of_scan = scans.as_ref().map(|scans| {
        let sample = |id: &&str| scans.sample_of.get(*id).cloned();
        sample_ids.iter().map(sample).collect()
    });
    let runtime =
        crate::methods::configure_methods_runtime_for_source(library).map_err(|e| e.to_string())?;
    let mut results = crate::run_store::run_store(
        &training,
        &crate::run_store::RunFacts {
            dataset: &dataset.name,
            dataset_id: super::training_dataset::fingerprint(&training)?,
            recipe: &json!(input.pipeline),
            task: match task {
                TrainingTask::Classification => dag_ml_results::store::Task::Classification,
                _ => dag_ml_results::store::Task::Regression,
            },
            graph: &request.graph,
            sample_ids,
            rows: provider.dataset_rows(),
            metadata: &features.dataset["dataset"]["metadata"],
            feature_count: provider.feature_count(),
            others: &others,
            targets: target_names
                .iter()
                .map(|name| (name.as_str(), None))
                .collect(),
            class_names: class_names.collect(),
            scans: sample_of_scan,
            scan_column: input.repetition.as_deref(),
            joins_scans: scans.map(|scans| scans.rule),
            widths: shown.widths(),
            exclusions: shown.exclusions(),
            versions: crate::run_options::versions(&request.graph, &runtime)
                .map_err(|e| e.to_string())?,
            seed_notice: host::host_session().and_then(|session| session.notice()),
            notices,
        },
    )?;
    if let Some(rank) = replaced {
        let node = training.outputs[0].binding.node_id.as_str();
        let models = &results.models;
        let name = models.iter().find(|model| model.node == node);
        let name = name.map_or(node, |model| model.name.as_str());
        let text = format!(
            "The refit of the best pipeline failed. `predict` and `export` use `{name}`, number \
             {rank} of the cross-validation, the best one that has a refit."
        );
        results.run.warnings.push(text);
    }
    // The results have these rows now.
    for member in std::iter::once(&mut training).chain(&mut others) {
        member.fold_predictions = Default::default();
    }
    let extra = &mut results.run.extra;
    if let Some(session) = host::host_session().filter(|session| session.has_hosts()) {
        // The seed of a fit derives from the seed of the run, its step, variant and fold.
        results.run.random_state["fits"] = json!(session.received_seeds());
        extra.insert("operators".into(), session.operators(&request.graph)?);
    }
    if let Some(parent) = super::parent_of_plan(&training.effective_plan) {
        extra.insert(super::PARENT.into(), parent.clone());
    }
    // The rows and the columns that each step gave in the refit.
    let shapes = [Some(&training.selected_variant_id), None];
    let shapes = shapes
        .map(|variant| shown.shapes(variant))
        .into_iter()
        .flatten();
    extra.insert("shapes".into(), json!(shapes.collect::<BTreeMap<_, _>>()));
    if keeps_folds {
        extra.insert(KEEP_MODELS.into(), json!("all"));
    }
    if !charts.is_empty() {
        extra.insert("charts".into(), json!(charts));
    }
    let mut pictures = Vec::new();
    if let Some(rows) = &drawn_rows {
        let _runtime = crate::methods::configure_methods_runtime_for_source(library)
            .map_err(|e| e.to_string())?;
        // The pipeline of a choice that won has its number in the names of its nodes.
        let graph = &training.effective_plan.graph_plan.graph;
        let labels = graph.nodes.iter();
        let mut labels = labels.filter_map(|node| node.metadata.get("dsl_generator_labels"));
        let survivor = labels.find_map(|labels| labels[0].as_str()?.strip_prefix("survivor"));
        let survivor = survivor.and_then(|number| number.parse::<usize>().ok());
        let places = places.charts.get(survivor.unwrap_or_default());
        let steps = ["pipeline", "steps"]
            .iter()
            .find_map(|key| dsl[*key].as_array());
        let own = crate::charts::StepCharts {
            rows,
            steps: steps.or(dsl.as_array()).map_or(&[], Vec::as_slice),
            graph,
            folds: training.effective_plan.fold_set.as_deref(),
            lineage: &training.lineage,
            variant: Some(&training.selected_variant_id),
            refitted: training.refit.requested,
            shown: &shown,
        };
        let told;
        (pictures, told) = own.describe_all(&charts, places.into_iter().flatten());
        results.run.notices.extend(told);
    }
    let mut config = read;
    config["pipeline"] = json!(input.pipeline);
    // Each pipeline with fitted models is a complete record, which predicts and exports by itself.
    let record = |training: &TrainingOutcome, package: String| -> Result<Value, String> {
        let of_folds = training.execution_bundle.all_fold_models();
        let of_folds = of_folds.map_err(|error| error.to_string())?.is_some();
        let fitted = training.refit.requested || of_folds;
        let package = fitted.then(|| predictor_package(training, package));
        let (config, package) = (config.clone(), package.transpose()?);
        let package = package.as_ref();
        Ok(crate::run_states::trained_record(
            DSL_PIPELINE_SCHEMA,
            config,
            training,
            package,
        ))
    };
    let id = format!("package:{run_id}");
    let mut run = record(&training, id)?;
    if drawn_rows.is_some() {
        // For the caller only: a workspace keeps the results, not the spectra.
        run["charts"] = json!(pictures);
    }
    if !others.is_empty() {
        let others = ranks.iter().zip(&others);
        let others =
            others.map(|(rank, member)| record(member, format!("package:{run_id}:rank:{rank}")));
        run["other_refits"] = others.collect::<Result<_, _>>()?;
    }
    results.run.keep_predictions = input.keep_predictions;
    results.seal_with(&crate::methods::host_metric::kept());
    Ok(DslFit::Scored(Box::new((run, results))))
}

/// The names of the splitters of this step, when none of them reads groups.
fn splitters_without_groups<'a>(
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
fn check_probabilities(request: &TrainingRequest, catalog: &Catalog) -> Result<(), String> {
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

/// The schema of the record of a recipe without a model.
const STEPS_SCHEMA: &str = "nirs4all.recipe-steps.v1";

/// Spectra alone are rows to predict. Without a training row, the steps of a run learn from them.
fn rows_alone_as_train(dataset: &Value) -> Option<Value> {
    use nirs4all_io_core::training_record::{partitions, rename_partition};
    let alone = dataset["dataset"]["y"].is_null()
        && partitions(dataset).next().is_some()
        && partitions(dataset).all(|part| part != "train");
    alone.then(|| {
        let mut dataset = dataset.clone();
        for part in ["predict", "test", "val"] {
            rename_partition(&mut dataset, part, "train");
        }
        dataset
    })
}

/// The dataset with its validation rows named as test rows, when it has any.
fn validation_rows_as_test(dataset: &Value) -> Option<Value> {
    use nirs4all_io_core::training_record::{partitions, rename_partition};
    let held = ["val", "predict"];
    partitions(dataset)
        .any(|part| held.contains(&part))
        .then(|| {
            let mut dataset = dataset.clone();
            for part in held {
                rename_partition(&mut dataset, part, "test");
            }
            dataset
        })
}

/// Every generated pipeline ends in a model of the dataset's task.
fn check_terminal_role(request: &TrainingRequest, chosen: RecipeTask) -> Result<(), String> {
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

#[cfg(test)]
#[path = "dsl_pipeline_tests.rs"]
pub(crate) mod tests;
