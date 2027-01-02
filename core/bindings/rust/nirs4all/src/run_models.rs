//! The models of a recipe, from its graph: the name, the operator, the parameters and the steps of
//! each one.
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::{
    branch_path, joins_models, refit_params, step_text, GraphSpec, NodeId, NodeSpec,
    SplitInvocation, GROUP_MODELS_METADATA_KEY,
};
use dag_ml_results::store::{Model, ModelRole, Step};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

/// Where DAG-ML writes the `finetune_params` of a model in its node.
const FINETUNE: &str = "dsl_finetune_params";

/// The parameters that a variant chose for each node.
pub(crate) type NodeParams = BTreeMap<NodeId, BTreeMap<String, Value>>;

/// A model of the recipe, before the choices of a variant.
#[derive(Clone, Debug)]
pub(crate) struct RunModel {
    pub node: NodeId,
    /// The nodes of the models that it reads.
    pub inputs: Vec<NodeId>,
    /// The node of each step.
    steps: Vec<NodeId>,
    /// What the search inside each fold looks for, when the model has one.
    search: Value,
    pub model: Model,
}

impl RunModel {
    /// A model that no node of the graph describes.
    pub fn alone(model: Model) -> Self {
        Self {
            node: NodeId::new("model:failed").expect("a valid name"),
            inputs: Vec::new(),
            steps: Vec::new(),
            search: Value::Null,
            model,
        }
    }

    /// The model with the values that a variant chose.
    pub fn in_variant(&self, chosen: &NodeParams) -> Model {
        let mut made = self.model.clone();
        if let Some(own) = chosen.get(&self.node) {
            made.params.extend(own.clone());
            made.choices.extend(own.clone());
        }
        let mut names = BTreeMap::new();
        for (node, step) in self.steps.iter().zip(&mut made.steps) {
            let count = names.entry(step.name.clone()).or_insert(0);
            *count += 1;
            let Some(own) = chosen.get(node) else {
                continue;
            };
            step.params.extend(own.clone());
            for (param, value) in own {
                let path = match *count {
                    1 => format!("{}.{param}", step.name),
                    at => format!("{}[{at}].{param}", step.name),
                };
                made.choices.insert(path, value.clone());
            }
        }
        made
    }
}

/// The parameters of a model and of its steps, with the path of each one: `alpha`, `pca.n`, and
/// `pca[2].n` for the second step of this name.
fn by_path(model: &Model) -> BTreeMap<String, Value> {
    let own = model.params.clone();
    let mut names = BTreeMap::new();
    let steps = model.steps.iter().flat_map(|step| {
        let count = names.entry(&step.name).or_insert(0);
        *count += 1;
        let name = match *count {
            1 => step.name.clone(),
            at => format!("{}[{at}]", step.name),
        };
        let params = step.params.iter();
        params.map(move |(param, value)| (format!("{name}.{param}"), value.clone()))
    });
    own.into_iter().chain(steps).collect()
}

/// Write in each model the parameters that tell it from the other models with the same steps,
/// however the recipe lists them: a grid, a choice of values, or the whole models one by one.
pub(crate) fn add_choices(models: &mut [Model]) {
    let steps = |model: &Model| {
        let steps = model.steps.iter().map(|step| step.operator.clone());
        (
            model.operator.clone(),
            Vec::from_iter(steps),
            model.branch.clone(),
            model.group.clone(),
        )
    };
    let mut alike: BTreeMap<_, Vec<usize>> = BTreeMap::new();
    for (at, model) in models.iter().enumerate() {
        // The name of a mean of models holds no parameter.
        if model.operator.is_some() {
            alike.entry(steps(model)).or_default().push(at);
        }
    }
    for alike in alike.into_values().filter(|alike| alike.len() > 1) {
        let params = Vec::from_iter(alike.iter().map(|at| by_path(&models[*at])));
        let paths = params.iter().flat_map(BTreeMap::keys);
        for path in paths.collect::<BTreeSet<_>>() {
            if params
                .iter()
                .all(|own| own.get(path) == params[0].get(path))
            {
                continue;
            }
            for (at, own) in alike.iter().zip(&params) {
                if let Some(value) = own.get(path) {
                    models[*at].choices.insert(path.clone(), value.clone());
                }
            }
        }
    }
}

/// The first letters of the hash of these parts.
pub(crate) fn short_hash(parts: &[&str]) -> String {
    let mut hash = Sha256::new();
    for part in parts {
        hash.update((part.len() as u64).to_le_bytes());
        hash.update(part);
    }
    let text = format!("{:x}", hash.finalize());
    text[..12].into()
}

/// What a recipe says of all its models: how it splits the rows, what chooses the best model, and
/// its search over the whole recipe.
pub(crate) struct Protocol {
    splits: Value,
    criterion: Value,
    /// The steps and the space of `tuning`, as one text.
    tuned: Option<String>,
}

impl Protocol {
    /// `score` is the one that ranks the models of the run.
    pub fn of(recipe: &Value, split: Option<&SplitInvocation>, score: Option<&str>) -> Self {
        // The first criterion of a refit gives the best model.
        let refit = match &recipe["refit"] {
            Value::Array(several) => several.first().unwrap_or(&Value::Null),
            one => one,
        };
        let ranking = refit["ranking"].as_str().filter(|name| *name != "rmsecv");
        let tuned = recipe.get("tuning").filter(|tuning| !tuning.is_null());
        Self {
            splits: splits(&recipe["dsl"], split),
            criterion: json!([score, ranking, refit["metric"], refit["direction"]]),
            tuned: tuned.map(|tuning| {
                let mut tuned = json!([steps_of(&recipe["dsl"]), tuning]);
                leave_out(&mut tuned, &SEEDS);
                leave_out(&mut tuned, &["score_sample_ids", "calibration_sample_ids"]);
                // The same text whatever the order of the fields.
                let text = dag_ml_core::stable_json_fingerprint(&tuned);
                text.unwrap_or_else(|_| tuned.to_string())
            }),
        }
    }
}

/// The names of the seeds in the parameters of a splitter and in the options of a search.
const SEEDS: [&str; 3] = [
    "random_state",
    "seed",
    crate::methods::host::HOST_SEED_PARAM,
];

fn leave_out(value: &mut Value, names: &[&str]) {
    match value {
        Value::Object(fields) => {
            fields.retain(|name, _| !names.contains(&name.as_str()));
            fields.values_mut().for_each(|one| leave_out(one, names));
        }
        Value::Array(items) => items.iter_mut().for_each(|one| leave_out(one, names)),
        _ => {}
    }
}

/// The steps of a recipe, as it writes them.
fn steps_of(dsl: &Value) -> &Value {
    let named = ["pipeline", "steps"].into_iter();
    named.filter_map(|name| dsl.get(name)).next().unwrap_or(dsl)
}

/// How a recipe splits the rows: the columns that keep rows together, and its splitter with the
/// parameters or the number of folds that it lists. Null for a recipe that leaves this to the
/// dataset.
fn splits(dsl: &Value, split: Option<&SplitInvocation>) -> Value {
    let Some(split) = split else {
        return Value::Null;
    };
    let steps = steps_of(dsl).as_array().into_iter().flatten();
    let written = steps.chain([dsl]).find(|step| step.get("split").is_some());
    let written = written.or_else(|| dsl.get("split_invocation"));
    if let Some(splitter) = &split.controller_id {
        let columns = ["group_by", "group"].into_iter();
        let columns = columns.filter_map(|name| written?.get(name));
        let columns = columns.map(|columns| match columns {
            Value::String(_) => json!([columns]),
            several => several.clone(),
        });
        let mut params = json!(split.params);
        leave_out(&mut params, &SEEDS);
        return json!([splitter, params, columns.collect::<Vec<_>>()]);
    }
    let folds = split.fold_set.as_ref().filter(|_| written.is_some());
    json!(folds.map(|set| set.folds.len()))
}

impl RunModel {
    /// What the same candidate has in common over datasets and runs: its steps, its parameters,
    /// its search and the protocol of its recipe, without the seeds and without what a search
    /// finds. `made` is the model of a variant, and `inputs` has the recipes of those that it
    /// reads.
    pub fn recipe_id(&self, made: &Model, inputs: &[String], protocol: &Protocol) -> String {
        let steps = made.steps.iter().map(|step| (&step.operator, &step.params));
        let own = match &protocol.tuned {
            // The steps and the parameters of the model are those that the search found.
            Some(tuned) => {
                let input = made.role != ModelRole::Candidate;
                json!([
                    tuned,
                    made.role,
                    made.branch,
                    input.then_some(&made.operator)
                ])
            }
            None => json!([
                steps.collect::<Vec<_>>(),
                made.operator,
                // A mean of models has no operator: its name says how it joins them.
                made.operator.is_none().then_some(&made.name),
                made.params,
                made.refit_params,
                self.search,
            ]),
        };
        let parts = json!([
            own,
            made.source,
            made.group,
            inputs,
            protocol.splits,
            protocol.criterion
        ]);
        short_hash(&[&parts.to_string()])
    }
}

/// Name, operator, parameters and seed of a step or of a model. None for a join, which has no
/// operator.
pub(crate) fn described(node: &NodeSpec, seed: &Value) -> Option<Step> {
    let operator = match &node.operator {
        Some(Value::String(name)) => name.clone(),
        Some(Value::Object(fields)) => fields.get("class")?.as_str()?.to_owned(),
        _ => return None,
    };
    let given = node.metadata.get("dsl_name").and_then(Value::as_str);
    let short = operator.rsplit(['.', ':']).next().unwrap_or(&operator);
    let trained = short == crate::methods::host::TRAINED_OPERATOR;
    let file = node.params.get("name").filter(|_| trained);
    let name = given.or(file.and_then(Value::as_str)).unwrap_or(short);
    // The operator names its method already.
    let params = node.params.iter().filter(|(name, value)| {
        *name != "method_id" && **value != crate::methods::host::not_given()
    });
    Some(Step {
        name: name.to_owned(),
        params: params
            .map(|(name, value)| (name.clone(), value.clone()))
            .collect(),
        seed: seed.clone(),
        operator,
    })
}

/// The name of a merge that ends a recipe: `mean of PLS, Ridge`, or `Ridge by site` for one
/// model for each group of a metadata column.
fn join_name(node: &NodeSpec, models: &[String]) -> String {
    let column = node.metadata.get(GROUP_MODELS_METADATA_KEY);
    let mut names = Vec::new();
    for (at, name) in models.iter().enumerate() {
        if models[..at].contains(name) {
            continue;
        }
        let count = models.iter().filter(|other| *other == name).count();
        names.push(match (count, column) {
            (1, _) | (_, Some(_)) => name.clone(),
            (count, None) => format!("{count} {name}"),
        });
    }
    let names = names.join(", ");
    match column {
        Some(column) => format!("{names} by {}", column.as_str().unwrap_or("group")),
        None => format!("mean of {names}"),
    }
}

/// The name of a residual model, from the join of its base and of its learner: the one of the user,
/// or `Residual_PLS+Ridge`. None for another node.
fn residual_name(graph: &GraphSpec, join: &NodeSpec) -> Option<String> {
    let part = |key: &str| {
        let id = join.metadata.get(key)?.as_str()?;
        let node = graph.nodes.iter().find(|node| node.id.as_str() == id)?;
        Some(described(node, &Value::Null)?.name)
    };
    let (base, learner) = (part("residual_base")?, part("residual_learner")?);
    match join.metadata.get("dsl_name") {
        Some(own) => own.as_str().map(str::to_owned),
        None => Some(format!("Residual_{base}+{learner}")),
    }
}

/// The source, or the group of rows, that a branch gives to its steps.
fn part_of_data(node: &NodeSpec) -> (Option<String>, Option<String>) {
    let selector = node.metadata.get("dsl_branch_selector");
    let source = selector.and_then(|one| one.get("source")?.as_str());
    let columns = selector.and_then(|one| one.get("metadata")?.as_object());
    let group = columns.filter(|columns| columns.len() == 1);
    let group = group.and_then(|columns| columns.values().next());
    let group = group.map(|value| match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    });
    (source.map(str::to_owned), group)
}

/// These nodes as models, in the order of the recipe.
pub(crate) fn models_of<'a>(
    graph: &GraphSpec,
    nodes: impl IntoIterator<Item = &'a NodeId>,
    seeds: &Value,
) -> Vec<RunModel> {
    let positions = graph.nodes.iter().zip(0_usize..);
    let positions = positions.map(|(node, at)| (&node.id, at));
    let positions = positions.collect::<BTreeMap<_, _>>();
    let get = |id: &NodeId| positions.get(id).map(|&at| &graph.nodes[at]);
    let (mut inputs, mut outputs) = (BTreeMap::<_, Vec<_>>::new(), BTreeMap::<_, Vec<_>>::new());
    for edge in &graph.edges {
        let (from, to) = (&edge.source.node_id, &edge.target.node_id);
        inputs.entry(to).or_default().push(edge);
        outputs.entry(from).or_default().push(to);
    }
    let learners = graph.nodes.iter().filter_map(|join| {
        let learner = join.metadata.get("residual_learner")?.as_str()?;
        Some((learner, join))
    });
    let learners = learners.collect::<BTreeMap<_, _>>();
    let mut nodes = nodes
        .into_iter()
        .filter_map(|id| positions.get(id).copied())
        .collect::<Vec<_>>();
    nodes.sort_unstable();
    nodes.dedup();
    let models = BTreeSet::from_iter(nodes.iter().map(|at| &graph.nodes[*at].id));
    let mut found = Vec::new();
    for own in nodes.iter().map(|at| &graph.nodes[*at]) {
        let mut before = BTreeSet::from([&own.id]);
        let mut open = vec![&own.id];
        while let Some(target) = open.pop() {
            for edge in inputs.get(target).into_iter().flatten() {
                if before.insert(&edge.source.node_id) {
                    open.push(&edge.source.node_id);
                }
            }
        }
        let mut order = before.iter().filter_map(|id| positions.get(id));
        let mut order = Vec::from_iter(order.by_ref().copied());
        order.sort_unstable();
        // Describe just this model's ancestors, in the order of the recipe.
        let edges = before.iter().filter_map(|id| inputs.get(id)).flatten();
        let chain = GraphSpec {
            id: graph.id.clone(),
            interface: Default::default(),
            nodes: order.iter().map(|&at| graph.nodes[at].clone()).collect(),
            edges: edges.copied().cloned().collect(),
            search_space_fingerprint: None,
            metadata: BTreeMap::new(),
        };
        let name = |node: &NodeSpec| Some(described(node, &Value::Null)?.name);
        let text = step_text(&chain, own, &before, &name);
        let steps = order.iter().map(|&at| &graph.nodes[at]);
        let steps = steps.filter(|node| node.id != own.id);
        let steps = steps.filter_map(|node| {
            let step = described(node, &seeds[node.id.as_str()])?;
            Some((node.id.clone(), step))
        });
        let (step_nodes, steps) = steps.unzip();
        let operator = described(own, &seeds[own.id.as_str()]);
        let read = inputs.get(&own.id).into_iter().flatten();
        let read = Vec::from_iter(read.map(|edge| &edge.source.node_id));
        let mut shown = operator
            .as_ref()
            .map_or_else(|| own.id.to_string(), |step| step.name.clone());
        if joins_models(own) {
            let joined = read.iter().filter_map(|id| name(get(id)?));
            shown = join_name(own, &Vec::from_iter(joined));
        }
        if let Some(own) = residual_name(graph, own) {
            shown = own;
        }
        // The learner predicts what the base leaves, not the target: it does not take the name.
        let whole = learners.get(own.id.as_str());
        let whole = whole.and_then(|join| residual_name(graph, join));
        if let Some(name) = &whole {
            shown = format!("{name} (learner)");
        }
        let (source, group) = part_of_data(own);
        let model = Model {
            name: shown,
            operator: operator.as_ref().map(|step| step.operator.clone()),
            params: operator.map(|step| step.params).unwrap_or_default(),
            refit_params: refit_params(&own.metadata)
                .into_iter()
                .flatten()
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect(),
            branch: branch_path(&own.metadata)
                .into_iter()
                .map(str::to_owned)
                .collect(),
            steps,
            preprocessings: text,
            source,
            group,
            role: match (whole.is_some(), outputs.contains_key(&own.id)) {
                (true, _) => ModelRole::Part,
                // A base model of a stack is not a pipeline to compare with the others.
                (false, true) => ModelRole::Input,
                (false, false) => ModelRole::Candidate,
            },
            ..Model::default()
        };
        // The nearest models before this one, through the steps between them.
        let (mut direct, mut open) = (BTreeSet::new(), read);
        let mut passed = BTreeSet::new();
        while let Some(id) = open.pop() {
            if models.contains(id) {
                direct.insert(positions[id]);
            } else if passed.insert(id) {
                let edges = inputs.get(id).into_iter().flatten();
                open.extend(edges.map(|edge| &edge.source.node_id));
            }
        }
        found.push(RunModel {
            node: own.id.clone(),
            inputs: direct
                .iter()
                .map(|&at| graph.nodes[at].id.clone())
                .collect(),
            steps: step_nodes,
            search: {
                let mut search = own.metadata.get(FINETUNE).cloned().unwrap_or_default();
                leave_out(&mut search, &SEEDS);
                search
            },
            model,
        });
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run_store::tests::{data, RIDGE, SCALE};

    /// The recipes of the models that a run makes of these fields, with other fields beside them.
    fn recipes(fields: Value, more: Value) -> Vec<String> {
        let library = std::env::var("NIRS4ALL_METHODS_LIB").unwrap();
        let mut dataset = data();
        let places = (0..12).map(|row| format!("field{}", row / 2));
        dataset["dataset"]["metadata"] = json!({"field": places.collect::<Vec<_>>()});
        let mut recipe = fields;
        recipe["schema"] = json!("dag-ml.pipeline-dsl.v1");
        let mut record = json!({"dataset": dataset, "pipeline": recipe});
        for (name, value) in more.as_object().unwrap() {
            record[name] = value.clone();
        }
        let run = crate::test_results::run(&record, "spectra", library.as_ref(), "run:recipes");
        let run = run.unwrap();
        let models = run.store().models.iter();
        models.map(|model| model.recipe_id.clone()).collect()
    }

    #[test]
    fn a_recipe_is_its_steps_with_its_splitter_its_criterion_and_its_search() {
        if !crate::methods::test_runtime::available() {
            return;
        }
        let ridge = json!({"model": {"class": RIDGE, "params": {"alpha": 0.5}}});
        let kfold = |count: u32| json!({"split": "kfold", "n_splits": count, "shuffle": true});
        let of = |fields: Value| recipes(fields, json!({}));
        let usual = of(json!({"dsl": [kfold(2), SCALE, ridge]}));
        assert_eq!(usual.len(), 1);

        // Another seed draws other folds of the same recipe.
        let seed = json!({"random_state": 5});
        assert_eq!(
            recipes(json!({"dsl": [kfold(2), SCALE, ridge]}), seed),
            usual
        );
        // Folds of the dataset are not written in the recipe.
        let free = json!({"dsl": [SCALE, ridge]});
        let given = json!({"folds": crate::run_store::tests::folds()});
        assert_eq!(recipes(free.clone(), given), of(free.clone()));

        let grouped =
            json!({"split": "kfold", "n_splits": 2, "shuffle": true, "group_by": "field"});
        let tuned = |values: Value| {
            let search = json!({"n_trials": 2, "model_params": {"alpha": values}});
            let model = json!({"model": {"class": RIDGE}, "finetune_params": search});
            json!({"dsl": [kfold(2), SCALE, model]})
        };
        let searched = |values: Value| {
            let search = json!({"n_trials": 2, "seed": 3, "space": {"model.alpha": values}});
            json!({"dsl": [kfold(2), SCALE, ridge], "tuning": search})
        };
        let others = [
            free,
            json!({"dsl": [kfold(5), SCALE, ridge]}),
            json!({"dsl": [grouped, SCALE, ridge]}),
            json!({"dsl": [kfold(2), SCALE, ridge], "selection": {"metric": "mae"}}),
            tuned(json!([0.1, 5.0])),
            tuned(json!([0.1, 9.0])),
            searched(json!([0.1, 5.0])),
            searched(json!([0.1, 9.0])),
        ];
        let mut all = BTreeSet::from_iter(usual);
        for (count, recipe) in (2..).zip(others) {
            let made = of(recipe.clone());
            assert_eq!(made.len(), 1, "{recipe}");
            all.extend(made);
            assert_eq!(all.len(), count, "{recipe}");
        }
    }
}
