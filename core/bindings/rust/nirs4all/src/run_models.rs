//! The models of a recipe, from its graph: the name, the operator, the parameters and the steps of
//! each one.
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::{
    branch_path, joins_models, refit_params, step_text, GraphSpec, NodeId, NodeSpec,
    GROUP_MODELS_METADATA_KEY,
};
use dag_ml_results::store::{Model, ModelRole, Step};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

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
    pub model: Model,
}

impl RunModel {
    /// A model that no node of the graph describes.
    pub fn alone(model: Model) -> Self {
        Self {
            node: NodeId::new("model:failed").expect("a valid name"),
            inputs: Vec::new(),
            steps: Vec::new(),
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

/// What the same candidate has in common over datasets and runs: its steps and its parameters,
/// without the seeds and without what a search finds.
pub(crate) fn recipe_id(model: &Model, inputs: &[String]) -> String {
    let steps = model
        .steps
        .iter()
        .map(|step| (&step.operator, &step.params));
    let steps = steps.collect::<Vec<_>>();
    let parts = json!([
        steps,
        model.operator,
        // A mean of models has no operator: its name says how it joins them.
        model.operator.is_none().then_some(&model.name),
        model.params,
        model.refit_params,
        model.source,
        model.group,
        inputs
    ]);
    short_hash(&[&parts.to_string()])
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
    let params = node.params.iter();
    let params = params.filter(|(_, value)| **value != crate::methods::host::not_given());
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
            model,
        });
    }
    found
}
