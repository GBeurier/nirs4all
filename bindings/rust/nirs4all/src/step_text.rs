//! The steps before a model as one line for a reader: `detrend>[snv | msc>detrend]>scale`.
//! The sides of a pair of brackets read the same columns, and what follows reads them all.
use std::collections::{BTreeMap, BTreeSet};

use dag_ml_core::graph::{NodeKind, NodeSpec, PortKind};
use dag_ml_core::{GraphSpec, NodeId};

/// A side that gives its columns as they are, beside others. It is the word of the recipes.
const NOTHING: &str = "passthrough";

#[derive(Clone, PartialEq)]
enum Part<'a> {
    Step(&'a NodeSpec),
    Sides(Vec<Chain<'a>>),
}

type Chain<'a> = Vec<Part<'a>>;

/// The steps of `before`, which are those that lead to `node`. A step on the target has `y:`
/// before its name. `name` gives nothing for a join, which is no step.
pub(crate) fn step_text(
    graph: &GraphSpec,
    node: &NodeSpec,
    before: &BTreeSet<&NodeId>,
    name: &dyn Fn(&NodeSpec) -> Option<String>,
) -> String {
    let steps = graph.nodes.iter().filter(|step| before.contains(&step.id));
    let on_target = steps.filter(|step| step.kind == NodeKind::YTransform);
    let on_target = on_target.filter_map(name).map(|name| format!("y:{name}"));
    let mut steps = Vec::from_iter(on_target);
    let mut chains = Chains {
        graph,
        name,
        known: BTreeMap::new(),
    };
    let features = text(&chains.before(node), name);
    steps.extend((!features.is_empty()).then_some(features));
    steps.join(">")
}

struct Chains<'a, 'n> {
    graph: &'a GraphSpec,
    name: &'n dyn Fn(&NodeSpec) -> Option<String>,
    /// The chain that ends with each node.
    known: BTreeMap<&'a NodeId, Chain<'a>>,
}

impl<'a> Chains<'a, '_> {
    fn before(&mut self, node: &'a NodeSpec) -> Chain<'a> {
        let mut sides = Vec::new();
        for port in &node.ports.inputs {
            let edges = self.graph.edges.iter().filter(|edge| {
                edge.target.node_id == node.id && edge.target.port_name == port.name
            });
            let sources = edges.map(|edge| &edge.source.node_id).collect::<Vec<_>>();
            match port.kind {
                PortKind::Target => {}
                // The columns of the dataset. The last model of a stack reads them only on demand.
                PortKind::Data
                    if sources.is_empty()
                        && (node.operator.is_none()
                            || node.metadata.get("stacking_original_features")
                                == Some(&true.into())) =>
                {
                    sides.push(Vec::new())
                }
                _ => sides.extend(sources.into_iter().map(|source| self.through(source))),
            }
        }
        join(sides)
    }

    fn through(&mut self, id: &'a NodeId) -> Chain<'a> {
        if let Some(chain) = self.known.get(id) {
            return chain.clone();
        }
        let Some(node) = self.graph.nodes.iter().find(|node| node.id == *id) else {
            return Vec::new();
        };
        let mut chain = self.before(node);
        chain.extend((self.name)(node).map(|_| Part::Step(node)));
        self.known.insert(id, chain.clone());
        chain
    }
}

/// The common start of the sides, then what differs. A step that DAG-ML copies for each view or
/// source comes once, after its sides.
fn join(sides: Vec<Chain<'_>>) -> Chain<'_> {
    let mut left = Vec::new();
    for side in sides {
        if !left.contains(&side) {
            left.push(side);
        }
    }
    if left.len() < 2 {
        return left.pop().unwrap_or_default();
    }
    let first = left[0].clone();
    let shared = first
        .iter()
        .enumerate()
        .take_while(|(at, part)| left.iter().all(|side| side.get(*at) == Some(part)));
    let shared = shared.count();
    let mut chain = first[..shared].to_vec();
    for side in &mut left {
        side.drain(..shared);
    }
    let mut sides = Vec::new();
    while !left.is_empty() {
        let mut side = left.remove(0);
        let same = |other: &Chain<'_>| is_copy(side.last(), other.last());
        let (copies, others): (Vec<_>, Vec<_>) = left.into_iter().partition(same);
        left = others;
        if !copies.is_empty() {
            let step = side.last().cloned();
            let members = std::iter::once(side).chain(copies);
            let members = members.map(|mut member| {
                member.pop();
                member
            });
            side = join(members.collect());
            side.extend(step);
        }
        sides.push(side);
    }
    match sides.len() {
        1 => chain.extend(sides.remove(0)),
        _ => chain.push(Part::Sides(sides)),
    }
    chain
}

/// Whether the two are one written step: DAG-ML names its copies `<step>__<view or source>`.
fn is_copy(one: Option<&Part<'_>>, other: Option<&Part<'_>>) -> bool {
    let (Some(Part::Step(one)), Some(Part::Step(other))) = (one, other) else {
        return false;
    };
    let written = |node: &NodeSpec| Some(node.id.as_str().split_once("__")?.0.to_owned());
    written(one).is_some_and(|step| Some(step) == written(other))
        && (&one.operator, &one.params) == (&other.operator, &other.params)
}

fn text(chain: &Chain<'_>, name: &dyn Fn(&NodeSpec) -> Option<String>) -> String {
    let parts = chain.iter().filter_map(|part| match part {
        Part::Step(node) => name(node),
        Part::Sides(sides) => {
            let sides = sides.iter().map(|side| match side.is_empty() {
                true => NOTHING.to_owned(),
                false => text(side, name),
            });
            Some(format!("[{}]", sides.collect::<Vec<_>>().join(" | ")))
        }
    });
    parts.collect::<Vec<_>>().join(">")
}
