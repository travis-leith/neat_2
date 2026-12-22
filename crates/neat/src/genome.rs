//! NEAT genomes and their genetic operators.
//!
//! All operators are pure functions. Random decisions come from a seed (see `arena::rng`).

use crate::config::{Activation, NeatConfig};
use arena::rng::{below, chance, derive_seed, normal};
use itertools::Itertools;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::iter::once;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    Input,
    Bias,
    Hidden,
    Output,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct NodeGene {
    pub id: u32,
    pub kind: NodeKind,
    /// The activation function of a hidden node. `None` means the default of the genome.
    pub activation: Option<Activation>,
}

/// A connection with `recurrent = false` is a forward connection. The enabled forward connections
/// of a genome are always acyclic. A recurrent connection reads the value of its source from the last step.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ConnectionGene {
    pub innovation: u32,
    pub source: u32,
    pub target: u32,
    pub weight: f64,
    pub enabled: bool,
    pub recurrent: bool,
}

/// Nodes are sorted by identifier. Connections are sorted by innovation number.
///
/// Node identifiers: inputs are `0..inputs`, the bias is `inputs`, and the outputs follow.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Genome {
    /// The activation function of hidden nodes.
    pub activation: Activation,
    /// The activation function of output nodes.
    pub output_activation: Activation,
    pub nodes: Vec<NodeGene>,
    pub connections: Vec<ConnectionGene>,
}

/// The innovation history. The maps hold only the changes of the current generation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Innovations {
    next_innovation: u32,
    next_node: u32,
    // A checkpoint is written only between generations, when these maps are empty.
    #[serde(skip)]
    connections: BTreeMap<(u32, u32), u32>,
    #[serde(skip)]
    splits: BTreeMap<u32, (u32, u32, u32)>,
}

impl Innovations {
    pub fn new(next_node: u32, next_innovation: u32) -> Self {
        Self {
            next_innovation,
            next_node,
            connections: BTreeMap::new(),
            splits: BTreeMap::new(),
        }
    }

    /// The innovation number for a new connection.
    fn connection(self, source: u32, target: u32) -> (u32, Self) {
        match self.connections.get(&(source, target)) {
            Some(&innovation) => (innovation, self),
            None => (
                self.next_innovation,
                Self {
                    connections: self
                        .connections
                        .into_iter()
                        .chain(once(((source, target), self.next_innovation)))
                        .collect(),
                    next_innovation: self.next_innovation + 1,
                    ..self
                },
            ),
        }
    }

    /// The new node and the two new innovation numbers for a split of a connection.
    fn split(self, innovation: u32) -> ((u32, u32, u32), Self) {
        match self.splits.get(&innovation) {
            Some(&split) => (split, self),
            None => {
                let split = (
                    self.next_node,
                    self.next_innovation,
                    self.next_innovation + 1,
                );
                (
                    split,
                    Self {
                        splits: self
                            .splits
                            .into_iter()
                            .chain(once((innovation, split)))
                            .collect(),
                        next_node: self.next_node + 1,
                        next_innovation: self.next_innovation + 2,
                        ..self
                    },
                )
            }
        }
    }

    /// Clears the history of the last generation. The counters continue.
    pub fn new_generation(self) -> Self {
        Self::new(self.next_node, self.next_innovation)
    }
}

/// Tags that make independent seeds for the random decisions of the operators.
mod tag {
    pub const WEIGHTS: u64 = 1;
    pub const ADD_NODE: u64 = 2;
    pub const ADD_CONNECTION: u64 = 3;
    pub const TOGGLE: u64 = 4;
    pub const DECIDE: u64 = 5;
    pub const PRUNE_CONNECTION: u64 = 6;
    pub const PRUNE_NODE: u64 = 7;
    pub const ENABLE: u64 = 8;
    pub const ACTIVATION: u64 = 9;
}

fn sorted_connections(connections: impl Iterator<Item = ConnectionGene>) -> Vec<ConnectionGene> {
    connections
        .map(|c| (c.innovation, c))
        .collect::<BTreeMap<_, _>>()
        .into_values()
        .collect()
}

fn sorted_nodes(nodes: impl Iterator<Item = NodeGene>) -> Vec<NodeGene> {
    nodes
        .map(|n| (n.id, n))
        .collect::<BTreeMap<_, _>>()
        .into_values()
        .collect()
}

/// The source and target of each enabled forward connection.
pub fn forward_edges(connections: &[ConnectionGene]) -> Vec<(u32, u32)> {
    connections
        .iter()
        .filter(|c| c.enabled && !c.recurrent)
        .map(|c| (c.source, c.target))
        .collect()
}

/// The enabled forward connections as adjacency lists.
struct Graph(HashMap<u32, Vec<u32>>);

impl Graph {
    fn new(edges: impl Iterator<Item = (u32, u32)>) -> Self {
        Self(edges.into_group_map())
    }

    /// True if a path goes from `from` to `to`. A depth-first search, O(nodes + edges).
    // Performance exception: a profile of a long run showed 81 % of the time in the cycle check.
    // The earlier pure fixed-point version rebuilt a set of all reachable nodes in each pass.
    fn reaches(&self, from: u32, to: u32) -> bool {
        let mut stack = vec![from];
        let mut seen = HashSet::from([from]);
        while let Some(node) = stack.pop() {
            if node == to {
                return true;
            }
            self.0.get(&node).into_iter().flatten().for_each(|&next| {
                if seen.insert(next) {
                    stack.push(next);
                }
            });
        }
        false
    }

    /// All nodes that have a path from one of `start`, including `start`.
    // Performance exception: see `reaches`.
    fn reachable_from(&self, start: impl Iterator<Item = u32>) -> HashSet<u32> {
        let mut stack: Vec<u32> = start.collect();
        let mut seen: HashSet<u32> = stack.iter().copied().collect();
        while let Some(node) = stack.pop() {
            self.0.get(&node).into_iter().flatten().for_each(|&next| {
                if seen.insert(next) {
                    stack.push(next);
                }
            });
        }
        seen
    }

    /// True if a new edge from `source` to `target` makes a cycle. An edge from a node to the same node is a cycle.
    fn creates_cycle(&self, source: u32, target: u32) -> bool {
        source == target || self.reaches(target, source)
    }

    // Performance exception: see `reaches`. The graph grows by one edge without a copy.
    fn with_edge(mut self, source: u32, target: u32) -> Self {
        self.0.entry(source).or_default().push(target);
        self
    }
}

/// The nodes that can affect an output: the outputs, and all nodes with a path of enabled connections
/// (forward or recurrent) to an output. Other nodes have no effect on the moves of the network.
pub fn relevant_nodes(genome: &Genome) -> HashSet<u32> {
    let reversed = Graph::new(
        genome
            .connections
            .iter()
            .filter(|c| c.enabled)
            .map(|c| (c.target, c.source)),
    );
    let outputs = genome
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Output)
        .map(|n| n.id);
    reversed.reachable_from(outputs)
}

/// True if a new edge from `source` to `target` makes a cycle with `edges`.
pub fn creates_cycle(edges: &[(u32, u32)], source: u32, target: u32) -> bool {
    Graph::new(edges.iter().copied()).creates_cycle(source, target)
}

/// Disables each connection of `newly_enabled` (in innovation order) that closes a cycle with the
/// other enabled forward connections. The other forward connections must be acyclic.
fn repair_cycles(
    connections: Vec<ConnectionGene>,
    newly_enabled: &BTreeSet<u32>,
) -> Vec<ConnectionGene> {
    let base = Graph::new(
        connections
            .iter()
            .filter(|c| c.enabled && !c.recurrent && !newly_enabled.contains(&c.innovation))
            .map(|c| (c.source, c.target)),
    );
    let (_, rejected) = connections
        .iter()
        .filter(|c| newly_enabled.contains(&c.innovation))
        .fold((base, BTreeSet::new()), |(graph, rejected), c| {
            if graph.creates_cycle(c.source, c.target) {
                (
                    graph,
                    rejected.into_iter().chain(once(c.innovation)).collect(),
                )
            } else {
                (graph.with_edge(c.source, c.target), rejected)
            }
        });
    connections
        .into_iter()
        .map(|c| {
            if rejected.contains(&c.innovation) {
                ConnectionGene {
                    enabled: false,
                    ..c
                }
            } else {
                c
            }
        })
        .collect()
}

impl Genome {
    /// A genome with all inputs and the bias connected to all outputs, with random weights.
    pub fn initial(inputs: u32, outputs: u32, config: &NeatConfig, seed: u64) -> Self {
        let bias = inputs;
        let nodes = (0..inputs)
            .map(|id| NodeGene {
                id,
                kind: NodeKind::Input,
                activation: None,
            })
            .chain(once(NodeGene {
                id: bias,
                kind: NodeKind::Bias,
                activation: None,
            }))
            .chain((0..outputs).map(|k| NodeGene {
                id: bias + 1 + k,
                kind: NodeKind::Output,
                activation: None,
            }))
            .collect();
        let connections = (0..=bias)
            .flat_map(|source| (0..outputs).map(move |k| (source, k)))
            .map(|(source, k)| {
                let innovation = source * outputs + k;
                ConnectionGene {
                    innovation,
                    source,
                    target: bias + 1 + k,
                    weight: normal(derive_seed(seed, u64::from(innovation)))
                        * config.weight_init_std,
                    enabled: true,
                    recurrent: false,
                }
            })
            .collect();
        Self {
            activation: config.activation,
            output_activation: config.output_activation,
            nodes,
            connections,
        }
    }

    /// The first node identifier and the first innovation number that `initial` does not use.
    pub const fn initial_counters(inputs: u32, outputs: u32) -> (u32, u32) {
        (inputs + 1 + outputs, (inputs + 1) * outputs)
    }

    pub fn enabled_connections(&self) -> usize {
        self.connections.iter().filter(|c| c.enabled).count()
    }

    pub fn recurrent_connections(&self) -> usize {
        self.connections
            .iter()
            .filter(|c| c.enabled && c.recurrent)
            .count()
    }
}

/// Each enabled weight changes with probability `weight_mutations / enabled connections`, so a child
/// gets on average `weight_mutations` changed weights, independent of the genome size. A changed
/// weight gets a new random value with probability `weight_replace_rate`, or else a small change.
fn mutate_weights(genome: Genome, config: &NeatConfig, seed: u64) -> Genome {
    let rate = (config.weight_mutations / genome.enabled_connections().max(1) as f64).min(1.0);
    let connections = genome
        .connections
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            let s = derive_seed(seed, i as u64);
            let weight = match (
                c.enabled && chance(derive_seed(s, 2), rate),
                chance(derive_seed(s, 0), config.weight_replace_rate),
            ) {
                (false, _) => c.weight,
                (true, true) => normal(derive_seed(s, 1)) * config.weight_init_std,
                (true, false) => c.weight + normal(derive_seed(s, 1)) * config.weight_perturb_std,
            };
            ConnectionGene {
                weight: weight.clamp(-config.weight_limit, config.weight_limit),
                ..c
            }
        })
        .collect();
    Genome {
        connections,
        ..genome
    }
}

/// A source, a target, and the recurrent flag for a new connection, or `None` if no attempt finds a valid pair.
pub fn connection_candidate(
    genome: &Genome,
    config: &NeatConfig,
    seed: u64,
) -> Option<(u32, u32, bool)> {
    let targets: Vec<u32> = genome
        .nodes
        .iter()
        .filter(|n| matches!(n.kind, NodeKind::Hidden | NodeKind::Output))
        .map(|n| n.id)
        .collect();
    let existing: BTreeSet<(u32, u32)> = genome
        .connections
        .iter()
        .map(|c| (c.source, c.target))
        .collect();
    let graph = Graph::new(forward_edges(&genome.connections).into_iter());
    (0..config.add_connection_attempts).find_map(|attempt| {
        let s = derive_seed(seed, attempt);
        let source = genome.nodes[below(derive_seed(s, 0), genome.nodes.len() as u64) as usize].id;
        let target = targets[below(derive_seed(s, 1), targets.len() as u64) as usize];
        let cycle = graph.creates_cycle(source, target);
        (!existing.contains(&(source, target)) && (config.allow_recurrent || !cycle))
            .then_some((source, target, cycle))
    })
}

/// Adds a connection. A connection that makes a cycle is recurrent, or is rejected if `allow_recurrent` is false.
pub fn add_connection(
    genome: Genome,
    innovations: Innovations,
    config: &NeatConfig,
    seed: u64,
) -> (Genome, Innovations) {
    match connection_candidate(&genome, config, seed) {
        None => (genome, innovations),
        Some((source, target, recurrent)) => {
            let (innovation, innovations) = innovations.connection(source, target);
            let new = ConnectionGene {
                innovation,
                source,
                target,
                weight: normal(derive_seed(seed, u64::MAX)) * config.weight_init_std,
                enabled: true,
                recurrent,
            };
            let connections = sorted_connections(genome.connections.into_iter().chain(once(new)));
            (
                Genome {
                    connections,
                    ..genome
                },
                innovations,
            )
        }
    }
}

/// Splits an enabled connection `A -> B` into `A -> C` (weight 1, forward) and `C -> B`
/// (the old weight and the old recurrent flag). The old connection becomes disabled.
/// The activation function of a new hidden node: a random entry of `node_activations`, or `None`
/// (the default of the genome) if the list is empty.
fn new_node_activation(config: &NeatConfig, seed: u64) -> Option<Activation> {
    let list = &config.node_activations;
    (!list.is_empty()).then(|| list[below(seed, list.len() as u64) as usize])
}

pub fn add_node(
    genome: Genome,
    innovations: Innovations,
    config: &NeatConfig,
    seed: u64,
) -> (Genome, Innovations) {
    let enabled: Vec<ConnectionGene> = genome
        .connections
        .iter()
        .filter(|c| c.enabled)
        .copied()
        .collect();
    match enabled.get(below(seed, enabled.len().max(1) as u64) as usize) {
        None => (genome, innovations),
        Some(&old) => {
            let ((node, in_innovation, out_innovation), innovations) =
                innovations.split(old.innovation);
            if genome.nodes.iter().any(|n| n.id == node) {
                return (genome, innovations);
            }
            let into = ConnectionGene {
                innovation: in_innovation,
                source: old.source,
                target: node,
                weight: 1.0,
                enabled: true,
                recurrent: false,
            };
            let out_of = ConnectionGene {
                innovation: out_innovation,
                source: node,
                target: old.target,
                weight: old.weight,
                enabled: true,
                recurrent: old.recurrent,
            };
            let connections = sorted_connections(
                genome
                    .connections
                    .into_iter()
                    .map(|c| {
                        if c.innovation == old.innovation {
                            ConnectionGene {
                                enabled: false,
                                ..c
                            }
                        } else {
                            c
                        }
                    })
                    .chain([into, out_of]),
            );
            let nodes = sorted_nodes(genome.nodes.into_iter().chain(once(NodeGene {
                id: node,
                kind: NodeKind::Hidden,
                activation: new_node_activation(config, derive_seed(seed, 1)),
            })));
            (
                Genome {
                    nodes,
                    connections,
                    ..genome
                },
                innovations,
            )
        }
    }
}

/// The genome with the connection at `index` enabled or disabled.
fn with_enabled(genome: Genome, index: usize, enabled: bool) -> Genome {
    Genome {
        connections: genome
            .connections
            .into_iter()
            .enumerate()
            .map(|(i, c)| {
                if i == index {
                    ConnectionGene { enabled, ..c }
                } else {
                    c
                }
            })
            .collect(),
        ..genome
    }
}

/// The index of a random connection with `enabled == want`, or `None` if there is no such connection.
fn random_connection(genome: &Genome, want: bool, seed: u64) -> Option<usize> {
    let candidates: Vec<usize> = (0..genome.connections.len())
        .filter(|&i| genome.connections[i].enabled == want)
        .collect();
    candidates
        .get(below(seed, candidates.len().max(1) as u64) as usize)
        .copied()
}

/// Disables one random enabled connection. A disable never makes a cycle.
fn disable_connection(genome: Genome, seed: u64) -> Genome {
    match random_connection(&genome, true, seed) {
        Some(index) => with_enabled(genome, index, false),
        None => genome,
    }
}

/// Enables one random disabled connection. A forward connection stays disabled if it would make a cycle.
fn enable_connection(genome: Genome, seed: u64) -> Genome {
    match random_connection(&genome, false, seed) {
        Some(index) => {
            let c = genome.connections[index];
            if c.recurrent
                || !creates_cycle(&forward_edges(&genome.connections), c.source, c.target)
            {
                with_enabled(genome, index, true)
            } else {
                genome
            }
        }
        None => genome,
    }
}

/// Removes one random disabled connection gene. The network does not change.
fn prune_connection(genome: Genome, seed: u64) -> Genome {
    match random_connection(&genome, false, seed) {
        None => genome,
        Some(index) => Genome {
            connections: genome
                .connections
                .into_iter()
                .enumerate()
                .filter(|&(i, _)| i != index)
                .map(|(_, c)| c)
                .collect(),
            ..genome
        },
    }
}

/// Removes one random hidden node that cannot affect an output, with all its connections.
/// The network does not change.
fn prune_node(genome: Genome, seed: u64) -> Genome {
    let relevant = relevant_nodes(&genome);
    let dead: Vec<u32> = genome
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Hidden && !relevant.contains(&n.id))
        .map(|n| n.id)
        .collect();
    match dead.get(below(seed, dead.len().max(1) as u64) as usize) {
        None => genome,
        Some(&node) => Genome {
            nodes: genome.nodes.into_iter().filter(|n| n.id != node).collect(),
            connections: genome
                .connections
                .into_iter()
                .filter(|c| c.source != node && c.target != node)
                .collect(),
            ..genome
        },
    }
}

/// Gives one random hidden node a new activation function from `node_activations`.
fn mutate_activation(genome: Genome, config: &NeatConfig, seed: u64) -> Genome {
    let hidden: Vec<usize> = (0..genome.nodes.len())
        .filter(|&i| genome.nodes[i].kind == NodeKind::Hidden)
        .collect();
    match (
        hidden.get(below(seed, hidden.len().max(1) as u64) as usize),
        new_node_activation(config, derive_seed(seed, 1)),
    ) {
        (Some(&index), Some(activation)) => Genome {
            nodes: genome
                .nodes
                .into_iter()
                .enumerate()
                .map(|(i, n)| {
                    if i == index {
                        NodeGene {
                            activation: Some(activation),
                            ..n
                        }
                    } else {
                        n
                    }
                })
                .collect(),
            ..genome
        },
        _ => genome,
    }
}

/// Applies each mutation operator with its configured probability.
pub fn mutate(
    genome: Genome,
    innovations: Innovations,
    config: &NeatConfig,
    seed: u64,
) -> (Genome, Innovations) {
    let decide = |k: u64, p: f64| chance(derive_seed(derive_seed(seed, tag::DECIDE), k), p);
    let genome = mutate_weights(genome, config, derive_seed(seed, tag::WEIGHTS));
    let genome = if decide(4, config.prune_node_rate) {
        prune_node(genome, derive_seed(seed, tag::PRUNE_NODE))
    } else {
        genome
    };
    let genome = if decide(5, config.prune_connection_rate) {
        prune_connection(genome, derive_seed(seed, tag::PRUNE_CONNECTION))
    } else {
        genome
    };
    let (genome, innovations) = if decide(1, config.add_node_rate) {
        add_node(
            genome,
            innovations,
            config,
            derive_seed(seed, tag::ADD_NODE),
        )
    } else {
        (genome, innovations)
    };
    let (genome, innovations) = if decide(2, config.add_connection_rate) {
        add_connection(
            genome,
            innovations,
            config,
            derive_seed(seed, tag::ADD_CONNECTION),
        )
    } else {
        (genome, innovations)
    };
    let genome = if decide(3, config.disable_rate) {
        disable_connection(genome, derive_seed(seed, tag::TOGGLE))
    } else {
        genome
    };
    let genome = if decide(6, config.enable_rate) {
        enable_connection(genome, derive_seed(seed, tag::ENABLE))
    } else {
        genome
    };
    let genome = if decide(7, config.activation_mutation_rate) {
        mutate_activation(genome, config, derive_seed(seed, tag::ACTIVATION))
    } else {
        genome
    };
    (genome, innovations)
}

/// The child of two parents. The structure (nodes, connections, and recurrent flags) comes from `fitter`.
/// For a matching gene, the weight comes from either parent at random. A gene that is enabled in both
/// parents is enabled, and a gene that is disabled in both parents is disabled. If only one parent has
/// the gene disabled, the gene is disabled with probability `disable_inherited_rate`.
pub fn crossover(fitter: &Genome, other: &Genome, config: &NeatConfig, seed: u64) -> Genome {
    let others: BTreeMap<u32, &ConnectionGene> = other
        .connections
        .iter()
        .map(|c| (c.innovation, c))
        .collect();
    let connections: Vec<ConnectionGene> = fitter
        .connections
        .iter()
        .enumerate()
        .map(|(i, &c)| match others.get(&c.innovation) {
            None => c,
            Some(o) => {
                let s = derive_seed(seed, i as u64);
                let weight = if chance(derive_seed(s, 0), 0.5) {
                    c.weight
                } else {
                    o.weight
                };
                let enabled = match (c.enabled, o.enabled) {
                    (true, true) => true,
                    (false, false) => false,
                    _ => !chance(derive_seed(s, 1), config.disable_inherited_rate),
                };
                ConnectionGene {
                    weight,
                    enabled,
                    ..c
                }
            }
        })
        .collect();
    // The forward connections that are also enabled in `fitter` are acyclic. Only a newly enabled
    // forward connection can close a cycle.
    let newly_enabled: BTreeSet<u32> = connections
        .iter()
        .zip(&fitter.connections)
        .filter(|(c, f)| c.enabled && !f.enabled && !c.recurrent)
        .map(|(c, _)| c.innovation)
        .collect();
    Genome {
        connections: if newly_enabled.is_empty() {
            connections
        } else {
            repair_cycles(connections, &newly_enabled)
        },
        ..fitter.clone()
    }
}

#[derive(Clone, Copy, Default)]
struct Alignment {
    matching: f64,
    weight_difference: f64,
    disjoint: f64,
    excess: f64,
}

/// Aligns two connection lists that are sorted by innovation number, in one merge pass.
fn align(a: &[ConnectionGene], b: &[ConnectionGene], acc: Alignment) -> Alignment {
    match (a.split_first(), b.split_first()) {
        (None, None) => acc,
        (None, Some(_)) => Alignment {
            excess: acc.excess + b.len() as f64,
            ..acc
        },
        (Some(_), None) => Alignment {
            excess: acc.excess + a.len() as f64,
            ..acc
        },
        (Some((x, a_rest)), Some((y, b_rest))) => match x.innovation.cmp(&y.innovation) {
            std::cmp::Ordering::Equal => {
                become align(
                    a_rest,
                    b_rest,
                    Alignment {
                        matching: acc.matching + 1.0,
                        weight_difference: acc.weight_difference + (x.weight - y.weight).abs(),
                        ..acc
                    },
                )
            }
            std::cmp::Ordering::Less => {
                become align(
                    a_rest,
                    b,
                    Alignment {
                        disjoint: acc.disjoint + 1.0,
                        ..acc
                    },
                )
            }
            std::cmp::Ordering::Greater => {
                become align(
                    a,
                    b_rest,
                    Alignment {
                        disjoint: acc.disjoint + 1.0,
                        ..acc
                    },
                )
            }
        },
    }
}

/// The compatibility distance `c1 E / N + c2 D / N + c3 W`.
pub fn distance(a: &Genome, b: &Genome, config: &NeatConfig) -> f64 {
    let x = align(&a.connections, &b.connections, Alignment::default());
    let size = a.connections.len().max(b.connections.len());
    let n = if size < config.small_genome_size {
        1.0
    } else {
        size as f64
    };
    let mean_difference = if x.matching > 0.0 {
        x.weight_difference / x.matching
    } else {
        0.0
    };
    config.excess_coefficient * x.excess / n
        + config.disjoint_coefficient * x.disjoint / n
        + config.weight_coefficient * mean_difference
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gene(innovation: u32, source: u32, target: u32, weight: f64) -> ConnectionGene {
        ConnectionGene {
            innovation,
            source,
            target,
            weight,
            enabled: true,
            recurrent: false,
        }
    }

    fn recurrent(innovation: u32, source: u32, target: u32) -> ConnectionGene {
        ConnectionGene {
            recurrent: true,
            ..gene(innovation, source, target, 1.0)
        }
    }

    fn genome(connections: Vec<ConnectionGene>) -> Genome {
        let ids: BTreeSet<u32> = connections
            .iter()
            .flat_map(|c| [c.source, c.target])
            .collect();
        Genome {
            activation: Activation::Identity,
            output_activation: Activation::Identity,
            nodes: ids
                .into_iter()
                .map(|id| NodeGene {
                    id,
                    kind: if id == 0 {
                        NodeKind::Input
                    } else {
                        NodeKind::Hidden
                    },
                    activation: None,
                })
                .collect(),
            connections,
        }
    }

    #[test]
    fn distance_counts_excess_disjoint_and_weight_difference() {
        let a = genome(vec![
            gene(1, 0, 1, 1.0),
            gene(2, 1, 2, 0.0),
            gene(4, 0, 2, 0.0),
        ]);
        let b = genome(vec![
            gene(1, 0, 1, 2.0),
            gene(3, 0, 3, 0.0),
            gene(5, 3, 2, 0.0),
            gene(6, 1, 3, 0.0),
        ]);
        // Matching: 1 (difference 1). Disjoint: 2, 3, 4. Excess: 5, 6.
        let config = NeatConfig {
            excess_coefficient: 10.0,
            disjoint_coefficient: 100.0,
            weight_coefficient: 1.0,
            ..NeatConfig::default()
        };
        assert_eq!(distance(&a, &b, &config), 20.0 + 300.0 + 1.0);
        assert_eq!(distance(&b, &a, &config), 20.0 + 300.0 + 1.0);
    }

    #[test]
    fn crossover_takes_structure_from_the_fitter_parent() {
        let fitter = genome(vec![
            gene(1, 0, 1, 1.0),
            gene(2, 1, 2, 1.0),
            gene(4, 0, 2, 1.0),
        ]);
        let other = genome(vec![
            gene(1, 0, 1, 2.0),
            gene(3, 0, 3, 2.0),
            gene(5, 3, 2, 2.0),
        ]);
        let children: Vec<Genome> = (0..64)
            .map(|s| crossover(&fitter, &other, &NeatConfig::default(), s))
            .collect();
        assert!(
            children
                .iter()
                .all(|c| c.connections.iter().map(|g| g.innovation).eq([1, 2, 4]))
        );
        assert!(
            children
                .iter()
                .all(|c| c.connections[1].weight == 1.0 && c.connections[2].weight == 1.0)
        );
        let matching: BTreeSet<u64> = children
            .iter()
            .map(|c| c.connections[0].weight.to_bits())
            .collect();
        assert_eq!(
            matching,
            BTreeSet::from([1.0f64.to_bits(), 2.0f64.to_bits()])
        );
    }

    #[test]
    fn crossover_disables_a_forward_connection_that_closes_a_cycle() {
        // The fitter parent has 1 -> 2 enabled and 2 -> 1 disabled. The other parent has the opposite.
        let fitter = genome(vec![
            gene(1, 1, 2, 1.0),
            ConnectionGene {
                enabled: false,
                ..gene(2, 2, 1, 1.0)
            },
        ]);
        let other = genome(vec![
            ConnectionGene {
                enabled: false,
                ..gene(1, 1, 2, 1.0)
            },
            gene(2, 2, 1, 1.0),
        ]);
        let config = NeatConfig {
            disable_inherited_rate: 0.0,
            ..NeatConfig::default()
        };
        let child = crossover(&fitter, &other, &config, 0);
        assert!(child.connections[0].enabled);
        assert!(!child.connections[1].enabled);
    }

    #[test]
    fn connection_that_closes_a_cycle_is_recurrent_or_rejected() {
        // 0 -> 1 -> 2. The only candidate pair that does not exist is 2 -> 1.
        let g = Genome {
            nodes: vec![
                NodeGene {
                    id: 0,
                    kind: NodeKind::Input,
                    activation: None,
                },
                NodeGene {
                    id: 1,
                    kind: NodeKind::Hidden,
                    activation: None,
                },
                NodeGene {
                    id: 2,
                    kind: NodeKind::Output,
                    activation: None,
                },
            ],
            ..genome(vec![
                gene(1, 0, 1, 1.0),
                gene(2, 1, 2, 1.0),
                gene(3, 0, 2, 1.0),
                recurrent(4, 1, 1),
                recurrent(5, 2, 2),
            ])
        };
        let recurrent = NeatConfig {
            allow_recurrent: true,
            add_connection_attempts: 1000,
            ..NeatConfig::default()
        };
        assert_eq!(connection_candidate(&g, &recurrent, 0), Some((2, 1, true)));
        let feed_forward = NeatConfig {
            allow_recurrent: false,
            ..recurrent
        };
        assert_eq!(connection_candidate(&g, &feed_forward, 0), None);
    }

    #[test]
    fn same_split_in_one_generation_gets_the_same_numbers() {
        let innovations = Innovations::new(10, 100);
        let (first, innovations) = innovations.split(3);
        let (second, innovations) = innovations.split(3);
        assert_eq!(first, second);
        let (later, _) = innovations.new_generation().split(3);
        assert_eq!(later, (11, 102, 103));
    }

    #[test]
    fn prune_node_removes_only_a_node_that_cannot_affect_an_output() {
        // 0 -> 1 -> 2 (output), and 0 -> 3 where node 3 has no outgoing connection.
        let g = Genome {
            nodes: vec![
                NodeGene {
                    id: 0,
                    kind: NodeKind::Input,
                    activation: None,
                },
                NodeGene {
                    id: 1,
                    kind: NodeKind::Hidden,
                    activation: None,
                },
                NodeGene {
                    id: 2,
                    kind: NodeKind::Output,
                    activation: None,
                },
                NodeGene {
                    id: 3,
                    kind: NodeKind::Hidden,
                    activation: None,
                },
            ],
            ..genome(vec![
                gene(1, 0, 1, 1.0),
                gene(2, 1, 2, 1.0),
                gene(3, 0, 3, 1.0),
            ])
        };
        let after = prune_node(g, 0);
        assert!(after.nodes.iter().map(|n| n.id).eq([0, 1, 2]));
        assert!(after.connections.iter().map(|c| c.innovation).eq([1, 2]));
        assert_eq!(prune_node(after.clone(), 0), after);
    }

    #[test]
    fn prune_connection_removes_only_a_disabled_gene() {
        let g = genome(vec![
            gene(1, 0, 1, 1.0),
            ConnectionGene {
                enabled: false,
                ..gene(2, 1, 2, 1.0)
            },
        ]);
        let after = prune_connection(g.clone(), 5);
        assert!(after.connections.iter().map(|c| c.innovation).eq([1]));
        assert_eq!(prune_connection(after.clone(), 5), after);
    }

    #[test]
    fn crossover_keeps_a_gene_disabled_in_both_parents_disabled() {
        let off = |i, s, t| ConnectionGene {
            enabled: false,
            ..gene(i, s, t, 1.0)
        };
        let fitter = genome(vec![gene(1, 0, 1, 1.0), off(2, 0, 2)]);
        let other = genome(vec![gene(1, 0, 1, 2.0), off(2, 0, 2)]);
        let config = NeatConfig {
            disable_inherited_rate: 0.0,
            ..NeatConfig::default()
        };
        assert!((0..32).all(|s| !crossover(&fitter, &other, &config, s).connections[1].enabled));
    }

    #[test]
    fn weight_mutation_changes_the_same_number_of_weights_for_any_genome_size() {
        let config = NeatConfig {
            weight_mutations: 5.0,
            ..NeatConfig::default()
        };
        let changed = |inputs| {
            let g = Genome::initial(inputs, 10, &config, 0);
            (0..200u64)
                .map(|s| {
                    mutate_weights(g.clone(), &config, s)
                        .connections
                        .iter()
                        .zip(&g.connections)
                        .filter(|(a, b)| a.weight != b.weight)
                        .count()
                })
                .sum::<usize>() as f64
                / 200.0
        };
        // 110 and 1010 connections: on average 5 changed weights for both.
        let (small, large) = (changed(10), changed(100));
        assert!((4.5..5.5).contains(&small), "{small}");
        assert!((4.5..5.5).contains(&large), "{large}");
    }

    #[test]
    fn disable_and_enable_change_one_connection_of_the_right_state() {
        let g = genome(vec![
            gene(1, 0, 1, 1.0),
            ConnectionGene {
                enabled: false,
                ..gene(2, 1, 2, 1.0)
            },
        ]);
        let disabled = disable_connection(g.clone(), 3);
        assert!(disabled.connections.iter().all(|c| !c.enabled));
        let enabled = enable_connection(g, 3);
        assert!(enabled.connections.iter().all(|c| c.enabled));
    }

    #[test]
    fn enable_does_not_close_a_forward_cycle() {
        let g = genome(vec![
            gene(1, 1, 2, 1.0),
            ConnectionGene {
                enabled: false,
                ..gene(2, 2, 1, 1.0)
            },
        ]);
        assert_eq!(enable_connection(g.clone(), 0), g);
    }

    #[test]
    fn new_and_mutated_hidden_nodes_take_functions_from_the_list() {
        let config = NeatConfig {
            node_activations: vec![Activation::Gaussian, Activation::Sine],
            ..NeatConfig::default()
        };
        let g = Genome::initial(2, 1, &config, 0);
        let (split, _) = add_node(g, Innovations::new(4, 3), &config, 0);
        let hidden = |g: &Genome| {
            g.nodes
                .iter()
                .filter(|n| n.kind == NodeKind::Hidden)
                .map(|n| n.activation)
                .collect::<Vec<_>>()
        };
        assert!(matches!(
            hidden(&split)[..],
            [Some(Activation::Gaussian | Activation::Sine)]
        ));
        let seen: BTreeSet<String> = (0..32)
            .map(|s| {
                format!(
                    "{:?}",
                    hidden(&mutate_activation(split.clone(), &config, s))[0]
                )
            })
            .collect();
        assert_eq!(seen.len(), 2);
        let standard = NeatConfig::default();
        let (plain, _) = add_node(
            Genome::initial(2, 1, &standard, 0),
            Innovations::new(4, 3),
            &standard,
            0,
        );
        assert_eq!(hidden(&plain), vec![None]);
    }
}
