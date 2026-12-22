//! The executable form of a genome.

use crate::config::{Activation, StateReset};
use crate::genome::{ConnectionGene, Genome, NodeKind, relevant_nodes};
use arena::{Game, Player};
use itertools::Itertools;
use std::collections::{BTreeSet, HashMap};

/// A compiled network. Node index order: inputs, the bias, and then the other nodes in the
/// topological order of the forward connections. The incoming connections of each computed node
/// are one contiguous slice of the connection arrays.
#[derive(Clone, Debug)]
pub struct Phenotype {
    inputs: usize,
    node_count: usize,
    /// The activation function of each computed node.
    activation: Vec<Activation>,
    /// For computed node `k`, its connections are `start[k]..start[k + 1]`.
    start: Vec<usize>,
    source: Vec<usize>,
    weight: Vec<f64>,
    recurrent: Vec<bool>,
    outputs: Vec<usize>,
    has_recurrent: bool,
    reset_per_move: bool,
}

/// The node values of the last step and of the current step.
#[derive(Clone, Debug, Default)]
pub struct NetState {
    pub prev: Vec<f64>,
    pub curr: Vec<f64>,
}

/// The computed nodes in layers: each layer holds the nodes whose forward sources are all in earlier layers.
fn topological_order(
    remaining: BTreeSet<u32>,
    incoming: &HashMap<u32, Vec<u32>>,
    order: Vec<u32>,
) -> Vec<u32> {
    if remaining.is_empty() {
        return order;
    }
    let ready: BTreeSet<u32> = remaining
        .iter()
        .copied()
        .filter(|node| {
            incoming
                .get(node)
                .is_none_or(|sources| sources.iter().all(|s| !remaining.contains(s)))
        })
        .collect();
    assert!(
        !ready.is_empty(),
        "the enabled forward connections are acyclic"
    );
    let rest = remaining.difference(&ready).copied().collect();
    become topological_order(rest, incoming, order.into_iter().chain(ready).collect())
}

/// `buffer` with `len` zeros. It reuses the memory of `buffer`.
// Performance exception: the buffers are reused between games, so that game play does not allocate (NFR-P2).
fn zeroed(mut buffer: Vec<f64>, len: usize) -> Vec<f64> {
    buffer.clear();
    buffer.resize(len, 0.0);
    buffer
}

impl Phenotype {
    pub fn compile(genome: &Genome, state_reset: StateReset) -> Self {
        let fixed: Vec<u32> = genome
            .nodes
            .iter()
            .filter(|n| matches!(n.kind, NodeKind::Input | NodeKind::Bias))
            .map(|n| n.id)
            .collect();
        // Only nodes that can affect an output are computed. The outputs do not change.
        let relevant = relevant_nodes(genome);
        let computed: BTreeSet<u32> = genome
            .nodes
            .iter()
            .filter(|n| {
                matches!(n.kind, NodeKind::Hidden | NodeKind::Output) && relevant.contains(&n.id)
            })
            .map(|n| n.id)
            .collect();
        let enabled: Vec<&ConnectionGene> = genome
            .connections
            .iter()
            .filter(|c| c.enabled && relevant.contains(&c.target))
            .collect();
        let forward_incoming: HashMap<u32, Vec<u32>> = enabled
            .iter()
            .filter(|c| !c.recurrent)
            .map(|c| (c.target, c.source))
            .into_group_map();
        let order: Vec<u32> = fixed
            .iter()
            .copied()
            .chain(topological_order(computed, &forward_incoming, Vec::new()))
            .collect();
        let index: HashMap<u32, usize> = order.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        let incoming: HashMap<u32, Vec<&ConnectionGene>> =
            enabled.iter().map(|&c| (c.target, c)).into_group_map();
        let per_node: Vec<Vec<&ConnectionGene>> = order[fixed.len()..]
            .iter()
            .map(|id| incoming.get(id).cloned().unwrap_or_default())
            .collect();
        let start = (0..=per_node.len())
            .map(|k| per_node[..k].iter().map(Vec::len).sum())
            .collect();
        let flat: Vec<&ConnectionGene> = per_node.into_iter().flatten().collect();
        let outputs: BTreeSet<u32> = genome
            .nodes
            .iter()
            .filter(|n| n.kind == NodeKind::Output)
            .map(|n| n.id)
            .collect();
        Self {
            inputs: genome
                .nodes
                .iter()
                .filter(|n| n.kind == NodeKind::Input)
                .count(),
            node_count: order.len(),
            activation: order[fixed.len()..]
                .iter()
                .map(|id| {
                    let own = genome
                        .nodes
                        .iter()
                        .find(|n| n.id == *id)
                        .and_then(|n| n.activation);
                    match (own, outputs.contains(id)) {
                        (Some(a), _) => a,
                        (None, true) => genome.output_activation,
                        (None, false) => genome.activation,
                    }
                })
                .collect(),
            start,
            source: flat.iter().map(|c| index[&c.source]).collect(),
            weight: flat.iter().map(|c| c.weight).collect(),
            recurrent: flat.iter().map(|c| c.recurrent).collect(),
            outputs: genome
                .nodes
                .iter()
                .filter(|n| n.kind == NodeKind::Output)
                .map(|n| index[&n.id])
                .collect(),
            has_recurrent: flat.iter().any(|c| c.recurrent),
            reset_per_move: state_reset == StateReset::PerMove,
        }
    }

    pub const fn node_count(&self) -> usize {
        self.node_count
    }

    pub fn outputs(&self) -> &[usize] {
        &self.outputs
    }

    /// A state for the start of a game. It reuses the memory of `state`.
    pub fn cleared(&self, state: NetState) -> NetState {
        NetState {
            prev: zeroed(state.prev, self.node_count),
            curr: zeroed(state.curr, self.node_count),
        }
    }

    /// One step. The node values of this step are in `curr` of the result.
    /// A forward connection reads its source from `curr`. A recurrent connection reads it from `prev`.
    // Performance exception: the step writes into a reused buffer, so that game play does not allocate (NFR-P2).
    pub fn activate(
        &self,
        inputs: impl Iterator<Item = f64>,
        NetState { prev, mut curr }: NetState,
    ) -> NetState {
        curr.iter_mut()
            .zip(inputs.chain(std::iter::once(1.0)))
            .for_each(|(value, input)| *value = input);
        (0..self.start.len() - 1).for_each(|k| {
            let sum: f64 = (self.start[k]..self.start[k + 1])
                .map(|c| {
                    self.weight[c]
                        * if self.recurrent[c] {
                            prev[self.source[c]]
                        } else {
                            curr[self.source[c]]
                        }
                })
                .sum();
            curr[self.inputs + 1 + k] = self.activation[k].apply(sum);
        });
        NetState { prev, curr }
    }

    /// `activate` without the recurrent branch. It is correct only for a feed-forward network.
    /// It exists only for the benchmark that measures the cost of the recurrent support (NFR-N1).
    #[doc(hidden)]
    // Performance exception: see `activate`.
    pub fn activate_feed_forward_only(
        &self,
        inputs: impl Iterator<Item = f64>,
        NetState { prev, mut curr }: NetState,
    ) -> NetState {
        curr.iter_mut()
            .zip(inputs.chain(std::iter::once(1.0)))
            .for_each(|(value, input)| *value = input);
        (0..self.start.len() - 1).for_each(|k| {
            let sum: f64 = (self.start[k]..self.start[k + 1])
                .map(|c| self.weight[c] * curr[self.source[c]])
                .sum();
            curr[self.inputs + 1 + k] = self.activation[k].apply(sum);
        });
        NetState { prev, curr }
    }

    /// The output values of a state after `activate`.
    pub fn output_values<'a>(&'a self, state: &'a NetState) -> impl Iterator<Item = f64> + 'a {
        self.outputs.iter().map(|&o| state.curr[o])
    }
}

/// A NEAT bot. It selects the move with the highest output, from all outputs. If outputs are equal,
/// it selects the lowest move index. It does not remove illegal moves.
impl<G: Game> Player<G> for Phenotype {
    type State = NetState;

    fn reset(&self, state: NetState, _seed: u64) -> NetState {
        self.cleared(state)
    }

    fn select_move(&self, position: G::Position, state: NetState) -> (G::Move, NetState) {
        let state = if self.reset_per_move && self.has_recurrent {
            self.cleared(state)
        } else {
            state
        };
        let state = self.activate(G::encode(position), state);
        let (best, _) = self.output_values(&state).enumerate().fold(
            (0, f64::NEG_INFINITY),
            |(bi, bv), (i, v)| {
                if v > bv { (i, v) } else { (bi, bv) }
            },
        );
        let NetState { prev, curr } = state;
        (
            G::move_from_index(best),
            NetState {
                prev: curr,
                curr: prev,
            },
        )
    }

    fn is_stateful(&self) -> bool {
        self.has_recurrent && !self.reset_per_move
    }
}
