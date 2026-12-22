//! A simple and slow evaluator that works directly on the genome. Tests and benchmarks compare
//! the phenotype with it.

use crate::genome::{Genome, NodeKind};
use std::collections::BTreeMap;
use std::iter::once;

/// The value of `node` in this step, with a memo of the values that are already known.
/// Plain recursion is permitted here: the depth is at most the number of nodes.
fn value(
    genome: &Genome,
    node: u32,
    inputs: &[f64],
    prev: &BTreeMap<u32, f64>,
    memo: BTreeMap<u32, f64>,
) -> (f64, BTreeMap<u32, f64>) {
    if let Some(&v) = memo.get(&node) {
        return (v, memo);
    }
    let gene = genome
        .nodes
        .iter()
        .find(|n| n.id == node)
        .expect("connections refer to existing nodes");
    let kind = gene.kind;
    let (v, memo) = match kind {
        NodeKind::Input => (inputs[node as usize], memo),
        NodeKind::Bias => (1.0, memo),
        NodeKind::Hidden | NodeKind::Output => {
            let activation = gene.activation.unwrap_or(if kind == NodeKind::Output {
                genome.output_activation
            } else {
                genome.activation
            });
            let (sum, memo) = genome
                .connections
                .iter()
                .filter(|c| c.enabled && c.target == node)
                .fold((Vec::new(), memo), |(terms, memo), c| {
                    let (source, memo) = if c.recurrent {
                        (prev.get(&c.source).copied().unwrap_or(0.0), memo)
                    } else {
                        value(genome, c.source, inputs, prev, memo)
                    };
                    (
                        terms.into_iter().chain(once(c.weight * source)).collect(),
                        memo,
                    )
                });
            (activation.apply(sum.into_iter().sum()), memo)
        }
    };
    (v, memo.into_iter().chain(once((node, v))).collect())
}

/// The values of all nodes in one step. `prev` holds the values of the last step.
pub fn step(genome: &Genome, inputs: &[f64], prev: &BTreeMap<u32, f64>) -> BTreeMap<u32, f64> {
    genome.nodes.iter().fold(BTreeMap::new(), |memo, n| {
        value(genome, n.id, inputs, prev, memo).1
    })
}

/// The output values of a step, in output order.
pub fn outputs(genome: &Genome, values: &BTreeMap<u32, f64>) -> Vec<f64> {
    genome
        .nodes
        .iter()
        .filter(|n| n.kind == NodeKind::Output)
        .map(|n| values[&n.id])
        .collect()
}
