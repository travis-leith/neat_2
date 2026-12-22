//! Property tests for genome invariants and for the phenotype.

use crate::config::{NeatConfig, StateReset};
use crate::genome::{
    Genome, Innovations, NodeKind, creates_cycle, crossover, forward_edges, mutate,
};
use crate::phenotype::{NetState, Phenotype};
use crate::reference;
use arena::rng::{derive_seed, unit};
use proptest::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

const INPUTS: u32 = 3;
const OUTPUTS: u32 = 2;

fn config(allow_recurrent: bool) -> NeatConfig {
    NeatConfig {
        allow_recurrent,
        add_connection_rate: 0.6,
        add_node_rate: 0.3,
        disable_rate: 0.3,
        node_activations: vec![
            crate::config::Activation::Gaussian,
            crate::config::Activation::Sine,
            crate::config::Activation::Abs,
            crate::config::Activation::Tanh,
        ],
        activation_mutation_rate: 0.3,
        enable_rate: 0.3,
        prune_connection_rate: 0.2,
        prune_node_rate: 0.2,
        weight_mutations: 20.0,
        disable_inherited_rate: 0.5,
        ..NeatConfig::default()
    }
}

/// One round: each genome is mutated, then each genome is crossed with its neighbour.
fn round(
    genomes: Vec<Genome>,
    innovations: Innovations,
    config: &NeatConfig,
    seed: u64,
) -> (Vec<Genome>, Innovations) {
    let (mutated, innovations) = genomes.into_iter().enumerate().fold(
        (Vec::new(), innovations),
        |(done, innovations), (i, g)| {
            let (g, innovations) = mutate(g, innovations, config, derive_seed(seed, i as u64));
            (
                done.into_iter()
                    .chain(std::iter::once(g))
                    .collect::<Vec<_>>(),
                innovations,
            )
        },
    );
    let crossed = (0..mutated.len())
        .map(|i| {
            crossover(
                &mutated[i],
                &mutated[(i + 1) % mutated.len()],
                config,
                derive_seed(seed, 100 + i as u64),
            )
        })
        .collect();
    (crossed, innovations.new_generation())
}

fn evolved(seed: u64, rounds: u64, allow_recurrent: bool) -> Vec<Genome> {
    let config = config(allow_recurrent);
    let (next_node, next_innovation) = Genome::initial_counters(INPUTS, OUTPUTS);
    let start: Vec<Genome> = (0..4)
        .map(|i| Genome::initial(INPUTS, OUTPUTS, &config, derive_seed(seed, i)))
        .collect();
    let (genomes, _) = (0..rounds).fold(
        (start, Innovations::new(next_node, next_innovation)),
        |(g, inn), r| round(g, inn, &config, derive_seed(seed, 1000 + r)),
    );
    genomes
}

fn check_invariants(genome: &Genome, allow_recurrent: bool) -> Result<(), TestCaseError> {
    let ids: Vec<u32> = genome.nodes.iter().map(|n| n.id).collect();
    prop_assert!(
        ids.windows(2).all(|w| w[0] < w[1]),
        "nodes sorted and unique"
    );
    prop_assert!(
        genome
            .connections
            .windows(2)
            .all(|w| w[0].innovation < w[1].innovation),
        "connections sorted and unique"
    );
    let pairs: BTreeSet<(u32, u32)> = genome
        .connections
        .iter()
        .map(|c| (c.source, c.target))
        .collect();
    prop_assert_eq!(
        pairs.len(),
        genome.connections.len(),
        "no duplicate connections"
    );
    let kinds: BTreeMap<u32, NodeKind> = genome.nodes.iter().map(|n| (n.id, n.kind)).collect();
    prop_assert!(
        genome
            .connections
            .iter()
            .all(|c| kinds.contains_key(&c.source)
                && matches!(
                    kinds.get(&c.target),
                    Some(NodeKind::Hidden | NodeKind::Output)
                ))
    );
    let edges = forward_edges(&genome.connections);
    prop_assert!(
        (0..edges.len()).all(|i| {
            let others: Vec<(u32, u32)> = edges
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, &e)| e)
                .collect();
            !creates_cycle(&others, edges[i].0, edges[i].1)
        }),
        "forward connections are acyclic"
    );
    prop_assert!(allow_recurrent || genome.connections.iter().all(|c| !c.recurrent));
    Ok(())
}

fn inputs(seed: u64, step: u64) -> Vec<f64> {
    (0..u64::from(INPUTS))
        .map(|i| unit(derive_seed(derive_seed(seed, step), i)) * 2.0 - 1.0)
        .collect()
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(64))]

    #[test]
    fn mutation_and_crossover_keep_the_invariants(seed: u64, rounds in 0u64..25, allow_recurrent: bool) {
        evolved(seed, rounds, allow_recurrent).iter().try_for_each(|g| check_invariants(g, allow_recurrent))?;
    }

    #[test]
    fn phenotype_matches_the_reference_over_several_steps(seed: u64, rounds in 0u64..25, allow_recurrent: bool) {
        evolved(seed, rounds, allow_recurrent).iter().try_for_each(|genome| {
            let phenotype = Phenotype::compile(genome, StateReset::PerGame);
            let start = (phenotype.cleared(NetState::default()), BTreeMap::new());
            (0..4u64).try_fold(start, |(state, prev), step| {
                let x = inputs(seed, step);
                let state = phenotype.activate(x.iter().copied(), state);
                let values = reference::step(genome, &x, &prev);
                let expected = reference::outputs(genome, &values);
                let actual: Vec<f64> = phenotype.output_values(&state).collect();
                prop_assert_eq!(expected.len(), actual.len());
                prop_assert!(expected.iter().zip(&actual).all(|(e, a)| (e - a).abs() < 1e-9), "{:?} != {:?}", expected, actual);
                let NetState { prev: old, curr } = state;
                Ok((NetState { prev: curr, curr: old }, values))
            }).map(|_| ())
        })?;
    }
}

#[test]
fn recurrent_connection_reads_the_last_step() {
    use crate::config::Activation;
    use crate::genome::{ConnectionGene, NodeGene};
    // Input 0, bias 1, output 2 with a self-connection: out[t] = in[t] + 0.5 * out[t - 1].
    let genome = Genome {
        activation: Activation::Identity,
        output_activation: Activation::Identity,
        nodes: vec![
            NodeGene {
                id: 0,
                kind: NodeKind::Input,
                activation: None,
            },
            NodeGene {
                id: 1,
                kind: NodeKind::Bias,
                activation: None,
            },
            NodeGene {
                id: 2,
                kind: NodeKind::Output,
                activation: None,
            },
        ],
        connections: vec![
            ConnectionGene {
                innovation: 0,
                source: 0,
                target: 2,
                weight: 1.0,
                enabled: true,
                recurrent: false,
            },
            ConnectionGene {
                innovation: 1,
                source: 2,
                target: 2,
                weight: 0.5,
                enabled: true,
                recurrent: true,
            },
        ],
    };
    let phenotype = Phenotype::compile(&genome, StateReset::PerGame);
    let (_, outputs) = [1.0, 0.0, 0.0].iter().fold(
        (phenotype.cleared(NetState::default()), Vec::new()),
        |(state, outputs), &x| {
            let NetState { prev, curr } = phenotype.activate(std::iter::once(x), state);
            let out = curr[phenotype.outputs()[0]];
            (
                NetState {
                    prev: curr,
                    curr: prev,
                },
                outputs
                    .into_iter()
                    .chain(std::iter::once(out))
                    .collect::<Vec<_>>(),
            )
        },
    );
    assert_eq!(outputs, vec![1.0, 0.5, 0.25]);
}

const XOR: [([f64; 2], f64); 4] = [
    ([0.0, 0.0], 0.0),
    ([0.0, 1.0], 1.0),
    ([1.0, 0.0], 1.0),
    ([1.0, 1.0], 0.0),
];

fn xor_outputs(genome: &Genome) -> Vec<f64> {
    let phenotype = Phenotype::compile(genome, StateReset::PerMove);
    XOR.iter()
        .map(|(x, _)| {
            let state =
                phenotype.activate(x.iter().copied(), phenotype.cleared(NetState::default()));
            phenotype.output_values(&state).next().unwrap_or(0.0)
        })
        .collect()
}

fn xor_fitness(genome: &Genome) -> f64 {
    let error: f64 = xor_outputs(genome)
        .iter()
        .zip(&XOR)
        .map(|(o, (_, t))| (o - t).powi(2))
        .sum();
    (4.0 - error).max(0.0).powi(2)
}

fn solves_xor(genome: &Genome) -> bool {
    xor_outputs(genome)
        .iter()
        .zip(&XOR)
        .all(|(o, (_, t))| (o - t).abs() < 0.5)
}

/// The generation in which some genome solves XOR, or `None` within `limit` generations.
fn generations_to_solve_xor(
    population: crate::Population,
    config: &NeatConfig,
    seed: u64,
    limit: u32,
) -> Option<u32> {
    match population.genomes.iter().any(solves_xor) {
        true => Some(population.generation),
        false if population.generation >= limit => None,
        false => {
            let fitness: Vec<f64> = population.genomes.iter().map(xor_fitness).collect();
            let generation_seed = derive_seed(seed, u64::from(population.generation));
            let (next, _) = population.next(&fitness, config, generation_seed);
            become generations_to_solve_xor(next, config, seed, limit)
        }
    }
}

/// A sanity check of the NEAT core: it must solve XOR, which needs a hidden node.
#[test]
fn neat_solves_xor() {
    // XOR genomes have only a few connections, so a child gets fewer changed weights than with the
    // tic-tac-toe default.
    let config = NeatConfig {
        population_size: 150,
        weight_mutations: 0.5,
        ..NeatConfig::default()
    };
    let solved: Vec<Option<u32>> = (0..10)
        .map(|seed| {
            generations_to_solve_xor(
                crate::Population::new(2, 1, &config, seed),
                &config,
                seed,
                300,
            )
        })
        .collect();
    eprintln!("generations to solve XOR: {solved:?}");
    assert!(
        solved.iter().filter(|s| s.is_some()).count() >= 8,
        "{solved:?}"
    );
}
