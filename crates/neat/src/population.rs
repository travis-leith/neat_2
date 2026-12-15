//! The population, speciation, and reproduction.

use crate::config::NeatConfig;
use crate::genome::{Genome, Innovations, crossover, distance, mutate};
use arena::rng::{below, chance, derive_seed};
use itertools::Itertools;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::iter::once;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Species {
    pub id: u32,
    pub representative: Genome,
    pub best_fitness: f64,
    /// The number of generations without improvement of `best_fitness`.
    pub stagnant: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Population {
    pub generation: u32,
    pub genomes: Vec<Genome>,
    pub species: Vec<Species>,
    pub innovations: Innovations,
    pub threshold: f64,
    pub next_species_id: u32,
}

/// The NEAT metrics of one generation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GenerationReport {
    pub species: usize,
    pub species_sizes: Vec<usize>,
    pub nodes_mean: f64,
    pub nodes_max: usize,
    pub connections_mean: f64,
    pub connections_max: usize,
    pub recurrent_mean: f64,
    pub recurrent_max: usize,
    pub threshold: f64,
}

struct Group<'a> {
    id: u32,
    representative: &'a Genome,
    members: Vec<usize>,
    previous: Option<&'a Species>,
}

enum Child {
    Elite(usize),
    Offspring(Vec<usize>),
}

fn append<T>(items: Vec<T>, item: T) -> Vec<T> {
    items.into_iter().chain(once(item)).collect()
}

/// Puts each genome, in index order, into the first species within the threshold.
fn speciate<'a>(
    genomes: &'a [Genome],
    species: &'a [Species],
    threshold: f64,
    config: &NeatConfig,
    next_id: u32,
) -> (Vec<Group<'a>>, u32) {
    let start: Vec<Group<'a>> = species
        .iter()
        .map(|s| Group {
            id: s.id,
            representative: &s.representative,
            members: Vec::new(),
            previous: Some(s),
        })
        .collect();
    let (groups, next_id) =
        genomes
            .iter()
            .enumerate()
            .fold(
                (start, next_id),
                |(groups, next_id), (i, genome)| match groups
                    .iter()
                    .position(|g| distance(g.representative, genome, config) < threshold)
                {
                    Some(p) => (
                        groups
                            .into_iter()
                            .enumerate()
                            .map(|(k, g)| {
                                if k == p {
                                    Group {
                                        members: append(g.members, i),
                                        ..g
                                    }
                                } else {
                                    g
                                }
                            })
                            .collect(),
                        next_id,
                    ),
                    None => (
                        append(
                            groups,
                            Group {
                                id: next_id,
                                representative: genome,
                                members: vec![i],
                                previous: None,
                            },
                        ),
                        next_id + 1,
                    ),
                },
            );
    (
        groups
            .into_iter()
            .filter(|g| !g.members.is_empty())
            .collect(),
        next_id,
    )
}

/// The members of a species, from best to worst fitness. Equal fitness: lower index first.
fn ranked(members: &[usize], fitness: &[f64]) -> Vec<usize> {
    members
        .iter()
        .copied()
        .sorted_by(|&a, &b| fitness[b].total_cmp(&fitness[a]).then(a.cmp(&b)))
        .collect()
}

/// Divides `total` in proportion to `weights` (largest remainder method). Equal weights if all are 0.
fn allocate(weights: &[f64], total: usize) -> Vec<usize> {
    let sum: f64 = weights.iter().sum();
    let exact: Vec<f64> = weights
        .iter()
        .map(|w| {
            if sum > 0.0 {
                w / sum * total as f64
            } else {
                total as f64 / weights.len() as f64
            }
        })
        .collect();
    let floors: Vec<usize> = exact.iter().map(|x| x.floor() as usize).collect();
    let missing = total - floors.iter().sum::<usize>();
    let extra: BTreeSet<usize> = (0..weights.len())
        .sorted_by(|&a, &b| {
            (exact[b] - exact[b].floor())
                .total_cmp(&(exact[a] - exact[a].floor()))
                .then(a.cmp(&b))
        })
        .take(missing)
        .collect();
    floors
        .iter()
        .enumerate()
        .map(|(i, f)| f + usize::from(extra.contains(&i)))
        .collect()
}

fn children(ranked: &[usize], count: usize, config: &NeatConfig) -> Vec<Child> {
    let elite = usize::from(count > 0 && ranked.len() >= config.elitism_min_species_size);
    let parents =
        ((config.survival_fraction * ranked.len() as f64).ceil() as usize).clamp(1, ranked.len());
    once(Child::Elite(ranked[0]))
        .take(elite)
        .chain((elite..count).map(|_| Child::Offspring(ranked[..parents].to_vec())))
        .collect()
}

fn make_child(
    child: &Child,
    genomes: &[Genome],
    fitness: &[f64],
    innovations: Innovations,
    config: &NeatConfig,
    seed: u64,
) -> (Genome, Innovations) {
    match child {
        Child::Elite(i) => (genomes[*i].clone(), innovations),
        Child::Offspring(parents) => {
            let pick = |k: u64| parents[below(derive_seed(seed, k), parents.len() as u64) as usize];
            let first = pick(0);
            let base = if parents.len() > 1 && chance(derive_seed(seed, 1), config.crossover_rate) {
                let second = pick(2);
                let first_is_fitter = fitness[first] > fitness[second]
                    || (fitness[first] == fitness[second] && first <= second);
                let (fitter, other) = if first_is_fitter {
                    (first, second)
                } else {
                    (second, first)
                };
                crossover(
                    &genomes[fitter],
                    &genomes[other],
                    config,
                    derive_seed(seed, 3),
                )
            } else {
                genomes[first].clone()
            };
            mutate(base, innovations, config, derive_seed(seed, 4))
        }
    }
}

/// The selection fitness: the rewarded fitness times `1 - size_penalty * enabled connections`, but not less than 0.
fn penalised(fitness: &[f64], genomes: &[Genome], config: &NeatConfig) -> Vec<f64> {
    fitness
        .iter()
        .zip(genomes)
        .map(|(f, g)| f * (1.0 - config.size_penalty * g.enabled_connections() as f64).max(0.0))
        .collect()
}

fn report(genomes: &[Genome], sizes: Vec<usize>, threshold: f64) -> GenerationReport {
    let n = genomes.len() as f64;
    let measure = |f: fn(&Genome) -> usize| {
        let values: Vec<usize> = genomes.iter().map(f).collect();
        (
            values.iter().sum::<usize>() as f64 / n,
            values.iter().copied().max().unwrap_or(0),
        )
    };
    let (nodes_mean, nodes_max) = measure(|g| g.nodes.len());
    let (connections_mean, connections_max) = measure(Genome::enabled_connections);
    let (recurrent_mean, recurrent_max) = measure(Genome::recurrent_connections);
    GenerationReport {
        species: sizes.len(),
        species_sizes: sizes,
        nodes_mean,
        nodes_max,
        connections_mean,
        connections_max,
        recurrent_mean,
        recurrent_max,
        threshold,
    }
}

impl Population {
    pub fn new(inputs: u32, outputs: u32, config: &NeatConfig, seed: u64) -> Self {
        let (next_node, next_innovation) = Genome::initial_counters(inputs, outputs);
        Self {
            generation: 0,
            genomes: (0..config.population_size)
                .map(|i| Genome::initial(inputs, outputs, config, derive_seed(seed, i as u64)))
                .collect(),
            species: Vec::new(),
            innovations: Innovations::new(next_node, next_innovation),
            threshold: config.compatibility_threshold,
            next_species_id: 0,
        }
    }

    /// The next generation, from the rewarded fitness of each genome. Fitness values must not be negative.
    /// Selection uses the fitness after the size penalty.
    pub fn next(
        self,
        rewarded: &[f64],
        config: &NeatConfig,
        seed: u64,
    ) -> (Self, GenerationReport) {
        let Population {
            generation,
            genomes,
            species,
            innovations,
            threshold,
            next_species_id,
        } = self;
        let selection = penalised(rewarded, &genomes, config);
        let fitness = selection.as_slice();
        let (groups, next_species_id) =
            speciate(&genomes, &species, threshold, config, next_species_id);
        let generation_report = report(
            &genomes,
            groups.iter().map(|g| g.members.len()).collect(),
            threshold,
        );
        let best = ranked(&(0..genomes.len()).collect::<Vec<_>>(), fitness)[0];
        let stats: Vec<(&Group, Vec<usize>, f64, u32)> = groups
            .iter()
            .map(|g| {
                let order = ranked(&g.members, fitness);
                let top = fitness[order[0]];
                let stagnant = match g.previous {
                    Some(p) if top <= p.best_fitness => p.stagnant + 1,
                    _ => 0,
                };
                let best_fitness = g.previous.map_or(top, |p| p.best_fitness.max(top));
                (g, order, best_fitness, stagnant)
            })
            .filter(|(g, _, _, stagnant)| {
                *stagnant < config.stagnation_limit || g.members.contains(&best)
            })
            .collect();
        let shares = allocate(
            &stats
                .iter()
                .map(|(g, _, _, _)| {
                    g.members.iter().map(|&i| fitness[i].max(0.0)).sum::<f64>()
                        / g.members.len() as f64
                })
                .collect::<Vec<_>>(),
            config.population_size,
        );
        let plan: Vec<Child> = stats
            .iter()
            .zip(&shares)
            .flat_map(|((_, order, _, _), &count)| children(order, count, config))
            .collect();
        let (next_genomes, innovations) = plan.iter().enumerate().fold(
            (Vec::new(), innovations),
            |(made, innovations), (k, child)| {
                let (genome, innovations) = make_child(
                    child,
                    &genomes,
                    fitness,
                    innovations,
                    config,
                    derive_seed(seed, k as u64),
                );
                (append(made, genome), innovations)
            },
        );
        let next_species = stats
            .iter()
            .zip(&shares)
            .filter(|(_, count)| **count > 0)
            .map(|((g, _, best_fitness, stagnant), _)| Species {
                id: g.id,
                representative: genomes[g.members[below(
                    derive_seed(seed, u64::MAX - u64::from(g.id)),
                    g.members.len() as u64,
                ) as usize]]
                    .clone(),
                best_fitness: *best_fitness,
                stagnant: *stagnant,
            })
            .collect();
        let next_threshold = match groups.len().cmp(&config.target_species) {
            std::cmp::Ordering::Less => {
                (threshold - config.threshold_step).max(config.threshold_min)
            }
            std::cmp::Ordering::Greater => threshold + config.threshold_step,
            std::cmp::Ordering::Equal => threshold,
        };
        (
            Population {
                generation: generation + 1,
                genomes: next_genomes,
                species: next_species,
                innovations: innovations.new_generation(),
                threshold: next_threshold,
                next_species_id,
            },
            generation_report,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_keeps_the_total_and_follows_the_weights() {
        assert_eq!(allocate(&[1.0, 1.0, 2.0], 10), vec![3, 2, 5]);
        assert_eq!(allocate(&[0.0, 0.0], 5), vec![3, 2]);
        assert_eq!(allocate(&[0.0, 3.0], 7), vec![0, 7]);
    }

    #[test]
    fn size_penalty_lowers_the_fitness_of_a_larger_genome() {
        let small = Genome::initial(2, 1, &NeatConfig::default(), 0);
        let large = Genome {
            connections: small
                .connections
                .iter()
                .chain(&small.connections)
                .copied()
                .collect(),
            ..small.clone()
        };
        let config = NeatConfig {
            size_penalty: 0.01,
            ..NeatConfig::default()
        };
        assert_eq!(
            penalised(&[1.0, 1.0], &[small, large], &config),
            vec![0.97, 0.94]
        );
    }

    #[test]
    fn next_generation_keeps_the_population_size() {
        let config = NeatConfig {
            population_size: 50,
            ..NeatConfig::default()
        };
        let population = Population::new(3, 2, &config, 1);
        let fitness: Vec<f64> = (0..50).map(|i| f64::from(i % 7)).collect();
        let (next, report) = population.next(&fitness, &config, 2);
        assert_eq!(next.genomes.len(), 50);
        assert_eq!(next.generation, 1);
        assert_eq!(report.species_sizes.iter().sum::<usize>(), 50);
        let (after, _) = next.next(&fitness, &config, 3);
        assert_eq!(after.genomes.len(), 50);
    }
}
