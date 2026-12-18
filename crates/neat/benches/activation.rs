use arena::rng::derive_seed;
use criterion::{Criterion, criterion_group, criterion_main};
use neat::genome::{Innovations, connection_candidate, crossover, mutate};
use neat::{Genome, NeatConfig, NetState, Phenotype, StateReset, reference};
use std::collections::BTreeMap;
use std::hint::black_box;

/// A tic-tac-toe-sized genome (18 inputs, 9 outputs) after `rounds` rounds of structural mutations.
fn grown(allow_recurrent: bool, rounds: u64, seed: u64) -> Genome {
    let config = NeatConfig {
        allow_recurrent,
        add_node_rate: 0.5,
        add_connection_rate: 0.8,
        ..NeatConfig::default()
    };
    let (next_node, next_innovation) = Genome::initial_counters(18, 9);
    let start = (
        Genome::initial(18, 9, &config, seed),
        Innovations::new(next_node, next_innovation),
    );
    let (genome, _) = (0..rounds).fold(start, |(g, inn), r| {
        let (g, inn) = mutate(g, inn, &config, derive_seed(seed, r));
        (g, inn.new_generation())
    });
    genome
}

fn bench_activate(c: &mut Criterion, name: &str, p: &Phenotype, only_forward: bool) {
    let inputs = [
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ];
    let state = p.cleared(NetState::default());
    c.bench_function(name, |b| {
        b.iter_batched(
            || state.clone(),
            |s| {
                if only_forward {
                    p.activate_feed_forward_only(black_box(inputs).into_iter(), s)
                } else {
                    p.activate(black_box(inputs).into_iter(), s)
                }
            },
            criterion::BatchSize::SmallInput,
        )
    });
}

fn bench(c: &mut Criterion) {
    let inputs = [
        1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
    ];
    let feed_forward = grown(false, 40, 1);
    let recurrent = grown(true, 40, 1);
    println!(
        "feed-forward genome: {} nodes, {} enabled connections; recurrent genome: {} nodes, {} enabled connections ({} recurrent)",
        feed_forward.nodes.len(),
        feed_forward.enabled_connections(),
        recurrent.nodes.len(),
        recurrent.enabled_connections(),
        recurrent.recurrent_connections()
    );
    let ff = Phenotype::compile(&feed_forward, StateReset::PerGame);
    let rec = Phenotype::compile(&recurrent, StateReset::PerGame);
    bench_activate(c, "activate/feed_forward", &ff, false);
    bench_activate(
        c,
        "activate/feed_forward_without_recurrent_branch",
        &ff,
        true,
    );
    bench_activate(c, "activate/recurrent", &rec, false);
    c.bench_function("activate/reference_feed_forward", |b| {
        b.iter(|| reference::step(&feed_forward, black_box(&inputs), &BTreeMap::new()))
    });
    // Two large genomes with many disabled genes, as in a long run.
    let config = NeatConfig {
        disable_rate: 0.5,
        enable_rate: 0.5,
        ..NeatConfig::default()
    };
    let large = |seed| {
        let g = grown(false, 200, 3);
        (0..400u64).fold(g, |g, r| {
            mutate(
                g,
                Innovations::new(10_000, 100_000),
                &NeatConfig {
                    add_node_rate: 0.0,
                    add_connection_rate: 0.0,
                    ..config.clone()
                },
                derive_seed(seed, r),
            )
            .0
        })
    };
    let (a, b) = (large(11), large(12));
    println!(
        "large genomes: {} nodes, {} connections ({} enabled)",
        a.nodes.len(),
        a.connections.len(),
        a.enabled_connections()
    );
    c.bench_function("crossover/large", |bench| {
        bench.iter(|| crossover(black_box(&a), black_box(&b), &config, 5))
    });
    c.bench_function("add_connection/large", |bench| {
        bench.iter(|| connection_candidate(black_box(&a), &config, 9))
    });
    c.bench_function("compile/feed_forward", |b| {
        b.iter(|| Phenotype::compile(black_box(&feed_forward), StateReset::PerGame))
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
