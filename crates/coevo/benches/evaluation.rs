use arena::oracle::score_positions;
use arena::play_game;
use criterion::{Criterion, criterion_group, criterion_main};
use games::tic_tac_toe::{Oracle, TicTacToe};
use neat::{NeatConfig, Phenotype, Population, StateReset};
use std::hint::black_box;

fn bench(c: &mut Criterion) {
    let config = NeatConfig::default();
    let population = Population::new(9, 9, &config, 3);
    let bots: Vec<Phenotype> = population
        .genomes
        .iter()
        .map(|g| Phenotype::compile(g, StateReset::PerGame))
        .collect();
    let oracle = Oracle::new();
    let coevo_config = coevo::CoevoConfig::default();

    c.bench_function("game/two_bots", |b| {
        b.iter(|| play_game::<TicTacToe, _, _>(&bots[0], &bots[1], black_box(0)))
    });
    c.bench_function("oracle/all_positions", |b| {
        b.iter(|| score_positions::<TicTacToe, _, _>(&bots[0], &oracle))
    });
    let pool = |threads| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("thread pool")
    };
    let one = pool(1);
    let all = pool(0);
    let games = 2 * coevo::pairings(bots.len(), 0, &coevo_config, 0).len();
    println!("one generation: {} bots, {games} games", bots.len());
    c.bench_function("generation/one_thread", |b| {
        b.iter(|| {
            one.install(|| coevo::evaluate::<TicTacToe, _>(&bots, &[], &coevo_config, black_box(1)))
        })
    });
    c.bench_function("generation/all_threads", |b| {
        b.iter(|| {
            all.install(|| coevo::evaluate::<TicTacToe, _>(&bots, &[], &coevo_config, black_box(1)))
        })
    });
    c.bench_function("generation/reproduction", |b| {
        let fitness: Vec<f64> = (0..bots.len()).map(|i| (i % 13) as f64).collect();
        b.iter_batched(
            || population.clone(),
            |p| p.next(&fitness, &config, 5),
            criterion::BatchSize::LargeInput,
        )
    });
}

criterion_group!(benches, bench);
criterion_main!(benches);
