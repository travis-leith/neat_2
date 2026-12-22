# arena

Evolutionary algorithms for two-player games. The first version evolves tic-tac-toe players with NEAT and competitive coevolution (pure self-play). An oracle measures the real quality of the players, but selection never uses it.

Documents: [docs/requirements.md](docs/requirements.md) and [docs/design.md](docs/design.md).

## Build

The project uses Rust nightly (`rust-toolchain.toml` selects it).

```sh
cargo build --release
```

To optimise for the CPU of this machine:

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

The binary is `target/release/arena`. The examples below use `cargo run --release --`.

## Train

```sh
cargo run --release -- train                                   # all defaults
cargo run --release -- train --config configs/tic_tac_toe.toml # a configuration file
cargo run --release -- train --resume runs/tic_tac_toe/checkpoint.json --max-generations 1000
cargo run --release -- train --resume runs/tic_tac_toe/checkpoint.json --config configs/other.toml
```

With `--config`, a resumed run continues from the checkpoint with a new configuration. If `run.name` and `run.output_dir` of the configuration give the directory of the checkpoint, the run continues in that directory: the metrics files continue, and `config.toml` gets the new settings. Thus you can stop a run, edit its configuration, and continue it, as many times as necessary. If the configuration gives a different directory, the run continues there as a branch, and the original run directory does not change.

[configs/tic_tac_toe.toml](configs/tic_tac_toe.toml) shows all parameters with their defaults and a description. Copy it and change it for a new run. Each run needs its own `run.name`.

A run writes these files to `runs/<name>/`:

| File | Content |
| --- | --- |
| `config.toml` | The configuration of the run. |
| `metrics.jsonl` | One JSON record for each generation, with all metrics. |
| `metrics.csv` | One row for each generation, with the scalar metrics. Missing values are `NA`. |
| `champion.json` | The champion of the last generation. |
| `checkpoint.json` | The full run state. `--resume` continues from it with the same results. |

The terminal shows at most one progress line each second (`run.progress_interval_seconds`). Ctrl+C stops the run after the current generation and writes a checkpoint. The results do not depend on the number of threads.

## Evaluate and inspect

```sh
cargo run --release -- eval runs/tic_tac_toe/champion.json
cargo run --release -- inspect runs/tic_tac_toe/champion.json
```

`eval` shows the oracle score (the fraction of perfect moves) and the results against the perfect player and the random player.

## Play

```sh
cargo run --release -- play --genome runs/tic_tac_toe/champion.json
cargo run --release -- play --opponent perfect --first human
cargo run --release -- play --opponent random --seed 7
```

Enter a move with one key. The keys match the board: `q w e` / `a s d` / `z x c`. A move to an occupied cell disqualifies the player who makes it, human or bot.

## HyperNEAT

```sh
cargo run --release -- train --config configs/hyperneat_coevolution.toml
cargo run --release -- train --config configs/hyperneat_oracle.toml
```

With `run.algorithm = "hyperneat"`, NEAT evolves a CPPN that computes the weights of the bot's network from the board coordinates (see [docs/algorithms/hyperneat/design.md](docs/algorithms/hyperneat/design.md)). `eval`, `play`, and `inspect` work with the champion files of both algorithms.

## Diagnostic runs

```sh
cargo run --release -- train --config configs/diagnostic_tactics.toml
cargo run --release -- train --config configs/diagnostic_oracle.toml
```

These runs replace coevolution with a supervised fitness (`run.fitness`): the fraction of correct moves on the immediate wins and blocks (`tactics`), or of perfect moves on all positions (`oracle`). They show what NEAT can learn with direct supervision. The metrics have a `fitness_source` column.

## Explore settings

```sh
scripts/sweep.sh
SECONDS_PER_RUN=900 PARALLEL=4 THREADS=4 SEEDS="1 2 3 4" scripts/sweep.sh
```

`SET=scripts/variants/diagnostic.sh scripts/sweep.sh` runs the diagnostic variant set (oracle fitness). The script runs each variant of the variant set file (default `scripts/variants/coevolution.sh`) with each seed, a few runs at the same time. The default output directory is `runs/sweep_<date>_<time>`. Each run has its own directory with `metrics.csv`. `<OUT>/runs.csv` lists the runs, their variants, and the changed settings.

## Test

```sh
cargo test --release
```

## Benchmarks

```sh
cargo bench
```

Results on the development machine (16 logical cores), with the default configuration:

| Benchmark | Time |
| --- | --- |
| Activation, feed-forward genome (18 inputs, 48 nodes, 223 connections) | 322 ns |
| Activation, same genome, copy without the recurrent branch | 277 ns |
| Activation, recurrent genome (7 recurrent connections) | 320 ns |
| Activation, reference evaluator (pure, on the genome) | 16.8 µs |
| Compile a genome to a phenotype | 18.5 µs |
| Crossover of two large genomes (131 nodes, 529 connections) | 30 µs |
| One game between two initial bots | 0.49 µs |
| Oracle score on all 4,520 positions | 0.88 ms |
| Coevolution of one generation (200 bots, 4,000 games), 1 thread | 2.65 ms |
| Coevolution of one generation, 16 threads | 0.89 ms |
| Reproduction of one generation (speciation, crossover, mutation) | 0.98 ms |

A full training run does about 125 generations each second at the start. The speed goes down as the networks grow.
