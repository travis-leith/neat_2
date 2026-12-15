# Project design

This document tells **how** the system satisfies the project requirements in [requirements.md](requirements.md). Each section names the requirements that it satisfies.

The algorithm and game designs are in:

- [algorithms/neat/design.md](algorithms/neat/design.md)
- [games/tic_tac_toe/design.md](games/tic_tac_toe/design.md)

## 1. Workspace structure

Satisfies: FR-G3, NFR-E1, NFR-E2.

A Cargo workspace with these crates:

| Crate | Content | Depends on |
| --- | --- | --- |
| `arena` | Game, player, and oracle traits. Match runner. Reference players. Oracle score (methods A and B). Counter-based random numbers. | none |
| `games` | Tic-tac-toe and its oracle. Later games go here. | `arena` |
| `neat` | NEAT genome, operators, speciation, reproduction, phenotype compiler, evaluator, reference evaluator. | `arena` |
| `coevo` | Opponent selection, points, parallel tournament evaluation. It works with any `Player`, not only NEAT bots. | `arena` |
| `cli` | The `arena` binary: `train`, `eval`, `play`, `inspect`. The training loop, configuration, files, metrics, and the TUI. | all |

`neat` and `games` do not depend on each other. This makes FR-G3 a rule that the compiler checks.

## 2. Core traits

Satisfies: FR-G1, FR-G2, FR-G4, FR-PL1 to FR-PL4, NFR-E1, NFR-E2.

### 2.1 Game

The `Game` trait supplies the items of FR-G2. Positions are small immutable `Copy` values. A move returns a new position.

Constants of the trait:

- `NAME`: the game name in saved files.
- `INPUT_LEN`: the length of the position encoding.
- `MOVE_COUNT`: the size of the move index space.

`encode` returns an iterator of numbers, so that it does not allocate memory. `move_from_index` maps a network output to a move.

### 2.2 Oracle

The `Oracle` trait is separate from `Game`. A game supplies an oracle only if it has one (FR-G4). The oracle gives:

- the perfect moves in a position,
- an iterator over all reachable non-terminal positions.

`arena` has a generic `PerfectPlayer` that uses any oracle. It selects at random between equal perfect moves.

### 2.3 Player

A player has an associated state type with a `Default` value. The match runner takes a state, gives it to `reset` at the start of each game, and then gives it to the player for each move (FR-PL3). The match runner returns the states at the end of the game. Thus a caller can reuse the memory of a state for the next game (section 4.3). A stateless player uses `()`.

`is_stateful` tells whether a move can depend on the earlier moves of the game. The oracle score uses it (section 7).

`arena` has a generic `RandomPlayer`.

### 2.4 Network bot

The first version has no generic network bot in `arena`. The NEAT phenotype implements `Player` directly (see [algorithms/neat/design.md](algorithms/neat/design.md), section 6). The bot:

1. encodes the position,
2. activates the network,
3. selects the move index with the highest output, from all outputs (no masking of illegal moves, FR-PL1),
4. selects the lowest move index if outputs are equal (FR-PL2).

### 2.5 Algorithm

The first version has no `Algorithm` trait. The games, the coevolution, and the oracle score work with any `Player`, so a new algorithm can use them without change. The training loop, the files, and the metrics in `cli` are specific to NEAT. A second algorithm needs an `Algorithm` trait there (NFR-E1).

## 3. Match runner

Satisfies: FR-C3, FR-PL1, FR-PL3.

The match runner plays one game between two players. It is a tail-recursive function (with `become`) that takes the position and the two player states, and returns the last position, the outcome, and the two states. Before it applies a move, it checks the move against the list of legal moves of the game. If the move is not legal, the game ends with the disqualification of the player that moved. A pairing calls the match runner two times, once for each colour.

## 4. Parallel evaluation

Satisfies: NFR-P1, NFR-P2, NFR-D1.

### 4.1 Thread pool

The system uses `rayon`. The configuration sets the number of threads. The value 0 means one thread for each logical core.

### 4.2 Work split

The coevolution crate makes the full list of pairings for a generation before it starts any game. Each pairing is one task. `rayon` divides the list between the threads with work stealing.

`rayon` collects the results in list order. The system adds the points of each genome in list order. Thus the fitness values do not depend on which thread did which task. A test confirms that 1 thread and 4 threads give identical results.

The phenotypes of the population and of the hall of fame are compiled in parallel, one time for each generation.

### 4.3 Per-thread buffers

Each `rayon` thread keeps one pair of player states (`map_init`). For each pairing, the thread gives the states to the match runner and takes them back. `reset` clears them without new memory. Thus game play does not allocate memory. This is mutable state under the performance exception of [AGENTS.md](../AGENTS.md). It stays inside `coevo::evaluate`, which has a pure interface.

### 4.4 Evaluation backend

The first version has no evaluation backend trait. `coevo::evaluate` is a generic function over the game and the player type. NFR-E3 is not satisfied yet.

## 5. Random numbers

Satisfies: FR-R1, NFR-D1, FR-PL4.

- The run has one master seed.
- The system uses counter-based random numbers (SplitMix64 in `arena::rng`). Each random value is a pure function of a seed. A new seed comes from a parent seed and a stable index (`derive_seed`).
- Each generation has the seed `derive_seed(master, generation)`. Each part of a generation (coevolution, reproduction, oracle) gets its own tag. Each pairing, child, and gene gets a seed from its index.
- No code keeps a mutable RNG. Thus the result does not depend on the number of threads or on the order of evaluation.

## 6. Coevolution

Satisfies: FR-C1 to FR-C5.

- Each genome selects `population_opponents` distinct opponents from the rest of the population, and `hall_of_fame_opponents` from the hall of fame. The selection takes the opponents with the smallest hash of (seed, index). A count of at least `population_size - 1` gives a full round robin. In that case, each pair of genomes plays two pairings (four games).
- Both genomes of a population pairing get points. Hall-of-fame genomes get no points.
- Rewarded fitness is the sum of the points (FR-C4) of a genome, divided by the number of games that it played. Thus genomes with different numbers of games are comparable.
- Default points: win 1.0, draw 0.5, loss 0.1, win by disqualification 1.0, loss by disqualification 0.0. A normal loss gets more points than a disqualification, so that a bot gets a reward when it learns the rules. Points must not be negative, because the offspring allocation uses them as weights.
- The hall of fame stores genomes. The champion of each generation goes in. When it is full, the oldest genome leaves.

## 7. Oracle score

Satisfies: FR-O1 to FR-O5.

The system has two methods to choose and score positions. Both are in `arena::oracle`.

**Method A: all reachable positions.** The system takes each reachable non-terminal position from the oracle, gives it to the bot with a clean state, and checks whether the move is perfect.

**Method B: positions along played games.** The bot plays full games against a reference player. The system keeps the bot state between moves, as in a real game. A wrapper player checks each move of the bot. The bot moves first in the even games. A disqualification ends the game.

The `oracle.position_set` setting selects the score:

- `auto` (default): Method A for a stateless bot (feed-forward, or recurrent with `per_move` reset). Method B against the perfect player for a stateful bot (recurrent with `per_game` reset). Each game has its own seed, so the perfect player varies its moves.
- `all_positions`, `perfect_games`, `random_games`: a fixed choice. A stateful bot never uses Method A. It uses `perfect_games` instead.

The default number of Method B games is 100 against each reference player (`oracle.games`). The report always contains Method A (if the bot is stateless), both Method B scores, and the records against both reference players. The metrics record the position set that the system used.

## 8. Run control

Satisfies: FR-R2 to FR-R5.

- The configuration file is TOML, with the sections `run`, `coevolution`, `oracle`, and `neat`. A missing parameter gets its default. An unknown parameter is an error. [configs/tic_tac_toe.toml](../configs/tic_tac_toe.toml) shows all defaults with a description of each parameter. A test confirms that the file and the defaults in the code agree (NFR-Doc3).
- `step` does one generation. It is a pure function of the run state.
- The training loop is a tail-recursive function over generations. It adds the side effects: files and terminal output.
- A Ctrl+C handler sets an atomic flag. The training loop reads the flag between generations. If the flag is set, the loop stops and writes a checkpoint.

## 9. Persistence

Satisfies: FR-P1 to FR-P4.

- All saved types use `serde`. All files are JSON. `serde_json` uses the `float_roundtrip` feature, so that numbers load back exactly.
- Each file has a kind, a format version, and the game name. The system checks them on load.
- A genome file holds the genome and the state reset policy.
- A checkpoint holds the configuration, the population (genomes, species, innovation counters, threshold, generation), and the hall of fame. Because the random seeds come from the master seed and the generation number (section 5), the checkpoint needs no RNG state. A test confirms that a run that stops and continues gives the same results as a run without a stop.
- The system writes each file to a temporary file first, and then renames it.
- Files of a run go to `<output_dir>/<name>/`: `config.toml`, `metrics.jsonl`, `metrics.csv`, `champion.json`, and `checkpoint.json`. A new run does not start in a directory that has a checkpoint or metrics.

## 10. Metrics

Satisfies: FR-M1 to FR-M3.

- The system writes one JSON Lines record for each generation to `metrics.jsonl`. The NEAT metrics are a nested object in the record.
- The system also writes one row for each generation to `metrics.csv`, for analysis in tools such as R. The CSV file has only scalar columns: it has no species sizes. A missing value is `NA`. The first line is the header.
- Both files have `elapsed_seconds` (the time since the start of the process; it starts again at 0 after a resume) and `seconds` (the time for the generation).
- The terminal shows at most one progress line in `run.progress_interval_seconds` (default 1 second). The log files get every generation.
- The progress line shows the generation, the best and mean rewarded fitness, the disqualification rate, the champion oracle score and its position set, the champion records against the reference players, the number of species, the mean genome size, and the games per second.

## 11. CLI and TUI

Satisfies: FR-CLI1, FR-U1 to FR-U7.

- The CLI uses `clap` with subcommands. `play` takes `--genome` for a saved bot, or `--opponent perfect|random` for a reference player.
- The TUI is plain text on standard input and output. It uses only the `Game` and `Player` traits. Thus a new game gets the TUI without new TUI code (FR-U7). FR-U6 (show the bot's outputs and the perfect moves) is not done.
- The TUI loop is a tail-recursive function over games.

## 12. Build and tools

Satisfies: NFR-P4, NFR-P5, NFR-S1 to NFR-S4.

- `rust-toolchain.toml` selects nightly.
- The release profile uses `lto = "fat"`, `codegen-units = 1`, and `panic = "abort"`. The README documents a `target-cpu=native` build option.
- Benchmarks use `criterion`. Property tests use `proptest`.

## 13. Open design questions

- How many Method B games give a stable oracle score? The default is 100. The value is in the configuration.
