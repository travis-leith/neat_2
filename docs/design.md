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
| `hyperneat` | HyperNEAT substrate, its development from a CPPN, and its move selection. | `arena`, `neat` |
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

There is no `Algorithm` trait. The games, the coevolution, and the oracle score work with any `Player`. NEAT and HyperNEAT both evolve NEAT genomes and differ only in how a genome becomes a bot, so `cli` selects this with `run.algorithm` and `cli::bot::Development` (see [algorithms/hyperneat/design.md](algorithms/hyperneat/design.md)). An algorithm that does not evolve NEAT genomes needs an `Algorithm` trait in `cli` (NFR-E1).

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
- The default `population_opponents` is 30. In a settings exploration, 30 opponents gave a population oracle score of 0.40 and a legal fraction of 0.69 after 10 minutes, against 0.28 and 0.51 with 10 opponents. With fewer games, the fitness is too noisy for selection to keep useful connections.
- Both genomes of a population pairing get points. Hall-of-fame genomes get no points.
- Rewarded fitness is the sum of the points (FR-C4) of a genome, divided by the number of games that it played. Thus genomes with different numbers of games are comparable.
- Default points: win 1.0, draw 0.5, loss 0.2, win by disqualification 1.0, loss by disqualification 0.0, legal move 0.03, win speed 0. A normal loss gets more points than a disqualification, so that a bot gets a reward when it learns the rules. Points must not be negative, because the offspring allocation uses them as weights.
- Win speed: a win (not a win by disqualification) gets `win_speed` for each of the winner's own moves fewer than `MAX_SIDE_MOVES`. Reason: a mistake analysis of a coevolution population showed that 14 % of its moves missed an immediate win and 10 % missed a block. In a population that also makes these mistakes, a win now and a win later give the same points, and a lost game that lasts longer gets only a little more (legal-move points). With direct supervision (FR-R6), the same NEAT settings reached an oracle score of 0.87; coevolution reached about 0.72. The extra points reward taking a win at once. They only add to a win, so the order of the outcomes stays. In a settings exploration (6 variants, 3 seeds, 10 minutes), win speed 0, 0.05, 0.1, and 0.2 gave population oracle scores between 0.70 and 0.72, with no clear difference. The default is therefore 0; the setting stays for later experiments.
- Legal-move points: a player in a lost game (a loss or a disqualification) gets `legal_move` for each of its legal moves. A won or drawn game always gets the maximum, `legal_move × MAX_SIDE_MOVES` (5 for tic-tac-toe). Thus a player never gets more points when it delays a win. The match runner counts the legal moves; an illegal move is not counted.
- Reason: when most games end with a disqualification, all genomes get about the same points, and selection has no direction (disengagement). The legal-move points give more points to a player that is disqualified later, so selection can prefer players that know more of the rules. The points come only from the game, not from the oracle.
- Before a run starts, `Points::check` confirms that all points are not negative, that win and win by disqualification are more than draw, that draw > loss + the maximum legal-move points, and that loss > loss by disqualification + the maximum legal-move points. Thus the order of the outcomes is the same for all game lengths (FR-C4).
- Random openings (FR-C6): each pairing starts from a number of uniformly random legal moves, which come from the pairing seed. The number is uniform in `opening_plies_min..=opening_plies_max` (default 5 and 5). Game 1 starts from the opening with the player on the first side; game 2 starts from the same opening with the sides exchanged. The opening moves get no legal-move points. The match runner counts the legal moves of each side separately.
- Reason: the bots are deterministic. Without an opening, a pairing has only two possible games, and the population meets only a few positions. Selection then rewards play that beats the specific mistakes of the current opponents, and the population cycles. With openings, each pairing samples new positions. A settings exploration (3 seeds, 10 minutes) gave these population oracle scores at the end of the run: 0 opening moves 0.36, 1 move 0.49, 2 moves 0.57, 3 moves 0.54, 4 moves 0.61. The legal fraction with 4 moves was 0.94, against 0.63 without openings. A second exploration gave 5 moves 0.64, 6 moves 0.64, and 4 moves 0.62. Ranges that include short openings were worse: 0 to 4 moves 0.58, 0 to 6 moves 0.60, 2 to 6 moves 0.62. A population of 500 (with 4 moves) gave 0.65, the best result, with fewer connections (141 against 238).
- The hall of fame stores genomes. The champion goes in after each `hall_of_fame_interval` generations (default 10). When it is full (`hall_of_fame_size`, default 50), the oldest genome leaves. With the defaults, the hall of fame covers the last 500 generations. With an interval of 1, it held only very recent champions, which are similar to the current population.

## 7. Oracle score

Satisfies: FR-O1 to FR-O5.

The system has two methods to choose and score positions. Both are in `arena::oracle`.

**Method A: all reachable positions.** The system takes each reachable non-terminal position from the oracle, gives it to the bot with a clean state, and checks whether the move is perfect.

**Method B: positions along played games.** The bot plays full games against a reference player. The system keeps the bot state between moves, as in a real game. A wrapper player checks each move of the bot. The bot moves first in the even games. A disqualification ends the game.

The `oracle.position_set` setting selects the score:

- `auto` (default): Method A for a stateless bot (feed-forward, or recurrent with `per_move` reset). Method B against the perfect player for a stateful bot (recurrent with `per_game` reset). Each game has its own seed, so the perfect player varies its moves.
- `all_positions`, `perfect_games`, `random_games`: a fixed choice. A stateful bot never uses Method A. It uses `perfect_games` instead.

The default number of Method B games is 100 against each reference player (`oracle.games`).

Each score also counts the legal moves (FR-O7). After each `oracle.population_interval` generations (default 50), the system calculates the score and the legal fraction of each genome of the population, on the same position set as the champion, and reports the mean score, the maximum score, and the mean legal fraction. It plays games only if the position set needs them. The report always contains Method A (if the bot is stateless), both Method B scores, and the records against both reference players. The metrics record the position set that the system used.

## 8. Diagnostic runs

Satisfies: FR-R6, FR-C1.

- `run.fitness` selects the fitness source: `coevolution` (default), `tactics`, or `oracle`.
- `arena::Task` is a set of positions, each with the moves that count as correct. `Task::score` gives the fraction of positions in which a player selects a correct move, each from a clean player state.
- `oracle`: `Task::from_oracle` uses all reachable non-terminal positions and their perfect moves.
- `tactics`: each game can supply a tactics task. For tic-tac-toe, see [games/tic_tac_toe/design.md](games/tic_tac_toe/design.md).
- The training step calls `coevo::evaluate` only for `coevolution`. For a task, the fitness of each bot is its task score, and no games are played. The rest of the step (reproduction, oracle measures, hall of fame, metrics, files) does not change.
- `metrics.jsonl` and `metrics.csv` have a `fitness_source` column, and the program prints the fitness source at the start of a diagnostic run.

## 9. Run control

Satisfies: FR-R2 to FR-R5.

- The configuration file is TOML, with the sections `run`, `coevolution`, `oracle`, and `neat`. A missing parameter gets its default. An unknown parameter is an error. [configs/tic_tac_toe.toml](../configs/tic_tac_toe.toml) shows all defaults with a description of each parameter. A test confirms that the file and the defaults in the code agree (NFR-Doc3).
- `step` does one generation. It is a pure function of the run state.
- The training loop is a tail-recursive function over generations. It adds the side effects: files and terminal output.
- `train --resume <checkpoint> --config <file>` continues with a new configuration: the population and hall of fame come from the checkpoint, and the configuration, seed, and run directory come from the file. If the run directory of the file is the directory of the checkpoint, the run continues there, the metrics files continue, and `config.toml` is replaced. Otherwise the run directory must be new (a branch).
- A Ctrl+C handler sets an atomic flag. The training loop reads the flag between generations. If the flag is set, the loop stops and writes a checkpoint.

## 10. Persistence

Satisfies: FR-P1 to FR-P4.

- All saved types use `serde`. All files are JSON. `serde_json` uses the `float_roundtrip` feature, so that numbers load back exactly.
- Each file has a kind, a format version, and the game name. The system checks them on load.
- A genome file holds the genome and the state reset policy.
- A checkpoint holds the configuration, the population (genomes, species, innovation counters, threshold, generation), and the hall of fame. Because the random seeds come from the master seed and the generation number (section 5), the checkpoint needs no RNG state. A test confirms that a run that stops and continues gives the same results as a run without a stop.
- The system writes each file to a temporary file first, and then renames it.
- Files of a run go to `<output_dir>/<name>/`: `config.toml`, `metrics.jsonl`, `metrics.csv`, `champion.json`, and `checkpoint.json`. A new run does not start in a directory that has a checkpoint or metrics.

## 11. Metrics

Satisfies: FR-M1 to FR-M3.

- The system writes one JSON Lines record for each generation to `metrics.jsonl`. The NEAT metrics are a nested object in the record.
- The system also writes one row for each generation to `metrics.csv`, for analysis in tools such as R. The CSV file has only scalar columns: it has no species sizes. A missing value is `NA`. The first line is the header. The population columns (`population_oracle_mean`, `population_oracle_max`, `population_legal_mean`) have a value only in the generations where the population score is calculated; otherwise they are `NA`.
- Both files have `elapsed_seconds` (the time since the start of the process; it starts again at 0 after a resume) and `seconds` (the time for the generation).
- The terminal shows at most one progress line in `run.progress_interval_seconds` (default 1 second). The log files get every generation.
- The progress line shows the generation, the best and mean rewarded fitness, the disqualification rate, the champion oracle score and its position set, the champion records against the reference players, the number of species, the mean genome size, and the games per second.

## 12. CLI and TUI

Satisfies: FR-CLI1, FR-U1 to FR-U7.

- The CLI uses `clap` with subcommands. `play` takes `--genome` for a saved bot, or `--opponent perfect|random` for a reference player.
- The TUI is plain text on standard input and output. It uses only the `Game` and `Player` traits. Thus a new game gets the TUI without new TUI code (FR-U7). FR-U6 (show the bot's outputs and the perfect moves) is not done.
- The TUI loop is a tail-recursive function over games.

## 13. Build and tools

Satisfies: NFR-P4, NFR-P5, NFR-S1 to NFR-S4.

- `rust-toolchain.toml` selects nightly.
- The release profile uses `lto = "fat"`, `codegen-units = 1`, and `panic = "abort"`. The README documents a `target-cpu=native` build option.
- Benchmarks use `criterion`. Property tests use `proptest`.

## 14. Open design questions

- How many Method B games give a stable oracle score? The default is 100. The value is in the configuration.
