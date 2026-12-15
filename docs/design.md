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
| `arena` | Game, oracle, player, and algorithm traits. Match runner. RNG utilities. Metrics types. | none |
| `coevo` | Opponent selection, hall of fame, parallel tournament evaluation, oracle score calculation. | `arena` |
| `neat` | NEAT genome, operators, speciation, phenotype compiler, evaluator. | `arena` |
| `games` | Tic-tac-toe, its oracle, and its reference players. Later games go here. | `arena` |
| `cli` | The `arena` binary: `train`, `eval`, `play`, `inspect`, and the TUI. | all |

`neat` and `games` do not depend on each other. This makes FR-G3 a rule that the compiler checks.

## 2. Core traits

Satisfies: FR-G1, FR-G2, FR-G4, FR-PL1 to FR-PL3, NFR-E1, NFR-E2.

### 2.1 Game

The `Game` trait supplies the items of FR-G2. Positions are small immutable `Copy` values where possible, so that the hot loop does not allocate memory (NFR-P2). A move returns a new position. It does not change the old position.

Constants of the trait:

- `INPUT_LEN`: the length of the position encoding.
- `MOVE_COUNT`: the size of the move index space.

### 2.2 Oracle

The `Oracle` trait is separate from `Game`. A game supplies an oracle only if it has one (FR-G4). The oracle gives:

- the set of perfect moves for a position,
- an iterator over all reachable non-terminal positions.

### 2.3 Player

A player has an associated state type. The match runner makes a clean state at the start of each game and gives it to the player for each move (FR-PL3). A stateless player uses `()` as its state type. Thus stateless players have no cost.

To prevent allocation in the hot loop, the state of a bot can hold buffers that the system makes one time for each thread and reuses for each game (section 4.3).

### 2.4 Network bot

Many algorithms evolve neural networks. Thus `arena` has a generic network bot. It uses any network that maps an input vector of length `INPUT_LEN` to an output vector of length `MOVE_COUNT`. The bot:

1. encodes the position,
2. activates the network,
3. selects the move index with the highest output, from all outputs (no masking of illegal moves, FR-PL1),
4. selects the lowest move index if outputs are equal.

Step 4 satisfies FR-PL2.

### 2.5 Algorithm

The `Algorithm` trait connects an algorithm to the framework. It supplies:

- the first population, from the configuration and the seed,
- the next population, from the current population and the rewarded fitness values,
- a bot for a genome,
- the algorithm-specific metrics (FR-M1),
- the serializable algorithm state (FR-P1).

## 3. Match runner

Satisfies: FR-C3, FR-PL1, FR-PL3.

The match runner plays one game between two players. It is a tail-recursive function (with `become`) that takes the position and the two player states, and returns the outcome. Before it applies a move, it checks the move against the list of legal moves of the game. If the move is not legal, the game ends with the disqualification of the player that moved. A pairing calls the match runner two times, once for each colour.

## 4. Parallel evaluation

Satisfies: NFR-P1, NFR-P2, NFR-P3, NFR-D1, NFR-E3.

### 4.1 Thread pool

The system uses `rayon`. The configuration sets the number of threads. The default is the number of logical cores.

### 4.2 Work split

The coevolution crate makes the full list of pairings for a generation before it starts any game. Each pairing is one task. `rayon` divides the list between the threads with work stealing, so that no core waits.

The result of each task is stored by its index in the list. The system adds the results in index order. Thus the fitness values do not depend on which thread did which task, or on the order in which tasks finished.

### 4.3 Per-thread buffers

Each thread keeps one set of evaluation buffers (for example the node values of a network). The match runner borrows them for each game and clears them at the start of the game. Thus the hot loop does not allocate memory. This is mutable state under the performance exception of [AGENTS.md](../AGENTS.md). It stays inside the evaluation function, which has a pure interface.

### 4.4 Evaluation backend

The tournament evaluation is behind a trait. The first version has only the CPU backend. A later backend (for example GPU) can implement the same trait (NFR-E3).

## 5. Random numbers

Satisfies: FR-R1, NFR-D1, FR-PL4.

- The run has one master seed.
- Each task gets its own RNG. The system makes its seed from the master seed, the generation number, a purpose tag (for example "pairing", "mutation", or "oracle"), and a stable task index. The system mixes these values with a hash function.
- No task uses a shared RNG. Thus the result does not depend on the number of threads.
- The RNG type is a seedable, portable generator (for example ChaCha8), so that results are the same on all platforms.

## 6. Coevolution

Satisfies: FR-C1 to FR-C5.

- The opponent selection methods of FR-C2 each make a list of opponent references: a population index or a hall-of-fame index. A combination joins the lists.
- The hall of fame stores genomes, not bots. The system builds the bots one time for each generation.
- Rewarded fitness for a genome is the sum of its points (FR-C4), divided by the number of games that it played. Thus genomes with different numbers of games are comparable.

## 7. Oracle score

Satisfies: FR-O1 to FR-O5.

The system has two methods to choose and score positions.

**Method A: all reachable positions.** The system takes each reachable non-terminal position from the oracle, gives it to the bot with a clean state, and checks whether the move is perfect. The positions are independent, so the system can check them in parallel.

**Method B: positions along played games.** The bot plays full games against a reference player. The system keeps the bot state between moves, as in a real game. For each move of the bot, the system checks whether the move is perfect. The system plays a configurable number of games, with the bot as first player in half of them.

A bot tells the framework whether it is stateful. For a stateful bot, the system does not allow Method A, and it uses Method B (FR-O5). The metrics record the method and the opponent.

The perfect player selects at random between equal perfect moves, with an RNG from section 5. Otherwise, Method B against the perfect player would always reach the same few positions.

## 8. Run control

Satisfies: FR-R2 to FR-R5.

- The configuration file is TOML. Each section belongs to one part: run, coevolution, oracle, and the algorithm. Each parameter has a default and a description in the code (NFR-Doc3).
- The training loop is a tail-recursive function over generations. It takes the run state and returns the final run state.
- A Ctrl+C handler sets an atomic flag. The training loop reads the flag between generations. If the flag is set, the loop writes a checkpoint and stops. The handler and the flag are side effects at the edge of the system.

## 9. Persistence

Satisfies: FR-P1 to FR-P4.

- All saved types use `serde`.
- Each file starts with a header: a format version and a file kind.
- Single genomes use JSON.
- Checkpoints use a compact binary format. A checkpoint holds the population, the algorithm state, the hall of fame, the generation number, and the master seed. Because the RNG seeds come from the master seed and the generation number (section 5), the checkpoint does not need to store a separate RNG state.
- The champion of each run goes to `runs/<run-name>/champion.json`.

## 10. Metrics

Satisfies: FR-M1 to FR-M3.

- The system writes one JSON Lines record for each generation to `runs/<run-name>/metrics.jsonl`.
- The algorithm-specific metrics are a nested object in the record.
- The progress line shows the generation number, the best rewarded fitness, the champion oracle score, and the games per second.

## 11. CLI and TUI

Satisfies: FR-CLI1, FR-U1 to FR-U7.

- The CLI uses `clap` with subcommands.
- The TUI is plain text on standard input and output. It uses only the `Game` trait for display and input, and the optional `Oracle` trait for FR-U6. Thus a new game gets the TUI without new TUI code (FR-U7).
- The TUI loop is a tail-recursive function over game positions.

## 12. Build and tools

Satisfies: NFR-P4, NFR-P5, NFR-S1 to NFR-S4.

- `rust-toolchain.toml` selects nightly.
- The release profile uses `lto = "fat"`, `codegen-units = 1`, and `panic = "abort"`. The README documents a `target-cpu=native` build option.
- Benchmarks use `criterion`. Property tests use `proptest`.
- Profiles use `perf` or `cargo flamegraph`.

## 13. Open design questions

- Which compact binary format is best for checkpoints (for example `bincode` or `postcard`)?
- How many games must Method B play to give a stable oracle score?
