# Project requirements

This document gives the project-level requirements. It tells **what** the system must do and **how well**. It does not tell how the system does it. For the "how", see [design.md](design.md).

## 0. Document structure

| Level | Requirements | Design |
| --- | --- | --- |
| Project | [requirements.md](requirements.md) | [design.md](design.md) |
| Algorithm: NEAT | [algorithms/neat/requirements.md](algorithms/neat/requirements.md) | [algorithms/neat/design.md](algorithms/neat/design.md) |
| Algorithm: HyperNEAT | [algorithms/hyperneat/requirements.md](algorithms/hyperneat/requirements.md) | [algorithms/hyperneat/design.md](algorithms/hyperneat/design.md) |
| Game: tic-tac-toe | [games/tic_tac_toe/requirements.md](games/tic_tac_toe/requirements.md) | [games/tic_tac_toe/design.md](games/tic_tac_toe/design.md) |

Rules for the documents:

- Each requirement has an identifier (for example FR-G1). Identifiers do not change. If a requirement is removed, its identifier is not used again.
- Lower-level documents refer to the project-level requirements that they depend on.
- Each design section refers to the requirements that it satisfies.

## 1. Purpose

This project examines evolutionary algorithms for two-player, turn-based games. The first algorithm is standard NEAT (NeuroEvolution of Augmenting Topologies, Stanley and Miikkulainen, 2002). The first game is tic-tac-toe.

The project has these goals:

- Evolve players that play a game well.
- Use all CPU cores on one machine efficiently.
- Measure the real quality of evolved players with an oracle.
- Let a human play against an evolved bot in a terminal.
- Make it easy to add more algorithms and more games later.

## 2. Terms

| Term | Meaning |
| --- | --- |
| Algorithm | An evolutionary method, for example NEAT. |
| Game | A two-player, deterministic, perfect-information, turn-based game, for example tic-tac-toe. |
| Genome | The encoding of one evolved individual. Each algorithm defines its own genome. |
| Player | Anything that selects a move in a position: an evolved bot, a reference player, or a human. |
| Position | A game state in which one side must move. |
| Rewarded fitness | The fitness that selection uses. It comes only from competitive coevolution (games against other evolved players). |
| Oracle | A game-specific source of truth that knows the perfect moves in a position. A game can have no oracle. |
| Oracle score | A measurement of play quality against the oracle. Selection does not use it. It is for monitoring only. |
| Disqualification | The result when a player selects an illegal move. The player loses the game. |
| Perfect move | A legal move that keeps the best game-theoretic value of the position (win, draw, or loss) for the side to move. |
| Reference player | A fixed player that is not evolved: a random player, or a perfect player that uses the oracle. |
| Hall of fame | An archive of the best genomes from earlier generations. These genomes are opponents for the current population. |
| Champion | The genome with the best rewarded fitness in a generation, or a genome that the user selects for play. |
| Stateful player | A player whose move can depend on the earlier moves of the game, not only on the current position. |

## 3. Scope

### 3.1 In scope (first version)

- A framework for algorithms, games, evaluation, metrics, persistence, and play.
- NEAT (see [algorithms/neat/requirements.md](algorithms/neat/requirements.md)).
- HyperNEAT (see [algorithms/hyperneat/requirements.md](algorithms/hyperneat/requirements.md)).
- Tic-tac-toe (see [games/tic_tac_toe/requirements.md](games/tic_tac_toe/requirements.md)).
- Competitive coevolution for rewarded fitness.
- Oracle score.
- Parallel evaluation on all CPU cores of one machine.
- A terminal interface (TUI) for human vs bot games.
- A command-line interface (CLI) for training, evaluation, and play.
- Saving and loading of genomes, populations, and run checkpoints.

### 3.2 Out of scope (first version)

- Distribution across more than one machine. The user has only one machine.
- GPU evaluation. See section 6.3 for the reason.
- Graphical or web interfaces.
- Games with hidden information or chance.

### 3.3 Possible later work

- Other algorithms, for example CMA-ES, MAP-Elites, or other neuroevolution methods.
- More games, for example Connect Four, Othello, or Nim.

## 4. Functional requirements

### 4.1 Games

- **FR-G1** The system must have one generic interface for all games.
- **FR-G2** A game must supply:
  - the initial position,
  - the side to move,
  - the list of legal moves,
  - the position after a move,
  - terminal detection and the outcome (win, loss, or draw). Disqualification (FR-PL1) is not part of the game. The match runner handles it.
  - an encoding of the position as a fixed-length vector of numbers, from the view of the side to move (section 6.2),
  - a fixed-size move index space: the number of move indices, and the map between moves and indices,
  - a text representation of the position for the TUI,
  - the parsing of a human move from text, and a short hint that tells the human how to enter a move.
- **FR-G3** Algorithms must not contain game-specific code. Games must not contain algorithm-specific code.
- **FR-G4** A game can supply an oracle (section 4.4). The oracle is optional. Games without an oracle must still work, without oracle metrics.

### 4.2 Players and matches

- **FR-PL1** A player can select any move in the move index space. If the move is not legal, the player is disqualified and loses the game. The match runner checks legality with the list of legal moves of the game. The same rule applies to all players: evolved bots, reference players, and humans. The system must not remove or replace an illegal move (no masking), because the bots must learn the rules of the game.
- **FR-PL2** An evolved bot must be deterministic. The same history of positions must give the same move.
- **FR-PL3** A player can be stateful. A match must start each player with a clean state at the start of each game.
- **FR-PL4** The system must supply two reference players for each game with an oracle: a random player and a perfect player. The random player must take its random numbers from the run seed (FR-R1).

### 4.3 Rewarded fitness: competitive coevolution

- **FR-C1** In a coevolution run, rewarded fitness must come only from games between evolved players. The oracle must not have an effect on selection. Diagnostic runs (FR-R6) are the only exception.
- **FR-C2** The system must support these opponent selection methods:
  - full round robin in the population,
  - a random sample of K opponents from the population,
  - a sample of opponents from the hall of fame,
  - a combination of the above, with configurable weights.
- **FR-C3** Each pairing must play both colours (each player starts once), to remove first-move bias.
- **FR-C4** Points for win, draw, loss, win by disqualification of the opponent, and loss by disqualification must be configurable. A lost game (a loss or a disqualification) must also get configurable points for each legal move of the player, and a win must get configurable extra points for each move fewer than the maximum (a faster win). A longer game must never give more points than a win, and the order win > draw > loss > loss by disqualification must stay true for all game lengths. The system must not start a run with points that break this rule.
- **FR-C5** The hall of fame must have a configurable maximum size and a configurable insertion rule (for example, the champion of each generation).
- **FR-C6** The system must support a configurable range for the number of random legal moves at the start of each pairing. Both games of a pairing must start from the same opening, with the sides exchanged. The opening must come only from the rules of the game (uniform random legal moves), not from the oracle. The players stay deterministic.

### 4.4 Oracle score

- **FR-O1** For a game with an oracle, the oracle must give the set of perfect moves for each reachable non-terminal position.
- **FR-O2** The oracle score of a genome is the fraction of positions in which the move of the genome is a perfect move. An illegal move is not a perfect move. In games along which positions are scored, a disqualification ends the game. The position set must be configurable:
  - all reachable non-terminal positions (default for a stateless player),
  - only positions that the genome reaches in games against the perfect player, with a different seed for each game (default for a stateful player),
  - only positions that the genome reaches in games against the random player.
- **FR-O3** The system must also report the results of the genome against the perfect player and the random player (win, draw, loss, and disqualification rates).
- **FR-O4** The system must calculate the oracle score for each generation for at least the champion. It must also calculate the oracle score of each genome of the population at a configurable interval, and report the mean and the maximum. The champion changes in each generation, so its score is noisy. The population scores show the trend.
- **FR-O7** Next to each oracle score, the system must report the fraction of legal moves on the same positions. Legality comes from the rules of the game, not from the oracle.
- **FR-O5** For a stateful player, the "all reachable positions" set is not available, because its move in a position can depend on the earlier moves. The oracle score must then use only positions along played games. The system must report which position set it used.

### 4.5 Training run control

- **FR-R1** A run must use one master seed. All random numbers must come from this seed, so that a run is reproducible.
- **FR-R2** A run must stop on a configurable condition: maximum number of generations, maximum wall-clock time, or a target oracle score.
- **FR-R3** The system must save checkpoints at a configurable interval. A run must be able to continue from a checkpoint. A run must also be able to continue from a checkpoint with a different configuration, so that settings can be changed during a run. The run continues in the same run directory or, as a branch, in a new run directory.
- **FR-R4** The user must be able to stop a run safely with Ctrl+C. The system must then write a final checkpoint.
- **FR-R5** All run parameters must come from one configuration file. Each parameter must have a documented default.
- **FR-R6** For diagnosis, a run can use a supervised fitness instead of coevolution: the fraction of correct moves on a task of the game (for example, the perfect moves of the oracle). The run must use the same training loop, metrics, and files as a coevolution run, so that the results are comparable. The configuration and each metrics record must state the fitness source, so that a diagnostic run cannot be mistaken for a coevolution run.

### 4.6 Metrics and logging

- **FR-M1** For each generation, the system must record:
  - best, mean, and median rewarded fitness,
  - oracle score of the champion (and population statistics if enabled),
  - champion results against the perfect and random players,
  - disqualification rate in the coevolution games,
  - time for the generation and games per second,
  - the algorithm-specific metrics (each algorithm defines them).
- **FR-M2** The system must write metrics to a machine-readable file for later plots.
- **FR-M3** The system must show a short progress line in the terminal for each generation.

### 4.7 Persistence

- **FR-P1** The system must save and load single genomes, the full population, the full algorithm state, and the hall of fame.
- **FR-P2** The file formats must be versioned. Single genomes must be in a human-readable format.
- **FR-P3** The system must save the champion of each run to a known location, so that the play command can find it.
- **FR-P4** A checkpoint must contain all the data necessary to continue a run with the same results as a run without a stop (FR-R3, NFR-D1).

### 4.8 Human vs bot (TUI)

- **FR-U1** The user must be able to select a saved genome and play against it in the terminal.
- **FR-U2** The user must be able to select which side starts (human, bot, or random).
- **FR-U3** The TUI must show the position with the text representation of the game, and accept moves with the move parser of the game.
- **FR-U4** The TUI must reject malformed input (text that the move parser cannot read) with a clear message and ask again. An illegal move by the human disqualifies the human (FR-PL1).
- **FR-U5** The TUI must show the result at the end of the game and offer a new game.
- **FR-U6** Optional: the TUI can show the bot's evaluation of each move, and mark the perfect moves from the oracle.
- **FR-U7** A new game must get the TUI without new TUI code.

### 4.9 Command-line interface

- **FR-CLI1** The system must supply one binary with these subcommands:

| Command | Function |
| --- | --- |
| `train` | Start a run from a configuration file, or continue from a checkpoint. |
| `eval` | Calculate the oracle score and the results against the reference players for a saved genome. |
| `play` | Start a human vs bot game in the TUI. |
| `inspect` | Show the structure of a saved genome. |

## 5. Non-functional requirements

### 5.1 Performance

- **NFR-P1** Evaluation must use all logical CPU cores. The number of threads must be configurable.
- **NFR-P2** The hot loop (bot move selection and game play) must not allocate heap memory.
- **NFR-P3** Parallel efficiency: the throughput on all cores must be at least X % of the single-thread throughput, multiplied by the number of cores. The value of X will be set after the first benchmarks (section 8).
- **NFR-P4** The project must contain benchmarks for:
  - bot move selection,
  - one full game between two bots,
  - evaluation of one full generation,
  - oracle score calculation.
- **NFR-P5** Benchmarks or profiles must justify all performance-related design decisions.

### 5.2 Determinism and correctness

- **NFR-D1** Results must be identical for the same seed and configuration, independent of the thread count.
- **NFR-D2** Each algorithm and each game must have unit tests for its rules and invariants. The lower-level documents list them.
- **NFR-D3** The framework must have tests for: the match runner, the opponent selection, the oracle score calculation, and checkpoint save and load (a run that stops and continues gives the same results as a run without a stop).

### 5.3 Code style

- **NFR-S1** The project uses Rust nightly.
- **NFR-S2** The code must follow [AGENTS.md](../AGENTS.md): declarative and immutable code, iterator adapters, and tail recursion with `become` where an iterator adapter does not fit.
- **NFR-S3** Mutable or imperative code is permitted only where a benchmark or profile shows that it is necessary. Such code must stay local, must have a pure interface, and must have a comment that tells why.
- **NFR-S4** `cargo clippy` must show no warnings. `cargo fmt` must show no changes.

### 5.4 Documentation

- **NFR-Doc1** All documentation and code comments must use Simplified Technical English (ASD-STE100).
- **NFR-Doc2** The README must tell how to build, train, evaluate, and play.
- **NFR-Doc3** Each configuration parameter must have a description.

### 5.5 Extensibility

- **NFR-E1** A new algorithm must be able to use the same games, coevolution, oracle, metrics, persistence, and TUI without changes to them.
- **NFR-E2** A new game must need only an implementation of the game interface, and optionally an oracle.
- **NFR-E3** It must be possible to add a different evaluation backend later without changes to the algorithms.

## 6. Decisions and reasons

### 6.1 Rewarded fitness and oracle score are separate

Selection uses only coevolution, because the long-term aim is games where no oracle is available. The oracle score is the independent measure of real progress. It shows problems of coevolution, for example cycles (A beats B, B beats C, C beats A) or loss of skill over time.

### 6.2 One bot for both sides

The position encoding uses the view of the side to move. Thus one genome can play first or second, and coevolution can pair any two genomes.

### 6.3 CPU only, no GPU

A GPU is fast for large and regular operations, for example multiplication of large dense matrices, where many threads do the same operation. NEAT is a bad match for a GPU:

- Each genome has a different, irregular topology. A GPU cannot easily process many different topologies in one batch.
- The networks are very small (tic-tac-toe networks have tens of nodes). The cost to move data between CPU and GPU is larger than the computation.
- Game logic has many branches. Branches make GPU threads wait for each other.
- Speciation, crossover, and mutation operate on variable-length lists. This is slow on a GPU.

A modern multi-core CPU is the best match for this workload. NFR-E3 keeps a later GPU backend possible, for example for HyperNEAT, where the networks have a large and fixed structure.

## 7. Acceptance criteria (first version)

1. `train` runs an algorithm with coevolution on a game, uses all cores, and writes metrics and checkpoints.
2. Two runs with the same seed and configuration give identical metrics with 1 thread and with all threads.
3. A run that stops at a checkpoint and continues gives the same metrics as a run without a stop.
4. `eval` reports the oracle score and the results against the reference players for a saved genome.
5. `play` lets a human play a full game against a saved genome in the terminal.
6. All tests pass. `clippy` and `fmt` show no problems.
7. Benchmarks exist and their results are recorded in the README.
8. The acceptance criteria of the lower-level documents are satisfied.

## 8. Open questions

- What is the value of X in NFR-P3?
