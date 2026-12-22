# NEAT requirements

This document gives the requirements for the NEAT algorithm. The project-level requirements are in [../../requirements.md](../../requirements.md). The design is in [design.md](design.md).

Reference: K. O. Stanley and R. Miikkulainen, "Evolving Neural Networks through Augmenting Topologies", *Evolutionary Computation* 10(2), 2002.

## 1. Terms

| Term | Meaning |
| --- | --- |
| Network | The neural network that a NEAT genome encodes. |
| Phenotype | The executable form of a network, which the system builds from a genome. |
| Innovation number | A global identifier for a structural change. NEAT uses it to align genes during crossover. |
| Species | A group of genomes with a small compatibility distance between them. |
| Feed-forward network | A network without cycles. Its output is a function of the current input only. |
| Recurrent network | A network with cycles. Its output can also depend on the node values from earlier steps. |
| Step | One activation of the network. A bot does one step for each move. |

## 2. Dependencies on project requirements

| Project requirement | Effect on NEAT |
| --- | --- |
| FR-G2, FR-G3 | NEAT gets the input size from the position encoding and the output size from the move index space. It contains no game-specific code. |
| FR-PL1, FR-PL2, FR-PL3 | A NEAT bot is deterministic. An illegal move disqualifies it. A recurrent NEAT bot is a stateful player. |
| FR-O5 | A recurrent bot with memory between moves cannot use the "all reachable positions" oracle set. |
| FR-M1 | NEAT supplies its algorithm-specific metrics (FR-N13). |
| FR-P1 | The algorithm state includes the innovation history and the species. |
| NFR-D1 | All NEAT operators must be deterministic for a given seed. |

## 3. Functional requirements

### 3.1 Standard NEAT

- **FR-N1** The genome must contain node genes (input, bias, hidden, output) and connection genes (source, target, weight, enabled flag, innovation number).
- **FR-N2** The system must have these mutation operators:
  - weight perturbation and weight replacement of a configurable mean number of connections for each child, independent of the genome size,
  - add connection,
  - add node (split a connection),
  - disable a connection, and enable a disabled connection (two operators with separate rates),
  - prune a disabled connection, and prune a hidden node that cannot affect an output (both remove dead structure and do not change the network).
- **FR-N3** The system must track innovation numbers, so that the same structural change in one generation gets the same innovation number.
- **FR-N4** Crossover must align genes by innovation number. Matching genes come from either parent at random. Disjoint and excess genes come from the fitter parent.
- **FR-N5** Speciation must use the standard compatibility distance (excess genes, disjoint genes, and mean weight difference, with configurable coefficients).
- **FR-N6** The system must support a dynamic compatibility threshold that adjusts to keep a target number of species.
- **FR-N7** The system must use explicit fitness sharing within species.
- **FR-N8** The system must remove species that do not improve for a configurable number of generations (stagnation). It must keep at least the best species.
- **FR-N9** The system must support elitism for each species.
- **FR-N9a** The elite of a species and the protected best genome must be able to change to a younger genome with equal fitness, or with a fitness within a configurable tolerance after a configurable minimum age (neutral drift).
- **FR-N11** Activation functions must be configurable, separately for hidden nodes and for output nodes. Optionally, each new hidden node gets a random function from a configurable list, and a mutation can change it (needed for HyperNEAT CPPNs). The steepened sigmoid of the original paper must be available.
- **FR-N12** All NEAT parameters must come from the run configuration file (FR-R5).
- **FR-N17** Selection must use the rewarded fitness with a mild, configurable genome-size penalty. The genome size must count only the hidden nodes and enabled connections that can affect an output. The penalty must apply only to the size above a configurable threshold, so that it cannot push the networks below that size. The penalty must change the fitness only between coevolution and selection, without changes to games or to coevolution. The metrics must show the rewarded fitness without the penalty. A penalty of 0 must give selection on the rewarded fitness alone.

### 3.2 Feed-forward and recurrent networks

- **FR-N10** The configuration must have an `allow_recurrent` parameter. The default is `false` (section 5).
  - With `false`, all networks must be feed-forward.
  - With `true`, networks can contain cycles, including a connection from a node to itself.
- **FR-N14** With `allow_recurrent = true`, the configuration must have a `state_reset` parameter:
  - `per_game` (default): the node values are 0 at the start of each game. The network keeps memory between the moves of one game. The bot is a stateful player (FR-PL3).
  - `per_move`: the node values are 0 at the start of each move. The network has no memory between moves. The recurrent connections then give only extra computation in one step.
- **FR-N15** A change to one gene must not change the meaning of a different connection. For example, a mutation must not change a forward connection into a recurrent connection, or the opposite.

### 3.3 Metrics and inspection

- **FR-N13** NEAT must supply these metrics for each generation (FR-M1):
  - number of species and size of each species,
  - mean and maximum genome size (nodes and enabled connections),
  - number of recurrent connections (mean and maximum),
  - compatibility threshold.
- **FR-N16** The `inspect` command must show the nodes, the connections, the weights, and which connections are recurrent.

## 4. Non-functional requirements

- **NFR-N1** The support for recurrent networks must add no significant cost to the evaluation of feed-forward networks. A benchmark must show this.
- **NFR-N2** Unit tests must cover: crossover alignment, compatibility distance, cycle prevention, recurrent connection handling, and network activation (feed-forward, and recurrent over more than one step) against a reference implementation.
- **NFR-N3** Property tests must check genome invariants after mutation and crossover: no duplicate connections, valid node references, and the network type rule of FR-N10.

## 5. Decisions and reasons

### 5.1 Both network types, feed-forward by default

The framework supports both network types, because the extra work is small. Both types use the same genome, compiler, and evaluator (see [design.md](design.md)).

The capability and its use are separate decisions. Each run selects the network type with `allow_recurrent`. The default is `false`, for these reasons:

- In games with perfect information, the position holds all the information. A network does not need memory. Recurrent connections can make the search space larger without a benefit.
- A feed-forward network is a pure function of the position, so the oracle score can use all reachable positions (FR-O2).
- Feed-forward networks are easier to analyse.

Recurrent mode lets us measure if these reasons are correct. It is also necessary for later games where memory is useful.

## 6. Acceptance criteria

1. `train` runs NEAT with `allow_recurrent = false` and with `allow_recurrent = true`. In the first version, tic-tac-toe is the test case for both values only because it is the only game. This criterion does not mean that tic-tac-toe needs recurrent networks.
2. The benchmark of NFR-N1 exists and shows no significant cost.
3. All tests of NFR-N2 and NFR-N3 pass.

## 7. Open questions

None.
