# HyperNEAT requirements

This document gives the requirements for HyperNEAT (Stanley, D'Ambrosio, and Gauci, "A Hypercube-Based Encoding for Evolving Large-Scale Neural Networks", *Artificial Life* 15(2), 2009). The project-level requirements are in [../../requirements.md](../../requirements.md). HyperNEAT uses NEAT ([../neat/requirements.md](../neat/requirements.md)) to evolve its genomes. The design is in [design.md](design.md).

## 1. Terms

| Term | Meaning |
| --- | --- |
| CPPN | Compositional pattern-producing network: the network that NEAT evolves. It computes connection weights from node coordinates. |
| Substrate | The network of the bot. Its structure is fixed. The CPPN computes its weights. |
| Geometry | The board coordinates of the inputs and of the moves of a game. |

## 2. Functional requirements

- **FR-H1** The system must support HyperNEAT as an algorithm, selected by configuration (`run.algorithm`). NEAT must stay available.
- **FR-H2** A game can supply a geometry: the board coordinates and the input plane of each encoding input, and the board coordinates of each move. HyperNEAT needs a geometry. Other algorithms do not.
- **FR-H3** The CPPN must compute the weight of each substrate connection and each substrate bias from the coordinates of its nodes.
- **FR-H4** A CPPN output below a configurable threshold must give no connection.
- **FR-H5** The CPPN must be able to use several activation functions, including gaussian and sine (FR-N11).
- **FR-H6** HyperNEAT bots must follow the same rules as all players (FR-PL1): they select a move from all outputs, with no masking, and an illegal move disqualifies them.
- **FR-H7** HyperNEAT must work with every fitness source (coevolution and the diagnostic tasks), and with the existing metrics, files, `eval`, `play`, and `inspect`.

## 3. Non-functional requirements

- **NFR-H1** Unit tests must cover the weight expression (threshold and scale), the development of a substrate from a known CPPN, and move selection.
- **NFR-H2** HyperNEAT runs must give the same results for all thread counts (NFR-D1).

## 4. Decisions and reasons

HyperNEAT is the next algorithm because NEAT found the non-linear features of tic-tac-toe (for example "two own marks in a line and the third cell empty") only very slowly, also with direct supervision. These features repeat over the 8 lines and the 8 symmetries of the board. In HyperNEAT, one pattern of the CPPN can give the same feature on all lines. HyperNEAT was used for checkers for this reason (Gauci and Stanley, 2010).
