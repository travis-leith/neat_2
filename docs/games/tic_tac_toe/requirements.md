# Tic-tac-toe requirements

This document gives the requirements for the tic-tac-toe game. The project-level requirements are in [../../requirements.md](../../requirements.md). The design is in [design.md](design.md).

## 1. Dependencies on project requirements

| Project requirement | Effect on tic-tac-toe |
| --- | --- |
| FR-G1, FR-G2 | Tic-tac-toe implements the generic game interface. |
| FR-G4, FR-O1 | Tic-tac-toe supplies an oracle. |
| FR-PL4 | Tic-tac-toe supplies a random player and a perfect player. |
| FR-U3 | Tic-tac-toe supplies the text representation and the move parser for the TUI. |
| NFR-P2 | Game operations must not allocate heap memory. |

## 2. Functional requirements

- **FR-T1** The system must implement standard 3x3 tic-tac-toe. X moves first.
- **FR-T2** The position encoding must show the board from the view of the side to move: own marks, opponent marks, and empty cells must have different values. The same board with the colours exchanged must give the same encoding (section 6.2 of the project requirements).
- **FR-T3** The move index space must have 9 indices, one for each cell.
- **FR-T4** The oracle must know the game-theoretic value (win, draw, or loss) and the set of perfect moves for each reachable non-terminal position.
- **FR-T5** The TUI must show the board with X, O, and blank empty cells. The user enters a move with one key. The keys `q w e / a s d / z x c` match the layout of the board.
- **FR-T6** A move to an occupied cell disqualifies the user (FR-PL1).

## 3. Non-functional requirements

- **NFR-T1** Unit tests must cover:
  - win detection on all 8 lines,
  - draw detection,
  - illegal moves,
  - the encoding rule of FR-T2,
  - known oracle values: the empty board is a draw, and the number of reachable positions is correct,
  - the perfect player never loses against the random player or against itself.

## 4. Acceptance criteria

1. The champion oracle score increases over the generations in a default NEAT run.
2. A human can play a full game against a saved bot in the TUI.
3. All tests of NFR-T1 pass.

## 5. Open questions

- What is the target oracle score for a successful run (for example 100 % perfect moves on all reachable positions)?
