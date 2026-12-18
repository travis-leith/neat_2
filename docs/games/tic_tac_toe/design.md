# Tic-tac-toe design

This document tells **how** the system satisfies the tic-tac-toe requirements in [requirements.md](requirements.md). It uses the project design in [../../design.md](../../design.md).

## 1. Position

Satisfies: FR-T1, NFR-P2.

A position is a small `Copy` value:

- `own: u16`: a bit mask of the cells of the side to move,
- `opp: u16`: a bit mask of the cells of the other side,
- `x_to_move: bool`: which colour is the side to move. The TUI and the outcome use it.

Bit `i` is cell `i`, in row order from the top left (index 0 to 8).

The position stores the masks from the view of the side to move. A move sets a bit in `own`, and then exchanges `own` and `opp`. Thus the encoding (section 3) needs no branch on the colour.

## 2. Rules

Satisfies: FR-T1.

- Legal moves: the bits of `!(own | opp) & 0x1FF`.
- A win: one of the 8 line masks (3 rows, 3 columns, 2 diagonals) is fully in one mask. After a move, only the side that moved can have a new line, so the check needs only that mask.
- A draw: all 9 cells are full and there is no win.

All rule operations are bit operations, with no heap allocation.

## 3. Encoding and move index

Satisfies: FR-T2, FR-T3.

- Encoding: 18 values. Inputs 0 to 8 are 1 for each cell of `own` (the side to move). Inputs 9 to 17 are 1 for each cell of `opp`. All other values are 0. Because the masks are from the view of the side to move, the same board with the colours exchanged gives the same encoding.
- Reason: with a 9-value encoding (+1 own, -1 opponent, 0 empty), one weight cannot lower an output for both kinds of occupied cell. A network then needs hidden nodes to learn not to play on an occupied cell. With 18 inputs, one negative weight from each of the two inputs of a cell is sufficient. See section 8 for the measurements.
- Move index: the cell index (0 to 8). `MOVE_COUNT = 9`.

## 4. Oracle

Satisfies: FR-T4, FR-O1.

### 4.1 Table

The oracle is a table with 3^9 = 19,683 entries. The index of a board is its base-3 number: each cell is 0 (empty), 1 (X), or 2 (O). The table uses X and O, not own and opponent, so that each board has one index.

Each entry holds:

- a reachable flag,
- the game-theoretic value for the side to move (win, draw, or loss),
- a 9-bit mask of the perfect moves.

A direct index is faster than a hash map, and the table is small (about 20,000 entries of a few bytes).

### 4.2 Reachability

A board is reachable if:

- the number of X marks is equal to the number of O marks, or one more,
- not both sides have a line,
- if X has a line, X has one more mark than O,
- if O has a line, X and O have the same number of marks.

### 4.3 Calculation

The system calculates the table one time at startup. For each reachable non-terminal board, a minimax search finds the value of each legal move. The perfect moves are the moves whose value is equal to the best value.

The table is a pure function of the index: `(0..19683).map(solve)`. The minimax search uses plain recursion. This is permitted, because the depth is at most 9 (see [AGENTS.md](../../../AGENTS.md)).

Each entry has its own search, with no shared memo. The total work is a few million positions. In a release build, all tic-tac-toe tests, which include the table calculation, take less than 0.1 s. Thus the table needs no cache file.

### 4.4 Iterator

The tic-tac-toe `Oracle` implements the `arena::Oracle` trait (project design, section 2.2). Its iterator over reachable non-terminal positions walks the table in index order. Thus the order is deterministic.

## 4a. Tactics task

Satisfies: FR-R6 (project requirements).

`tactics_task` gives a diagnostic task: each reachable non-terminal position in which the side to move has an immediate win, or the other side has exactly one immediate win. The correct moves are the winning cells, or else the one blocking cell. They come from the lines of the game, not from the minimax solution. The oracle supplies only the list of reachable positions.

## 5. Reference players

Satisfies: FR-PL4.

Tic-tac-toe uses the generic reference players of `arena` (project design, section 2.2 and 2.3):

- `RandomPlayer`: selects a legal move uniformly at random.
- `PerfectPlayer`: selects a perfect move from the oracle, uniformly at random between equal perfect moves.

Both take their random numbers from the game seed (project design, section 5).

## 6. Text and input

Satisfies: FR-T5, FR-T6, FR-U3.

The text representation shows X and O. Empty cells are blank:

```text
 X |   | O
---+---+---
   | X |  
---+---+---
   |   |  
```

The move parser accepts one key, with spaces around it. Upper case and lower case are both accepted. The keys match the board layout:

```text
 q | w | e
---+---+---
 a | s | d
---+---+---
 z | x | c
```

The parser returns the cell index of the key. It does not check legality. An occupied cell goes to the match runner, which disqualifies the human (FR-PL1). The move hint is `Keys: q w e / a s d / z x c`.

## 7. Tests

Satisfies: NFR-T1.

- Win detection for each of the 8 lines, for both colours.
- Draw detection on a full board with no line.
- An occupied cell is not a legal move. A move to an occupied cell gives disqualification.
- Encoding: a board and the same board with the colours exchanged (and the other side to move) give the same encoding.
- Oracle: the empty board is a draw. The number of reachable boards is 5,478, and the number of reachable non-terminal boards is 4,520.
- The perfect player never loses in many games against the random player and against itself.

## 8. Open design questions

None. The encoding question is closed. The measurements that led to the 18-input encoding: after 1,500 generations with the 9-value encoding, the champion oracle score stayed at about 0.2. With 18 inputs, it reached about 0.44 in 400 generations. Both runs had the default configuration.
