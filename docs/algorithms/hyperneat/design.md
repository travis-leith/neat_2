# HyperNEAT design

This document tells **how** the system satisfies the HyperNEAT requirements in [requirements.md](requirements.md). The CPPNs are NEAT genomes ([../neat/design.md](../neat/design.md)).

## 1. Geometry

Satisfies: FR-H2.

`arena::Geometry` is a trait that a game can implement in addition to `Game`. It supplies `PLANES`, `input_coordinates(i)` (x, y, plane), and `move_coordinates(i)` (x, y). Coordinates are in [-1, 1].

Tic-tac-toe: cell (row, column) has x = column − 1 and y = 1 − row. Plane 0 holds the marks of the side to move (inputs 0 to 8), plane 1 the marks of the other side (inputs 9 to 17).

## 2. Substrate

Satisfies: FR-H3, FR-H6.

- Inputs: the position encoding of the game.
- One hidden layer with `hyperneat.hidden_planes` planes (default 1; 0 means no hidden layer). Each plane has one node at each move coordinate, like a channel of a convolution layer. Hidden node `q × MOVE_COUNT + c` is in plane `q` at the coordinates of move `c`. Activation `hyperneat.hidden_activation` (default relu).
- Outputs: one node at each move coordinate, with no activation function.
- Connections: each input to each hidden node, each hidden node to each output, and each input to each output (a direct path). Each hidden node and each output has a bias.
- The bot selects the output with the highest value, from all outputs. Equal outputs: the lowest index. There is no masking (FR-PL1).
- The substrate keeps its input and hidden values in the player state (`NetState`), so that game play does not allocate memory.

## 3. CPPN

Satisfies: FR-H3, FR-H4, FR-H5.

- Inputs: `(x1, y1, x2, y2)`, the coordinates of the source node and the target node, and the bias node of NEAT.
- Outputs, one for each connection group. With P input planes and H hidden planes, in this order: input plane p to hidden plane q (index p·H + q); input plane p to the outputs; hidden plane q to the outputs; the biases of hidden plane q; the output biases. That is P·H + P + 2H + 1 outputs: 7 for P = 2 and H = 1 (own to hidden, opponent to hidden, own to output, opponent to output, hidden to output, hidden bias, output bias), and 19 for H = 4.
- A bias is queried with the coordinates of its node as target and (0, 0) as source.
- Weight expression: the output is clamped to [-1, 1]. An absolute value below `weight_threshold` (default 0.2) gives weight 0. Other values are scaled from [threshold, 1] to [0, `weight_scale`] (default 3), with the same sign.
- The CPPN must be feed-forward: a HyperNEAT run with `neat.allow_recurrent = true` does not start.
- The configuration [configs/hyperneat_oracle.toml](../../../configs/hyperneat_oracle.toml) gives new hidden CPPN nodes a random function from gaussian, sine, tanh, abs, identity, and relu, and the outputs tanh.

## 4. Integration

Satisfies: FR-H1, FR-H7.

- `cli::bot::Development` tells how a genome becomes a bot: `Direct` (NEAT) or `HyperNeat` with its configuration. `Bot` is a `Player` that is either a NEAT phenotype or a substrate.
- The training step develops all genomes of the population and of the hall of fame one time for each generation, in parallel. The rest of the step does not change.
- The genome file stores the development, so that `eval`, `play`, and `inspect` build the correct bot.
- A HyperNEAT population has genomes with 4 inputs and the CPPN outputs above.

## 5. Tests

Satisfies: NFR-H1, NFR-H2.

- Weight expression: values below the threshold, scaling, and clamping.
- Development: a CPPN that gives a constant only to one output gives that weight to all connections of that group and 0 to all others. With 2 hidden planes, the bias output of plane 1 sets only the biases of plane 1.
- The output index of each group, for 1 and for 4 hidden planes.
- Move selection: equal outputs give the lowest index.
- The training determinism test includes a HyperNEAT run with 1 and 4 threads.
