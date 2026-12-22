# An introduction to HyperNEAT

This document explains HyperNEAT to a reader who knows NEAT, fully connected neural networks, and convolutional neural networks (CNNs). It uses tic-tac-toe as the example, and it shows how this project implements HyperNEAT. For the exact design, see [../algorithms/hyperneat/design.md](../algorithms/hyperneat/design.md).

## 1. The problem that HyperNEAT solves

### 1.1 Direct encoding

NEAT uses a *direct encoding*: each connection gene in the genome is one connection in the network, with its own weight. If a network needs 300 connections, the genome has 300 connection genes, and evolution must find each weight separately.

This is a problem when the task has *regularities*. In tic-tac-toe, the rule "two of my marks in a line and the third cell empty: play there" is the same rule for all 8 lines. A direct encoding cannot express "the same rule for all lines". Evolution must discover the rule 8 times, once for each line, with separate weights. Also, a change that improves one line does not improve the others.

Our experiments showed this problem. NEAT learned the line tactics only very slowly, also with direct supervision by the oracle.

### 1.2 The CNN comparison

A CNN solves a similar problem for images. A convolution uses the same small filter at each position of the image (*weight sharing*). Thus one learned filter detects an edge anywhere in the image.

But in a CNN, a human designer selects the regularity in advance: "the same filter at every position" (translation). The network cannot discover a different regularity, for example a mirror symmetry or "the same rule for rows, columns, and diagonals".

### 1.3 Indirect encoding

HyperNEAT uses an *indirect encoding*. The genome does not list the weights. It is a small program that *computes* the weights. If the program says "the weight depends only on the distance between two cells", then all connections with the same distance get the same weight, automatically. Evolution can find regularities like this, and the designer does not need to select them in advance.

The idea comes from biology. The DNA of an animal does not list each connection of the brain. It describes a process of development, and that process repeats patterns: two similar eyes, many similar vertebrae.

## 2. The two networks of HyperNEAT

HyperNEAT has two networks. It is important not to confuse them.

| | Substrate | CPPN |
| --- | --- | --- |
| What it is | The network that plays the game (the "brain" of the bot). | The network that computes the weights of the substrate (the "genome"). |
| Structure | Fixed. The designer selects it. | Evolved by NEAT. |
| Size | Can be large (hundreds or thousands of connections). | Usually small (tens of connections). |
| Inputs | The game position. | Coordinates of two substrate nodes. |
| Outputs | The move values. | The weight of the connection between those two nodes. |

### 2.1 The substrate

*Substrate* is the name for the network of the bot. "Substrate" means a base layer on which something grows. Here the weights "grow" on it.

The important point: **each substrate node has a position in space**, usually the position of the thing that it represents. In our tic-tac-toe substrate:

- each input node sits on its board cell,
- each hidden node sits on a board cell,
- each output node sits on the cell of its move.

We use coordinates from −1 to 1. The top-left cell is (−1, 1), the centre is (0, 0), and the bottom-right cell is (1, −1).

```text
 (-1, 1) | (0, 1) | (1, 1)
---------+--------+--------
 (-1, 0) | (0, 0) | (1, 0)
---------+--------+--------
 (-1,-1) | (0,-1) | (1,-1)
```

Our encoding has two inputs for each cell: one for "my mark" and one for "the opponent's mark". Thus there are two input *planes*, each a 3 × 3 grid. Think of the planes as the colour channels of an image.

The structure of the substrate is fixed and fully connected between layers, like a small vanilla network:

```text
input planes (2 × 9)  --->  hidden layer (9)  --->  outputs (9)
          \__________________________________________/
                       direct connections
```

The substrate does not evolve. Only its weights change, and the CPPN computes them.

### 2.2 The CPPN

*CPPN* means *compositional pattern-producing network*. It is a small neural network with two special properties:

1. **Its inputs are coordinates.** For a connection from a source node at (x1, y1) to a target node at (x2, y2), the CPPN gets the four numbers x1, y1, x2, y2. Its output gives the weight of that connection. (Section 4.1 tells how the CPPN can serve a substrate with several layers and planes, when the inputs give only board positions.)
2. **Its nodes use many different activation functions**, not only a sigmoid. Typical functions are gaussian, sine, absolute value, and linear. Each function makes a different kind of pattern.

"Compositional" means that the CPPN composes (chains) simple functions. "Pattern-producing" means that, when you query it at many coordinates, the outputs make a pattern over space.

NEAT evolves the CPPN as a normal NEAT genome: add node, add connection, weight mutation, crossover, speciation. The only differences are the inputs (coordinates) and the many activation functions.

## 3. How a CPPN makes regularities

Each activation function gives a typical pattern. The table shows what a CPPN node computes from one coordinate expression.

| CPPN computation | Pattern over the board | Example use |
| --- | --- | --- |
| `gaussian(x2 − x1)` | Large when the two nodes are in the same column, small otherwise. | "Connect cells in the same column." |
| `gaussian(x2 − x1) · gaussian(y2 − y1)` | Large only for the same cell. | "Each cell affects only its own output." |
| `abs(x1)` | The same value for left and right columns. | Left-right mirror symmetry. |
| `sine(3 · x1)` | A repeating pattern across the board. | Repetition. |
| `gaussian(x1 + y1 − x2 − y2)` | Large along a diagonal direction. | Diagonal lines. |
| `x2 − x1` (linear) | A gradient. | "Prefer cells to the right." |

When NEAT adds nodes and connections to the CPPN, it combines these patterns. For example, the sum of a "same row" pattern and a "same column" pattern gives "same row or same column", which is part of what the line tactics need.

### 3.1 The relation to convolution

If a CPPN computes the weight only from the *difference* of the coordinates, for example `f(x2 − x1, y2 − y1)`, then the weight between two nodes depends only on their relative position. That is exactly a convolution: the same filter at each position.

So a convolution is one special case of what a CPPN can express. But the CPPN can also express other patterns, for example mirror symmetry (`abs(x1)`) or patterns that depend on the absolute position. And evolution finds the regularity. The designer does not select it.

## 4. Building the substrate from the CPPN

To make a bot from a genome, the system *queries* the CPPN one time for each connection of the substrate:

```text
for each source node s and each target node t of the substrate:
    output = CPPN(x_s, y_s, x_t, y_t)
    weight(s -> t) = express(output)
```

This step is often called *development*. It happens one time for each genome in each generation, before the games. During a game, only the substrate runs. The CPPN does not run.

### 4.1 The exact inputs and outputs of the CPPN

**Layers and planes.** The substrate has *layers* (steps in depth: inputs, hidden, outputs) and, in each layer, one or more *planes*. A plane is a full 3 × 3 grid of nodes, one node at each cell, like a channel of a CNN layer. Our input layer has two planes (own marks and opponent marks). The hidden layer has `hidden_planes` planes (one by default). Nodes in different planes of the same layer have the same board coordinates.

**Inputs.** Each query of the CPPN has 5 inputs:

| Input | Meaning |
| --- | --- |
| x1, y1 | board coordinates of the source node |
| x2, y2 | board coordinates of the target node |
| bias | always 1 (the usual NEAT bias node) |

The inputs give only board positions. They do not give the layer or the plane of a node.

**Outputs.** Each query gives a *vector* of outputs, one for each *connection group*. A group is a pair "source layer and plane → target layer and plane". With one hidden plane, the vector has 7 values:

| Output index | Connection group |
| --- | --- |
| 0 | own-mark plane → hidden plane |
| 1 | opponent-mark plane → hidden plane |
| 2 | own-mark plane → outputs |
| 3 | opponent-mark plane → outputs |
| 4 | hidden plane → outputs |
| 5 | bias → each hidden node |
| 6 | bias → each output |

**How one weight is found.** Example: the connection from the own-mark input at cell (−1, 1) to the hidden node at cell (0, 0).

1. The system knows the group from the fixed structure of the substrate: own-mark plane → hidden plane, so output index 0.
2. It queries the CPPN with (x1, y1, x2, y2) = (−1, 1, 0, 0).
3. It takes output 0 of the vector, applies the threshold and the scaling (section 4.2), and uses the result as the weight.
4. The other outputs of this query are not used.

Thus the **layer and the plane go into the choice of the output**, and the coordinates only locate the two nodes on the board. This is how a CPPN with only board coordinates as inputs serves a substrate with a hidden layer and several planes. All groups share the same CPPN, so they can share patterns, for example a "same line" node.

For a bias, there is no source node. The system queries the CPPN with the target node's coordinates as (x2, y2) and (0, 0) as (x1, y1).

**Several hidden planes.** With P input planes and H hidden planes, there is one output for each input plane and hidden plane pair, one for each input plane to the outputs, one for each hidden plane to the outputs, one for the biases of each hidden plane, and one for the output biases: P·H + P + 2H + 1 outputs. With P = 2 and H = 4, that is 19.

**The number of queries.** With one hidden plane, the substrate needs 423 queries for each genome: 162 (inputs → hidden) + 162 (inputs → outputs) + 81 (hidden → outputs) + 18 (biases). With 4 hidden planes, it needs 1,179.

**An alternative: extra coordinates.** Some HyperNEAT versions give the layer (and the plane) as extra inputs, for example (x1, y1, z1, x2, y2, z2), and use one weight output for all connections. Then the CPPN can make patterns that change smoothly from layer to layer, but it must learn by itself to tell the groups apart. With many planes, this is more compact than one output for each group. This project uses one output for each group.

### 4.2 The expression threshold

The CPPN output usually has a value for every pair of nodes. But a good substrate often has *no* connection between most pairs. HyperNEAT uses a threshold:

- If the absolute output is below the threshold (0.2 by default), the substrate has no connection (weight 0).
- Otherwise, the output is scaled to the weight range (up to 3 by default), with the same sign.

Thus a CPPN can switch off whole regions of connections, for example "no connections between distant cells".

### 4.3 A small example

Suppose the evolved CPPN computes, for output 2 (own marks → outputs):

```text
w = gaussian(x2 − x1) · gaussian(y2 − y1) − 0.5
```

- For an own mark and the output of the **same cell** (difference 0): `w = 1 − 0.5 = 0.5`. After expression this is a positive weight.
- For **different cells**: the gaussian is small, so `w` is about −0.5. This is a negative weight.

The result: an own mark *raises* the value of its own cell's output, and *lowers* the other outputs. That is probably not useful for tic-tac-toe. But note how one small formula sets all 81 weights of the group in one regular pattern. A single mutation of the formula changes all 81 weights together.

## 5. The complete HyperNEAT loop

```text
1. NEAT keeps a population of CPPN genomes.
2. For each CPPN genome:
     a. develop the substrate (query the CPPN for each connection),
     b. evaluate the substrate as a bot (games, or a diagnostic task).
3. The bot's fitness becomes the fitness of the CPPN genome.
4. NEAT makes the next generation of CPPNs (speciation, crossover, mutation).
5. Repeat.
```

Selection, speciation, and the rest of NEAT do not change. Only step 2a is new.

## 6. Strengths and weaknesses

**Strengths:**

- **Regularity:** one CPPN pattern can apply the same rule over the whole board. This is the main reason why we use HyperNEAT for tic-tac-toe.
- **Large networks:** the CPPN stays small when the substrate gets larger. The same kind of CPPN could compute the weights of a Connect Four substrate.
- **Geometry from the problem:** the board layout is given to the algorithm, but the designer does not need to select which regularities are useful.

**Weaknesses:**

- **The designer must select the substrate:** the number of layers, the node positions, and the connection groups. A poor substrate limits what HyperNEAT can learn.
- **Irregular details are hard:** if one specific weight must differ from the pattern, the CPPN needs extra structure for that exception. Direct encoding is better for irregular problems.
- **A slower start:** NEAT starts with direct connections that a weight change can adjust one by one. HyperNEAT first has to find a useful pattern. In our first one-minute check, HyperNEAT was lower than NEAT at the start.

## 7. Variants (not implemented here)

- **HyperNEAT-LEO** (link expression output): a separate CPPN output decides whether a connection exists, instead of the threshold.
- **ES-HyperNEAT** (evolvable substrate): the CPPN also decides where hidden nodes are, so the designer does not need to place them.
- **Adaptive HyperNEAT:** the CPPN also computes learning rules for the substrate's weights.

## 8. How this project implements HyperNEAT

| Concept | In this project |
| --- | --- |
| Board coordinates | `arena::Geometry`, implemented by tic-tac-toe |
| Substrate | `hyperneat::Substrate` |
| Development | `Substrate::develop` |
| CPPN | a NEAT genome with 4 coordinate inputs (and the bias), one output for each connection group (7 with one hidden plane), and per-node activation functions |
| Configuration | `run.algorithm = "hyperneat"`, the `[hyperneat]` section (including `hidden_planes`), and `neat.node_activations` |
| Runs | `configs/hyperneat_oracle.toml`, `configs/hyperneat_oracle_4planes.toml`, and `configs/hyperneat_coevolution.toml` |

`inspect` shows the CPPN of a champion: its nodes, their activation functions, and its connections. `eval` and `play` build the substrate from the CPPN, then use it as a normal bot.

## 9. Glossary

| Term | Meaning |
| --- | --- |
| Direct encoding | Each gene is one connection weight (NEAT). |
| Indirect encoding | The genome is a program that computes the network (HyperNEAT). |
| Substrate | The bot's network. Its structure is fixed, and each node has coordinates. |
| CPPN | Compositional pattern-producing network: the evolved network that computes substrate weights from node coordinates. |
| Development | Building the substrate by querying the CPPN for each connection. |
| Query | One activation of the CPPN for one pair of nodes. |
| Expression threshold | The minimum absolute CPPN output that gives a connection. |
| Layer | One step in depth of the substrate: inputs, hidden, or outputs. |
| Plane | One full grid of nodes in a layer, for example the own marks. A layer can have several planes, like the channels of a CNN layer. |
| Connection group | All connections from one plane of one layer to one plane of another layer. Each group has its own CPPN output. |
| Regularity | A pattern that repeats, for example the same rule for all lines of the board. |

## 10. References

- K. O. Stanley, "Compositional pattern producing networks: A novel abstraction of development", *Genetic Programming and Evolvable Machines* 8(2), 2007.
- K. O. Stanley, D. B. D'Ambrosio, and J. Gauci, "A hypercube-based encoding for evolving large-scale neural networks", *Artificial Life* 15(2), 2009.
- J. Gauci and K. O. Stanley, "Autonomous evolution of topographic regularities in artificial neural networks", *Neural Computation* 22(7), 2010. (HyperNEAT for checkers.)
- S. Risi and K. O. Stanley, "An enhanced hypercube-based encoding for evolving the placement, density, and connectivity of neurons", *Artificial Life* 18(4), 2012. (ES-HyperNEAT.)
