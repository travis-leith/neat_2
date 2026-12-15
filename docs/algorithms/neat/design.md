# NEAT design

This document tells **how** the system satisfies the NEAT requirements in [requirements.md](requirements.md). It uses the project design in [../../design.md](../../design.md).

## 1. Genome

Satisfies: FR-N1, FR-N10, FR-N15.

### 1.1 Genes

A node gene has an identifier and a type (input, bias, hidden, or output). The genome has two activation functions from the configuration: one for all hidden nodes and one for all output nodes (section 6.7).

The bias is a node with a constant output of 1. Its connections are ordinary connection genes. Thus evolution can disable a bias connection, enable it again, or add a new one, with the usual mutation operators.

A connection gene has:

- source node and target node,
- weight,
- enabled flag,
- **recurrent flag**,
- innovation number.

The genome keeps the connection genes sorted by innovation number. Crossover and compatibility distance then need only one merge pass over the two lists.

### 1.2 Forward and recurrent connections

A connection with `recurrent = false` is a **forward connection**. A connection with `recurrent = true` is a **recurrent connection**.

Invariant: the enabled forward connections of a genome are always acyclic. All operators keep this invariant.

The flag is set when the connection is made, and it does not change after that. Thus the meaning of each connection is fixed (FR-N15).

Reason: the compiler could find back connections with a graph search. But the result of that search depends on the search order. A small change to the genome could then change which connections are back connections, and the behaviour of the network could change in an unexpected way.

## 2. Innovation history

Satisfies: FR-N3, FR-P1.

The innovation history maps a structural change to its innovation number:

- add connection: the key is (source, target),
- add node: the key is the split connection.

The history for the current generation is a map. The system makes the children of a generation one after the other, in a fixed order, so that the innovation numbers do not depend on the number of threads (NFR-D1). The maps are cleared at the end of each generation. A checkpoint stores only the next node identifier and the next innovation number.

## 3. Mutation operators

Satisfies: FR-N2, FR-N10.

### 3.1 Add connection and the cycle check

1. Select a source node and a target node at random. The target cannot be an input or a bias node.
2. If the connection already exists (enabled or disabled), try a new pair. After `add_connection_attempts` pairs, stop.
3. Do the cycle check: a depth-first search from the target along the enabled forward connections (adjacency lists, O(nodes + connections)). If the search reaches the source, the new connection makes a cycle. A connection from a node to itself is also a cycle. The search uses a mutable stack and visited set under the performance exception of AGENTS.md: a profile of a long run showed 81 % of the time in an earlier, pure version of the check.
4. If there is no cycle, add a forward connection.
5. If there is a cycle:
   - with `allow_recurrent = false`, reject the pair and try a new pair,
   - with `allow_recurrent = true`, add a recurrent connection.

The cycle check runs in both modes. Only step 5 is different. The networks have tens of nodes, so the check is not a significant cost. It runs during mutation, not during evaluation.

### 3.2 Add node

The operator selects an enabled connection A→B at random. It disables it and adds a node C, a forward connection A→C with weight 1, and a connection C→B with the old weight and the old recurrent flag. C has no other forward connections, so the change keeps the invariant of section 1.2. A recurrent A→B stays a delay of one step.

### 3.3 Enable or disable a connection

The operator selects one connection at random. An enabled connection becomes disabled. A disabled forward connection becomes enabled only if this does not make a cycle (the cycle check of section 3.1). Otherwise the operator does nothing.

### 3.4 Weights

Each weight of a child changes with probability `weight_mutation_rate` (default 0.05). A changed weight gets a new random value with probability `weight_replace_rate`, or else a small change from a normal distribution with standard deviation `weight_perturb_std` (default 0.2). Weights stay in `[-weight_limit, weight_limit]`.

Reason: an earlier version changed all weights of 80 % of children, with standard deviation 0.5. In a population with about 2,000 connections for each genome, a child then kept only 44 % of the moves of its parent (on all 4,520 positions), so selection could not keep improvements. With the current defaults, a child of the same parent keeps 79 % of its moves. The change is also smaller for smaller genomes, because the number of changed weights is proportional to the genome size.

### 3.5 Deletion

- Delete connection (`delete_connection_rate`): removes one random connection gene.
- Delete node (`delete_node_rate`): removes one random hidden node and all its connections. Input, bias, and output nodes are never removed.

A removal never makes a cycle, so both operators keep the invariant of section 1.2. Without deletion, a genome can only grow, and selection cannot make the population smaller (FR-N17).

### 3.6 Order

Each child gets the mutation operators in this order, each with its own probability: weights, delete node, delete connection, add node, add connection, enable or disable.

The default rates are low ("modest, slow mutation"): add connection 0.05, add node 0.02, delete connection 0.04, delete node 0.01, enable or disable 0.01.

## 4. Crossover

Satisfies: FR-N4, FR-N10.

1. The structure of the child comes from the fitter parent: its nodes, its connections, and their recurrent flags. If both parents have equal fitness, the parent with the lower population index is the fitter parent.
2. For a matching gene, the weight comes from either parent at random. If either parent has the gene disabled, the gene is disabled with probability `disable_inherited_rate`. Otherwise it is enabled.
3. Disjoint and excess genes come from the fitter parent without change.

Step 2 can enable a forward connection that is disabled in the fitter parent, so a cycle is possible. The other enabled forward connections of the child are also enabled in the fitter parent, so they are acyclic. To keep the invariant, the system starts from them and examines only the newly enabled forward connections, in innovation-number order. It disables each one that closes a cycle, and adds the others to the graph. It does this in both modes. With large genomes (131 nodes, 529 connections), a crossover takes about 30 µs. The earlier version, which examined all connections, took about 476 µs with genomes of similar size (122 nodes, 448 connections).

Reason: with `allow_recurrent = true`, the system could set the recurrent flag instead. But that would change the meaning of the connection (FR-N15).

## 5. Speciation and selection

Satisfies: FR-N5 to FR-N9.

- Compatibility distance: δ = c1·E/N + c2·D/N + c3·W̄, as in the original paper. N is the size of the larger genome, or 1 if both genomes have fewer than `small_genome_size` connection genes. One merge pass over the two sorted connection lists finds E, D, and W̄.
- Each species has a representative: a random member of the last generation. The system examines the genomes in population index order and puts each genome in the first species within the threshold. A genome with no such species starts a new species.
- After each generation, the threshold changes by a configurable step towards the target number of species.
- Adjusted fitness is the rewarded fitness divided by the species size.
- Each species gets offspring in proportion to its total adjusted fitness. The largest remainder method rounds the numbers, so that the total population size stays constant.
- The best genome of each species with at least `elitism_min_species_size` members goes to the next generation without changes (elitism).
- Parents come from the best `survival_fraction` of each species. A child comes from crossover of two random parents with probability `crossover_rate`, or else is a copy of one random parent. Then it gets mutations.
- A species whose best fitness does not exceed its earlier best for `stagnation_limit` generations gets no offspring. The species with the best genome is never removed.
- Size penalty (FR-N17): `Population::next` takes the rewarded fitness and calculates the selection fitness: rewarded fitness × max(0, 1 − `size_penalty` × enabled connections). All selection steps (species statistics, stagnation, offspring allocation, parents, elitism) use the selection fitness. The default `size_penalty` is 0.0001: a genome with 171 enabled connections (the initial tic-tac-toe genome) keeps 98.3 % of its fitness, and a genome with 500 keeps 95 %.

## 6. Phenotype

Satisfies: NFR-P2, NFR-N1, FR-N14.

### 6.1 Compilation

The system compiles each genome to a phenotype one time for each generation, not one time for each game. The phenotype contains only enabled connections. Its layout:

- The nodes are in the topological order of the forward connections. Inputs and the bias come first.
- For each node, its incoming connections are in one contiguous slice of a connection array.
- The connection arrays are a structure of arrays: source indices, weights, and a recurrent flag.

The evaluator does not walk the genome graph during activation.

### 6.2 Activation (one step)

The evaluator keeps two buffers of node values:

- `prev`: the node values of the last step,
- `curr`: the node values of this step.

For one step:

1. Write the inputs and the bias into `curr`.
2. For each other node, in topological order:
   - add the weighted values of its incoming connections,
     - a forward connection reads its source from `curr` (this step),
     - a recurrent connection reads its source from `prev` (the last step),
   - apply the activation function, and write the result into `curr`.
3. Read the outputs from `curr`.
4. Exchange `prev` and `curr`.

The topological order makes sure that a forward source is calculated before it is read.

Example. Forward connections `In → H1`, `H1 → H2`, `H2 → Out`. Recurrent connection `Out → H1`. Order: `In, H1, H2, Out`.

```text
H1[t]  = f( w1 * In[t]  +  w4 * Out[t-1] )   recurrent: last step
H2[t]  = f( w2 * H1[t] )                      forward: this step
Out[t] = f( w3 * H2[t] )                      forward: this step
```

### 6.3 Why two buffers

With one buffer, a recurrent connection whose source comes later in the order reads the old value, which is correct. But a recurrent connection whose source comes earlier in the order reads the new value, which is not correct. This can occur, for example, after a mutation enables or disables forward connections and so changes the topological order. Two buffers prevent this error in all cases.

### 6.4 Cost for feed-forward networks

A feed-forward network has no recurrent connections, so the evaluator never reads `prev`. The calculation is then a pure feed-forward pass, but the evaluator still tests the recurrent flag of each connection.

The benchmark of NFR-N1 (`cargo bench -p neat`) compares `activate` with a copy that has no recurrent branch. With the 9-input encoding, `activate` took about 279 ns and the copy about 254 ns (10 % more). With the 18-input encoding (48 nodes, 223 connections), `activate` takes about 322 ns and the copy about 277 ns (16 % more). Whether this cost is significant is an open question (section 8).

### 6.5 State and reset

The two buffers are the player state (project design, section 2.3). They come from the per-thread buffers (project design, section 4.3).

- At the start of each game, `reset` sets both buffers to 0, with the length of the network.
- `state_reset = per_move`: the bot also sets both buffers to 0 before each step. The bot reports that it is stateless.
- `state_reset = per_game`: the bot keeps the buffers between moves. It reports that it is stateful only if it has an enabled recurrent connection (FR-O5).
- A bot without enabled recurrent connections is always stateless, so the oracle score uses all positions for it.

### 6.6 Immutability

The genome and the phenotype are immutable. Only the activation buffers change. This is mutable state under the performance exception of [AGENTS.md](../../../AGENTS.md). It stays inside the activation function, which has a pure interface: it takes the inputs and the state, and returns the outputs and the new state.

### 6.7 Activation functions

Satisfies: FR-N11.

- `neat.activation` is the activation function of all hidden nodes. The default is the steepened sigmoid of the original paper, `1 / (1 + exp(-4.9 x))`.
- `neat.output_activation` is the activation function of all output nodes. The default is `identity`: the bot compares the weighted sums of the output nodes.
- Input and bias nodes have no activation function.
- The activation functions are not subject to evolution. All genomes of a run have the same functions.

Reason for `identity` on the outputs: the bot selects the output with the highest value. A function that always increases (sigmoid, tanh) does not change which output is highest, except when it saturates. A saturated function maps different sums to the same value, so different moves get equal outputs. A champion of a long run with steepened-sigmoid outputs had 66 % of its output values at exactly 0 or 1, and equal highest outputs in 19 % of all positions. Then mutations do not change the moves, and selection has nothing to act on.

Softmax is not used. It does not change which output is highest, so it does not change a deterministic bot. It would matter only for a bot that selects moves at random with the softmax probabilities. That would break FR-PL2.

Possible later work: an activation function for each node, with a mutation that changes it.

## 7. Tests

- Unit tests: compatibility distance, crossover alignment, cycle repair in crossover, the recurrent flag of a new connection, innovation numbers of a split, offspring allocation, population size.
- Property tests: after many rounds of mutation and crossover, with and without `allow_recurrent`, the genome invariants hold (sorted genes, no duplicate connections, valid node references, acyclic forward connections, no recurrent connections in feed-forward mode). The phenotype gives the same outputs as the reference evaluator over four steps.
- A recurrent self-connection gives the expected values over three steps.
- XOR: NEAT must solve XOR in at most 300 generations in at least 8 of 10 seeds. This checks the NEAT core without games.

The feed-forward and the recurrent parts were built together. The property tests cover both.

## 8. Open design questions

- Is the 10 % to 16 % cost of the recurrent branch (section 6.4) significant? Two separate arrays for forward and recurrent connections, or a separate feed-forward evaluator, could remove it.
