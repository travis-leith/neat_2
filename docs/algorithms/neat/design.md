# NEAT design

This document tells **how** the system satisfies the NEAT requirements in [requirements.md](requirements.md). It uses the project design in [../../design.md](../../design.md).

## 1. Genome

Satisfies: FR-N1, FR-N10, FR-N15.

### 1.1 Genes

A node gene has an identifier, a type (input, bias, hidden, or output), and an activation function.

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

The history for the current generation is a map. The system makes the mutations of a generation in a fixed order (by genome index), so that the innovation numbers do not depend on the number of threads (NFR-D1). The history is part of the algorithm state in a checkpoint.

## 3. Mutation operators

Satisfies: FR-N2, FR-N10.

### 3.1 Add connection and the cycle check

1. Select a source node and a target node at random. The target cannot be an input or a bias node.
2. If the connection already exists, stop.
3. Do the cycle check: search from the target along the enabled forward connections. If the search reaches the source, the new connection makes a cycle. A connection from a node to itself is also a cycle.
4. If there is no cycle, add a forward connection.
5. If there is a cycle:
   - with `allow_recurrent = false`, reject the connection,
   - with `allow_recurrent = true`, add a recurrent connection.

The cycle check runs in both modes. Only step 5 is different. The networks have tens of nodes, so the check is not a significant cost. It runs during mutation, not during evaluation.

### 3.2 Add node

The operator disables a connection A→B and adds a node C, a connection A→C with weight 1, and a connection C→B with the old weight. The new connections get the recurrent flag of the old connection. Thus the change keeps the invariant of section 1.2.

### 3.3 Enable a connection

The operator can enable a disabled forward connection only if this does not make a cycle. It uses the cycle check of section 3.1. If there is a cycle, the operator does nothing.

### 3.4 Weights

Weight perturbation adds a value from a normal distribution. Weight replacement sets a new random value. The configuration sets the rates, the standard deviation, and the weight limits.

## 4. Crossover

Satisfies: FR-N4, FR-N10.

1. Merge the two connection lists by innovation number.
2. Matching genes come from either parent at random. Disjoint and excess genes come from the fitter parent.
3. If both parents have equal fitness, the system selects one parent as the "fitter" parent by a fixed rule (the lower population index). Then the structure comes from one parent only.

With step 3, the child has the same connections as one parent. The flags and the enabled state can come from the other parent for matching genes. Thus the child can have an enabled forward connection that was disabled in the parent that gave the structure, and a cycle is possible.

To keep the invariant, the system checks the enabled forward connections of the child in innovation-number order. It disables each connection that closes a cycle. It does this in both modes.

Reason: with `allow_recurrent = true`, the system could set the recurrent flag instead. But that would change the meaning of the connection (FR-N15).

## 5. Speciation and selection

Satisfies: FR-N5 to FR-N9.

- Compatibility distance: δ = c1·E/N + c2·D/N + c3·W̄, as in the original paper. The configuration sets c1, c2, c3, and the rule for N.
- Each species has a representative from the last generation. The system examines the genomes in population index order and puts each genome in the first species within the threshold.
- After each generation, the threshold changes by a configurable step towards the target number of species.
- Adjusted fitness is the rewarded fitness divided by the species size.
- Each species gets offspring in proportion to its total adjusted fitness. The system rounds the numbers with a deterministic rule, so that the total population size stays constant.
- The best genome of each species with more than a configurable size goes to the next generation without changes (elitism).
- A species without improvement for a configurable number of generations gets no offspring. The species with the best genome is never removed.

## 6. Phenotype

Satisfies: NFR-P2, NFR-N1, FR-N14.

### 6.1 Compilation

The system compiles each genome to a phenotype one time for each generation, not one time for each game. The phenotype contains only enabled connections. Its layout:

- The nodes are in the topological order of the forward connections. Inputs and the bias come first.
- For each node, its incoming connections are in one contiguous slice of a connection array.
- The connection arrays are a structure of arrays: source indices, weights, and a recurrent flag. Alternatively, the compiler can keep two separate arrays for forward and recurrent connections, if a benchmark shows that this is faster.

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

A feed-forward network has no recurrent connections, so the evaluator never reads `prev`. The calculation is then a pure feed-forward pass. The only extra cost is the exchange of the buffers. The benchmark of NFR-N1 must confirm this.

### 6.5 State and reset

The two buffers are the player state (project design, section 2.3). They come from the per-thread buffers (project design, section 4.3).

- `state_reset = per_game`: the match runner sets both buffers to 0 at the start of the game. The bot reports that it is stateful (FR-O5).
- `state_reset = per_move`: the bot sets both buffers to 0 before each step. The bot reports that it is stateless.
- `allow_recurrent = false`: the reset policy has no effect. The bot reports that it is stateless.

### 6.6 Immutability

The genome and the phenotype are immutable. Only the activation buffers change. This is mutable state under the performance exception of [AGENTS.md](../../../AGENTS.md). It stays inside the activation function, which has a pure interface: it takes the inputs and the state, and returns the outputs and the new state.

## 7. Implementation order

1. Build the shared design: the recurrent flag, the phenotype compiler, the evaluator with two buffers, and the player state. Test it with feed-forward networks.
2. Then add the recurrent branches and their unit tests: accept cycles in add connection (section 3.1, step 5), the reset policy (section 6.5), and the stateful flag for the oracle (FR-O5).

When the shared evaluator is tested on the simpler case first, errors in the recurrent branches are easier to isolate.

## 8. Open design questions

- Do one connection array with a flag, or two separate arrays, give faster activation (section 6.1)?
- Must the bias be a node, or a value for each node?
