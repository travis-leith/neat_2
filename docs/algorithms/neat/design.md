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

### 3.3 Disable and enable

- Disable (`disable_rate`, default 0): one random enabled connection becomes disabled. A disable never makes a cycle.
- Enable (`enable_rate`, default 0.01): one random disabled connection becomes enabled. A disabled forward connection stays disabled if it would make a cycle (the cycle check of section 3.1).

The default disable rate is 0, as in standard NEAT. Then a connection is disabled only when add node splits it and replaces it with two new connections, so a genome cannot lose connections through mutation. Reason: on a fitness plateau, small inherited advantages of smaller genomes (for example, crossover changes more weights in a larger genome) add up over many generations. With a disable rate of 0.01, a run with population 500 and size-independent weight mutation still shrank from about 190 to 89 enabled connections between generations 30,000 and 39,000, and the quality went down.

The two operators have separate rates, so that the balance between them is a setting. An earlier single operator selected any connection and changed its state. In a genome with many disabled genes, it then enabled connections more often than it disabled them.

### 3.4 Weights

Each enabled weight of a child changes with probability `weight_mutations / enabled connections`. Thus a child gets on average `weight_mutations` changed weights (default 5), independent of the genome size. A changed weight gets a new random value with probability `weight_replace_rate`, or else a small change from a normal distribution with standard deviation `weight_perturb_std` (default 0.5). Weights stay in `[-weight_limit, weight_limit]`.

Reasons:

- A first version changed all weights of 80 % of children, with standard deviation 0.5. In a population with about 2,000 connections for each genome, a child then kept only 44 % of the moves of its parent (on all 4,520 positions), so selection could not keep improvements.
- A second version changed each weight with a fixed probability (0.05). Then a larger genome got more changed weights, and its children were more often damaged. When the fitness stopped rising, this made selection prefer smaller genomes, without a size penalty and without a better game result. In a run with population 500, the networks shrank from about 200 to 36 enabled connections between generations 18,000 and 37,000, while the mean fitness stayed the same, and then the quality went down. The genetic operators alone, without selection, made the networks grow slightly (measured on the same population), so the cause was selection.

### 3.5 Pruning

- Prune connection (`prune_connection_rate`, default 0.05): removes one random disabled connection gene.
- Prune node (`prune_node_rate`, default 0.05): removes one random hidden node that cannot affect an output, with all its connections. A node can affect an output if a path of enabled connections (forward or recurrent) goes from it to an output.

Both operators remove only dead structure, so the network and its moves do not change. They keep the genomes small, so that crossover and the compatibility distance stay fast, and disabled genes do not make related genomes look different.

An earlier version had deletion of any connection or hidden node. In a settings exploration (delete connection 0.04, delete node 0.02), the genomes shrank in all variants, also without a size penalty, from 171 to about 20 enabled connections. That is too few to learn the rules of tic-tac-toe, because each output needs a connection from both inputs of its cell. Pruning cannot shrink the network, so this cannot occur.

### 3.6 Order

Each child gets the mutation operators in this order, each with its own probability: weights, prune node, prune connection, add node, add connection, disable, enable.

The default rates: add connection 0.03, add node 0.02, disable 0, enable 0.01, prune connection 0.05, prune node 0.05. A settings exploration with add connection 0.05 and add node 0.02 showed steady growth to about 1,000 enabled connections in 10 minutes in all variants, and the generations became about 20 times slower. A size penalty relative to the population mean cannot stop growth that all genomes share. With random openings, add connection 0.01 gave the same population oracle score as 0.03 (0.57 for both), with about half the connections (241 against 464) and about 30 % faster generations.

The default `weight_perturb_std` is 0.5. In a settings exploration (8 variants, 2 seeds, 10 minutes each), 0.5 gave the best champion oracle score; 0.05 and 0.2 gave worse scores.

## 4. Crossover

Satisfies: FR-N4, FR-N10.

1. The structure of the child comes from the fitter parent: its nodes, its connections, and their recurrent flags. If both parents have equal fitness, the parent with the lower population index is the fitter parent.
2. For a matching gene, the weight comes from either parent at random. A gene that is enabled in both parents is enabled. A gene that is disabled in both parents is disabled. If only one parent has the gene disabled, the gene is disabled with probability `disable_inherited_rate`.

   The original NEAT rule also enables a gene that is disabled in both parents, with probability 1 − `disable_inherited_rate`. A settings exploration showed that this enables many genes in each crossover, because add node disables a gene each time. Then `disable_rate` had almost no effect on the network size.

   The default `disable_inherited_rate` is 0.5, not 0.75 as in the original paper. Reason: if a fraction f of the genomes has a gene disabled, a child of two random parents has it disabled with probability f² + 2f(1 − f) × rate. With 0.5, this is f, so crossover is neutral. With 0.75, it is f(1.5 − 0.5f), which is more than f, so a disabled gene spreads through the population without selection. Together with the rule that a gene disabled in both parents stays disabled, this made the networks shrink in a settings exploration: from 171 to about 35 enabled connections in 10 minutes, and to 17 with a population of 1,000.
3. Disjoint and excess genes come from the fitter parent without change.

Step 2 can enable a forward connection that is disabled in the fitter parent, so a cycle is possible. The other enabled forward connections of the child are also enabled in the fitter parent, so they are acyclic. To keep the invariant, the system starts from them and examines only the newly enabled forward connections, in innovation-number order. It disables each one that closes a cycle, and adds the others to the graph. It does this in both modes. With large genomes (131 nodes, 529 connections), a crossover takes about 30 µs. The earlier version, which examined all connections, took about 476 µs with genomes of similar size (122 nodes, 448 connections).

Reason: with `allow_recurrent = true`, the system could set the recurrent flag instead. But that would change the meaning of the connection (FR-N15).

## 5. Speciation and selection

Satisfies: FR-N5 to FR-N9.

- Compatibility distance: δ = c1·E/N + c2·D/N + c3·W̄, as in the original paper. N is the size of the larger genome, or 1 if both genomes have fewer than `small_genome_size` connection genes. One merge pass over the two sorted connection lists finds E, D, and W̄.
- Each species has a representative: a random member of the last generation. The system examines the genomes in population index order and puts each genome in the first species within the threshold. A genome with no such species starts a new species.
- After each generation, the threshold is multiplied by `threshold_factor` (default 1.1) if there are more species than `target_species`, or divided by it if there are fewer. It cannot go below `threshold_min` (default 0.01). A relative change works at every scale. An earlier fixed step of 0.1 could not settle below 0.1: with a minimum of 0.01, the threshold jumped between 0.01 and 0.11, and a diagnostic run had about 160 species against a target of 10. With a minimum of 0.1, a 2.5-hour diagnostic run had only 1 or 2 species for most of the run, and 61 different structures in 500 genomes: the population converged, and progress stopped after generation 22,000.
- Adjusted fitness is the rewarded fitness divided by the species size.
- Each species gets offspring in proportion to its total adjusted fitness. The largest remainder method rounds the numbers, so that the total population size stays constant.
- The best genome of each species with at least `elitism_min_species_size` members goes to the next generation without changes (elitism).
- Leader (FR-N9a): `Population::born` holds the generation in which each genome was made; an elite keeps its value. The elite of a species, and the genome whose species is protected from stagnation, is the leader of its group. The leader is the best genome, but if the best genome is at least `champion_min_age` generations old, it is the youngest genome with a fitness of at least the best fitness minus `champion_tolerance`. Both default to 0: a younger genome with equal fitness then replaces the old one. Without this rule, ties went to the lower index, which is always the old elite, so the lineage could not drift through networks with equal fitness. The reported champion is the genome with the highest fitness; equal fitness: the youngest.
- Parents come from the best `survival_fraction` of each species. A child comes from crossover of two random parents with probability `crossover_rate`, or else is a copy of one random parent. Then it gets mutations.
- A species whose best fitness does not exceed its earlier best for `stagnation_limit` generations gets no offspring. The species with the best genome is never removed.
- Size penalty (FR-N17): `Population::next` takes the rewarded fitness and calculates the selection fitness: rewarded fitness × max(0, 1 − `size_penalty` × excess). The size of a genome is the number of hidden nodes and enabled connections in its compiled network, so only the structure that can affect an output (section 6.1). The excess is the size above `size_penalty_threshold` (default 500), or 0. All selection steps (species statistics, stagnation, offspring allocation, parents, elitism) use the selection fitness. The default `size_penalty` is 0.001: a genome 50 above the threshold keeps 95 % of its fitness.
- Reason for a fixed threshold: an earlier penalty on the absolute size changed all fitness values by about the same factor, so it had no effect on selection. A later penalty on the size above the population mean always penalised the larger half of the population, so the mean size went down without end. In a 15-minute run (population 500), the networks shrank from 190 to 44 enabled connections; only 5 of the 171 initial connections stayed enabled, and the disqualification rate went up from 4 % to 23 %. Two 12-minute runs that were the same except for the penalty confirmed the cause: without the penalty the networks grew to 367 connections, with it they shrank to 62. With a fixed threshold, size has no effect on selection below the threshold, so the penalty only stops growth above it.

## 6. Phenotype

Satisfies: NFR-P2, NFR-N1, FR-N14.

### 6.1 Compilation

The system compiles each genome to a phenotype one time for each generation, not one time for each game. The phenotype contains only enabled connections. Its layout:

- Only nodes that can affect an output are compiled (see section 3.5), with their enabled incoming connections. Other nodes have no effect on the outputs, so the outputs do not change. The property test against the reference evaluator confirms this.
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

- `neat.activation` is the activation function of all hidden nodes. The default is `relu`. With non-negative inputs, as in tic-tac-toe, a node that add node makes passes its input through unchanged (relu(1 · x) = x), so the split does not change the network. In a diagnostic sweep (oracle fitness, 10 minutes, 3 seeds), relu gave 0.788 against 0.778 for the steepened sigmoid of the original paper. In a 2.5-hour diagnostic run, relu with add connection 0.03 and add node 0.02 reached 0.870; a network without hidden nodes reaches about 0.79, so the networks found useful non-linear structure.
- `neat.output_activation` is the activation function of all output nodes. The default is `identity`: the bot compares the weighted sums of the output nodes.
- Input and bias nodes have no activation function.
- The activation functions are not subject to evolution. All genomes of a run have the same functions.

Reason for `identity` on the outputs: the bot selects the output with the highest value. A function that always increases (sigmoid, tanh) does not change which output is highest, except when it saturates. A saturated function maps different sums to the same value, so different moves get equal outputs. A champion of a long run with steepened-sigmoid outputs had 66 % of its output values at exactly 0 or 1, and equal highest outputs in 19 % of all positions. Then mutations do not change the moves, and selection has nothing to act on.

Softmax is not used. It does not change which output is highest, so it does not change a deterministic bot. It would matter only for a bot that selects moves at random with the softmax probabilities. That would break FR-PL2.

- Per-node functions: a node gene has an optional activation function. `None` means the default of the genome. If `node_activations` is not empty, add node gives the new hidden node a random function from it, and the activation mutation (`activation_mutation_rate`) gives a random hidden node a new function from it. The available functions also include gaussian, sine, and abs. Crossover takes the nodes from the fitter parent, with their functions. Standard NEAT runs use an empty list.

## 7. Tests

- Unit tests: compatibility distance, crossover alignment, cycle repair in crossover, the recurrent flag of a new connection, innovation numbers of a split, offspring allocation, population size.
- Property tests: after many rounds of mutation and crossover, with and without `allow_recurrent`, the genome invariants hold (sorted genes, no duplicate connections, valid node references, acyclic forward connections, no recurrent connections in feed-forward mode). The phenotype gives the same outputs as the reference evaluator over four steps.
- A recurrent self-connection gives the expected values over three steps.
- XOR: NEAT must solve XOR in at most 300 generations in at least 8 of 10 seeds. This checks the NEAT core without games.

The feed-forward and the recurrent parts were built together. The property tests cover both.

## 8. Open design questions

- Is the 10 % to 16 % cost of the recurrent branch (section 6.4) significant? Two separate arrays for forward and recurrent connections, or a separate feed-forward evaluator, could remove it.
