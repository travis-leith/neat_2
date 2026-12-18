# AGENTS.md

## Code style (Rust, nightly)

- Prefer declarative, immutable code: pure functions, expressions, iterator adapters. Keep side effects at the edges.
- Do not use `let mut` or loops that change state, unless the performance exception applies.
- For iteration that does not fit an iterator adapter, use tail recursion with `become` (`#![feature(explicit_tail_calls)]`).
  - The caller and the callee must have matching signatures.
  - Do not pass references to the caller's locals.
  - Do not use plain recursion when the depth is unbounded.
- Declare each function before its first use in the file, as in F#. This applies to free functions, to methods in an `impl` block, and to test helpers. Put a public entry point after the functions that it calls.
  - Mutual recursion makes this order impossible. Prefer to remove the mutual recursion. If this is not possible, put the functions next to each other.

### Compatibility

Backward compatibility is not a goal. Configuration files, checkpoints, and saved genomes from earlier versions do not need to load. Make a required change directly. Do not add migration code, compatibility defaults, or old field names.

### Performance exception

Imperative or mutable code is permitted only when a benchmark or profile shows that it is necessary. Keep it local, give the caller a pure interface, and write a comment that tells why.

## Documentation and communication

Use Simplified Technical English (ASD-STE100) as the standard for all documentation, code comments, and chat replies. Follow its rules by default: short sentences (about 20 words for procedures, 25 for descriptions), active voice, and one term for each meaning. Depart from a rule only when strict compliance makes the text less clear or less accurate.
