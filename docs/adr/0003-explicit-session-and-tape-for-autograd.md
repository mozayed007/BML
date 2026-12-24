# ADR 0003: Explicit Session and Tape for autograd

- Status: Accepted

## Context

Many autograd libraries attach graph state to tensors and rely on hidden global state, Python hooks, or closures. Blood has no implicit sharing or garbage collector, and closures are second class and cannot be stored in fields. A hidden graph would also make memory lifetime and inference costs hard to reason about.

## Decision

Forward operations are tape-free by default. Inference uses plain tensors with no graph allocation.

Training uses an explicit `Session` that owns a `Tape`. The tape records differentiable operation nodes and saved tensors for the current session. Operation kinds are represented by closed enums or generic node types, never stored closures. Backward, gradient zeroing, and optimizer steps are explicit calls. The session owns or explicitly copies saved state, and resetting or dropping it releases the tape.

## Consequences

- Training loops are more explicit than PyTorch loops, and graph state is visible in types and lifetimes.
- Inference pays no autograd overhead and cannot leak graph references.
- Saved tensors and tape memory are owned explicitly, which fits Blood's memory model and sealed persistence.
- Gradient parity with PyTorch is semantic and tested through cassettes and gradient checks.
- Features such as checkpointing or gradient accumulation must be expressed as explicit session operations.
