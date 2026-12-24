# ADR 0004: Owned contiguous arrays first

- Status: Accepted

## Context

Blood has no implicit sharing and no garbage collector. Strided views, aliasing, and reference-counted buffers add lifetimes and ownership subtleties that would slow the first working implementation. Early milestones need predictable memory, straightforward testing, and simple serialization and FFI boundaries.

## Decision

`bml.array` starts with owned dense contiguous row-major storage for f32 and f64 vectors and 2D arrays.

- Constructors own their data.
- Operations return owned outputs or mutate through explicit `mut`.
- Slicing, row or column extraction, and transpose allocate copies.
- Views, strides, zero-copy slicing, and advanced indexing are deferred.
- Future views or sharing must be explicit in the type and must not silently change the value semantics of the owned API.

## Consequences

- Memory layout is simple and deterministic, which makes shape checks, persistence, and future FFI to contiguous kernels easier.
- Correctness work is not blocked on lifetime or aliasing design.
- Copies increase memory traffic and cost; benchmarks must include them.
- Adding views later is an optimization behind an explicit API, not a silent semantic change.
- Full N-D layout and broadcasting are deferred; the first implementation is 1D vectors and 2D dense arrays.
