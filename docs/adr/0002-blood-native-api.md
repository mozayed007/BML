# ADR 0002: Blood-native API

- Status: Accepted

## Context

Upstream Python APIs rely on features Blood does not have: operator overloading, keyword arguments as commonly used in Python, callable hooks, dynamic typing, monkeypatching, and closure fields. Copying those signatures would produce awkward Blood code and hide ownership and failure semantics. At the same time, users need clear mappings to familiar algorithms and expected behavior.

## Decision

`bml.*` APIs are Blood-native in shape and target semantic parity with upstream references. Parity is defined by results under the comparator policy, not by matching signatures, argument names, class layouts, or reprs.

- Use named operations and functions, not overloaded operators.
- Use fully qualified `bml.*` names.
- Use config structs, closed enums, and generics instead of callbacks and duck typing.
- Use explicit ownership through borrowing, `mut`, and `move`.
- Use explicit failures with `fails { bml.core.Error }` and `?`.

Each package scorecard maps upstream API families to `parity`, `adapted`, `excluded`, or `pending`.

## Consequences

- Existing Python code is not a drop-in replacement. Migration requires mapping calls and types to Blood-native forms.
- Ownership, mutation, and failure behavior are visible at call sites.
- Algorithms cannot rely on runtime hooks, monkeypatching, or user-supplied callables stored in objects.
- APIs may change before 1.0, and changes must update docs and scorecards.
- Conformance harnesses call semantic operations rather than attempting to mirror upstream signatures.
