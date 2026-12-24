# ADR 0001: Pure Blood runtime

- Status: Accepted

## Context

Blood AI targets a Blood-native machine learning stack on the pinned Blood compiler. Blood 0.0.19 is pre-1.0 and has explicit ownership, no implicit sharing or garbage collector, and no central package registry. Upstream ML libraries depend on Python runtimes and native extension modules. Linking C or Python into the runtime would turn the project into a binding layer and make the default build depend on those ecosystems.

## Decision

Production `bml.*` packages run only on Blood `std` and pure-Blood first-party packages for I/O and tests. All numerical, statistical, ML, and deep learning algorithms are implemented in this repository. No C or Python runtime is required or linked into Blood packages.

Native acceleration, such as OpenBLAS or CUDA, is off by default and deferred. If added, it is optional, uses explicit FFI to system or vendor drivers, keeps a pure Blood fallback, and never becomes a dependency of the default build.

## Consequences

- The default build is portable to any host where the pinned Blood toolchain runs, without Python or native library dependencies.
- Algorithms and data formats must be built here, so early coverage is narrower than upstream libraries.
- Pure Blood remains the correctness reference. Optional native backends must pass the same conformance cassettes.
- Python is confined to the dev-only oracle harness under `reference/` and is never part of runtime workflows.
- Benchmarks must report pure and native results separately, per the benchmark policy.
