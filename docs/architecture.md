# Architecture

Blood AI is a pure Blood machine learning stack. The design starts from Blood's language model rather than porting Python library signatures. The pinned compiler is Blood 0.0.19, which is pre-1.0 and has no compatibility promise across compiler releases.

## Design constraints from Blood

- No operator overloading. Operations are named functions such as `bml.array.Array.matmul(a, b)` and `bml.array.Array.add(a, b)`.
- No imports. Names are fully qualified, for example `bml.array.Vector` and `bml.core.Error`.
- `let` is mutable by default. Parameters borrow unless declared `mut` or `move`.
- No implicit sharing and no garbage collector. Ownership and copies are explicit.
- Closures are second class and cannot be stored in fields. Pipelines, metrics, and optimizers therefore use closed enums and generics, not callback fields.
- Failures are explicit with `fails { ... }` and `?`. Typed errors are values, not exceptions.
- No central package registry. Dependencies use workspace paths or git tags, and resolved lockfiles stay tracked.
- Workspace members are declared in `workspace.blood` as `members: ["packages/*"]`.

## Package layers

| Layer | Package | Responsibility | Allowed dependencies |
| --- | --- | --- | --- |
| Foundation | `bml.core` | Typed errors, explicit RNG, CRC-32, little-endian helpers, sealed binary envelope | Blood `std` only |
| Numeric | `bml.array` | Owned dense f32/f64 `Vector` and 2D `Array`, elementwise operations, 2D broadcasting, matmul/matvec, reductions | `bml.core` |
| Linear algebra | `bml.linalg` | Dense solvers, factorizations, norms, matrix functions | `bml.core`, `bml.array` |
| Scientific | `bml.sci` | Special functions, integration, optimization, interpolation, FFT, signal, statistics, sparse core | `bml.core`, `bml.array`, `bml.linalg` |
| Tabular | `bml.frame` | Typed columns, indexing, missing data, alignment, groupby, joins, reshape, windows | `bml.core`, `bml.array` |
| Statistical models | `bml.statsmodels` | OLS/GLM, discrete models, time series, diagnostics and tests | `bml.core`, `bml.array`, `bml.linalg`, `bml.sci`, `bml.frame` |
| Classical ML | `bml.ml` | Estimators, preprocessing, pipelines, model selection, metrics | `bml.core`, `bml.array`; later `bml.linalg`, `bml.sci`, optionally `bml.frame` |
| Deep learning | `bml.torch` | Tensors, explicit Session/Tape autograd, layers, losses, optimizers, persistence | `bml.core`, `bml.array`, `bml.linalg` |
| Modalities | `bml.vision`, `bml.audio` | Transforms, local dataset adapters, models | `bml.core`, `bml.array`, `bml.torch`, Blood first-party image/audio packages |
| Verification | `bml.conformance` | Cassette replay and result comparators | Tested packages, as a dev and test layer |
| Examples | `packages/examples` | Runnable end-to-end workflows | Public packages plus first-party I/O with explicit capabilities |

Dependency flow:

```text
bml.core
  -> bml.array
       -> bml.linalg -> bml.sci
       -> bml.frame
bml.linalg + bml.sci + bml.frame -> bml.statsmodels
bml.core + bml.array + bml.linalg + bml.sci -> bml.ml
bml.frame -. optional later .-> bml.ml
bml.core + bml.array + bml.linalg -> bml.torch -> bml.vision, bml.audio
bml.conformance -> tested packages (dev/test only)
packages/examples -> public packages + first-party I/O (explicit caps)
reference/ (Python, dev only) -> pinned oracle packages, never runtime
```

Rules:

- Dependencies point downward only. There are no cycles between packages.
- Numerical packages declare `caps: []`. They do not read files, use clocks, spawn processes, or touch the network.
- I/O lives at the edges: examples, tests, or thin adapters use Blood first-party packages such as `csv`, `arrow`, `parquet`, `image`, `audio`, and `verify` with explicit capabilities.
- `reference/` is a dev-only Python harness. It is never imported, linked, or invoked by Blood packages at runtime.

## Blood-specific designs

### Owned dense arrays first

`bml.array` stores data in owned contiguous row-major storage. `Vector` is a one-dimensional f32 or f64 buffer and `Array` is a dense two-dimensional row-major matrix backed by an owned `Vec<f32>` or `Vec<f64>` selected by a closed dtype enum.

- Constructors copy values into owned storage.
- Operations return owned outputs or mutate through an explicit `mut` parameter.
- `slice_rows`, `slice_cols`, `transpose`, and row or column extraction allocate copies. There are no strides, views, or aliasing in the first implementation.
- Shapes are checked with overflow-safe arithmetic. Failures use typed variants such as `InvalidShape`, `ShapeMismatch`, `DimensionMismatch`, `BroadcastMismatch`, and `IndexOutOfBounds`.

Consequences: predictable memory, simple ownership, and contiguous buffers that are easy to seal or pass to a future FFI backend. The cost is extra copying. Views and zero-copy slices are a later optimization; any future view must make borrowing explicit and preserve the value semantics of the owned API. Full NumPy N-D broadcasting is not part of the first array version; 2D broadcasting is the current subset.

### Explicit Session and Tape for autograd

Autograd does not live in tensors as hidden global state. Forward operations are tape-free by default, so inference allocates no graph.

For training, `bml.torch` will use an explicit `Session` that owns a `Tape`:

- The session records operation nodes and saved tensors for differentiable forward operations.
- Backward walks the tape in reverse. Gradient accumulation, zeroing, and optimizer steps are separate explicit calls.
- Nodes identify operations through closed enums or generic operation types. They do not store closures, which cannot live in Blood struct fields.
- The tape owns or explicitly copies saved tensors; there is no implicit sharing or garbage collector. Resetting or dropping the session releases the tape.

The API is intentionally different from PyTorch. Parity means matching forward values and gradients under the comparator policy, not matching `requires_grad` attributes or Python hooks.

### Config to FittedModel

Estimators separate configuration from learned state:

1. A closed config struct holds hyperparameters and validation rules.
2. `fit` borrows input data and config, validates shapes and values, and returns a `FittedModel` with learned parameters and a snapshot of the config.
3. `predict`, `transform`, and `inverse_transform` borrow the fitted model and do not mutate it.
4. A later `fit` creates a new fitted model. Incremental updates, if added, use a distinct method with explicit semantics.

Fitted models are closed enums or structs tagged by model kind. This makes serialization, pattern matching, and exhaustive tests straightforward. There are no duck-typed estimators, Python-style hooks, or runtime plugin objects.

### Closed enums and generics instead of stored closures

Because closures cannot be stored in fields, composition is static:

- A pipeline is a generic or nested set of stage enums, for example a scaler stage followed by an estimator stage. Fitting produces a fitted pipeline with fitted stages in the same order.
- Metrics and scorers are enums or generic tags, not function pointers.
- Optimizers and losses are closed types selected by config.
- Adding an algorithm adds a package, enum variant, or generic implementation and updates exhaustive matches.

This gives static dispatch, explicit persistence, and no hidden callbacks. The trade-off is that new variants require source changes and are breaking before 1.0. There is no runtime extensibility through user-supplied functions.

### Explicit RNG

There is no global or thread-local RNG. `bml.core.SplitMix64` holds explicit state and exposes `next_u64`, `next_f64`, and `next_f32`. Stochastic operations accept a seed or an explicit draw source; they do not consume hidden clock state.

Requirements for stochastic APIs:

- Document the draw order and seed-to-state mapping.
- Require an explicit seed or RNG state in configs.
- Use injected draws in parity cassettes so algorithm parity is tested separately from upstream RNG streams.
- Keep RNG draws deterministic if parallel execution is added later. Precompute draws or assign independent streams; never share mutable RNG state across tasks.

### Typed errors

All public packages share `bml.core.Error`, an enum with variants including `ShapeMismatch`, `DimensionMismatch`, `BroadcastMismatch`, `InvalidShape`, `InvalidConfig`, `IndexOutOfBounds`, `NonFinite`, `Singular`, `NoConvergence`, `InvalidLabels`, `UnsupportedMulticlass`, `EmptyInput`, `InvalidFormat`, and `ChecksumMismatch`.

Functions that can fail declare `fails { bml.core.Error }` and callers propagate with `?`. Error categories are part of the API contract; messages and tracebacks are not. New variants are added explicitly and all match sites are updated. Numeric instability is reported as `NonFinite`, `Singular`, or `NoConvergence` rather than silently returning corrupt values.

### Effects and capabilities

Capabilities are declared in each `package.blood`. Pure numerical packages use `caps: []`. File, network, process, clock, and standard I/O effects appear only in examples, tests, or adapters that declare them. For example, model persistence is split:

- `bml.*` encodes and decodes model bytes.
- The calling example or test performs file reads and writes using explicit capabilities and first-party I/O packages.
- `bml.conformance` embeds deterministic cassette inputs (generated from the dev fixtures) and writes an actual-output JSON; it performs no oracle calls.

This keeps numerical code testable in memory and makes side effects visible in manifests.

### Sealed binary persistence without pickle

Model persistence uses a versioned, checksummed binary format built from the `bml.core` envelope:

```text
"BML1" | format version u32 | payload length u64 | CRC-32 u32 | payload bytes
```

All integer fields are little-endian. `bml.core.unseal` validates minimum length, magic, envelope version, exact payload length, and CRC-32. It returns `InvalidFormat` for structural problems and `ChecksumMismatch` for corrupted payload bytes.

The payload is a versioned binary model document, not Python pickle or any executable format. Stage 1 payloads contain:

- Payload schema version.
- Model kind and format version.
- Estimator or pipeline config snapshot.
- Learned parameters as dtype, shape, and contiguous little-endian data.
- Explicit stage order for pipelines.

Rules:

- Encoding is deterministic. The same fitted model produces the same bytes; no timestamps, object addresses, or unordered iteration enter the payload.
- Decoding validates the envelope first, then payload version, model kind, shapes, and lengths. Unknown versions, truncated data, and shape mismatches fail with typed errors.
- CRC-32 detects accidental corruption only. It is not authentication or tamper protection; do not load untrusted models as a security boundary.
- Python pickle, joblib, and code-executing serializers are excluded.

Pre-1.0 there is no compatibility promise. Format versions are explicit, unsupported versions fail rather than being guessed, and migrations can be added later as explicit tooling.

### Native backends later

The pure Blood path is the default and the reference for correctness. Native acceleration, such as OpenBLAS or CUDA, is off by default and planned for Stage 6. Any native backend must sit behind explicit FFI, use system or vendor drivers, keep a pure fallback, and pass the same conformance cassettes. No C or Python runtime becomes a dependency of the default build.

## Stage 1 data flow

Stage 1 is one narrow vertical slice: fit, evaluate, persist, and compare tabular estimators from a CSV or synthetic source.

```text
CSV file or synthetic generator
  -> example layer: numeric CSV parser / synthetic arrays, explicit caps
  -> owned bml.array f64 Array and Vector inputs
  -> train_test_split (explicit SplitMix64 seed or chronological split)
  -> Pipeline.fit on training split
       StandardScaler.fit -> transform training arrays
       LinearRegression | Ridge | LogisticRegression.fit
       (private Cholesky/Newton solvers in bml.ml for this slice)
  -> FittedPipeline
       predict / transform on test split
       regression or classification metrics
       encode payload -> bml.core.seal -> bytes -> file (example I/O)
       reload bytes -> bit-identical predictions
  -> bml.conformance (pure Blood)
       runs generated cases from pinned cassette inputs
       writes stage1-actual.json
  -> reference/judge.py (dev only)
       compares actual outputs with 98 pinned fixtures under parity policy
       reports passed, failed, missing, and extra cases
```

Flow details:

1. Input loading is not part of `bml.ml`. The Stage 1 example parses the numeric `x1,x2,y` CSV in its own example layer with explicit `.Env`, `.Fs`, and `.Stdio` capabilities, validates rows, and converts them to f64 arrays. A synthetic workflow generates the same data in memory. First-party `csv` integration belongs to `bml.frame`.
2. `train_test_split` splits rows deterministically. Shuffling consumes an explicit RNG or injected draws; no global RNG is used.
3. `Pipeline` fits each stage on the training split only. `StandardScaler` stores training means and scales in the fitted pipeline. The estimator sees scaled training data and returns a fitted model with coefficients or weights plus intercept.
4. Prediction walks the fitted stages in order, reusing training statistics. Metrics compare predictions with targets using typed metric enums.
5. Persistence serializes the fitted pipeline into the canonical payload, wraps it with `bml.core.seal`, and lets the example write bytes to disk. Loading reverses the steps and rejects checksum or version failures.
6. The dev-only Python harness runs pinned scikit-learn, NumPy, and SciPy to generate fixtures with exact inputs and expected outputs. A dev generator turns fixture inputs into `packages/conformance/generated_cases.blood`; the compiled pure-Blood binary computes actual outputs, and `reference/judge.py` compares them. Python never runs inside the Blood workflow.

The Stage 1 slice is complete: `tools/stage1-e2e.sh` passes with 126 tests, 98/98 cassettes (77 Stage 1 + 21 numeric-core), and the standalone example binary. Broader estimator, dataframe, scientific, and deep learning coverage belongs to later stages.
