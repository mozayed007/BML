# Architecture

Blood AI is a pure Blood machine learning stack. The design starts from Blood's language model rather than porting Python library signatures. The pinned compiler is Blood 0.0.30 (`c28f09053cb2fdabfd3bd6ee6aa8222ad3614309`, `blood 0.0.30 (#b47e811c, store vintage #0a10e4f8)`), which is pre-1.0 and has no compatibility promise across compiler releases.

## Design constraints from Blood

- No operator overloading. Operations are named functions such as `bml.array.Array.matmul(a, b)` and `bml.array.Array.add(a, b)`.
- No imports. Names are fully qualified, for example `bml.array.Vector` and `bml.core.Error`.
- `let` is mutable by default. Parameters borrow unless declared `mut` or `move`.
- No implicit sharing and no garbage collector. Ownership and copies are explicit.
- Closures are second class and cannot be stored in fields. Pipelines, metrics, and optimizers therefore use closed enums and generics, not callback fields.
- Failures are explicit with `fails { ... }` and `?`. Typed errors are values, not exceptions.
- No central package registry. Dependencies use workspace paths or `source: .Blood` declarations pinned to `anomalyco/blood@v0.0.30` (`c28f09053cb2fdabfd3bd6ee6aa8222ad3614309`) in the tracked `package.lock` (26 locked entries: 13 zero-FFI `caps: []` default packages `blas`, `arrow`, `parquet`, `csv`, `gguf`, `image`, `flac`, `audio`, `bitmap`, `sketch`, `ffv1`, `lz4`, `snappy`; opt-in `gpu` for `bml.gpu`; opt-in `bsqlite` for `bml.sql`; the `http`, `html`, `schedule`, `tls`, `tls.io`, `jsonrpc`, `mcp`, `mcp.client`, `mcp.http`, and `mcp.stdio` stack for opt-in `bml.serve`; and test-only `verify`).
- Workspace members are declared in `workspace.blood` as `members: ["packages/*", "benchmarks/kaggle/blood", "benchmarks/micro"]` (22 workspace members total).

## Package layers

| Layer | Package | Responsibility | Allowed dependencies |
| --- | --- | --- | --- |
| Foundation | `bml.core` | Typed errors, explicit RNG, CRC-32, little-endian helpers, sealed binary envelope | Blood `std` only |
| Numeric | `bml.array` | Owned dense f32/f64 `Vector` and 2D `Array`, strided f64/f32/u8/bool/i64/complex `NdArray` views/broadcasting/axis reductions, `.npy`/`.npz` codecs, BLIS `6x8` `f64x4` and `6x16` `f32x8` SIMD FMA GEMM, `blas.Blas` service bridge (`SimdBlas`) | `bml.core`, official `blas` (`source: .Blood`) |
| Linear algebra | `bml.linalg` | Dense solvers, factorizations, norms, matrix functions | `bml.core`, `bml.array` |
| Scientific | `bml.sci` | Special functions, integration, optimization, interpolation, FFT, signal, statistics, sparse core | `bml.core`, `bml.array`, `bml.linalg` |
| Tabular | `bml.frame` | Typed columns, indexing, missing data, alignment, groupby, joins, reshape, windows, Arrow IPC, Parquet reader/writer, official CSV bridges | `bml.core`, `bml.array`, official `arrow`, `parquet`, `csv`, `snappy` (`source: .Blood`) |
| SQL (opt-in) | `bml.sql` | In-memory `:memory:` SQL bridge (`SELECT`, `WHERE`, `GROUP BY`, `HAVING`, `JOIN`, CTEs, window functions) over `bml.frame.DataFrame` | `bml.core`, `bml.frame`, official `bsqlite` (`source: .Blood`) |
| Statistical models | `bml.statsmodels` | OLS/WLS/GLS, GLM, GEE, MixedLM, discrete models, survival, time series, diagnostics and tests | `bml.core`, `bml.array`, `bml.linalg`, `bml.sci`, `bml.frame` |
| Classical ML | `bml.ml` | Estimators, preprocessing, pipelines, model selection, metrics, `DBSCAN`, `OneVsRest*`, text vectorizers (`CountVectorizer`, `Tfidf*`) | `bml.core`, `bml.array`, `bml.linalg`, `bml.sci` |
| Parallel CPU (opt-in) | `bml.parallel` | Deterministic `caps: [.Scheduler]` `std.tasks` parallel `matmul_par`, tree/ensemble `fit_par`, and bit-exact (`1T == 4T`) multicore `QuantLlamaModel` inference (`quant_matvec_par_into`, `quant_matmul_nt_par_into`, `quant_forward_prefill_par`, `quant_forward_step_par`, `quant_generate_tokens_par`) across all 11 GGUF formats (`10` tests incl. `pkg/verify` fiber-determinism proof) | `bml.core`, `bml.array`, `bml.ml`, `bml.llm` |
| OpenBLAS (opt-in) | `bml.openblas` | Runtime `dlopen("libopenblas.so.0")` BLAS provider (`DT_NEEDED = [libc.so.6]`) with automatic `SimdBlas` CPU fallback (`3` tests) | `bml.core`, `bml.array`, official `blas` (`source: .Blood`) |
| Deep learning | `bml.torch` | Tensors, explicit Session/Tape autograd, unified `TensorBackend`, layers, losses, optimizers, safetensors and GGUF v2/v3 tensor loader covering all 11 formats (`F32`/`F16`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q8_0`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_K` plus `F64`), sealed persistence (`84` tests) | `bml.core`, `bml.array`, `bml.linalg`, official `gguf` (`source: .Blood`) |
| Tokenization | `bml.tokenizer` | Byte-Level BPE, SentencePiece Unigram, HuggingFace `tokenizer.json`, GGUF vocabularies, and GGUF chat template auto-detection (`ChatMl`, `Llama3`, `Llama2`, `Gemma`, `RawRole`) with stop-token resolution (`13` tests) | `bml.core`, official `gguf` (`source: .Blood`) |
| LLM inference & LoRA | `bml.llm` | Dense `LlamaModel`, weight-only quantized `QuantLlamaModel` (all 11 GGUF formats with 4-row `f32x8` + `load_u64_le` `quant_matvec_rows_f32_into` and `QuantScratch`), `embed_tokens` pooling, `KvCache`, `TextGenerator` / `QuantTextGenerator`, UTF-8/stop-holdback `StreamedGeneration` / `generate_streamed`, `LoraAdapter` + capability-free `BMLR` `LoraWeightEntry` codec + `apply_lora_bytes` (`25` tests) | `bml.core`, `bml.array`, `bml.linalg`, `bml.torch`, `bml.tokenizer`, official `gguf` (`source: .Blood`) |
| Serving (opt-in) | `bml.serve` | Pure-Blood HTTP + MCP server (`DT_NEEDED = [libc.so.6]`): OpenAI endpoints (`/health`, `/v1/models`, `/v1/completions`, `/v1/chat/completions` with ChatML templating and SSE `"stream": true` via `pkg/http` `write_sse_event`, `/v1/embeddings`, `POST /v1/tokenize`), Streamable HTTP `/mcp` + stdio MCP (`bml_tokenize`, `bml_inspect_gguf`, `bml_llm_generate`, `bml_embed`), `--quant`, `--chat`, and `--lora <adapter.bmlr>` across HTTP/stdio/`--eval-gguf` (`6` tests) | `bml.core`, `bml.array`, `bml.torch`, `bml.tokenizer`, `bml.llm`, official `gguf`, `http`, `jsonrpc`, `mcp`, `mcp.http`, `mcp.stdio` (`source: .Blood`) |
| Modalities | `bml.vision`, `bml.audio` | Transforms, local dataset adapters, models (`ResNet`, `Transformer`, `ConformerEncoder`, `RnntModel`), PNG/JPEG/WebP/BMP/QOI/GIF/Lanczos + multi-stream RIFF AVI (`Mjpeg`/`RawRgb24` + PCM16 audio + `idx1` + OpenDML `AVIX`, `28` `bml.vision` tests), and FLAC + torchaudio-parity mu-law, ITU-T G.711 A-law/mu-law WAV (`0x0006`/`0x0007`), 4-bit IMA-ADPCM WAV (`0x0011`), RFC 3533 Ogg CRC-32, RFC 9639 Ogg-FLAC, and RFC 7845 Ogg-Opus inspector (`28` `bml.audio` tests) | `bml.core`, `bml.array`, `bml.torch`, official `image` / `flac` / `audio` (`source: .Blood`) |
| PTX compiler | `bml.ptx` | Standalone pure-Blood (`caps: []`, `deps: []`, zero FFI) typed PTX IR, verifier, emitter, `f16`/`bf16`/`fp8` codecs, `sm_70` training/CNN/SDPA and `25`-kernel all-11-GGUF-format LLM modules (`0B` spills), `sm_80`/`sm_89` Tensor Core GEMM + FlashAttention-2 (`flash_sdpa_f16_tc_fwd_f32`, `flash_sdpa_bf16_tc_fwd_f32`), CPU-runnable NVPTX64 kernels (`11` tests) | Blood `std` only |
| GPU (opt-in) | `bml.gpu` | Optional runtime `dlopen("libcuda.so.1")` CUDA PTX / `sm_80`/`sm_89` Tensor Core + FlashAttention-2 (`bml_cuda_launch_sdpa_fwd_tiled` with `sm_70` fallback) + zero-fork Blood->NVPTX64 backend, zero-PCIe `Autograd`/`GpuTensorBackend`, and VRAM-resident `bml.gpu.LlamaModel` / `bml.gpu.TextGenerator` across all 11 GGUF formats with `0` `F32` host expansion, `embed_tokens`, `embed_text`, `generate_with_options`, and automatic CPU fallback (`57` tests) | `bml.core`, `bml.array`, `bml.ptx`, `bml.torch`, `bml.llm`, `bml.tokenizer`, official `gpu` (`source: .Blood`) |
| Verification | `bml.conformance` | Cassette replay and result comparators | Tested packages, as a dev and test layer |
| Examples & benchmarks | `packages/examples`, `benchmarks/micro`, `benchmarks/kaggle/blood` | Runnable end-to-end workflows and reproducible micro/Kaggle benchmark harnesses | Public packages plus first-party I/O with explicit capabilities |

Dependency flow:

```text
bml.core
  -> bml.array
       -> bml.linalg -> bml.sci
       -> bml.frame -. opt-in .-> bml.sql (official bsqlite)
       -. opt-in .-> bml.openblas (dlopen libopenblas)
  -> bml.tokenizer (official gguf)
bml.linalg + bml.sci + bml.frame -> bml.statsmodels
bml.core + bml.array + bml.linalg + bml.sci -> bml.ml
bml.core + bml.array + bml.ml + bml.llm -. opt-in .-> bml.parallel (caps: [.Scheduler])
bml.core + bml.array + bml.linalg -> bml.torch -> bml.vision, bml.audio
bml.torch + bml.tokenizer -> bml.llm -. opt-in .-> bml.serve (official http + mcp)
bml.ptx (standalone, Blood std only)
bml.core + bml.array + bml.ptx + bml.torch + bml.llm + bml.tokenizer + official gpu -. opt-in .-> bml.gpu
bml.conformance -> tested packages (dev/test only)
packages/examples, benchmarks/* -> public packages + first-party I/O (explicit caps)
reference/ (Python, dev only) -> pinned oracle packages, never runtime
```

Rules:

- Dependencies point downward only. There are no cycles between packages.
- Numerical packages declare `caps: []`. They do not read files, use clocks, spawn processes, or touch the network.
- Official `.Blood` packages from `anomalyco/blood@v0.0.30` (`c28f09053cb2fdabfd3bd6ee6aa8222ad3614309`) are pinned in `package.lock` (26 locked entries): 13 zero-FFI `caps: []` default dependencies (`blas`, `arrow`, `parquet`, `csv`, `gguf`, `image`, `flac`, `audio`, `bitmap`, `sketch`, `ffv1`, `lz4`, `snappy`), opt-in `gpu` in `bml.gpu`, opt-in `bsqlite` in `bml.sql`, the `http`/`html`/`schedule`/`tls`/`tls.io`/`jsonrpc`/`mcp`/`mcp.client`/`mcp.http`/`mcp.stdio` stack in opt-in `bml.serve`, and test-only `verify`. FFI/scheduler packages (`blas.cblas`, `kmeans`) stay outside default `bml.*` dependencies.
- `Array.matmul` and `Array.matvec` execute pure-Blood BLIS-style `6x8` `f64x4` SIMD FMA kernels (`packages/array/kernels.blood`, with zero-alloc streaming `f32 -> f64` panel packing for `f32`). `bml.array` also exposes `matmul_blas`, `matvec_blas`, `dot_blas`, and `pub layer SimdBlas: blas.Blas` so `needs { blas.Blas }` callers can run `SimdBlas`, `blas.Ref`, or external `blas.cblas.Live` without adding `-lopenblas` to BML.
- File, stdin/stdout, and environment effects live only at the edges (`bml.examples`, `bml.conformance`, tests) with explicit capabilities.
- `reference/` is a dev-only Python harness. It is never imported, linked, or invoked by Blood packages at runtime.

## Blood-specific designs

### Owned dense arrays first

`bml.array` stores data in owned contiguous row-major storage. `Vector` is a one-dimensional f32 or f64 buffer and `Array` is a dense two-dimensional row-major matrix backed by an owned `Vec<f32>` or `Vec<f64>` selected by a closed dtype enum.

- Constructors copy values into owned storage.
- Operations return owned outputs or mutate through an explicit `mut` parameter.
- `slice_rows`, `slice_cols`, `transpose`, and row or column extraction allocate copies. There are no strides, views, or aliasing in the first implementation.
- Shapes are checked with overflow-safe arithmetic. Failures use typed variants such as `InvalidShape`, `ShapeMismatch`, `DimensionMismatch`, `BroadcastMismatch`, and `IndexOutOfBounds`.

Consequences: predictable memory, simple ownership, and contiguous buffers that are easy to seal or pass to optional native backends. The cost is extra copying on owned `Array`/`Vector` transforms. On top of those owned types, `packages/array/ndarray.blood` now provides arbitrary-rank strided f64 `NdArray` views (`slice`, `slice_axis`, `permute`, `transpose`, N-D broadcasting, and arbitrary-axis reductions), and `Array`/`Vector` expose borrowed `as_f64_slice`/`as_f32_slice` accessors without changing owned value semantics.

### Explicit Session and Tape for autograd

Autograd does not live in tensors as hidden global state. Forward operations are tape-free by default, so inference allocates no graph.

For training, `bml.torch` uses an explicit `Session` that owns a `Tape`:

- The session records operation nodes and saved tensors for differentiable forward operations.
- Backward walks the tape in reverse. Gradient accumulation, zeroing, and optimizer steps are separate explicit calls.
- Nodes identify operations through closed enums or generic operation types. They do not store closures, which cannot live in Blood struct fields.
- The tape owns or explicitly copies saved tensors; there is no implicit sharing or garbage collector. `Session` recycles buffers across resets, and `compact_tape`/`clear_tape` or dropping the session releases tape storage.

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

The payload is a versioned binary model document, not Python pickle or any executable format. Across the stack, ten sealed payload schemas sit inside `BML1`: `BMML`, `BMS4`, `BMW3` (`bml.ml`), `BMDF` (`bml.frame`), `BMSM` (`bml.statsmodels`), `BMTP`, `BMT2` (`bml.torch`), `BMLR` (`bml.llm` LoRA adapters), `BMV1` (`bml.vision`), and `BMA1` (`bml.audio`). Each payload contains:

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

### Optional native acceleration

The pure Blood path is the default and the reference for correctness (`DT_NEEDED = [libc.so.6]`). Optional CUDA acceleration lives in `packages/gpu` (`bml.gpu`) using runtime `dlopen("libcuda.so.1")` combined with pure-Blood `bml.ptx` (`PTX ISA 7.0`, `7.1`, and `8.7` Tensor Core GEMM, `sm_80`/`sm_89` Tensor Core FlashAttention-2, and `25`-kernel `sm_70` all-11-GGUF-format LLM modules), zero-fork Blood-source NVPTX64 kernels, zero-PCIe `Autograd` / `GpuTensorBackend`, and VRAM-resident `bml.gpu.LlamaModel` / `bml.gpu.TextGenerator` quantized LLM inference with automatic pure-Blood CPU fallback; see [gpu-architecture.md](gpu-architecture.md). Optional runtime OpenBLAS acceleration lives in `packages/openblas` (`bml.openblas`) via `dlopen("libopenblas.so.0")` with automatic `SimdBlas` CPU fallback, and optional deterministic multicore `std.tasks` helpers (`matmul_par`, `fit_par`, and bit-exact `QuantLlamaModel` inference) live in `packages/parallel` (`bml.parallel`, `caps: [.Scheduler]`). No C or Python runtime becomes a dependency of the default build.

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
       (centered Householder QR/SVD, Cholesky, and damped Newton solvers in bml.ml)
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

The initial Stage 1 slice completed with 126 tests and 98/98 cassettes (`77` Stage 1 + `21` initial numeric-core). The full workspace now passes **756/756 unit tests** (`674` default pure-Blood across `bml.core` `4`, `bml.array` `41`, `bml.linalg` `53`, `bml.sci` `75`, `bml.frame` `46`, `bml.statsmodels` `66`, `bml.ml` `178`, `bml.torch` `84`, `bml.tokenizer` `13`, `bml.llm` `25`, `bml.vision` `28`, `bml.audio` `28`, `bml.ptx` `11`, `bml.examples` `19`, `bml.micro` `3`; plus `82` opt-in across `bml.gpu` `57`, `bml.sql` `6`, `bml.parallel` `10`, `bml.openblas` `3`, and `bml.serve` `6`) across **22 workspace members** (`0` lint findings) and **444/444 conformance cassettes** across 15 modules under Blood `0.0.30` via `tools/stage1-e2e.sh`, alongside the standalone `bml.examples` and `bml-serve` binaries.
