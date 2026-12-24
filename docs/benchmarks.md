# Benchmarks

All timings in this document are engineering baselines measured in strict compliance with [benchmark-policy.md](benchmark-policy.md). Correctness was verified first via `bash tools/stage1-e2e.sh` (**362/362 unit tests**, **288/288 oracle conformance cassettes**). Pure-Blood CPU results and optional `bml.gpu` CUDA PTX results are reported separately; default `bml.*` builds never link or require CUDA or native libraries.

## Reproducibility record

- **Command**:
  ```sh
  cd BML
  bash tools/run-benchmarks.sh
  ```
  `tools/run-benchmarks.sh` stages an isolated ephemeral workspace in `/tmp/bml-bench-ws` (on WSL ext4 `/tmp`), builds `/tmp/bml-bench-ws/bml-bench` against `/tmp/bml-bench-db`, checks thread-count invariance across `BLOOD_THREADS` in `{1, 2, 4, 16}`, runs the timed suite, and writes the raw JSON record to `artifacts/benchmarks-raw.json`.
- **Revision**: working tree snapshot on `2026-12-24` (prior to initial git commit). File SHA-256 digests at measurement time:
  - `tools/run-benchmarks.sh`: `e48f2699e1a7837bc6449924077fdd83c7e60a8392696aeba12d3c50c29cc901`
  - `tools/stage1-e2e.sh`: `5f334171ec9fec3652a6eb0aaba55f0698f17fba33ae317ca0159e08f16baa68`
  - `packages/examples/data/linear.csv`: `a351f00ebb8f72aa282b679054020ca230a78636f5056e579cf8a6416553df70`
  - `artifacts/benchmarks-raw.json`: `0660c9a61821a19e9e44fe682baacadaf083004114b0fc18d8c1df328e8fb166`
- **Compiler and build**:
  - `blood 0.0.19 (#5e13f0cd, store vintage #c0ae8ad1)`
  - Build command: `BLOOD_NO_VERDICT_CACHE=1 blood --db /tmp/bml-bench-db build bml.bench.main --release --opt 3 -o /tmp/bml-bench-ws/bml-bench`
  - Target: `x86_64-unknown-linux-gnu` (release build with `--opt 3`; Blood's default integer overflow checks remain enabled).
- **Machine and OS**:
  - CPU: `AMD Ryzen 7 9800X3D 8-Core Processor` (1 socket, 8 physical cores, 16 logical threads; 384 KiB L1d, 256 KiB L1i, 8 MiB L2, 96 MiB L3; AVX2, FMA, AVX-512).
  - Memory: `30 GiB` WSL2 system RAM (`29 GiB` available) + `8.0 GiB` swap.
  - GPU (optional `bml.gpu` section only): `NVIDIA GeForce RTX 4070 Ti SUPER`, `16376 MiB` (`17,170,956,288` bytes) VRAM, NVIDIA driver `621.47`, CUDA Driver API `13050` (CUDA 13.5) loaded dynamically via `/usr/lib/wsl/lib/libcuda.so.1`.
  - OS & WSL: Ubuntu under WSL2 (`WSL 3.0.5.0`, kernel `Linux 6.18.58.1-microsoft-standard-WSL2 #1 SMP PREEMPT_DYNAMIC x86_64`, host Windows `10.0.26300.9974`). Compute benchmarks are pure in-memory after startup; binary executes from `/tmp/bml-bench-ws/bml-bench`.
- **Threads**:
  - Baseline tables below run with `BLOOD_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`.
  - Current pure-Blood algorithms execute sequentially on 1 CPU thread (`PoolTasks` is not invoked inside `bml.*` kernels).
- **Backends**:
  - `pure`: 100% pure Blood (`bml.array`, `bml.linalg`, `bml.ml`, `bml.torch`, `bml.audio`), zero FFI, zero C/BLAS libraries.
  - `bml.gpu (CUDA PTX)`: optional `packages/gpu` (`provide { bml.gpu.LiveCuda }`), `cuda_shim.c` compiled with `-std=c11 -O2 -Wall -Wextra -ldl`, runtime `dlopen`/`dlsym` against `libcuda.so.1` (zero `-lcuda` link dependency), PTX ISA 7.0 (`.target sm_70`) 16x16 tiled `matmul_f64` and `.f64`-accumulating `matmul_f32`.
- **Inputs**:
  - Dense matrices and vectors are generated deterministically in memory before warmup via `bml.core.SplitMix64.new(seed)` mapping `2 * u - 1` into `[-1, 1)` (with `+8.0` diagonal shift on `seed=601` `64x64` linear-algebra input to ensure well-conditioned non-singular solves). Exact seeds are listed per row.
  - Audio input (`16000` `f64` samples = 1.0 s at 16 kHz) is the deterministic two-tone signal `0.5 * sin(2*pi*440*t) + 0.25 * sin(2*pi*1000*t)`.
- **Procedure**:
  - Compilation and input generation occur outside the timed loop.
  - Each workload runs `warmup` unmeasured iterations (warming CPU caches and, for `bml.gpu`, initializing the cached `CUcontext` and JIT-compiled `CUmodule`), followed by `samples` measured iterations timed individually with `std.perf.now_ns()`.
  - Reported statistics: **median**, **p95**, **min**, and **max** latency in milliseconds (`ms`), plus IEEE-754 `u64` output checksum bits.
  - Allocations inside the timed region are included honestly (owned output `Array`/`Vector` allocations on CPU; fresh `Session` tape + forward + backward + `Sgd.step` for `bml.torch` training steps; full per-call host extraction, device allocation, H2D/D2H transfers, synchronization, and `cuMemFree` for `bml.gpu`).
- **Correctness**:
  - Verified by `288/288` conformance cassettes (`array/matmul_f64`, `array/matmul_f32`, `linalg/solve_3x3`, `linalg/svd_singular_values_3x2`, `linear/ridge_alpha0p1_intercept_true`, `torch/mlp_forward_backward`, `torch/conv2d_stride_pad_backward`, `audio/stft_center_true_and_false`, `audio/mfcc_and_dct_ortho`) and `8/8` `bml.gpu` unit tests.
  - Every `bml.gpu` benchmark compares its final GPU output matrix elementwise against the pure-Blood CPU reference matrix on the exact same `SplitMix64` inputs and records `max_abs_err`.

## Thread-count invariance

`tools/run-benchmarks.sh` executes `/tmp/bml-bench-ws/bml-bench --invariance-only` with `BLOOD_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, and `MKL_NUM_THREADS` set to `1`, `2`, `4`, and `16`:

| Thread setting (`BLOOD_THREADS`) | `128x128` `f64` `matmul` sum (IEEE-754 bits) | `128x8` `RandomForestClassifier` prediction sum (IEEE-754 bits) | Result |
| --- | --- | --- | --- |
| `1` | `4644667154903829188` | `4634274385308418048` | pass (reference) |
| `2` | `4644667154903829188` | `4634274385308418048` | bit-identical |
| `4` | `4644667154903829188` | `4634274385308418048` | bit-identical |
| `16` | `4644667154903829188` | `4634274385308418048` | bit-identical |

## Pure-Blood CPU baselines (`--release --opt 3`, `BLOOD_THREADS=1`)

All rows below run 100% pure Blood on 1 CPU thread (`AMD Ryzen 7 9800X3D`) with zero FFI or native BLAS libraries. Raw sample summaries live in `artifacts/benchmarks-raw.json`.

| Workload | Shape / config | Dtype | Seed | Warmup / Samples | Median (ms) | p95 (ms) | Min (ms) | Max (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `bml.array.matmul` | `128x128 @ 128x128` | `f64` | `101, 102` | `5 / 30` | `1.740` | `6.808` | `1.392` | `10.032` |
| `bml.array.matmul` | `128x128 @ 128x128` | `f32` | `103, 104` | `5 / 30` | `2.421` | `8.066` | `2.086` | `8.403` |
| `bml.array.matmul` | `256x256 @ 256x256` | `f64` | `201, 202` | `3 / 20` | `18.231` | `26.290` | `17.001` | `26.636` |
| `bml.array.matmul` | `256x256 @ 256x256` | `f32` | `203, 204` | `3 / 20` | `19.498` | `26.146` | `15.331` | `28.049` |
| `bml.array.matmul` | `512x512 @ 512x512` | `f64` | `501, 502` | `2 / 10` | `313.916` | `338.172` | `260.290` | `338.172` |
| `bml.array.matmul` | `512x512 @ 512x512` | `f32` | `503, 504` | `2 / 10` | `230.741` | `264.174` | `213.068` | `264.174` |
| `bml.linalg.solve` | `64x64` partial-pivot LU | `f64` | `601, 602` | `5 / 30` | `0.038` | `0.050` | `0.031` | `0.053` |
| `bml.linalg.qr` | `64x64` Householder QR | `f64` | `601` | `5 / 30` | `0.406` | `1.756` | `0.347` | `4.252` |
| `bml.linalg.svd` | `64x64` Jacobi reduced SVD | `f64` | `601` | `3 / 15` | `3.044` | `8.137` | `2.505` | `8.137` |
| `bml.ml.Ridge` (`fit` + `predict`) | `512x16` (`alpha=0.1`, intercept) | `f64` | `701, 702` | `5 / 30` | `0.127` | `1.244` | `0.107` | `2.336` |
| `bml.ml.RandomForestClassifier` (`fit` + `predict`) | `128x8` (`25` trees, `max_depth=6`) | `f64` | `801` (`seed=42`) | `2 / 15` | `2.491` | `10.313` | `2.318` | `10.313` |
| `bml.torch.Mlp` training step | `batch=64`, `16 -> 32 -> 1` (fwd + BCE + bwd + SGD) | `f64` | `901` (`seed=19`) | `5 / 30` | `0.147` | `0.387` | `0.126` | `0.637` |
| `bml.torch.Conv2d` training step | `4x3x16x16 -> 8`, `k=3,s=1,p=1` (fwd + ReLU + MSE + bwd + SGD) | `f64` | `951, 952` (`seed=17`) | `3 / 20` | `0.972` | `1.493` | `0.874` | `1.882` |
| `bml.audio.stft` | `16000` samples (1 s @ 16 kHz, `n_fft=512, hop=160, win=400`) | `f64` | harmonic | `3 / 20` | `0.916` | `7.943` | `0.833` | `10.013` |
| `bml.audio.mfcc` | `16000` samples (`13` MFCCs, `40` mels, `n_fft=512, hop=160`) | `f64` | harmonic | `3 / 20` | `1.895` | `8.967` | `1.544` | `9.134` |

Notes on pure-Blood CPU observations:
- `bml.array.matmul` uses a straightforward pure-Blood triple-nested loop with bounds/overflow safety and owned output allocation (`f32` widens elements to `f64` for inner-product accumulation before rounding back to `f32`, which explains why `128x128` and `256x256` `f32` cost slightly more than `f64` until `512x512` cache footprint favors 4-byte storage).
- `bml.torch` training step benchmarks construct a fresh `Session`, parameters, forward tape, `backward`, and `Sgd.step` on every repetition so initialization and tape allocation are included rather than hidden.

## Optional `bml.gpu` CUDA PTX vs Pure-Blood CPU (`NVIDIA GeForce RTX 4070 Ti SUPER`)

The table below compares pure-Blood single-thread CPU `Array.matmul` against optional `bml.gpu.matmul(..., .Cuda)` on the exact same `SplitMix64` input matrices (`--release --opt 3`). **This GPU path is optional and off by default.**

| Shape | Dtype | Seed | Pure-Blood CPU Median / p95 (ms) | `bml.gpu` CUDA PTX Median / p95 (ms) | `bml.gpu` Min / Max (ms) | `max_abs_err` vs CPU |
| --- | --- | --- | --- | --- | --- | --- |
| `256x256 @ 256x256` | `f64` | `201, 202` | `18.231 / 26.290` | `2.194 / 4.434` | `1.199 / 8.126` | `1.066e-14` |
| `256x256 @ 256x256` | `f32` | `203, 204` | `19.498 / 26.146` | `3.385 / 8.949` | `1.590 / 14.029` | `0.0` |
| `512x512 @ 512x512` | `f64` | `501, 502` | `313.916 / 338.172` | `15.031 / 60.309` | `8.535 / 60.309` | `2.132e-14` |
| `512x512 @ 512x512` | `f32` | `503, 504` | `230.741 / 264.174` | `11.982 / 22.590` | `6.139 / 22.590` | `0.0` |

### Exact timed boundary and overhead accounting for `bml.gpu`

Per `packages/gpu/gpu.blood` and `packages/gpu/cuda_shim.c`:
1. **Cached once during warmup**: `dlopen("/usr/lib/wsl/lib/libcuda.so.1")`, `cuInit(0)`, device discovery, primary `CUcontext` creation (`cuCtxCreate_v2`), and PTX module JIT compilation (`cuModuleLoadData`).
2. **Included inside EVERY timed `bml.gpu.matmul(..., .Cuda)` call**:
   - Host-side extraction (`a.to_f64_vec()` / `a.to_f32_vec()`, `b.to_f64_vec()` / `b.to_f32_vec()`) and zero-initialized host output buffer allocation,
   - `pthread_mutex_lock`, `cuCtxSetCurrent`, PTX byte comparison, and `cuModuleGetFunction`,
   - Three synchronous device allocations (`cuMemAlloc_v2` for `d_a`, `d_b`, and `d_out`),
   - Two synchronous PCIe host-to-device copies (`cuMemcpyHtoD_v2`),
   - Naive global-memory `16x16` grid-block PTX kernel launch (`cuLaunchKernel`) followed by full `cuCtxSynchronize`,
   - Synchronous device-to-host copy (`cuMemcpyDtoH_v2`), three `cuMemFree_v2` calls, and final `bml.array.Array` construction.

Because every call pays `cuMemAlloc_v2` + H2D/D2H PCIe transfers + `cuCtxSynchronize` + WSL2 WDDM driver round-trips (creating multi-millisecond p95 tail spikes under WSL2 GPU scheduling), `bml.gpu` is slower than pure-Blood CPU for tiny matrices (`< 128x128`) and achieves end-to-end call speedups once `O(N^3)` arithmetic dominates per-call driver/transfer overhead (`~5.8x-8.3x` median at `256x256` and `~19.3x-20.9x` median at `512x512` versus the unblocked single-thread pure-Blood loop). Resident device tensors and shared-memory/Tensor-Core tiling are future Stage 6+ optimizations.
