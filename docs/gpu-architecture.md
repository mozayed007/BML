# GPU architecture: Anomaly `pkg/gpu`, pure-Blood `bml.ptx`, and zero-fork NVPTX64

This document records what Anomaly (`anomalyco/blood`, upgraded to `v0.0.29` commit `e81cbcb1b714fe58b5f7105029795fb684385674` and inspected through `dev`) provides for GPU compute, how standalone pure-Blood `packages/ptx` (`bml.ptx`) compiles typed IR into verified PTX ISA 7.0 (including `sm_70` LLM kernels) and 8.7 modules with zero FFI and zero dependencies, how stock unforked `blood 0.0.29 --emit ir` compiles freestanding Blood functions to `sm_89` NVPTX64 PTX, how optional `packages/gpu` (`bml.gpu`) executes those kernels on CUDA hardware via `GpuComputeDriver` and zero-PCIe `GpuTensorBackend`, and the exact upstream gap spec for `anomalyco/blood`.

## 1. Status of GPU support in Blood (`v0.0.29` / `dev`)

| Component | Status (Verified) | Compute support | External backend extensibility |
| --- | --- | --- | --- |
| `pkg/gpu` (`Dep { name: "gpu", source: .Blood }`) | Pure-Blood, zero-FFI, `caps: []`, `@budget(max_heap_allocs: 0)` on core hot paths | `service Gpu` defines a full compute pass API (`create_compute_pipeline`, `begin_compute`, `dispatch`, `submit -> Fence`, `wait_fence`) and `Gpu.Sim` simulator | Blocked for native hardware: linear handle payloads (`priv issuer`, `priv raw`) are private to `namespace gpu` with no raw-handle bridge yet; `ShaderFormat` lists only `Wgsl`, `Msl`, `Spirv`, `Metallib`, `Dxil` (no `Ptx`) |
| `pkg/shader` | Pure-Blood fragment shader compiler (WGSL subset -> MSL 3.x + CPU interpreter) | Graphics/fragment only (`shader_vs` + `shader_fs`); no compute shaders, no PTX, no `f64` | N/A |
| `pkg/ui` native backends | Graphics UI renderers (`wgpu_linux.c`, `d3d12_win.c`, `metal_mac.m`) | UI rendering only; none implement `pkg/gpu`'s `service Gpu` | N/A |
| Blood compiler (`compiler/`) | Native CPU (LLVM) and WebAssembly codegen | No NVPTX, SPIR-V, or GPU kernel target exists yet | N/A |

Observed WSL2 host hardware and driver environment (`NVIDIA GeForce RTX 4070 Ti SUPER`, Ada Lovelace `sm_89`, `66` SMs, `264` 4th-gen Tensor Cores, `16,376 MiB` VRAM):
- `/usr/lib/wsl/lib/libcuda.so.1` (CUDA Driver API `13050`) is present and JIT-compiles both PTX ISA 7.0 (`sm_70`) and PTX ISA 8.7 (`sm_89`) modules at runtime via `dlopen`, requiring zero CUDA toolkit headers, zero `cuBLAS`/`CUTLASS`, and zero `-lcuda` static link dependencies.
- Theoretical ceilings on RTX 4070 Ti SUPER (`66` SMs, `2.61` to `2.64 GHz` boost): `~697 GFLOP/s` FP64 SIMT (`1/64` rate), `44.1` to `44.6 TFLOP/s` FP32 SIMT, `~88` to `89 TFLOP/s` `bf16` / `f16` (`f32` acc) Tensor Core, `~176` to `178 TFLOP/s` `f16` (`f16` acc) and `fp8` (`f32` acc) Tensor Core, and `~352` to `357 TFLOP/s` `fp8` (`f16` acc) Tensor Core. (4-bit `NVFP4` requires Blackwell `sm_100` / `sm_120` and is not supported on Ada `sm_89`.)
- Vulkan ICDs on this WSL2 host expose Mesa software/non-NVIDIA drivers only, and `reference/.venv-torch` ships CPU-only PyTorch (`2.16.0+cpu`, `torch.cuda.is_available() == False`).

## 2. Pure-Blood PTX compiler package (`packages/ptx`, `bml.ptx`)

Modeled after Anomaly's pure-Blood `pkg/shader`, `packages/ptx` is a 100% standalone package with **`caps: []`**, **`deps: []`**, and zero FFI (`7/7` unit tests passing, `0` `blood lint` findings). Default `bml.*` packages stay 100% pure Blood with `DT_NEEDED = [libc.so.6]`, and `bml.array.DType` remains `{ F32, F64 }`.

| File | Responsibility |
| --- | --- |
| `packages/ptx/types.blood` | `bml.ptx.Version` (`PTX_V7_0`, `PTX_V7_1`, `PTX_V8_0`, `PTX_V8_4`, `PTX_V8_7`), `bml.ptx.Arch` (`Sm70..Sm90`), `bml.ptx.Type`, `RegClass`, `StateSpace`, `MmaShape`, `MmaDType`, `MmaAccType`, `bml.ptx.Error`, and bit-exact software IEEE/OCP codecs (`f32_to_f16_bits`, `f16_bits_to_f32`, `f32_to_bf16_bits`, `bf16_bits_to_f32`, `f32_to_e4m3_bits`, `e4m3_bits_to_f32`, `f32_to_e5m2_bits`, `e5m2_bits_to_f32`) |
| `packages/ptx/ir.blood` | Typed PTX IR (`VReg`, `ParamDecl`, `SharedDecl`, `Inst` incl. `CvtPack2`, `CvtUnpackF16x2`, `LdMatrix`, `MmaSync`), `KernelIr`, `bml.ptx.Module`, `ModuleBuilder`, and `KernelBuilder` (with 1D `set_reqntid` and 3D `set_reqntid_3d`) |
| `packages/ptx/verify.blood` | `verify_module`: enforces `MAX_STATIC_SHARED_BYTES = 49,152`, power-of-two alignments, version/arch gates (incl. `PTX_V8_7` for FP8 `m16n8k32` with `f16` accumulation and `PTX_V8_4` for `f32` accumulation), label/param/shared resolution, and `LdMatrix`/`MmaSync` arity and register classes |
| `packages/ptx/emit.blood` | Deterministic `compile_module` text emitter (always runs `verify_module` first, guards `push_byte` with `< 128u8` proof) |
| `packages/ptx/kernels.blood` | Generates `build_sm70_small_f32_module()` (`19,445 B`, 2 kernels) and `build_sm89_tensor_module()` (`1,554,057 B`, 38 kernels: 10 cast/quantize/dequantize/row-bias utilities + 28 double-buffered `ldmatrix` + `mma.sync` Tensor Core GEMM & fused epilogue kernels) |
| `packages/ptx/llm_kernels.blood` | Generates `build_sm70_llm_ir` / `build_sm70_llm_module` (`9,211 B` PTX ISA 7.0, `0B` spills on Tesla T4 `sm_75`): `rmsnorm_f32`, `rope_f32` (NeoX half-split forward/inverse), `swiglu_f32`, and `dequant_gemv_q4_0_f32` (fused GGML Q4_0 block dequant + warp dot product) |
| `packages/ptx/blood_kernels.blood` | Four freestanding `@overflow(wrap)` safe-slice Blood kernels (`blood_nv_saxpy_f32`, `blood_nv_gelu_f32`, warp-cooperative `blood_nv_row_softmax_f32`, warp-cooperative `blood_nv_row_layernorm_f32`) with CPU-runnable intrinsic stubs (`nv_tid_x`, `nv_ctaid_x`, `nv_ntid_x`, `nv_nctaid_x`, `nv_warp_size`, `nv_shfl_down_f32`, `nv_shfl_idx_f32`, `nv_exp_f32`, `nv_rsqrt_f32`) |

Verified via `cuFuncGetAttribute` on RTX 4070 Ti SUPER: all 15 inspected `sm_70` / `sm_89` kernels have **`local = 0B`** (zero register spills), `48` to `128` registers, and `8,704 B` to `40,960 B` static shared memory.

### Generated kernel families

- **Small-grid `sm_70` `f32` SIMT (`build_sm70_small_f32_module`).** `matmul_f32_64x64` and `matmul_bias_relu_f32_64x64` use `.reqntid 16, 16, 1` (`256` threads, `4x4` per-thread register tile, `48` regs, `8,704 B` SMEM with transposed `sA` stride `68` and `sB` stride `68`). `bml.gpu.Session` dispatches these when `ceil(M / 128) * ceil(N / 128) < 66`.
- **Ada `sm_89` Tensor Core & conversion module (`build_sm89_tensor_module`, `.version 8.7`).**
  - Precision utilities: `cast_f32_to_f16`, `cast_f16_to_f32`, `cast_f32_to_bf16`, `cast_bf16_to_f32`, `quant_f32_to_e4m3`, `dequant_e4m3_to_f32`, `quant_f32_to_e5m2`, `dequant_e5m2_to_f32`, `add_row_bias_f16`, `add_row_bias_bf16`. Vectorized `cvt.rn[.satfinite].{f16x2,bf16x2,e4m3x2,e5m2x2}.f32` packing matches `bml.ptx` software codecs bit-for-bit across aligned and odd lengths.
  - `f16` and `bf16` Tensor Core GEMMs (`{64,128}x{64,128}x32`, `ldmatrix.m8n8.x4` + `.x2.trans`, `mma.sync.aligned.m16n8k16`): `f16` with `f32` and `f16` accumulators, `bf16` with `f32` accumulator, each with fused `bias_relu` variants.
  - `fp8` `e4m3` Tensor Core GEMMs (`{64,128}x{64,128}x64`, `ldmatrix.m8n8.x4` + `.x2`, `mma.sync.aligned.m16n8k32`): NN and NT layouts, `f32` and `f16` accumulators, fused NT `bias_relu` requantizing directly to `e4m3`, and fused NT `bias` outputting `f32` logits.
  - **FP8 + FP16 accumulation scaling note:** `mma.sync.m16n8k32...f16` accumulates unscaled `e4m3 * e4m3` products in `f16` (`max = 65,504`) before applying `alpha = a.scale * b.scale` in the epilogue. Full-range `absmax / 448` scaling overflows `f16` (`448 * 448 = 200,704 > 65,504`). Use `upload_fp8_e4m3_with_scale` with FP16-safe scaling (`absmax / 8` keeps dot products well under `65,504` up to `K = 4096`) when selecting `AccumMode.F16`.

### Zero-fork Blood-source to NVPTX64 pipeline (`tools/compile-blood-nvptx.py`)

`anomalyco/blood` does not need to be forked to compile Blood functions to PTX. Although `compiler/package.blood` (`trust: .Compiler`) cannot be imported as a library and stock `blood 0.0.25 --target nvptx64-nvidia-cuda` rejects native linking, stock `blood 0.0.25 --emit ir` exports LLVM IR shards for any pure-Blood package without unresolved `extern service` symbols.

1. `packages/ptx/blood_kernels.blood` defines four safe-slice (`[f32]`, `mut [f32]`), `@overflow(wrap)` kernels with zero `std.Unsafe` and zero FFI. Default `nv_*` placeholder functions (including `nv_warp_size() -> 1u32`, `nv_shfl_down_f32`, and `nv_shfl_idx_f32`) let the same source execute single-lane per row directly on CPU during `blood test`, while NVPTX64 runs 1 warp (32 coalesced lanes) per row with unrolled `shfl.sync.down.b32` / `shfl.sync.idx.b32` reductions and zero shared memory.
2. `tools/compile-blood-nvptx.py` (stdlib-only Python 3) invokes stock `blood 0.0.25 --emit ir` (32 LLVM IR shards), extracts the four Blood definitions, rewrites `nv_*` calls to LLVM NVVM intrinsics (`tid.x`, `ctaid.x`, `ntid.x`, `nctaid.x`, `i32 32`, `shfl.sync.down.f32`, `shfl.sync.idx.f32`, `ex2.approx.f`, `sqrt.rn.f`), lowers `@__blood_trap*` calls to `@llvm.trap()`, strips host `!prof` metadata references that collide with `!nvvm.annotations`, wraps each body in a `ptx_kernel` entry point, and runs `opt-18 -O3` followed by `llc-18 -mtriple=nvptx64-nvidia-cuda -mcpu=sm_89 -O3`.
3. The script validates the resulting `19,069 B` `sm_89` PTX via `cuModuleLoadDataEx` and `cuFuncGetAttribute` (all 4 kernels load cleanly with `local = 0B` spills: `18`, `22`, `37`, and `38` registers, `0B` SMEM, `maxT = 1024`) and writes `packages/gpu/blood_nvptx_gen.blood` (`20,434 B`, escaping literal `$` as `$$` for Blood strings, recording `BLOOD_NVPTX_SOURCE_SHA256 = 4ad76a335161390c295eb15c180e0c1684a1bfa6c0fd6bae6efa90a5e7fe8c92`). `bml.gpu.Session` launches `row_softmax_f32` and `row_layernorm_f32` with `rows * 32` threads (block size `256`, 8 warps per block).

## 3. Hybrid runtime and opt-in GPU autograd in `packages/gpu` (`bml.gpu`)

Optional `packages/gpu` combines Anomaly's official `pkg/gpu` primitives (`LeaseTracker`, `FrameRing`, `next_cap_pow2`, `CacheKey`, `LruIndex`, `Gpu.Sim`, `SimGpuTape`) with static PTX ISA 7.0 kernels (`packages/gpu/ptx.blood`, 20 kernels: `128x128x8` double-buffered `f32`, `32x32x16` `f64`, hoisted `.shared .f64` `f32_exact`, 2D-grid row-bias, vectorized elementwise, and `vec_relu_bwd_f32`) and on-demand modules compiled by `bml.ptx`.

- **Opt-in GPU autograd tape executor (`packages/gpu/autograd.blood`).** `bml.gpu.Autograd` records reverse-mode autograd tapes backed by resident `F32` `DeviceArray` buffers inside `bml.gpu.Session` (keeping `packages/torch` strictly pure Blood with `caps: []` and zero FFI). Supported ops: `param`, `input`, `add` (same-shape and `(1, cols)` row bias), `mul`, `matmul`, `linear` (`x @ W + b`), `relu`, `gelu`, `layer_norm`, `softmax_rows`, `mse`, `cross_entropy_logits`, `backward`, `sgd_step`, `adamw_step`, `zero_grad`, `clear_tape`, and `to_param_map` / `load_param_map` (`BMT2` CRC-32 sealed byte interop with `bml.torch.ParamMap`). When `libcuda.so.1` is absent (or via `bml.gpu.Autograd.new_cpu()`), `bml.gpu.Autograd.new()` falls back automatically to pure-Blood CPU execution so CPU-only CI passes every test. Every `DeviceArray` is released via `bml.gpu.Session.destroy` on `clear_tape` and `close` (`live_buffer_count() == 0` verified).

- **Wave P5 additions (`GpuComputeDriver`, `pkg/verify` aliasing proofs, and zero-PCIe GPU LoRA):**
  - `packages/gpu/device_driver.blood` introduces the internal `GpuComputeDriver` service (`CudaDriverAdapter` wrapping `CudaDriver`/`cuda_shim.c` and `SimDriverAdapter`) and verifies all 4 `bml.ptx` `sm_70` LLM kernels (`rmsnorm_f32`, `rope_f32`, `swiglu_f32`, `dequant_gemv_q4_0_f32`, `9,211` B PTX, `0B` spills on Tesla T4 `sm_75`) to `< 1e-5` parity vs exact CPU `f64`.
  - `packages/gpu/aliasing_verify_tests.blood` uses official `pkg/verify` (`Model<S, A>` + `Sut<S, A>`) to prove 3-slot `gpu.FrameRing` + `gpu.LeaseTracker` out-of-order fence completion and VRAM scratch-aliasing pool conformance (zero overlap, zero UAF, zero leaks) plus a negative planted premature-release overlap test with a shrunk replayable `bt1_` token.
  - `packages/gpu/lora_gpu_tests.blood` verifies `bml.llm.LoraAdapter` + `bml.llm.BackendRmsNorm` on both live Tesla T4 `GpuTensorBackend` and `BML_CUDA_DISABLE=1` CPU fallback (`pci_step_transfers() == 0`, monotonic CE loss drop `< 0.35 * first_loss`, bit-identical frozen base weights, `merge_into_base` parity, and `BMLR` CRC-32 round-trip).
  - Under `blood 0.0.29`, `packages/gpu` passes `42/42` unit tests and `packages/ptx` passes `7/7` unit tests in both live Tesla T4 GPU Run A and `BML_CUDA_DISABLE=1` CPU-fallback Run B.

- **16-byte `mod_key` kernel cache lookup.** `ensure_kernel_from_module` hashes the precomputed 16-byte BLAKE3 module digest (`mod_key.lo`, `mod_key.hi`) paired with `kernel_name` instead of re-hashing the `1.55 MB` `sm89_ptx` string on each launch, and materializes `ptx_bytes` only on LRU cache misses. This eliminated `~0.55 ms` of per-launch CPU hashing overhead.
- **Multi-precision `DeviceArray` and `bml.gpu.Session` API.** Adds `DeviceDType { F64, F32, F16, Bf16, Fp8E4m3, Fp8E5m2 }`, `AccumMode { F32, F16 }`, `alloc_device_zeros`, `upload_{f16,bf16,fp8_e4m3,fp8_e4m3_with_scale,fp8_e5m2,fp8_e5m2_with_scale}`, `download_{u16,u8,to_f32}`, `cast_into`, `matmul_tc_into`, `matmul_nt_tc_into`, `matmul_bias_relu_tc_into`, `matmul_nt_bias_relu_fp8_into`, and `matmul_nt_bias_fp8_into`.
- **Sealed FFI, linear VRAM ownership, and DMA safety.** All `CudaSys` bindings stay `priv fn`; `DeviceArray` is a `pub linear struct` fenced by `LeaseTracker` + `CUevent` inside `bml.gpu.Session.destroy`; concurrent sessions isolate physical `CUfunction` slots and reference-counted `CUmodule` entries; `FrameRing` allocates pinned memory before `grow_active` and falls back to synchronous `cuMemcpyHtoD_v2` above `16 MiB` (`STAGING_MAX_BYTES`).

### Verified throughput on RTX 4070 Ti SUPER (`artifacts/gpu-benchmarks-raw.json`, Blood `0.0.25`)

Measured with `warmup=5, samples=30` resident loops under `blood 0.0.25 (store vintage #e480e909)`, `100%` full-matrix exact `f64` verification (`full_matrix_verified: true`, including all `16,777,216` elements at `4096x4096`), strict `is_finite()` checks, and non-oracle static FP8 activation calibration (`seed_base + 101`, `1.05x` headroom):

| Kernel / Workload | Size | Resident median | Throughput | `rel_l2_err` vs exact `f64` |
| --- | --- | ---: | ---: | ---: |
| `matmul_f64` (`sm_70` `32x32x16`) | `2048x2048` | `35.757 ms` | `480.5 GFLOP/s` (`min 33.801 ms = 508.3 GF/s`) | `1.58e-15` |
| `matmul_f32_f64acc` (`sm_70` hoisted) | `2048x2048` | `38.901 ms` | `441.6 GFLOP/s` (`min 35.288 ms = 486.8 GF/s`) | `0.0` |
| `matmul_f32` (`sm_70` `128x128x8`) | `2048x2048` | `1.889 ms` | `9.10 TFLOP/s` (`min 0.650 ms = 26.44 TF/s`) | `8.10e-7` |
| `matmul_f32` (`sm_70` `128x128x8`) | `4096x4096` | `9.677 ms` | `14.20 TFLOP/s` (`min 5.403 ms = 25.44 TF/s`) | `1.15e-6` |
| `matmul_bf16_f32acc_128` (`sm_89` TC) | `4096x4096` | `2.360 ms` | `58.24 TFLOP/s` (`min 1.802 ms = 76.28 TF/s`) | `2.67e-3` |
| `matmul_f16_f32acc_128` (`sm_89` TC) | `4096x4096` | `2.645 ms` | `51.97 TFLOP/s` (`min 1.809 ms = 75.98 TF/s`) | `3.33e-4` |
| `matmul_f16_f16acc_128` (`sm_89` TC) | `4096x4096` | `1.490 ms` | `92.26 TFLOP/s` (`min 1.124 ms = 122.23 TF/s`) | `3.33e-3` |
| `matmul_nt_fp8_e4m3_f32acc_128` (`sm_89` TC) | `4096x4096` | `0.968 ms` | `142.00 TFLOP/s` (`min 0.912 ms = 150.76 TF/s`) | `3.61e-2` |
| `matmul_nt_fp8_e4m3_f16acc_128` (`sm_89` TC) | `4096x4096` | `0.680 ms` | `202.17 TFLOP/s` (`min 0.638 ms = 215.43 TF/s`) | `3.35e-2` |
| 3-layer MLP `fp8_e4m3_f16acc` (fused NT) | `2048x2048->2048->2048->64` | `0.234 ms` compute | `149.09 TFLOP/s` (`3,549.8x` vs CPU `f64`) | `4.79e-2` |
| `blood_nv_saxpy_f32` (Blood -> NVPTX64, L2) | `4,194,304` (`48 MiB`) | `0.069 ms` compute | `732.0 GB/s` (`6.1x` vs CPU `1T`) | `0.0` (bit-exact) |
| `blood_nv_saxpy_16m_f32` (Blood -> NVPTX64, DRAM) | `16,777,216` (`192 MiB`) | `0.347 ms` compute | `580.9 GB/s` (`86.4%` GDDR6X peak, `13.4x` vs CPU `1T`) | `0.0` (bit-exact) |
| `blood_nv_gelu_f32` (Blood -> NVPTX64) | `4,194,304` (`32 MiB`) | `0.051 ms` compute | `652.9 GB/s` / `816.1 GF/s` (`801.9x` vs CPU `1T`) | `2.33e-8` |
| `blood_nv_row_softmax_f32` (32-lane warp NVPTX64) | `4096x1024` (`32 / 80 MiB`) | `0.125 ms` compute | `269.1 GB/s` ideal / `672.8 GB/s` actual (`164.5x`) | `4.41e-7` |
| `blood_nv_row_layernorm_f32` (32-lane warp NVPTX64) | `4096x1024` (`32 / 64 MiB`) | `0.051 ms` compute | `657.6 GB/s` ideal / `1315.2 GB/s` actual (`68.7x`) | `2.52e-7` |

Upgrading `blood_nv_row_softmax_f32` and `blood_nv_row_layernorm_f32` from 1-thread/row to 32-lane warp-cooperative `shfl.sync` reductions (`rows * 32` threads, block size `256`, `0B` SMEM) accelerated `row_softmax_f32` by `5.2x` over the prior single-lane `0.646 ms` baseline (`269.1` vs `52.0 GB/s` ideal) and `row_layernorm_f32` by `9.5x` (`657.6` vs `69.5 GB/s` ideal). `blood_nv_saxpy_f32` (`48 MiB`) fits in the `48 MiB` L2 cache, so `blood_nv_saxpy_16m_f32` (`192 MiB`) isolates true GDDR6X DRAM throughput (`580.9 GB/s` vs `672.3 GB/s` peak = `86.4%`). Observed `nvidia-smi` during `gpu-benchmarks-raw.json`: driver `621.47`, `1740 MHz` SM, `5001 MHz` mem, `48.00 C`, `58.20 W`, `16376 MiB`.

### Local WSL2 GPU lockout and remote Google Colab workflow

To keep the local gaming PC idle by default while supporting remote GPU development, local WSL2 CUDA probing is disabled by default across `packages/gpu/cuda_shim.c`, `tools/compile-blood-nvptx.py`, and `tools/run-gpu-benchmarks.sh`:

- When `WSL_DISTRO_NAME` or `WSL_INTEROP` is set without `COLAB_RELEASE_TAG` / `COLAB_GPU`, `cuda_shim.c` skips `libcuda.so.1` and `/usr/lib/wsl/lib/libcuda.so.1` so `bml.gpu` falls back cleanly to pure-Blood CPU, `tools/compile-blood-nvptx.py` skips `cuModuleLoadDataEx`, and `tools/run-gpu-benchmarks.sh` exits with code `2`.
- Setting `BML_CUDA_DISABLE=1` (or `true`) forces CPU fallback on any host; setting `BML_ALLOW_LOCAL_CUDA=1` explicitly opts back into local WSL2 CUDA execution.
- Remote execution lives in [tools/bml_colab.ipynb](../tools/bml_colab.ipynb) (CPU runtime for full `check`, `test`, `lint`, `conformance`, and `examples`; GPU runtime for optional CUDA benchmarks).
- Remote Colab CPU-fallback verification (`2026-12-28`, isolated CPU Colab VM `Ubuntu 24.04.5 LTS`, `blood 0.0.25`, Clang `18.1.3`): `Verified:` `cc -std=c11 -O2 -Wall -Wextra -c packages/gpu/cuda_shim.c` compiles with zero warnings, `packages/ptx` + `packages/gpu` pass `23/23` tests on CPU fallback, and simulated WSL2 lockout (`WSL_DISTRO_NAME=Ubuntu`) and `BML_CUDA_DISABLE=1` pass `19/19` `bml.gpu` CPU-fallback tests and make `tools/run-gpu-benchmarks.sh` exit with code `2`. Live Colab CUDA GPU verification ran on `2026-12-29` (see below).

### Verified Colab GPU results (NVIDIA Tesla T4, `sm_75`)

Live Colab GPU verification ran on `2026-12-29` on an `Ubuntu 24.04.5 LTS` Colab GPU VM (`blood 0.0.25 (store vintage #e480e909)`, Clang `18.1.3`, LLD `18.1.3`, `Intel Xeon @ 2.00 GHz` 2-vCPU host). Colab `--gpu L4` returned HTTP `503 Service Unavailable`, so the session ran on `NVIDIA Tesla T4` (Turing `sm_75`, compute capability `7.5`, `40` SMs, `15,360 MiB` VRAM, driver `580.82.07`, CUDA Driver API `13000`).

- `Verified:` `BLOOD_NO_VERDICT_CACHE=1 blood --db /tmp/bml-ship-db test` passed all `496/496` workspace unit tests (`477` pure-Blood + `19` `bml.gpu`, `23/23` across `packages/ptx` + `packages/gpu`) with the live CUDA backend active (`COLAB_GPU=1`, `cuInit(0) == 0`, `probe_cuda()` reporting `Tesla T4`).
- `Verified:` `bash tools/run-gpu-benchmarks.sh` exited `0` (`51` result rows, `warmup=5, samples=30` resident loops, `full_matrix_verified: true`). Because `sm_75` is below compute capability `8.9`, the harness cleanly skipped `sm_89`-only Tensor Core (`f16`/`bf16`/`fp8`) and `blood_nvptx_gen.blood` sections while executing and verifying all `sm_70` `f32`, `f32_exact`, and `f64` GEMM and 3-layer MLP workloads. Observed `nvidia-smi` during the run: `Tesla T4`, driver `580.82.07`, `1590 MHz` SM, `5000 MHz` mem, `63 C`, `43.30 W`, `15360 MiB`.

| Kernel / Workload | Size | Resident median | Throughput | `rel_l2_err` vs exact `f64` |
| --- | --- | ---: | ---: | ---: |
| `matmul_f64` (`sm_70` `32x32x16`) | `2048x2048` | `69.658 ms` | `246.6 GFLOP/s` (`18.9x` vs CPU `1T`) | `1.58e-15` |
| `matmul_f32_f64acc` (`sm_70` hoisted) | `2048x2048` | `73.330 ms` | `234.3 GFLOP/s` (`18.2x` vs CPU `1T`) | `0.0` |
| `matmul_f32` (`sm_70` `128x128x8`) | `1024x1024` | `0.681 ms` | `3.15 TFLOP/s` (`258.0x` vs CPU `1T`) | `5.75e-7` |
| `matmul_f32` (`sm_70` `128x128x8`) | `2048x2048` | `6.297 ms` | `2.73 TFLOP/s` (`min 3.904 ms = 4.40 TF/s`, `210.3x`) | `8.10e-7` |
| `matmul_f32` (`sm_70` `128x128x8`) | `4096x4096` | `33.258 ms` | `4.13 TFLOP/s` (`min 32.685 ms = 4.20 TF/s`) | `1.15e-6` |
| 3-layer MLP `f32` (resident) | `256x512->512->256->10` | `0.121 ms` compute | `1.68 TFLOP/s` (`0.247 ms` e2e, `137.8x` vs CPU `1T`) | `2.70e-7` |
| 3-layer MLP `f32` (resident) | `2048x2048->2048->2048->64` | `8.564 ms` compute | `4.07 TFLOP/s` (`13.292 ms` e2e, `326.5x` vs CPU `1T`) | `8.88e-7` |
| 3-layer MLP `f64` (resident) | `2048x2048->2048->2048->64` | `142.714 ms` compute | `244.5 GFLOP/s` (`152.543 ms` e2e, `21.9x` vs CPU `1T`) | `1.58e-15` |

## 4. Upstream Anomaly gap spec (no fork required today)

Forking `anomalyco/blood` is not required for `nvptx64` kernel compilation because `tools/compile-blood-nvptx.py` compiles safe Blood source via stock `blood 0.0.29 --emit ir` + LLVM 18. Only the following narrow upstream additions remain tracked in `anomalyco/blood` (see also [upstream-anomaly-watch.md](upstream-anomaly-watch.md)):

1. **`pkg/gpu` raw-handle bridge and shimless native runtime (`#11931`).** Expose a capability-gated adapter inside `pkg/gpu` / shimless Metal/Vulkan `pkg/gpu_runtime` so external native backends like `bml.gpu`'s `GpuComputeDriver` can plug in cleanly while keeping linear handle payload fields private to ordinary callers.
2. **`ShaderFormat.Ptx` variant.** Extend `pub enum ShaderFormat` in `pkg/gpu/handles.blood` with `Ptx` (and optionally `Cubin` / `Fatbin`) so CUDA Driver API backends can implement `service Gpu` directly via `Gpu.compile_shader(.Ptx, ptx_bytes)`.
3. **Native compiler (`compiler/`) `--target nvptx64` backend (`#267`, `#11844`) and sub-32-bit float types.** Adding first-class `nvptx64-nvidia-cuda` kernel lowering plus built-in `f16` / `bf16` / `fp8` scalar types and NVVM intrinsic declarations would eliminate the external `opt-18` / `llc-18` IR rewrite script.
