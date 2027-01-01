# GPU architecture: Anomaly `pkg/gpu`, pure-Blood `bml.ptx`, and zero-fork NVPTX64

This document records what Anomaly (`anomalyco/blood`, pinned at `v0.0.30` commit `c28f09053cb2fdabfd3bd6ee6aa8222ad3614309`, `blood 0.0.30 (#b47e811c, store vintage #0a10e4f8)`, and inspected through `dev`) provides for GPU compute, how standalone pure-Blood `packages/ptx` (`bml.ptx`) compiles typed IR into verified PTX ISA 7.0 (`sm_70`), PTX ISA 7.1 (`sm_80`), and PTX ISA 8.7 (`sm_89`) modules with zero FFI and zero dependencies, how stock unforked `blood 0.0.30 --emit ir` compiles six freestanding Blood functions to portable `sm_70` NVPTX64 PTX, how optional `packages/gpu` (`bml.gpu`) executes those kernels on CUDA hardware via `GpuComputeDriver`, `Autograd`, zero-PCIe `GpuTensorBackend`, and VRAM-resident `bml.gpu.LlamaModel` / `bml.gpu.TextGenerator` quantized LLM inference, and the remaining upstream gap spec for `anomalyco/blood`.

## 1. Status of GPU support in Blood (`v0.0.30` / `dev`)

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
| `packages/ptx/verify.blood` | Exhaustive `verify_module` with zero wildcard catch-all: enforces `MAX_STATIC_SHARED_BYTES = 49,152`, power-of-two alignments, VReg bounds (`r.id < k.n_<cls>`), `BarSync` (`id <= 15`), `AtomGlobalAdd` (`.f32`/`.u32`/`.u64`), exact NVIDIA PTX ISA version/arch gates (`cvt.f32.bf16` and `cvt.rn.f16x2.f32` gated to `sm_89+` / `PTX_V8_0`, `cvt.rn.bf16[.x2].f32` gated to `sm_80+` / `PTX_V7_0`, FP8 `m16n8k32` gated to `sm_89+` / `PTX_V8_4` or `PTX_V8_7`), label/param/shared resolution, and `LdMatrix`/`MmaSync` arity and register classes (19 negative checks in `ptx_tests.blood`) |
| `packages/ptx/emit.blood` | Deterministic `compile_module` text emitter (always runs `verify_module` first, guards `push_byte` with `< 128u8` proof) |
| `packages/ptx/kernels.blood` | Multi-arch module generators: `build_sm70_small_f32_module()` (`sm_70` PTX 7.0, 2 kernels), `build_sm70_f16_cast_module()` (`sm_70` PTX 7.0, 3 portable `f16` cast/bias kernels), `build_sm80_tensor_module()` (`sm_80` PTX 7.1, 3 `bf16` cast/bias kernels using bit-exact `{0, bf16}` widening plus 32 `f16`/`bf16` `mma.sync.m16n8k16` GEMMs including 12 `.f32`-output NN/NT/TN kernels for mixed-precision autograd), and `build_sm89_tensor_module()` (`sm_89` PTX 8.7, adding `fp8 e4m3`/`e5m2` quantize/dequantize and Tensor Core GEMMs) |
| `packages/ptx/training_kernels.blood` | Generates `build_sm70_training_module()` (`sm_70` PTX 7.0): full training, CNN, BatchNorm2d, MaxPool2d, Embedding, Philox dropout, causal/non-causal SDPA, AdamW/SGD, and fused `row_rmsnorm_fwd_f32` / `row_rmsnorm_bwd_f32` kernels |
| `packages/ptx/llm_kernels.blood` | Generates `build_sm70_llm_ir` / `build_sm70_llm_module` (9 `sm_70` PTX ISA 7.0 kernels, `0B` local memory spills on Tesla T4 `sm_75` and NVIDIA L4 `sm_89`): `rmsnorm_f32`, `rope_f32` (NeoX half-split forward/inverse), `rope_interleaved_f32` (interleaved even/odd pair forward/inverse), `swiglu_f32`, `dequant_gemv_q4_0_f32` (fused GGML `Q4_0` block dequant + warp dot product), `dequant_gemv_q8_0_f32` (fused GGML `Q8_0` block dequant + warp dot product), `dequant_q8_0_to_f32` (1D grid-stride `Q8_0` dequant to `f32`), `dequant_q4_0_to_f32` (1D grid-stride `Q4_0` dequant to `f32`), and `gqa_decode_attn_f32` (warp-per-head grouped-query decode attention with online softmax) |
| `packages/ptx/blood_kernels.blood` | Six freestanding `@overflow(wrap)` safe-slice Blood kernels (`blood_nv_saxpy_f32`, `blood_nv_gelu_f32`, `blood_nv_silu_f32`, warp-cooperative `blood_nv_row_softmax_f32`, warp-cooperative `blood_nv_row_layernorm_f32`, warp-cooperative `blood_nv_row_rmsnorm_f32`) with CPU-runnable intrinsic stubs (`nv_tid_x`, `nv_ctaid_x`, `nv_ntid_x`, `nv_nctaid_x`, `nv_warp_size`, `nv_shfl_down_f32`, `nv_shfl_idx_f32`, `nv_exp_f32`, `nv_rsqrt_f32`) |

Verified via `cuFuncGetAttribute` on RTX 4070 Ti SUPER: all 15 inspected `sm_70` / `sm_89` kernels have **`local = 0B`** (zero register spills), `48` to `128` registers, and `8,704 B` to `40,960 B` static shared memory.

### Generated kernel families

- **Small-grid `sm_70` `f32` SIMT (`build_sm70_small_f32_module`).** `matmul_f32_64x64` and `matmul_bias_relu_f32_64x64` use `.reqntid 16, 16, 1` (`256` threads, `4x4` per-thread register tile, `48` regs, `8,704 B` SMEM with transposed `sA` stride `68` and `sB` stride `68`). `bml.gpu.Session` dispatches these when `ceil(M / 128) * ceil(N / 128) < 66`.
- **Ada `sm_89` Tensor Core & conversion module (`build_sm89_tensor_module`, `.version 8.7`).**
  - Precision utilities: `cast_f32_to_f16`, `cast_f16_to_f32`, `cast_f32_to_bf16`, `cast_bf16_to_f32`, `quant_f32_to_e4m3`, `dequant_e4m3_to_f32`, `quant_f32_to_e5m2`, `dequant_e5m2_to_f32`, `add_row_bias_f16`, `add_row_bias_bf16`. Vectorized `cvt.rn[.satfinite].{f16x2,bf16x2,e4m3x2,e5m2x2}.f32` packing matches `bml.ptx` software codecs bit-for-bit across aligned and odd lengths.
  - `f16` and `bf16` Tensor Core GEMMs (`{64,128}x{64,128}x32`, `ldmatrix.m8n8.x4` + `.x2.trans`, `mma.sync.aligned.m16n8k16`): `f16` with `f32` and `f16` accumulators, `bf16` with `f32` accumulator, each with fused `bias_relu` variants.
  - `fp8` `e4m3` Tensor Core GEMMs (`{64,128}x{64,128}x64`, `ldmatrix.m8n8.x4` + `.x2`, `mma.sync.aligned.m16n8k32`): NN and NT layouts, `f32` and `f16` accumulators, fused NT `bias_relu` requantizing directly to `e4m3`, and fused NT `bias` outputting `f32` logits.
  - **FP8 + FP16 accumulation scaling note:** `mma.sync.m16n8k32...f16` accumulates unscaled `e4m3 * e4m3` products in `f16` (`max = 65,504`) before applying `alpha = a.scale * b.scale` in the epilogue. Full-range `absmax / 448` scaling overflows `f16` (`448 * 448 = 200,704 > 65,504`). Use `upload_fp8_e4m3_with_scale` with FP16-safe scaling (`absmax / 8` keeps dot products well under `65,504` up to `K = 4096`) when selecting `AccumMode.F16`.

### Zero-fork Blood-source to `sm_70` NVPTX64 pipeline (`tools/compile-blood-nvptx.py`)

`anomalyco/blood` does not need to be forked to compile freestanding Blood kernels to portable `sm_70` PTX. Although `compiler/package.blood` (`trust: .Compiler`) cannot be imported as a library and upstream PR `#11844` (`feat/nvptx64-kernels`: `@kernel`, `@device`, `@ptx`, `--gpu-arch` restricted to `sm_89+`, `--emit=ptx|cubin`, `@budget(max_regs, max_spills, max_stack)`, and `std.gpu`) is still open, stock `blood 0.0.30 --emit ir` exports LLVM IR shards for any pure-Blood package without unresolved `extern service` symbols.

1. `packages/ptx/blood_kernels.blood` defines six safe-slice (`[f32]`, `mut [f32]`), `@overflow(wrap)` kernels with zero `std.Unsafe` and zero FFI: `blood_nv_saxpy_f32`, `blood_nv_gelu_f32`, `blood_nv_silu_f32`, `blood_nv_row_softmax_f32`, `blood_nv_row_layernorm_f32`, and `blood_nv_row_rmsnorm_f32`. Default `nv_*` placeholder functions let the same source execute single-lane per row directly on CPU during `blood test`, while NVPTX64 runs 1 warp of 32 coalesced lanes per row with unrolled `shfl.sync.down.b32` and `shfl.sync.idx.b32` reductions and zero shared memory.
2. `tools/compile-blood-nvptx.py` (stdlib-only Python 3, default `--arch sm_70`) invokes stock `blood 0.0.30 --emit ir` (32 LLVM IR shards), extracts the six Blood definitions, rewrites `nv_*` calls to LLVM NVVM intrinsics (`tid.x`, `ctaid.x`, `ntid.x`, `nctaid.x`, `i32 32`, `shfl.sync.down.f32`, `shfl.sync.idx.f32`, `ex2.approx.f`, `sqrt.rn.f`), lowers `@__blood_trap*` calls to `@llvm.trap()`, strips host `!prof` metadata references that collide with `!nvvm.annotations`, wraps each body in a `ptx_kernel` entry point, and runs `opt-18 -O3` followed by `llc-18 -mtriple=nvptx64-nvidia-cuda -mcpu=sm_70 -O3`.
3. The script validates the resulting `27,608 B` `sm_70` PTX via `cuModuleLoadDataEx` and `cuFuncGetAttribute`, enforcing a hard `local == 0B` zero-spill gate across all six kernels (`18`, `22`, `22`, `37`, `38`, and `37` registers, `0B` local, `0B` SMEM, `maxT = 1024`), and writes `packages/gpu/blood_nvptx_gen.blood` (`29,396 B`, escaping literal `$` as `$$`, recording `BLOOD_NVPTX_SOURCE_SHA256 = 02cf32a63d663dc24f5ad5b30800c3f707f6e04addb85ac82e3c21fe3f7da4a4`). `bml.gpu.Session` dispatches all six kernels on any `sm_70+` GPU, launching `row_softmax_f32`, `row_layernorm_f32`, and `row_rmsnorm_f32` with `rows * 32` threads at block size `256` (8 warps per block).

## 3. Hybrid runtime and opt-in GPU autograd in `packages/gpu` (`bml.gpu`)

Optional `packages/gpu` combines Anomaly's official `pkg/gpu` primitives (`LeaseTracker`, `FrameRing`, `next_cap_pow2`, `CacheKey`, `LruIndex`, `Gpu.Sim`, `SimGpuTape`) with static PTX ISA 7.0 kernels (`packages/gpu/ptx.blood`, 20 kernels: `128x128x8` double-buffered `f32`, `32x32x16` `f64`, hoisted `.shared .f64` `f32_exact`, 2D-grid row-bias, vectorized elementwise, and `vec_relu_bwd_f32`) and on-demand modules compiled by `bml.ptx`.

- **Opt-in GPU autograd tape executor (`packages/gpu/autograd.blood`).** `bml.gpu.Autograd` records reverse-mode autograd tapes backed by resident `F32` `DeviceArray` buffers inside `bml.gpu.Session` (keeping `packages/torch` strictly pure Blood with `caps: []` and zero FFI). Supported ops: `param`, `input`, `add` (same-shape and `(1, cols)` row bias), `mul`, `matmul`, `linear` (`x @ W + b`), `relu`, `gelu`, `layer_norm`, `softmax_rows`, `mse`, `cross_entropy_logits`, `backward`, `sgd_step`, `adamw_step`, `zero_grad`, `clear_tape`, and `to_param_map` / `load_param_map` (`BMT2` CRC-32 sealed byte interop with `bml.torch.ParamMap`). When `libcuda.so.1` is absent (or via `bml.gpu.Autograd.new_cpu()`), `bml.gpu.Autograd.new()` falls back automatically to pure-Blood CPU execution so CPU-only CI passes every test. Every `DeviceArray` is released via `bml.gpu.Session.destroy` on `clear_tape` and `close` (`live_buffer_count() == 0` verified).

- **Wave P5 additions (`GpuComputeDriver`, `pkg/verify` aliasing proofs, and zero-PCIe GPU LoRA):**
  - `packages/gpu/device_driver.blood` introduces the internal `GpuComputeDriver` service (`CudaDriverAdapter` wrapping `CudaDriver`/`cuda_shim.c` and `SimDriverAdapter`), and `packages/gpu/device_driver_tests.blood` verifies all 9 `bml.ptx` `sm_70` LLM kernels (`rmsnorm_f32`, `rope_f32`, `rope_interleaved_f32`, `swiglu_f32`, `dequant_gemv_q4_0_f32`, `dequant_gemv_q8_0_f32`, `dequant_q8_0_to_f32`, `dequant_q4_0_to_f32`, `gqa_decode_attn_f32`, `0B` spills on Tesla T4 `sm_75`) to `< 1e-5` parity vs exact CPU `f64`.
  - `packages/gpu/aliasing_verify_tests.blood` uses official `pkg/verify` (`Model<S, A>` + `Sut<S, A>`) to prove 3-slot `gpu.FrameRing` + `gpu.LeaseTracker` out-of-order fence completion and VRAM scratch-aliasing pool conformance (zero overlap, zero UAF, zero leaks) plus a negative planted premature-release overlap test with a shrunk replayable `bt1_` token.
  - `packages/gpu/lora_gpu_tests.blood` verifies `bml.llm.LoraAdapter` + `bml.llm.BackendRmsNorm` on both live Tesla T4 `GpuTensorBackend` and `BML_CUDA_DISABLE=1` CPU fallback (`pci_step_transfers() == 0`, monotonic CE loss drop `< 0.35 * first_loss`, bit-identical frozen base weights, `merge_into_base` parity, and `BMLR` CRC-32 round-trip).
- **2027-01-01 GPU/PTX hardening wave (`sm_70`/`sm_80`/`sm_89` multi-arch, TC mixed precision, and fused `rms_norm`):**
  - `bml.gpu.Session` caches `sm70_f16_ptx` and `sm80_tc_ptx` separately from `sm89_ptx`, routing `f16` casts and all 6 NVPTX64 kernels to `sm_70+`, `bf16` casts and `f16`/`bf16` Tensor Core GEMMs (NN/NT/TN, native and `.f32`-output) to `sm_80+`, and `fp8 e4m3`/`e5m2` to `sm_89+`.
  - `bml.gpu.Autograd` and `GpuTensorBackend` execute `matmul` and `linear` forward and backward through `sm_80+` `.f32`-output Tensor Core kernels when `PrecisionMode` is `Fp16` or `Bf16` (`uses_tensor_cores() == true`), bypassing software precision rounding on `matmul`/`linear` while keeping `pci_step_transfers() == 0`.
  - Native single-node `TensorBackend.rms_norm`, `Autograd.rms_norm`, and `bml.llm.BackendRmsNorm` dispatch directly to `blood_nv_row_rmsnorm_f32` forward and `row_rmsnorm_bwd_f32` backward on CUDA `sm_70+`, replacing the previous 6-node `[x, -x]` `layer_norm` workaround.
  - Direct 3D `[B, T, D]` forward and backward support covers `add`, `mul`, `matmul`, `linear`, `layer_norm`, `layer_norm_affine`, `rms_norm`, and `softmax_rows` across both `Autograd` and `CpuTensorBackend`.
  - Hardened four edge cases: `truncate_tape` frees non-param nodes created before late parameter registrations and marks them dead (`is_dead`), float ops reject `.Indices` nodes, `max_pool2d` and `batch_norm2d_train` validate padding and spatial count (`N * H * W >= 2`) before launch, and `cuda_shim.c` chunks SDPA launches across `bh > 65535` instead of failing.
- **Wave P6 VRAM-resident quantized LLM inference (`packages/gpu/llm_engine.blood`, `52/52` `bml.gpu` tests under Blood `0.0.30`):**
  - `bml.gpu.LlamaModel` and `bml.gpu.TextGenerator` are compile-time linear structs (`pub linear struct`) backed by a linear `bml.gpu.Session`; callers consume them with `.close(move ...)` to release every managed VRAM buffer (`live_buffer_count() == 0`).
  - At load time, quantized (`Q8_0`, `Q4_0`) and dense (`F32`) transformer weights, per-layer KV caches, RoPE cos/sin tables, and fixed scratch workspace buffers upload once to VRAM. Prefill and autoregressive decode then dispatch the 9 `sm_70` PTX LLM kernels from `packages/ptx/llm_kernels.blood` (`rmsnorm_f32`, `rope_f32`, `rope_interleaved_f32`, `swiglu_f32`, `dequant_gemv_q4_0_f32`, `dequant_gemv_q8_0_f32`, `dequant_q8_0_to_f32`, `dequant_q4_0_to_f32`, `gqa_decode_attn_f32`) plus `vec_add` and `matmul_nt` with **`weight_h2d_transfers_during_gen == 0`** and **`cuda_allocs_during_gen == 0`**.
  - When `BML_CUDA_DISABLE=1` or CUDA is unavailable, `bml.gpu.LlamaModel` falls back automatically to pure-Blood `bml.llm.QuantLlamaModel` on CPU.
  - Under `blood 0.0.30 (#b47e811c, store vintage #0a10e4f8)` on live Colab NVIDIA Tesla T4 (`sm_75`, driver `580.82.07`, `15360 MiB` VRAM), `packages/gpu` passes **`52/52`** unit tests and `packages/ptx` passes **`7/7`** unit tests (`59/59` combined, `721/721` workspace-wide, `434/434` conformance cassettes). On `SmolLM2-135M-Instruct-Q8_0.gguf` (`tools/run-llm-gpu-verify.sh`), `bml.gpu.LlamaModel` holds `136.40 MiB` (`143,025,408` B) in VRAM (`7.52x` compression vs dense `f64`), executes warm prefill in `20.46 ms`, prefill + 8-token greedy in `54.76 ms`, and 32-token autoregressive decode in `127.47 ms` (`3.98 ms/tok`, `251.03 tok/s`, `24.80x` vs dense CPU and `77.23x` vs `Q8_0` CPU) with `0` weight H2D transfers, `0` CUDA allocations during generation, `346` live buffers freed to `0` on `close`, `8/8` exact greedy match on both prompts vs dense CPU and HF FP32, and `0.9999999999998304` prefill logit cosine (`max_abs_err = 1.349e-5`); see [llm-verification.md](llm-verification.md).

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

### Verified Colab GPU results (NVIDIA Tesla T4, `sm_75`, Blood `0.0.25`)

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

### Verified Colab GPU results (NVIDIA L4, `sm_89`, Blood `0.0.29`)

Live Colab GPU verification ran on `2027-01-01` on an `Ubuntu 24.04.5 LTS` Colab L4 VM (`blood 0.0.29 (#60aab0c7, store vintage #0a10e4f8)`, Clang `18.1.3`, LLD `18.1.3`, `opt-18` / `llc-18` `18.1.3`, `Intel(R) Xeon(R) CPU @ 2.20GHz`, `12` logical CPUs, `NVIDIA L4` Ada Lovelace `sm_89`, `58` SMs, `23,034 MiB` VRAM, driver `580.82.07`, CUDA Driver API `13000`, `29.91 W` observed during benchmark).

- `Verified:` `BLOOD_NO_VERDICT_CACHE=1 BLOOD_RT_SCRUB=1 BLOOD_RT_NOCACHE=1 BLOOD_THREADS=4 blood test` passed all `700/700` workspace unit tests (`55/55` across `packages/ptx` + `packages/gpu`) in both Run A (`COLAB_GPU=1`, live L4 + `libopenblas0`) and Run B (`BML_CUDA_DISABLE=1 BML_OPENBLAS_DISABLE=1`), with `0` lint findings across all 22 workspace members and `424/424` conformance cassettes passing.
- `Verified:` `COLAB_GPU=1 bash tools/run-gpu-benchmarks.sh` exited `0`, writing `artifacts/gpu-benchmarks-raw.json` (`pci_step_transfers: 0`, `full_matrix_verified: true`), validated with `0` drift by `python3 tools/validate-benchmarks.py --gpu-only --check`.

| Kernel / Workload | Size | Resident median | E2E / per-call median | Throughput | `max_abs_err` | `rel_l2_err` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `matmul_f64` (`sm_70` `32x32x16`) | `2048x2048` | `36.775 ms` | `80.124 ms` | `467.2 GFLOP/s` | `4.05e-13` | `1.58e-15` |
| `matmul_f32_f64acc` (`sm_70` hoisted) | `2048x2048` | `39.326 ms` | `55.832 ms` | `436.9 GFLOP/s` | `0.0` | `0.0` |
| `matmul_f32` (`sm_70` `128x128x8`) | `2048x2048` | `1.249 ms` | `17.725 ms` | `13.75 TFLOP/s` | `1.49e-4` | `8.46e-7` |
| `matmul_f32` (`sm_70` `128x128x8`) | `4096x4096` | `13.829 ms` | - | `9.94 TFLOP/s` | `3.73e-4` | `1.15e-6` |
| `matmul_f16_f32acc_128` (`sm_80` TC) | `4096x4096` | `2.588 ms` | - | `53.11 TFLOP/s` | `5.12e-2` | `3.33e-4` |
| `matmul_f16_f16acc_128` (`sm_80` TC) | `4096x4096` | `2.324 ms` | - | `59.13 TFLOP/s` | `1.02` | `3.33e-3` |
| `matmul_bf16_f32acc_128` (`sm_80` TC) | `4096x4096` | `2.431 ms` | - | `56.54 TFLOP/s` | `4.23e-1` | `2.67e-3` |
| `matmul_nt_fp8_e4m3_f32acc_128` (`sm_89` TC) | `4096x4096` | `1.140 ms` | - | `120.59 TFLOP/s` | `4.11` | `3.61e-2` |
| `matmul_nt_fp8_e4m3_f16acc_128` (`sm_89` TC) | `4096x4096` | `1.329 ms` | - | `103.42 TFLOP/s` | `3.90` | `3.35e-2` |
| 3-layer MLP `fp8_e4m3_f32acc` | `2048x2048->2048->2048->64` | `0.332 ms` | `6.201 ms` | `105.12 TFLOP/s` | `9.84e-3` | `4.99e-2` |
| `blood_nv_saxpy_f32` (`sm_70` NVPTX64, L2) | `4,194,304` (`48 MiB`) | `0.059 ms` | `17.814 ms` | `853.5 GB/s` | `0.0` | `0.0` |
| `blood_nv_saxpy_16m_f32` (`sm_70` NVPTX64, DRAM) | `16,777,216` (`192 MiB`) | `0.815 ms` | `96.340 ms` | `246.9 GB/s` (`82.3%` L4 peak) | `0.0` | `0.0` |
| `blood_nv_gelu_f32` (`sm_70` NVPTX64) | `4,194,304` (`32 MiB`) | `0.032 ms` | `11.913 ms` | `1,060.2 GB/s` | `2.38e-7` | `2.33e-8` |
| `blood_nv_silu_f32` (`sm_70` NVPTX64) | `4,194,304` (`32 MiB`) | `0.032 ms` | `11.802 ms` | `1,042.3 GB/s` | `2.38e-7` | `3.30e-8` |
| `blood_nv_row_softmax_f32` (32-lane warp NVPTX64) | `4096x1024` | `0.055 ms` | `12.031 ms` | `615.2 GB/s` ideal | `6.98e-9` | `4.41e-7` |
| `blood_nv_row_layernorm_f32` (32-lane warp NVPTX64) | `4096x1024` | `0.045 ms` | `11.969 ms` | `744.9 GB/s` ideal | `1.67e-6` | `2.52e-7` |
| `blood_nv_row_rmsnorm_f32` (32-lane warp NVPTX64) | `4096x1024` | `0.036 ms` | `11.835 ms` | `932.9 GB/s` ideal | `1.67e-6` | `2.58e-7` |
| `gpu_autograd_zero_pcie` CNN (`0` PCIe) | `8x2x8x8->conv4->conv6->4` | `0.213 ms` | - | CPU `0.282 ms` | `0.0` | `0.0` |
| `gpu_autograd_zero_pcie` Causal SDPA (`0` PCIe) | `4x16xd32_causal_sdpa` | `0.174 ms` | - | CPU `0.401 ms` | `0.0` | `0.0` |

## 4. Upstream Anomaly gap spec (no fork required today)

Forking `anomalyco/blood` is not required for `nvptx64` kernel compilation because `tools/compile-blood-nvptx.py` compiles safe Blood source via stock `blood 0.0.30 --emit ir` + LLVM 18. Only the following narrow upstream additions remain tracked in `anomalyco/blood` (see also [upstream-anomaly-watch.md](upstream-anomaly-watch.md)):

1. **`pkg/gpu` raw-handle bridge and shimless native runtime (`#11931`).** Expose a capability-gated adapter inside `pkg/gpu` / shimless Metal/Vulkan `pkg/gpu_runtime` so external native backends like `bml.gpu`'s `GpuComputeDriver` can plug in cleanly while keeping linear handle payload fields private to ordinary callers.
2. **`ShaderFormat.Ptx` variant.** Extend `pub enum ShaderFormat` in `pkg/gpu/handles.blood` with `Ptx` (and optionally `Cubin` / `Fatbin`) so CUDA Driver API backends can implement `service Gpu` directly via `Gpu.compile_shader(.Ptx, ptx_bytes)`.
3. **Native compiler (`compiler/`) NVPTX64 kernels (`#11844`), broader GPU targets (`#267`), and sub-32-bit float types.** Open PR `#11844` (`feat/nvptx64-kernels`) adds `@kernel`, `@device`, `@ptx`, `--gpu-arch` restricted to `sm_89+` (`sm_89`, `sm_90a`, `sm_100a`, `sm_103a`, `sm_120a`), `--emit=ptx|cubin` via `BLOOD_NVPTX_CC` and `BLOOD_PTXAS`, `@budget(max_regs, max_spills, max_stack)`, and `std.gpu` for FFI-allowed packages (`gpu_pkg_allowed`). Open issue `#267` continues to track broader GPU targets including pre-`sm_89`, AMDGCN `amdgcn-amd-amdhsa` HSACO, and Vulkan SPIR-V, where `huaxel` posted `gfx1151` `huaxel/vein` field reports in comments `8190580081` and `8197221460` stacked on `#11844`. Widening `#11844` to pre-`sm_89` targets and adding built-in `bf16` and `fp8` scalar types would eventually replace `tools/compile-blood-nvptx.py` while keeping `bml.ptx` available for `caps: []` zero-external-tool PTX generation.
