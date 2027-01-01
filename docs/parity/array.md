# `bml.array` scorecard

- Upstream reference: NumPy `ndarray` semantics.
- Pinned oracle version: NumPy `2.5.5` (`reference/.venv`).
- Blood package state: built on Blood `0.0.30` (`caps: []`, `test_caps: []`, zero FFI) with **41 passing unit tests** and **70 NumPy 2.5.5 cassettes** (`array/*`, including `array/stable_sum`, `array/npy_roundtrip`, BLIS panel GEMM, IEEE-754 non-finite propagation, and typed error cassettes), covering owned f32/f64 1D `Vector` (including Neumaier `stable_sum`), dense 2D `Array`, zero-copy shared strided N-D views (`NdArray`, `F32NdArray`, `ComplexNdArray`, `BoolNdArray`, `I64NdArray`, `U8NdArray`, `NdDType`) with copy-on-write `.set()`, pure-Blood `.npy`/`.npz` codecs, boolean mask indexing (`mask_select`, broadcasted `where_mask`), negative-wrapping integer fancy indexing (`take_flat`, `take_axis`), stable NaN-last `argsort_f64`, broadcasting, axis reductions, non-finite masks, pure-Blood Cody-Waite FMA SIMD `exp` (`exp_f64x4`, `exp_f32x8`, `Array.exp`, `Vector.exp` at `<= 2 ULP`), cache-packed BLIS `6x8` `f64x4` and native `6x16` `f32x8` SIMD FMA GEMM, and the official `blas` (`anomalyco/blood@v0.0.30`) `blas.Blas` service bridge (zero-alloc general `SimdBlas` and `blas.Ref`). Deterministic `std.tasks` multicore GEMM (`matmul_par`, `matmul_nt_par`) lives in opt-in `bml.parallel` (`caps: [.Scheduler]`) so `bml.array` stays strictly `caps: []` for external `blood pkg add` consumers.
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

Shape and dtype are exact. Default numeric tolerances (`f64.default`: `atol=1e-12, rtol=1e-9`; `f32.default`: `atol=1e-6, rtol=1e-5`) apply to floating values. `f32` matrix products execute natively in `std.simd.f32x8` FMA registers (`6x16` microkernel) without widening panels to `f64`, matching `f32.default` tolerances and shape-invariant IEEE-754 `0.0 * NaN = NaN` semantics. Non-finite masks (`is_nan_mask`, `is_pos_inf_mask`, `is_neg_inf_mask`) compare exact positions. Complex `ComplexNdArray` cassettes compare real and imaginary `f64` components, modulus (`abs`), and phase (`angle`) against NumPy `complex128` outputs.

## API families

| API family | Status | Implementation | Oracle evidence (70 cassettes) |
| --- | --- | --- | --- |
| Vector.stable_sum() | adapted | Opt-in Neumaier summation in f64 for cancellation-sensitive data. Intermediate overflow is possible. | array/stable_sum against Python math.fsum and unit tests |
| 1D f32/f64 `Vector` construction, arithmetic, `exp`, reductions, finiteness | parity | built (`Vector.exp` via Cody-Waite FMA `exp_f64x4` / `exp_f32x8` `<= 2 ULP`) | unit tests + indirect coverage across linalg/sci/ml/statsmodels cassettes |
| 2D dense f32/f64 `Array` construction, access, `transpose`, `reshape`, `exp`, builders | parity | built (`Array.exp` via `exp_f64_into` / `exp_f32_into`) | `transpose_f64`, `transpose_f32` pass + unit tests |
| 2D elementwise arithmetic (`add`, `sub`, `mul`, `div`) & broadcasting | adapted | built (f32/f64 + mixed f64/f32 promotion) | 28 cassettes pass (`{add,sub,mul,div}_{f32,f64}_{same,bcast_row,bcast_col}` + `{add,sub,mul,div}_mixed_f64_f32`) |
| `matmul`, `matmul_nt`, `matmul_tn`, `matvec`, `vecmul` (f32 and f64) | adapted | built (cache-packed BLIS `6x8` `f64x4` and native `6x16` `f32x8` SIMD FMA kernels, vectorized `f32`/`f64` `matvec`/`vecmul`/`matmul_nt`/`matmul_tn`, shape-invariant IEEE-754 `NaN`/`Inf` propagation) | 7 cassettes pass (`matmul_f64`, `matmul_f32`, `matvec_f64`, `matvec_f32`, `gemm_transpose_blis_65x73`, `gemm_transpose_panel_97x259`, `error_matmul_shape_mismatch`) + `kernels_tests.blood` |
| Deterministic multicore GEMM (`bml.parallel.{matmul_par, matmul_nt_par, gemm_{f64,f32}{,_nt}_par_into}`) | adapted | built in opt-in `packages/parallel` (`caps: [.Scheduler]`, `needs { std.tasks.Tasks }`; `24`-row chunked `par_for_chunks_mut` independent of `Tasks.width()`) so `bml.array` stays strictly `caps: []` | `packages/parallel/parallel_tests.blood` verifies `Tasks.Deterministic` (1T) == `PoolTasks` (4T) bit-identical `.to_bits()` on `128x128` and `192x160` `f64`/`f32` matrices |
| Pure-Blood SIMD `exp` (`exp_f64x4`, `exp_f32x8`, `exp_f64_into`, `exp_f32_into`) | parity | built (41+53-bit `f64` and 16+24-bit `f32` Sterbenz Cody-Waite FMA Horner reduction + split `2^k1 * 2^k2` gradual subnormal scaling) | `kernels_tests.blood` verifies `<= 2 ULP` across 52,000+ normals, subnormals, overflow/underflow edges, `+-0.0`, `+-Inf`, `NaN` |
| `blas.Blas` service bridge (`matmul_blas`, `matvec_blas`, `dot_blas`, `SimdBlas`) | adapted | built (`source: .Blood` official `blas@v0.0.30`; `SimdBlas` dispatches native `f32x8` `sgemv`/`sgemm` and `f64x4` `dgemv`/`dgemm`) | `blas_bridge.blood` unit tests pass |
| 2D reductions (`sum`, `mean`, axis 0/1, `keepdims`) | adapted | built | 20 cassettes pass (`{sum,mean}_{f32,f64}_{all,all_keepdims,axis0,axis1,axis1_keepdims}`) |
| Zero-copy strided N-D views (`NdArray`, `F32NdArray`, `NdDType`): `slice`, `slice_axis`, `permute`, `transpose`, `reshape`, `to_contiguous`, copy-on-write `set` | adapted | built (`owned: Vec<T>` + `shared: Option<[T]>`, `@budget(max_buffer_copies: 0)` verified on `512x512` views; `F32NdArray` full parity with `NdArray`) | `ndarray_views_slice_permute_transpose` passes + 8 `ndarray_tests.blood` suites |
| N-D broadcasting arithmetic and arbitrary-axis reductions (`sum_axis`, `mean_axis`, `min_axis`, `max_axis`) | adapted | built (`NdArray` and `F32NdArray`) | `ndarray_broadcast_3d`, `ndarray_axis_reductions_3d` pass + `F32NdArray` unit tests |
| Non-finite masks (`is_nan_mask`, `is_pos_inf_mask`, `is_neg_inf_mask`, `first_non_finite`, `require_finite`) | parity | built (`NdArray` and `F32NdArray`) | 3 cassettes pass (`ndarray_nonfinite_masks`, `ieee754_nonfinite_exact_values`, `nonfinite_div_exp_masks_f32_f64`) |
| Pure-Blood NumPy `.npy` / `.npz` codecs | parity | built (zero-FFI `.npy` v1/v2 and uncompressed `.npz` reader/writer) | `npy_roundtrip` cassette + unit tests |
| Boolean/integer N-D arrays (`BoolNdArray`, `I64NdArray`, `U8NdArray`), zero-copy strided views, boolean mask indexing (`mask_select`, `where_mask`), integer fancy indexing (`take_flat`, `take_axis`), and stable `argsort_f64` | adapted | built (`fancy_index.blood`: zero-copy `slice`/`slice_axis`/`permute`/`transpose` + CoW `set` on `Bool`/`I64`/`U8`, logical `and`/`or`/`not`, negative wrap-around indexing, NaN-last stable merge argsort) | `ndarray_boolean_mask_and_where`, `ndarray_integer_take_and_argsort` cassettes + 5 `fancy_index_tests.blood` suites |
| Complex `NdArray` (`ComplexNdArray`) | adapted | built (`complex_ndarray.blood`: zero-copy shared `re`/`im` strided views on `slice`/`slice_axis`/`permute`/`transpose` + `real_view`/`imag_view` + CoW `set`, Smith-scaled `div`, `conj`/`abs`/`angle`, `matmul_2d`, `sum_all`, `sum_axis`) | `complex_ndarray_ops_and_matmul` + 6 `complex_ndarray_tests.blood` suites |
| Optional native GPU acceleration (`bml.gpu`) | adapted | built separately in `packages/gpu` (off by default, runtime `dlopen("libcuda.so.1")` PTX ISA 7.0 `sm_70`/`sm_75` & 8.7 `sm_89` Tensor Cores via `bml.ptx`, zero-fork Blood->NVPTX64 kernels, linear `bml.gpu.Session` & `bml.gpu.Autograd`) | `bml.ptx` + `bml.gpu` suites verify live GPU and CPU fallback |

## Explicit exclusions

- Object dtype and ragged Python objects.
- NumPy C API and compiled extension modules.
- `ndarray` subclasses and `__array_function__` or `__array_ufunc__` dispatch hooks.
- NumPy pickle support, `np.matrix`, `np.vectorize`, and formatted repr parity.
- NumPy random streams (RNG parity uses `SplitMix64` known answers and deterministic fixtures).
