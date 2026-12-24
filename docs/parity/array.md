# `bml.array` scorecard

- Upstream reference: NumPy `ndarray` semantics.
- Pinned oracle version: NumPy `2.5.5` (`reference/.venv`).
- Blood package state: built with **12 passing unit tests** and **58 passing NumPy 2.5.5 cassettes** (`array/*`), covering owned f32/f64 1D `Vector`, dense 2D `Array`, and arbitrary-rank strided f64 `NdArray` views, broadcasting, axis reductions, and non-finite masks.
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

Shape and dtype are exact. Default numeric tolerances (`f64.default`: `atol=1e-12, rtol=1e-9`; `f32.default`: `atol=1e-6, rtol=1e-5`) apply to floating values. `f32` matrix products accumulate inner products in `f64` before rounding to `f32`. Non-finite masks (`is_nan_mask`, `is_pos_inf_mask`, `is_neg_inf_mask`) compare exact positions.

## API families

| API family | Status | Implementation | Oracle evidence (58 cassettes) |
| --- | --- | --- | --- |
| 1D f32/f64 `Vector` construction, arithmetic, reductions, finiteness | parity | built | unit tests + indirect coverage across linalg/sci/ml/statsmodels cassettes |
| 2D dense f32/f64 `Array` construction, access, `transpose`, `reshape`, builders | parity | built | `transpose_f64`, `transpose_f32` pass + unit tests |
| 2D elementwise arithmetic (`add`, `sub`, `mul`, `div`) & broadcasting | adapted | built (f32/f64 + mixed f64/f32 promotion) | 28 cassettes pass (`{add,sub,mul,div}_{f32,f64}_{same,bcast_row,bcast_col}` + `{add,sub,mul,div}_mixed_f64_f32`) |
| `matmul`, `matvec` (f32 and f64) | adapted | built (f32 accumulates in f64) | 4 cassettes pass (`matmul_f64`, `matmul_f32`, `matvec_f64`, `matvec_f32`) |
| 2D reductions (`sum`, `mean`, axis 0/1, `keepdims`) | adapted | built | 20 cassettes pass (`{sum,mean}_{f32,f64}_{all,all_keepdims,axis0,axis1,axis1_keepdims}`) |
| General N-D `NdArray`: strided views, `slice`, `slice_axis`, `permute`, `transpose`, `reshape`, `to_contiguous` | adapted | built (f64 arbitrary rank with offset + strides) | `ndarray_views_slice_permute_transpose` passes + 6 `ndarray_tests.blood` suites |
| N-D broadcasting arithmetic and arbitrary-axis reductions (`sum_axis`, `mean_axis`, `min_axis`, `max_axis`) | adapted | built (f64 `NdArray`) | `ndarray_broadcast_3d`, `ndarray_axis_reductions_3d` pass |
| Non-finite masks (`is_nan_mask`, `is_pos_inf_mask`, `is_neg_inf_mask`, `require_finite`) | parity | built | `ndarray_nonfinite_masks` passes |
| Integer/boolean/complex `NdArray` dtypes and fancy boolean/integer array indexing | pending | not started | none yet |
| Optional native GPU acceleration (`bml.gpu`) | adapted | built separately in `packages/gpu` (off by default, runtime `dlopen("libcuda.so.1")` PTX) | 8 `bml.gpu` tests verify `f64`/`f32` `add`, `mul`, `relu`, `matmul` parity and CPU fallback |

## Explicit exclusions

- Object dtype and ragged Python objects.
- NumPy C API and compiled extension modules.
- `ndarray` subclasses and `__array_function__` or `__array_ufunc__` dispatch hooks.
- NumPy pickle support, `np.matrix`, `np.vectorize`, and formatted repr parity.
- NumPy random streams (RNG parity uses `SplitMix64` known answers and deterministic fixtures).
