# `bml.linalg` scorecard

- Upstream reference: `numpy.linalg` and `scipy.linalg`.
- Pinned oracle versions: NumPy `2.5.5` and SciPy `1.18.1` (`reference/.venv`).
- Blood package state: built with **39 passing unit tests** and **14 passing NumPy/SciPy cassettes** (`linalg/*`).
- Comparator and cassettes: [parity README](README.md).

## Comparator notes

Factorizations follow non-identifiability rules: singular values for SVD, sorted eigenvalues for symmetric (`eigh`) and general non-symmetric (`eig`, including complex-conjugate pairs `(re, im)` sorted deterministically) problems, and `P A = L U` reconstruction / pivot structure for partial-pivot LU. Rank-deficient least squares and Moore-Penrose pseudo-inverse use SVD singular-value cutoff `rcond * sigma_max`. Matrix exponential `expm` uses scaling-and-squaring with Pade approximants.

## API families

| API family | Status | Implementation | Oracle evidence (14 cassettes) |
| --- | --- | --- | --- |
| Dense linear solves (`solve`, `solve_matrix`) | adapted | built (f64 partial-pivot LU) | `solve_3x3`, `solve_matrix_3x2` pass |
| Norms, determinant, inverse, rank, condition (`det`, `inv`, Frobenius/1/inf norms, `cond_2`, `matrix_rank`) | adapted | built | `det_3x3`, `inv_3x3`, `norms_3x2`, `lstsq_rank_deficient_pinv_rank` pass |
| LU, QR, Cholesky (`lu`, `perm_matrix`, `qr`, `cholesky`) | adapted | built (square and rectangular `lu`, Householder `qr`, lower `cholesky`) | `lu_square_and_rectangular`, `cholesky_3x3` pass + QR reconstruction/orthogonality unit tests |
| Symmetric and general eigendecomposition & SVD (`eigh`, `hessenberg`, `eig`, `svd`) | adapted | built (`eigh` Jacobi, `eig` Hessenberg + Francis double-shift QR returning `Vec<(f64, f64)>`, reduced `svd`) | `eigh_values_3x3`, `eig_real_nonsymmetric_4x4`, `eig_complex_conjugate_4x4`, `svd_singular_values_3x2` pass |
| Least squares and pseudo-inverse (`lstsq`, `lstsq_rcond`, `lstsq_matrix`, `pinv`) | adapted | built (SVD minimum-norm solver with residuals, rank, singular values) | `lstsq_overdetermined_and_matrix`, `lstsq_rank_deficient_pinv_rank` pass |
| Matrix exponential (`expm`) | parity | built (Higham scaling-and-squaring Pade `[6/6]`/`[13/13]`) | `expm_small_and_scaled` passes |
| Generalized eig (`eigh(A, B)`), matrix `logm`/`sqrtm`, Sylvester/Lyapunov solvers | pending | not started | none yet |

## Explicit exclusions

- Direct BLAS and LAPACK ABI wrappers (`get_lapack_funcs`, low-level overwrite flags).
- Object arrays and Python callbacks in decomposition routines.
- Compiled extension internals and vendor library bindings as public API.
- Formatted matrix printing or repr parity.
