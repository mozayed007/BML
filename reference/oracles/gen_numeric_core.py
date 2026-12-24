#!/usr/bin/env python3
"""Generate Stage 2 numeric-core fixtures: linalg (NumPy) and sci (SciPy)."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import fft as spfft
from scipy import integrate as spintegrate
from scipy import interpolate as spinterp
from scipy import linalg as splinalg
from scipy import optimize as spopt
from scipy import signal as spsignal
from scipy import sparse as spsparse
from scipy.sparse import linalg as spsolve
from scipy.spatial import distance as spdist
from scipy import special as sps
from scipy import stats as spstats

from common import (
    TOL_F64,
    arr,
    make_fixture,
    package_version,
    scalar,
    write_module_fixtures,
)

GENERATOR = "reference/oracles/gen_numeric_core.py"
TOL_ALG = {"rtol": 1e-9, "atol": 1e-10}
TOL_SPECIAL = {"rtol": 1e-10, "atol": 1e-12}
TOL_PPF = {"rtol": 1e-8, "atol": 1e-9}
TOL_SOFTMAX = {"rtol": 1e-12, "atol": 1e-12}

SOLVE_A = np.array([[4.0, 1.0, 2.0], [1.0, 3.0, 0.0], [2.0, 0.0, 5.0]], dtype=np.float64)
SOLVE_B = np.array([7.0, 4.0, 9.0], dtype=np.float64)
SOLVE_B2 = np.array([[7.0, 1.0], [4.0, 2.0], [9.0, 3.0]], dtype=np.float64)
CHOL_A = np.array([[4.0, 1.0, 2.0], [1.0, 3.0, 0.5], [2.0, 0.5, 6.0]], dtype=np.float64)
SVD_A = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float64)
SYM_A = np.array([[2.0, 1.0, 0.0], [1.0, 2.0, 1.0], [0.0, 1.0, 2.0]], dtype=np.float64)


def linalg_fixtures() -> list[dict[str, Any]]:
    version = package_version("numpy")
    fx: list[dict[str, Any]] = []

    def add(case: str, fn: str, op: str, inputs: dict[str, Any], outputs: dict[str, Any], tol: dict[str, float], recipe: str, notes: str) -> None:
        fx.append(
            make_fixture(
                id=f"linalg/{case}",
                upstream_package="numpy",
                upstream_version=version,
                upstream_function=fn,
                operation=op,
                inputs=inputs,
                options={},
                outputs=outputs,
                comparators={k: {"kind": "close", **tol} for k in outputs},
                tolerance=tol,
                generator=GENERATOR,
                recipe=recipe,
                notes=notes,
            )
        )

    x = np.linalg.solve(SOLVE_A, SOLVE_B)
    add("solve_3x3", "numpy.linalg.solve", "solve", {"a": arr(SOLVE_A, "f64"), "b": arr(SOLVE_B, "f64")}, {"x": arr(x, "f64")}, TOL_ALG, "numpy.linalg.solve(A, b) on fixed 3x3 SPD A.", "unique solution")
    xm = np.linalg.solve(SOLVE_A, SOLVE_B2)
    add("solve_matrix_3x2", "numpy.linalg.solve", "solve_matrix", {"a": arr(SOLVE_A, "f64"), "b": arr(SOLVE_B2, "f64")}, {"x": arr(xm, "f64")}, TOL_ALG, "numpy.linalg.solve(A, B) with two RHS columns.", "unique matrix solution")
    inv = np.linalg.inv(SOLVE_A)
    add("inv_3x3", "numpy.linalg.inv", "inv", {"a": arr(SOLVE_A, "f64")}, {"inv": arr(inv, "f64")}, TOL_ALG, "numpy.linalg.inv(A).", "unique inverse")
    det = float(np.linalg.det(SOLVE_A)) + 0.0
    add("det_3x3", "numpy.linalg.det", "det", {"a": arr(SOLVE_A, "f64")}, {"det": scalar(det, "f64")}, TOL_ALG, "numpy.linalg.det(A).", "unique determinant")
    lower = np.linalg.cholesky(CHOL_A)
    add("cholesky_3x3", "numpy.linalg.cholesky", "cholesky", {"a": arr(CHOL_A, "f64")}, {"l": arr(lower, "f64")}, TOL_ALG, "numpy.linalg.cholesky(A) lower factor.", "positive diagonal unique")
    s = np.linalg.svd(SVD_A, compute_uv=False)
    add("svd_singular_values_3x2", "numpy.linalg.svd", "svd_singular_values", {"a": arr(SVD_A, "f64")}, {"s": arr(s, "f64")}, TOL_ALG, "numpy.linalg.svd(A, compute_uv=False).", "singular values sorted descending, unique")
    vals = np.linalg.eigvalsh(SYM_A)
    add("eigh_values_3x3", "numpy.linalg.eigvalsh", "eigh_values", {"a": arr(SYM_A, "f64")}, {"values": arr(vals, "f64")}, TOL_ALG, "numpy.linalg.eigvalsh(A).", "eigenvalues sorted ascending, unique")
    fro = float(np.linalg.norm(SVD_A, "fro")) + 0.0
    one = float(np.linalg.norm(SVD_A, 1)) + 0.0
    inf = float(np.linalg.norm(SVD_A, np.inf)) + 0.0
    cond = float(np.linalg.cond(SVD_A)) + 0.0
    add(
        "norms_3x2",
        "numpy.linalg.norm",
        "norms",
        {"a": arr(SVD_A, "f64")},
        {"frobenius": scalar(fro, "f64"), "one_norm": scalar(one, "f64"), "inf_norm": scalar(inf, "f64"), "cond_2": scalar(cond, "f64")},
        TOL_ALG,
        "Frobenius, 1-norm, infinity-norm, and 2-condition number of a 3x2 matrix.",
        "matrix norms; cond_2 = s_max / s_min",
    )

    # --- Wave 2 linalg: lstsq, pinv, matrix_rank, lu, eig, expm ---
    ls_a = np.array(
        [[1.0, 1.0, 0.5], [1.0, 2.0, -0.5], [1.0, 3.0, 1.0], [1.0, 4.0, 0.0], [1.0, 5.0, 1.5]],
        dtype=np.float64,
    )
    ls_b = np.array([2.6, 3.1, 6.2, 6.9, 10.4], dtype=np.float64)
    ls_bmat = np.array([[2.6, 1.0], [3.1, -0.5], [6.2, 2.0], [6.9, 0.5], [10.4, 3.5]], dtype=np.float64)
    sol1, res1, rnk1, svals1 = np.linalg.lstsq(ls_a, ls_b, rcond=1e-12)
    msol, mres, mrnk, _ = np.linalg.lstsq(ls_a, ls_bmat, rcond=1e-12)
    fx.append(
        make_fixture(
            id="linalg/lstsq_overdetermined_and_matrix",
            upstream_package="numpy",
            upstream_version=version,
            upstream_function="numpy.linalg.lstsq",
            operation="lstsq_overdetermined",
            inputs={"a": arr(ls_a, "f64"), "b": arr(ls_b, "f64"), "b_mat": arr(ls_bmat, "f64")},
            options={},
            outputs={
                "solution": arr(sol1, "f64"),
                "residuals": arr(res1, "f64"),
                "rank": int(rnk1),
                "singular_values": arr(svals1, "f64"),
                "mat_solution": arr(msol, "f64"),
                "mat_residuals": arr(mres, "f64"),
                "mat_rank": int(mrnk),
            },
            comparators={
                "solution": {"kind": "close", **TOL_ALG},
                "residuals": {"kind": "close", **TOL_ALG},
                "rank": {"kind": "int_exact"},
                "singular_values": {"kind": "close", **TOL_ALG},
                "mat_solution": {"kind": "close", **TOL_ALG},
                "mat_residuals": {"kind": "close", **TOL_ALG},
                "mat_rank": {"kind": "int_exact"},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="np.linalg.lstsq(A, b, rcond=1e-12) and np.linalg.lstsq(A, B, rcond=1e-12) on full-rank 5x3 matrix.",
            notes="vector and multi-RHS SVD least squares with squared L2 residuals",
        )
    )

    a_def = np.array(
        [[1.0, 2.0, 5.0], [2.0, -1.0, 0.0], [-1.0, 3.0, 5.0], [3.0, 1.0, 5.0]],
        dtype=np.float64,
    )
    b_def = np.array([4.0, 1.0, 3.0, 5.0], dtype=np.float64)
    a_wide = np.array(
        [[1.0, 0.5, -1.0, 2.0], [0.0, 2.0, 1.5, -0.5], [1.5, -1.0, 2.0, 1.0]],
        dtype=np.float64,
    )
    sol_def, res_def, rnk_def, s_def = np.linalg.lstsq(a_def, b_def, rcond=1e-12)
    pinv_def = np.linalg.pinv(a_def, rcond=1e-12)
    pinv_wide = np.linalg.pinv(a_wide, rcond=1e-12)
    rank_default = int(np.sum(s_def > 1e-12 * s_def[0]))
    rank_tol = int(np.sum(s_def > 5.0))
    fx.append(
        make_fixture(
            id="linalg/lstsq_rank_deficient_pinv_rank",
            upstream_package="numpy",
            upstream_version=version,
            upstream_function="numpy.linalg.pinv",
            operation="lstsq_pinv_rank",
            inputs={"a_def": arr(a_def, "f64"), "b_def": arr(b_def, "f64"), "a_wide": arr(a_wide, "f64")},
            options={"rcond": 1e-12, "tol": 5.0},
            outputs={
                "solution_def": arr(sol_def, "f64"),
                "residuals_len": int(len(res_def)),
                "rank_def": int(rnk_def),
                "pinv_def": arr(pinv_def, "f64"),
                "pinv_wide": arr(pinv_wide, "f64"),
                "rank_default": rank_default,
                "rank_tol": rank_tol,
            },
            comparators={
                "solution_def": {"kind": "close", **TOL_ALG},
                "residuals_len": {"kind": "int_exact"},
                "rank_def": {"kind": "int_exact"},
                "pinv_def": {"kind": "close", **TOL_ALG},
                "pinv_wide": {"kind": "close", **TOL_ALG},
                "rank_default": {"kind": "int_exact"},
                "rank_tol": {"kind": "int_exact"},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="Rank-deficient 4x3 lstsq (empty residuals), pinv on 4x3 and 3x4, and matrix_rank with default and explicit tol=5.0.",
            notes="minimum-norm SVD lstsq, Moore-Penrose pseudoinverse, and numerical rank",
        )
    )

    sp_ver = package_version("scipy")
    lu_sq = np.array(
        [[1.0, 2.0, -1.0, 3.0], [4.0, -1.0, 2.0, 1.0], [-2.0, 5.0, 1.0, -2.0], [0.5, 1.5, -4.0, 2.5]],
        dtype=np.float64,
    )
    lu_tall = np.array([[0.5, 2.0], [-3.0, 1.0], [1.5, -2.5], [2.0, 0.5]], dtype=np.float64)
    lu_wide = np.array([[1.0, -2.0, 3.0, 0.5], [-4.0, 1.5, -1.0, 2.5]], dtype=np.float64)
    psq_sp, lsq, usq = splinalg.lu(lu_sq)
    ptall_sp, ltall, utall = splinalg.lu(lu_tall)
    pwide_sp, lwide, uwide = splinalg.lu(lu_wide)
    lu_out = {
        "p_sq": arr(psq_sp.T, "f64"),
        "l_sq": arr(lsq, "f64"),
        "u_sq": arr(usq, "f64"),
        "p_tall": arr(ptall_sp.T, "f64"),
        "l_tall": arr(ltall, "f64"),
        "u_tall": arr(utall, "f64"),
        "p_wide": arr(pwide_sp.T, "f64"),
        "l_wide": arr(lwide, "f64"),
        "u_wide": arr(uwide, "f64"),
    }
    fx.append(
        make_fixture(
            id="linalg/lu_square_and_rectangular",
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.linalg.lu",
            operation="lu_factor",
            inputs={"a_sq": arr(lu_sq, "f64"), "a_tall": arr(lu_tall, "f64"), "a_wide": arr(lu_wide, "f64")},
            options={},
            outputs=lu_out,
            comparators={k: {"kind": "close", **TOL_ALG} for k in lu_out},
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="scipy.linalg.lu on 4x4, 4x2, and 2x4 matrices with distinct pivot magnitudes (P = P_scipy.T so P @ A = L @ U).",
            notes="partial-pivoting LU factorization P A = L U",
        )
    )

    p_uni = np.array(
        [[1.0, 1.0, 0.0, 0.0], [1.0, 2.0, 1.0, 0.0], [0.0, 1.0, 2.0, 1.0], [0.0, 0.0, 1.0, 2.0]],
        dtype=np.float64,
    )
    # Use unimodular L_uni @ U_uni with det == 1 so P^-1 is exact integer!
    l_uni = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0], [-1.0, 2.0, 1.0, 0.0], [0.0, -1.0, 1.0, 1.0]], dtype=np.float64)
    u_uni = np.array([[1.0, 2.0, -1.0, 0.0], [0.0, 1.0, 1.0, -1.0], [0.0, 0.0, 1.0, 2.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    p_sim = l_uni @ u_uni
    pinv_sim = np.rint(np.linalg.inv(p_sim))
    a_eig_real = p_sim @ np.diag([-3.0, -0.5, 1.25, 4.5]) @ pinv_sim
    ev_real = sorted(np.linalg.eigvals(a_eig_real), key=lambda z: (round(float(z.real), 10), -float(z.imag)))
    add(
        "eig_real_nonsymmetric_4x4",
        "numpy.linalg.eigvals",
        "eig_values",
        {"a": arr(a_eig_real, "f64")},
        {
            "eig_re": arr(np.array([z.real for z in ev_real], dtype=np.float64), "f64"),
            "eig_im": arr(np.array([z.imag for z in ev_real], dtype=np.float64), "f64"),
        },
        TOL_ALG,
        "numpy.linalg.eigvals(A) on dense nonsymmetric 4x4 real matrix with 4 distinct real eigenvalues.",
        "Hessenberg + Francis double-shift QR real spectrum sorted ascending by real part",
    )

    blk_c = np.array(
        [[-1.0, 2.5, 0.0, 0.0], [-2.5, -1.0, 0.0, 0.0], [0.0, 0.0, 2.0, 1.5], [0.0, 0.0, -1.5, 2.0]],
        dtype=np.float64,
    )
    a_eig_cplx = p_sim @ blk_c @ pinv_sim
    ev_cplx = sorted(np.linalg.eigvals(a_eig_cplx), key=lambda z: (round(float(z.real), 10), -float(z.imag)))
    add(
        "eig_complex_conjugate_4x4",
        "numpy.linalg.eigvals",
        "eig_values",
        {"a": arr(a_eig_cplx, "f64")},
        {
            "eig_re": arr(np.array([z.real for z in ev_cplx], dtype=np.float64), "f64"),
            "eig_im": arr(np.array([z.imag for z in ev_cplx], dtype=np.float64), "f64"),
        },
        TOL_ALG,
        "numpy.linalg.eigvals(A) on dense non-normal 4x4 real matrix with complex conjugate pairs -1+-2.5i and 2+-1.5i.",
        "complex-conjugate pairs ordered (re, +|im|) then (re, -|im|)",
    )

    ex_small = np.array([[0.0, -0.8, 0.2], [0.8, -0.3, -0.4], [-0.2, 0.4, -0.5]], dtype=np.float64)
    ex_large = np.array([[-2.0, 6.0, -1.5], [-6.0, -1.0, 4.0], [1.0, -3.5, -2.5]], dtype=np.float64)
    fx.append(
        make_fixture(
            id="linalg/expm_small_and_scaled",
            upstream_package="scipy",
            upstream_version=sp_ver,
            upstream_function="scipy.linalg.expm",
            operation="expm",
            inputs={"a_small": arr(ex_small, "f64"), "a_large": arr(ex_large, "f64")},
            options={},
            outputs={
                "expm_small": arr(splinalg.expm(ex_small), "f64"),
                "expm_large": arr(splinalg.expm(ex_large), "f64"),
            },
            comparators={
                "expm_small": {"kind": "close", **TOL_ALG},
                "expm_large": {"kind": "close", **TOL_ALG},
            },
            tolerance=TOL_ALG,
            generator=GENERATOR,
            recipe="scipy.linalg.expm on small-norm (||A||_1 < theta_13) and large-norm (||A||_1 > theta_13) 3x3 matrices.",
            notes="Higham [13/13] Pade scaling-and-squaring matrix exponential",
        )
    )
    return fx


def sci_fixtures() -> list[dict[str, Any]]:
    version = package_version("scipy")
    fx: list[dict[str, Any]] = []

    def add(case: str, fn: str, op: str, inputs: dict[str, Any], outputs: dict[str, Any], tol: dict[str, float], recipe: str, notes: str, options: dict[str, Any] | None = None) -> None:
        fx.append(
            make_fixture(
                id=f"sci/{case}",
                upstream_package="scipy",
                upstream_version=version,
                upstream_function=fn,
                operation=op,
                inputs=inputs,
                options=options or {},
                outputs=outputs,
                comparators={k: {"kind": "close", **tol} for k in outputs},
                tolerance=tol,
                generator=GENERATOR,
                recipe=recipe,
                notes=notes,
            )
        )

    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float64)
    add("expit_basic", "scipy.special.expit", "sigmoid", {"x": arr(x, "f64")}, {"out": arr(sps.expit(x), "f64")}, TOL_SPECIAL, "scipy.special.expit(x).", "logistic sigmoid, stable tails")
    add("softplus_basic", "numpy.logaddexp", "softplus", {"x": arr(x, "f64")}, {"out": arr(np.logaddexp(0.0, x), "f64")}, TOL_SPECIAL, "numpy.logaddexp(0, x).", "log(1+exp(x)) stable")
    logits = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    add("logsumexp_basic", "scipy.special.logsumexp", "logsumexp", {"v": arr(logits, "f64")}, {"out": scalar(sps.logsumexp(logits), "f64")}, TOL_SPECIAL, "scipy.special.logsumexp(v).", "scalar log-sum-exp")
    add("softmax_basic", "scipy.special.softmax", "softmax", {"v": arr(logits, "f64")}, {"out": arr(sps.softmax(logits), "f64")}, TOL_SOFTMAX, "scipy.special.softmax(v).", "normalized probabilities")
    add("log_softmax_basic", "scipy.special.log_softmax", "log_softmax", {"v": arr(logits, "f64")}, {"out": arr(sps.log_softmax(logits), "f64")}, TOL_SPECIAL, "scipy.special.log_softmax(v).", "normalized log probabilities")
    gx = np.array([0.5, 1.0, 2.0, 5.0, 10.0], dtype=np.float64)
    add("gammaln_basic", "scipy.special.gammaln", "gammaln", {"x": arr(gx, "f64")}, {"out": arr(sps.gammaln(gx), "f64")}, TOL_SPECIAL, "scipy.special.gammaln(x).", "log-gamma positive arguments")
    px = np.array([-1.96, -1.0, 0.0, 1.0, 1.96], dtype=np.float64)
    add("normal_pdf_basic", "scipy.stats.norm.pdf", "normal_pdf", {"x": arr(px, "f64")}, {"out": arr(spstats.norm.pdf(px), "f64")}, TOL_SPECIAL, "scipy.stats.norm.pdf(x).", "standard normal density")
    add("normal_cdf_basic", "scipy.stats.norm.cdf", "normal_cdf", {"x": arr(px, "f64")}, {"out": arr(spstats.norm.cdf(px), "f64")}, TOL_SPECIAL, "scipy.stats.norm.cdf(x).", "standard normal CDF")
    q = np.array([0.001, 0.025, 0.5, 0.975, 0.999], dtype=np.float64)
    add("normal_ppf_basic", "scipy.stats.norm.ppf", "normal_ppf", {"p": arr(q, "f64")}, {"out": arr(spstats.norm.ppf(q), "f64")}, TOL_PPF, "scipy.stats.norm.ppf(p).", "standard normal quantiles; Acklam + Halley vs SciPy")
    lx = np.array([-20.0, -2.0, 0.0, 2.0], dtype=np.float64)
    add("normal_logcdf_basic", "scipy.stats.norm.logcdf", "normal_logcdf", {"x": arr(lx, "f64")}, {"out": arr(spstats.norm.logcdf(lx), "f64")}, {"rtol": 1e-8, "atol": 1e-8}, "scipy.stats.norm.logcdf(x).", "includes lower-tail x=-20")
    v = np.array([1.0, 2.0, 3.0, 4.0, 10.0], dtype=np.float64)
    qs = [0.0, 0.25, 0.5, 0.75, 1.0]
    add("quantile_linear", "numpy.quantile", "quantile", {"v": arr(v, "f64")}, {"out": arr(np.quantile(v, qs), "f64")}, {"rtol": 1e-12, "atol": 1e-12}, "numpy.quantile(v, [0, .25, .5, .75, 1]) default linear.", "Hyndman-Fan type 7", options={"q": qs})
    mean = float(np.mean(v)) + 0.0
    var = float(np.var(v, ddof=0)) + 0.0
    add(
        "describe_basic",
        "numpy descriptive statistics",
        "describe",
        {"v": arr(v, "f64")},
        {
            "count": 5,
            "mean": scalar(mean, "f64"),
            "variance": scalar(var, "f64"),
            "std": scalar(var ** 0.5, "f64"),
            "min": scalar(float(np.min(v)), "f64"),
            "q1": scalar(2.0, "f64"),
            "median": scalar(3.0, "f64"),
            "q3": scalar(4.0, "f64"),
            "max": scalar(10.0, "f64"),
        },
        {"rtol": 1e-12, "atol": 1e-12},
        "Populate mean, var(ddof=0), min/max, and np.quantile at .25/.5/.75.",
        "count is an i64 exact comparator; all others close",
    )
    # Patch count comparator for describe_basic only.
    fx[-1]["comparators"]["count"] = {"kind": "int_exact"}
    cx = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    cy = np.array([2.0, 4.0, 5.0, 4.0, 5.0], dtype=np.float64)
    cov = float(np.cov(cx, cy, ddof=1)[0, 1]) + 0.0
    corr = float(np.corrcoef(cx, cy)[0, 1]) + 0.0
    add(
        "covariance_correlation",
        "numpy.cov / numpy.corrcoef",
        "cov_corr",
        {"x": arr(cx, "f64"), "y": arr(cy, "f64")},
        {"covariance": scalar(cov, "f64"), "correlation": scalar(corr, "f64")},
        {"rtol": 1e-12, "atol": 1e-12},
        "np.cov(x, y, ddof=1)[0,1] and np.corrcoef(x, y)[0,1].",
        "sample covariance and Pearson correlation",
    )

    # --- Sparse CSR (sparse.blood) ---
    coo_r = np.array([0, 0, 1, 2, 2, 0], dtype=np.int64)
    coo_c = np.array([2, 2, 1, 0, 3, 1], dtype=np.int64)
    coo_v = np.array([1.5, 0.5, 3.0, -2.0, 4.0, 0.0], dtype=np.float64)
    csr_coo = spsparse.coo_matrix((coo_v, (coo_r, coo_c)), shape=(3, 4)).tocsr()
    csr_coo.sum_duplicates()
    csr_coo.eliminate_zeros()
    csr_coo.sort_indices()
    fx.append(
        make_fixture(
            id="sci/csr_from_coo_canonical",
            upstream_package="scipy",
            upstream_version=version,
            upstream_function="scipy.sparse.coo_matrix",
            operation="csr_from_coo",
            inputs={"row_idx": arr(coo_r, "i64"), "col_idx": arr(coo_c, "i64"), "values": arr(coo_v, "f64")},
            options={"rows": 3, "cols": 4},
            outputs={
                "nnz": int(csr_coo.nnz),
                "indptr": arr(csr_coo.indptr.astype(np.int64), "i64"),
                "indices": arr(csr_coo.indices.astype(np.int64), "i64"),
                "data": arr(csr_coo.data, "f64"),
                "dense": arr(csr_coo.toarray(), "f64"),
                "diagonal": arr(csr_coo.diagonal(), "f64"),
                "data_sum": scalar(float(csr_coo.sum()), "f64"),
            },
            comparators={
                "nnz": {"kind": "int_exact"},
                "indptr": {"kind": "int_exact"},
                "indices": {"kind": "int_exact"},
                "data": {"kind": "close", **TOL_F64},
                "dense": {"kind": "close", **TOL_F64},
                "diagonal": {"kind": "close", **TOL_F64},
                "data_sum": {"kind": "close", **TOL_F64},
            },
            tolerance=TOL_F64,
            generator=GENERATOR,
            recipe="scipy.sparse.coo_matrix((values, (row_idx, col_idx)), shape=(3, 4)).tocsr() with sum_duplicates + eliminate_zeros.",
            notes="duplicate COO entries summed and exact zero omitted in canonical CSR",
        )
    )

    sp_a = np.array([[2.0, 0.0, -1.5, 0.0], [0.0, 3.0, 0.0, 4.0], [1.0, 0.0, 2.5, -0.5]], dtype=np.float64)
    sp_x = np.array([1.5, -2.0, 0.5, 3.0], dtype=np.float64)
    sp_b = np.array([[1.0, -1.0], [0.5, 2.0], [-2.0, 1.5], [3.0, 0.25]], dtype=np.float64)
    csr_a = spsparse.csr_matrix(sp_a)
    fx.append(
        make_fixture(
            id="sci/csr_matvec_matmat",
            upstream_package="scipy",
            upstream_version=version,
            upstream_function="scipy.sparse.csr_matrix",
            operation="csr_matvec_matmat",
            inputs={"a": arr(sp_a, "f64"), "x": arr(sp_x, "f64"), "b": arr(sp_b, "f64")},
            options={},
            outputs={
                "nnz": int(csr_a.nnz),
                "matvec": arr(csr_a @ sp_x, "f64"),
                "matmat": arr(csr_a @ sp_b, "f64"),
            },
            comparators={
                "nnz": {"kind": "int_exact"},
                "matvec": {"kind": "close", **TOL_F64},
                "matmat": {"kind": "close", **TOL_F64},
            },
            tolerance=TOL_F64,
            generator=GENERATOR,
            recipe="scipy.sparse.csr_matrix(A) @ x and @ B.",
            notes="sparse matrix-vector and sparse-dense matrix-matrix products",
        )
    )

    sp_a2 = np.array([[1.0, 0.0, 2.0, 0.0], [0.0, -3.0, 0.0, 1.5], [0.5, 0.0, 0.0, -2.0]], dtype=np.float64)
    sp_b2 = np.array([[0.0, 1.0, -2.0, 0.0], [2.5, 3.0, 0.0, 0.0], [0.5, 0.0, 4.0, 1.0]], dtype=np.float64)
    ca2 = spsparse.csr_matrix(sp_a2)
    cb2 = spsparse.csr_matrix(sp_b2)
    ct2 = ca2.T.tocsr()
    ct2.eliminate_zeros()
    csum2 = (ca2 + cb2).tocsr()
    csum2.eliminate_zeros()
    cdiff2 = (ca2 - cb2).tocsr()
    cdiff2.eliminate_zeros()
    fx.append(
        make_fixture(
            id="sci/csr_transpose_arith",
            upstream_package="scipy",
            upstream_version=version,
            upstream_function="scipy.sparse.csr_matrix",
            operation="csr_transpose_arith",
            inputs={"a": arr(sp_a2, "f64"), "b": arr(sp_b2, "f64")},
            options={"scale": 2.5},
            outputs={
                "transpose_nnz": int(ct2.nnz),
                "transpose_dense": arr(ct2.toarray(), "f64"),
                "sum_nnz": int(csum2.nnz),
                "sum_dense": arr(csum2.toarray(), "f64"),
                "diff_nnz": int(cdiff2.nnz),
                "diff_dense": arr(cdiff2.toarray(), "f64"),
                "scaled_dense": arr((2.5 * ca2).toarray(), "f64"),
                "total_sum": scalar(float(csum2.sum()), "f64"),
            },
            comparators={
                "transpose_nnz": {"kind": "int_exact"},
                "transpose_dense": {"kind": "close", **TOL_F64},
                "sum_nnz": {"kind": "int_exact"},
                "sum_dense": {"kind": "close", **TOL_F64},
                "diff_nnz": {"kind": "int_exact"},
                "diff_dense": {"kind": "close", **TOL_F64},
                "scaled_dense": {"kind": "close", **TOL_F64},
                "total_sum": {"kind": "close", **TOL_F64},
            },
            tolerance=TOL_F64,
            generator=GENERATOR,
            recipe="CSR transpose, add, sub (with cancellation elimination), scale, and sum.",
            notes="exact cancellations drop from nnz",
        )
    )

    cg_a = np.array([[4.0, 1.0, 0.0, 0.0], [1.0, 3.5, 0.5, 0.0], [0.0, 0.5, 3.0, 1.0], [0.0, 0.0, 1.0, 2.5]], dtype=np.float64)
    cg_b = np.array([6.0, 8.5, 7.5, 6.0], dtype=np.float64)
    cg_sol, cg_info = spsolve.cg(spsparse.csr_matrix(cg_a), cg_b, rtol=1e-12, atol=0.0)
    if cg_info != 0:
        raise RuntimeError(f"scipy cg failed: info={cg_info}")
    add(
        "csr_solve_cg",
        "scipy.sparse.linalg.cg",
        "csr_solve_cg",
        {"a": arr(cg_a, "f64"), "b": arr(cg_b, "f64")},
        {"x": arr(cg_sol, "f64")},
        TOL_ALG,
        "scipy.sparse.linalg.cg(csr_matrix(A), b, rtol=1e-12, atol=0.0) on 4x4 SPD tridiagonal matrix.",
        "conjugate gradient sparse SPD solve",
        options={"tol": 1e-11, "max_iter": 100},
    )

    # --- FFT & convolution (fft.blood) ---
    for case_name, sig_vals, note_str in [
        ("fft_pow2_8", [1.0, -0.5, 2.0, 0.25, -1.5, 0.75, 0.0, 1.25], "radix-2 FFT, RFFT positive bins, magnitudes, and IFFT roundtrip"),
        ("fft_nonpow2_6", [1.0, -2.0, 0.5, 3.25, 0.0, -1.0], "non-power-of-2 DFT, RFFT positive bins, magnitudes, and IFFT roundtrip"),
    ]:
        sig = np.array(sig_vals, dtype=np.float64)
        spec = spfft.fft(sig)
        rspec = spfft.rfft(sig)
        rt = spfft.ifft(spec).real
        add(
            case_name,
            "scipy.fft.fft",
            "fft_real",
            {"v": arr(sig, "f64")},
            {
                "fft_re": arr(spec.real, "f64"),
                "fft_im": arr(spec.imag, "f64"),
                "rfft_re": arr(rspec.real, "f64"),
                "rfft_im": arr(rspec.imag, "f64"),
                "magnitudes": arr(np.abs(spec), "f64"),
                "ifft_roundtrip": arr(rt, "f64"),
            },
            TOL_SPECIAL,
            "scipy.fft.fft(v), scipy.fft.rfft(v), np.abs(fft(v)), and scipy.fft.ifft(fft(v)).real.",
            note_str,
        )

    cre = np.array([1.5, -0.5, 2.0, -1.0], dtype=np.float64)
    cim = np.array([0.25, 1.0, -0.75, 0.5], dtype=np.float64)
    cz = cre + 1j * cim
    cfwd = spfft.fft(cz)
    cinv = spfft.ifft(cz)
    add(
        "fft_complex_4",
        "scipy.fft.fft",
        "fft_complex",
        {"re": arr(cre, "f64"), "im": arr(cim, "f64")},
        {
            "fft_re": arr(cfwd.real, "f64"),
            "fft_im": arr(cfwd.imag, "f64"),
            "ifft_re": arr(cinv.real, "f64"),
            "ifft_im": arr(cinv.imag, "f64"),
        },
        TOL_SPECIAL,
        "scipy.fft.fft(re + 1j*im) and scipy.fft.ifft(re + 1j*im) on length-4 complex signal.",
        "complex forward FFT and 1/N-scaled inverse IFFT",
    )

    conv_a = np.array([1.0, -0.5, 2.0, 1.5, -1.0], dtype=np.float64)
    conv_b = np.array([0.5, 1.25, -0.75], dtype=np.float64)
    add(
        "convolve_full",
        "scipy.signal.convolve",
        "convolve",
        {"a": arr(conv_a, "f64"), "b": arr(conv_b, "f64")},
        {"out": arr(spsignal.convolve(conv_a, conv_b, mode="full"), "f64")},
        TOL_F64,
        "scipy.signal.convolve(a, b, mode='full').",
        "full discrete linear convolution",
    )

    # --- Numerical integration & interpolation (integrate.blood) ---
    tx = np.array([0.0, 0.2, 0.7, 1.1, 1.8, 2.5], dtype=np.float64)
    ty = np.sin(tx) + 0.5 * tx * tx
    add(
        "integrate_trapezoid_nonuniform",
        "scipy.integrate.trapezoid",
        "integrate_trapezoid",
        {"x": arr(tx, "f64"), "y": arr(ty, "f64")},
        {
            "integral": scalar(float(spintegrate.trapezoid(ty, x=tx)), "f64"),
            "cumulative": arr(spintegrate.cumulative_trapezoid(ty, x=tx, initial=0.0), "f64"),
        },
        TOL_SPECIAL,
        "scipy.integrate.trapezoid(y, x=x) and cumulative_trapezoid(y, x=x, initial=0.0) on nonuniform grid.",
        "composite and cumulative trapezoidal quadrature",
    )

    sx = np.linspace(0.0, 2.0, 9, dtype=np.float64)
    sy = np.exp(-0.5 * sx) + sx ** 3
    add(
        "integrate_simpson_uniform",
        "scipy.integrate.simpson",
        "integrate_simpson",
        {"x": arr(sx, "f64"), "y": arr(sy, "f64")},
        {"integral": scalar(float(spintegrate.simpson(sy, x=sx)), "f64")},
        TOL_SPECIAL,
        "scipy.integrate.simpson(y, x=x) on 9-point uniform grid over [0, 2].",
        "composite Simpson 1/3 rule on odd sample count",
    )

    ix = np.array([0.0, 0.5, 1.5, 3.0, 4.0], dtype=np.float64)
    iy = np.array([1.0, 2.2, 0.8, 3.5, 2.0], dtype=np.float64)
    iq = np.array([0.0, 0.25, 1.0, 2.25, 4.0], dtype=np.float64)
    interp_fn = spinterp.interp1d(ix, iy, kind="linear")
    add(
        "interp_linear_interior",
        "scipy.interpolate.interp1d",
        "interp_linear",
        {"x": arr(ix, "f64"), "y": arr(iy, "f64"), "x_new": arr(iq, "f64")},
        {"y_new": arr(interp_fn(iq), "f64")},
        TOL_F64,
        "scipy.interpolate.interp1d(x, y, kind='linear')(x_new).",
        "piecewise linear interpolation including knots and midpoints",
    )

    px2 = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
    py2 = np.array([1.1, 2.9, 6.8, 13.1, 21.0, 31.2], dtype=np.float64)
    pq2 = np.array([0.5, 1.5, 2.5, 4.5], dtype=np.float64)
    vander = np.vander(px2, 3, increasing=True)
    pcoef, *_ = splinalg.lstsq(vander, py2)
    add(
        "polyfit_eval_deg2",
        "scipy.linalg.lstsq",
        "polyfit_eval",
        {"x": arr(px2, "f64"), "y": arr(py2, "f64"), "x_new": arr(pq2, "f64")},
        {"y_new": arr(np.vander(pq2, 3, increasing=True) @ pcoef, "f64")},
        TOL_ALG,
        "Degree-2 polynomial least-squares fit via SVD/lstsq evaluated at x_new.",
        "polynomial least squares evaluation",
        options={"degree": 2},
    )

    # --- Optimization & least squares (optimize.blood) ---
    ls_a = np.array([[1.0, 1.0, 0.5], [1.0, 2.0, -0.5], [1.0, 3.0, 1.0], [1.0, 4.0, 0.0], [1.0, 5.0, 1.5]], dtype=np.float64)
    ls_b = np.array([2.6, 3.1, 6.2, 6.9, 10.4], dtype=np.float64)
    ls_x, *_ = splinalg.lstsq(ls_a, ls_b)
    add(
        "least_squares_overdetermined",
        "scipy.linalg.lstsq",
        "least_squares",
        {"a": arr(ls_a, "f64"), "b": arr(ls_b, "f64")},
        {"x": arr(ls_x, "f64")},
        TOL_ALG,
        "scipy.linalg.lstsq(A, b)[0] on 5x3 overdetermined full-rank matrix.",
        "SVD least-squares solution",
    )

    lsu_a = np.array([[1.0, 1.0, 0.0, -1.0], [0.0, 1.0, 1.0, 2.0]], dtype=np.float64)
    lsu_b = np.array([2.0, 3.0], dtype=np.float64)
    lsu_x, *_ = splinalg.lstsq(lsu_a, lsu_b)
    add(
        "least_squares_underdetermined",
        "scipy.linalg.lstsq",
        "least_squares",
        {"a": arr(lsu_a, "f64"), "b": arr(lsu_b, "f64")},
        {"x": arr(lsu_x, "f64")},
        TOL_ALG,
        "scipy.linalg.lstsq(A, b)[0] minimum-norm solution on 2x4 underdetermined matrix.",
        "minimum-norm SVD least-squares solution",
    )

    res_gold = spopt.minimize_scalar(
        lambda t: t ** 4 - 3.0 * t ** 2 + t + 2.0,
        bounds=(0.5, 2.0),
        method="bounded",
        options={"xatol": 1e-12},
    )
    fx.append(
        make_fixture(
            id="sci/minimize_scalar_golden_quartic",
            upstream_package="scipy",
            upstream_version=version,
            upstream_function="scipy.optimize.minimize_scalar",
            operation="minimize_scalar_golden",
            inputs={"bracket": arr(np.array([0.5, 2.0], dtype=np.float64), "f64")},
            options={"objective": "quartic_t4_minus_3t2_plus_t_plus_2", "a": 0.5, "b": 2.0, "tol": 1e-11, "max_iter": 200},
            outputs={"x": scalar(float(res_gold.x), "f64"), "fun": scalar(float(res_gold.fun), "f64")},
            comparators={
                "x": {"kind": "close", "rtol": 1e-6, "atol": 1e-6},
                "fun": {"kind": "close", "rtol": 1e-10, "atol": 1e-11},
            },
            tolerance={"rtol": 1e-6, "atol": 1e-6},
            generator=GENERATOR,
            recipe="scipy.optimize.minimize_scalar(t^4 - 3*t^2 + t + 2, bounds=(0.5, 2.0), xatol=1e-12).",
            notes="zeroth-order golden-section search limited by sqrt(eps) in x and eps in f(x)",
        )
    )

    nm_x0 = np.array([0.0, 0.0], dtype=np.float64)
    res_nm = spopt.minimize(
        lambda v: (v[0] - 1.5) ** 2 + 2.0 * (v[1] + 0.5) ** 2 + 0.5 * (v[0] - 1.5) * (v[1] + 0.5) + 1.25,
        nm_x0,
        method="Nelder-Mead",
        options={"xatol": 1e-12, "fatol": 1e-13, "maxiter": 2000},
    )
    fx.append(
        make_fixture(
            id="sci/nelder_mead_quadratic_2d",
            upstream_package="scipy",
            upstream_version=version,
            upstream_function="scipy.optimize.minimize",
            operation="nelder_mead",
            inputs={"x0": arr(nm_x0, "f64")},
            options={"objective": "coupled_quadratic_2d", "step": 0.5, "tol": 1e-13, "max_iter": 1000},
            outputs={"x": arr(res_nm.x, "f64"), "fun": scalar(float(res_nm.fun), "f64")},
            comparators={
                "x": {"kind": "close", "rtol": 1e-5, "atol": 1e-5},
                "fun": {"kind": "close", "rtol": 1e-9, "atol": 1e-10},
            },
            tolerance={"rtol": 1e-5, "atol": 1e-5},
            generator=GENERATOR,
            recipe="scipy.optimize.minimize((x-1.5)^2 + 2*(y+0.5)^2 + 0.5*(x-1.5)*(y+0.5) + 1.25, [0, 0], method='Nelder-Mead').",
            notes="2D coupled quadratic minimized by Nelder-Mead simplex",
        )
    )

    # --- Incomplete beta/gamma and Student-t / chi2 / F distributions (incomplete.blood) ---
    ib_x = np.array([0.1, 0.25, 0.5, 0.75, 0.9], dtype=np.float64)
    ig_x = np.array([0.5, 1.5, 3.0, 6.0], dtype=np.float64)
    add(
        "incomplete_beta_gamma",
        "scipy.special.betainc",
        "incomplete_beta_gamma",
        {"beta_x": arr(ib_x, "f64"), "gamma_x": arr(ig_x, "f64")},
        {
            "betainc": arr(sps.betainc(2.5, 3.5, ib_x), "f64"),
            "gammainc_p": arr(sps.gammainc(2.5, ig_x), "f64"),
            "gammainc_q": arr(sps.gammaincc(2.5, ig_x), "f64"),
        },
        TOL_SPECIAL,
        "scipy.special.betainc(2.5, 3.5, x), gammainc(2.5, x), and gammaincc(2.5, x).",
        "regularized incomplete beta and lower/upper incomplete gamma",
        options={"a_beta": 2.5, "b_beta": 3.5, "a_gamma": 2.5},
    )

    td_x = np.array([-2.0, -0.5, 0.0, 1.0, 2.5], dtype=np.float64)
    td_p = np.array([0.025, 0.25, 0.5, 0.75, 0.95], dtype=np.float64)
    cd_x = np.array([0.5, 2.0, 4.0, 9.5], dtype=np.float64)
    fd_x = np.array([0.5, 1.5, 3.0, 5.0], dtype=np.float64)
    add(
        "student_t_chi2_f_dists",
        "scipy.stats.t",
        "student_t_chi2_f_dists",
        {"t_x": arr(td_x, "f64"), "p": arr(td_p, "f64"), "chi2_x": arr(cd_x, "f64"), "f_x": arr(fd_x, "f64")},
        {
            "t_pdf": arr(spstats.t.pdf(td_x, df=8.0), "f64"),
            "t_cdf": arr(spstats.t.cdf(td_x, df=8.0), "f64"),
            "t_ppf": arr(spstats.t.ppf(td_p, df=8.0), "f64"),
            "chi2_cdf": arr(spstats.chi2.cdf(cd_x, df=4.0), "f64"),
            "chi2_ppf": arr(spstats.chi2.ppf(td_p, df=4.0), "f64"),
            "f_cdf": arr(spstats.f.cdf(fd_x, dfn=3.0, dfd=10.0), "f64"),
            "f_ppf": arr(spstats.f.ppf(td_p, dfn=3.0, dfd=10.0), "f64"),
        },
        {"rtol": 1e-6, "atol": 1e-7},
        "scipy.stats.{t(df=8), chi2(df=4), f(3, 10)} pdf/cdf/ppf.",
        "continuous inference distributions via incomplete beta/gamma and CDF bisection",
        options={"df_t": 8.0, "df_chi2": 4.0, "d1": 3.0, "d2": 10.0},
    )

    # --- Wave 2 sci: interpolate, signal, spatial, distributions, hypothesis, brentq/quad/rk4 ---
    ib_kx = np.array([0.0, 0.5, 1.5, 3.0, 4.0], dtype=np.float64)
    ib_ky = np.array([1.0, 2.5, 0.5, 3.5, 2.0], dtype=np.float64)
    ib_qx = np.array([-1.0, -0.25, 0.0, 0.25, 2.25, 4.0, 5.0], dtype=np.float64)
    f_clamp = spinterp.interp1d(ib_kx, ib_ky, kind="linear", bounds_error=False, fill_value=(ib_ky[0], ib_ky[-1]))
    f_extrap = spinterp.interp1d(ib_kx, ib_ky, kind="linear", fill_value="extrapolate")
    f_fill = spinterp.interp1d(ib_kx, ib_ky, kind="linear", bounds_error=False, fill_value=-99.0)
    add(
        "interp1d_linear_boundaries",
        "scipy.interpolate.interp1d",
        "interp1d_linear_boundaries",
        {"x": arr(ib_kx, "f64"), "y": arr(ib_ky, "f64"), "x_new": arr(ib_qx, "f64")},
        {
            "clamp": arr(f_clamp(ib_qx), "f64"),
            "extrapolate": arr(f_extrap(ib_qx), "f64"),
            "fill": arr(f_fill(ib_qx), "f64"),
        },
        TOL_F64,
        "scipy.interpolate.interp1d linear with Clamp, Extrapolate, and Fill(-99.0) boundary modes.",
        "1-D piecewise linear interpolation boundary modes",
        options={"fill_value": -99.0},
    )

    cs_x = np.array([0.0, 0.6, 1.5, 2.7, 4.0], dtype=np.float64)
    cs_y = np.array([1.0, 2.1, 0.4, 2.8, 1.5], dtype=np.float64)
    cs_q = np.array([-0.2, 0.0, 0.3, 1.0, 2.1, 3.4, 4.2], dtype=np.float64)
    cs_nat = spinterp.CubicSpline(cs_x, cs_y, bc_type="natural", extrapolate=True)
    cs_nak = spinterp.CubicSpline(cs_x, cs_y, bc_type="not-a-knot", extrapolate=True)
    add(
        "cubic_spline_natural_and_not_a_knot",
        "scipy.interpolate.CubicSpline",
        "cubic_spline",
        {"x": arr(cs_x, "f64"), "y": arr(cs_y, "f64"), "x_new": arr(cs_q, "f64")},
        {
            "natural_val": arr(cs_nat(cs_q), "f64"),
            "natural_d1": arr(cs_nat(cs_q, 1), "f64"),
            "natural_d2": arr(cs_nat(cs_q, 2), "f64"),
            "not_a_knot_val": arr(cs_nak(cs_q), "f64"),
            "not_a_knot_d1": arr(cs_nak(cs_q, 1), "f64"),
            "not_a_knot_d2": arr(cs_nak(cs_q, 2), "f64"),
        },
        TOL_ALG,
        "scipy.interpolate.CubicSpline with bc_type='natural' and 'not-a-knot', values + 1st/2nd derivatives.",
        "C^2 cubic spline interpolation and analytic derivatives",
    )

    sc_a = np.array([1.0, -0.5, 2.0, 1.5, -1.0, 0.25, 3.0], dtype=np.float64)
    sc_b = np.array([0.5, -1.25, 2.0, 0.75], dtype=np.float64)
    add(
        "signal_convolve_correlate_modes",
        "scipy.signal.correlate",
        "signal_conv_corr",
        {"a": arr(sc_a, "f64"), "b": arr(sc_b, "f64")},
        {
            "conv_full": arr(spsignal.convolve(sc_a, sc_b, mode="full"), "f64"),
            "conv_same": arr(spsignal.convolve(sc_a, sc_b, mode="same"), "f64"),
            "conv_valid": arr(spsignal.convolve(sc_a, sc_b, mode="valid"), "f64"),
            "corr_full": arr(spsignal.correlate(sc_a, sc_b, mode="full"), "f64"),
            "corr_same": arr(spsignal.correlate(sc_a, sc_b, mode="same"), "f64"),
            "corr_valid": arr(spsignal.correlate(sc_a, sc_b, mode="valid"), "f64"),
        },
        TOL_F64,
        "scipy.signal.{convolve, correlate}(a, b, mode in ['full', 'same', 'valid']).",
        "1-D linear convolution and cross-correlation modes",
    )

    add(
        "signal_windows_hann_hamming_blackman",
        "scipy.signal.windows.hann",
        "signal_windows",
        {"lengths": arr(np.array([8, 7], dtype=np.int64), "i64")},
        {
            "hann_8": arr(spsignal.windows.hann(8, sym=True), "f64"),
            "hamming_8": arr(spsignal.windows.hamming(8, sym=True), "f64"),
            "blackman_8": arr(spsignal.windows.blackman(8, sym=True), "f64"),
            "hann_7": arr(spsignal.windows.hann(7, sym=True), "f64"),
            "hamming_7": arr(spsignal.windows.hamming(7, sym=True), "f64"),
            "blackman_7": arr(spsignal.windows.blackman(7, sym=True), "f64"),
        },
        TOL_SPECIAL,
        "Symmetric Hann, Hamming, and Blackman windows for even (8) and odd (7) lengths.",
        "spectral window tapers",
        options={"n_even": 8, "n_odd": 7},
    )

    lf_biir = np.array([0.4, 0.8, 0.4], dtype=np.float64)
    lf_aiir = np.array([2.0, -1.2, 0.5], dtype=np.float64)
    lf_bfir = np.array([0.25, -0.5, 0.75, 0.125], dtype=np.float64)
    lf_afir = np.array([1.0], dtype=np.float64)
    lf_x = np.array([1.0, 0.0, -0.5, 2.0, 1.5, -1.0, 0.5, 0.25, -0.75, 1.25], dtype=np.float64)
    add(
        "signal_lfilter_iir",
        "scipy.signal.lfilter",
        "signal_lfilter",
        {
            "b_iir": arr(lf_biir, "f64"),
            "a_iir": arr(lf_aiir, "f64"),
            "b_fir": arr(lf_bfir, "f64"),
            "a_fir": arr(lf_afir, "f64"),
            "x": arr(lf_x, "f64"),
        },
        {
            "y_iir": arr(spsignal.lfilter(lf_biir, lf_aiir, lf_x), "f64"),
            "y_fir": arr(spsignal.lfilter(lf_bfir, lf_afir, lf_x), "f64"),
        },
        TOL_SPECIAL,
        "scipy.signal.lfilter on 2nd-order IIR (a[0]=2.0) and 4-tap FIR filter.",
        "Direct-Form II Transposed digital filtering",
    )

    psd_t = np.arange(16, dtype=np.float64) / 16.0
    psd_x = 1.5 + 2.0 * np.cos(2.0 * np.pi * 2.0 * psd_t) + 0.75 * np.sin(2.0 * np.pi * 5.0 * psd_t)
    fp, pp = spsignal.periodogram(psd_x, fs=16.0, window="boxcar", detrend="constant", return_onesided=True, scaling="density")
    fw, pw = spsignal.welch(psd_x, fs=16.0, window="hann", nperseg=8, noverlap=4, detrend="constant", return_onesided=True, scaling="density")
    add(
        "signal_periodogram_and_welch",
        "scipy.signal.welch",
        "signal_psd",
        {"x": arr(psd_x, "f64")},
        {
            "periodogram_freqs": arr(fp, "f64"),
            "periodogram_psd": arr(pp, "f64"),
            "welch_freqs": arr(fw, "f64"),
            "welch_psd": arr(pw, "f64"),
        },
        TOL_SPECIAL,
        "One-sided mean-detrended periodogram (boxcar) and Welch PSD (periodic Hann, nperseg=8, noverlap=4).",
        "power spectral density estimation",
        options={"fs": 16.0, "nperseg": 8, "noverlap": 4},
    )

    sp_xa = np.array([[1.0, 2.0, -1.0], [2.5, -0.5, 1.5], [-1.0, 1.0, 2.0], [0.5, 3.0, 0.5]], dtype=np.float64)
    sp_xb = np.array([[0.5, 1.0, -0.5], [-2.0, 1.5, 1.0], [1.5, -1.0, 2.5]], dtype=np.float64)
    pe = spdist.pdist(sp_xa, metric="euclidean")
    add(
        "spatial_pdist_cdist_metrics",
        "scipy.spatial.distance.cdist",
        "spatial_distances",
        {"xa": arr(sp_xa, "f64"), "xb": arr(sp_xb, "f64")},
        {
            "pdist_euclidean": arr(pe, "f64"),
            "squareform_euclidean": arr(spdist.squareform(pe), "f64"),
            "pdist_sqeuclidean": arr(spdist.pdist(sp_xa, metric="sqeuclidean"), "f64"),
            "pdist_manhattan": arr(spdist.pdist(sp_xa, metric="cityblock"), "f64"),
            "pdist_cosine": arr(spdist.pdist(sp_xa, metric="cosine"), "f64"),
            "pdist_chebyshev": arr(spdist.pdist(sp_xa, metric="chebyshev"), "f64"),
            "cdist_euclidean": arr(spdist.cdist(sp_xa, sp_xb, metric="euclidean"), "f64"),
            "cdist_manhattan": arr(spdist.cdist(sp_xa, sp_xb, metric="cityblock"), "f64"),
            "cdist_cosine": arr(spdist.cdist(sp_xa, sp_xb, metric="cosine"), "f64"),
            "cdist_chebyshev": arr(spdist.cdist(sp_xa, sp_xb, metric="chebyshev"), "f64"),
        },
        TOL_SPECIAL,
        "scipy.spatial.distance.{pdist, squareform, cdist} across Euclidean, SqEuclidean, Manhattan, Cosine, Chebyshev.",
        "condensed and cross pairwise distance matrices",
    )

    knn_tr = np.array(
        [[2.0, 2.0], [1.0, 0.0], [-1.5, 0.5], [0.0, 1.0], [3.0, -1.0], [-0.5, -0.5]],
        dtype=np.float64,
    )
    knn_q = np.array([[0.0, 0.0], [2.2, 1.5], [-1.0, 0.2]], dtype=np.float64)
    de = spdist.cdist(knn_q, knn_tr, metric="euclidean")
    dm = spdist.cdist(knn_q, knn_tr, metric="cityblock")
    k_val = 3
    e_idx = np.array([sorted(range(len(knn_tr)), key=lambda j: (float(de[q, j]), j))[:k_val] for q in range(len(knn_q))], dtype=np.int64)
    e_dst = np.array([[de[q, j] for j in e_idx[q]] for q in range(len(knn_q))], dtype=np.float64)
    m_idx = np.array([sorted(range(len(knn_tr)), key=lambda j: (float(dm[q, j]), j))[:k_val] for q in range(len(knn_q))], dtype=np.int64)
    m_dst = np.array([[dm[q, j] for j in m_idx[q]] for q in range(len(knn_q))], dtype=np.float64)
    fx.append(
        make_fixture(
            id="sci/spatial_knn_euclidean_manhattan",
            upstream_package="scipy",
            upstream_version=version,
            upstream_function="scipy.spatial.distance.cdist",
            operation="spatial_knn",
            inputs={"train": arr(knn_tr, "f64"), "queries": arr(knn_q, "f64")},
            options={"k": k_val},
            outputs={
                "euc_indices": arr(e_idx, "i64"),
                "euc_distances": arr(e_dst, "f64"),
                "man_indices": arr(m_idx, "i64"),
                "man_distances": arr(m_dst, "f64"),
            },
            comparators={
                "euc_indices": {"kind": "int_exact"},
                "euc_distances": {"kind": "close", **TOL_SPECIAL},
                "man_indices": {"kind": "int_exact"},
                "man_distances": {"kind": "close", **TOL_SPECIAL},
            },
            tolerance=TOL_SPECIAL,
            generator=GENERATOR,
            recipe="Exact k-NN (k=3) under Euclidean and Manhattan distances with deterministic smaller-index tie-breaking.",
            notes="includes equidistant query [0,0] vs [1,0] (idx 1) and [0,1] (idx 3)",
        )
    )

    dt_x = np.array([-2.5, -0.75, 0.0, 1.25, 3.0], dtype=np.float64)
    dc_x = np.array([1.5, 6.0, 12.0, 22.0], dtype=np.float64)
    dp_q = np.array([0.01, 0.1, 0.5, 0.9, 0.99], dtype=np.float64)
    rv_t = spstats.t(df=5.5)
    rv_c = spstats.chi2(df=12.0)
    add(
        "dist_student_t_and_chisquare",
        "scipy.stats.chi2",
        "dist_t_chi2",
        {"t_x": arr(dt_x, "f64"), "chi2_x": arr(dc_x, "f64"), "p": arr(dp_q, "f64")},
        {
            "t_pdf": arr(rv_t.pdf(dt_x), "f64"),
            "t_logpdf": arr(rv_t.logpdf(dt_x), "f64"),
            "t_cdf": arr(rv_t.cdf(dt_x), "f64"),
            "t_ppf": arr(rv_t.ppf(dp_q), "f64"),
            "t_mean": scalar(float(rv_t.mean()), "f64"),
            "t_var": scalar(float(rv_t.var()), "f64"),
            "chi2_pdf": arr(rv_c.pdf(dc_x), "f64"),
            "chi2_logpdf": arr(rv_c.logpdf(dc_x), "f64"),
            "chi2_cdf": arr(rv_c.cdf(dc_x), "f64"),
            "chi2_ppf": arr(rv_c.ppf(dp_q), "f64"),
            "chi2_mean": scalar(float(rv_c.mean()), "f64"),
            "chi2_var": scalar(float(rv_c.var()), "f64"),
        },
        {"rtol": 1e-6, "atol": 1e-7},
        "StudentT(df=5.5) and ChiSquare(df=12.0) pdf, logpdf, cdf, ppf (including p=0.99 > 2*df), mean, var.",
        "continuous distribution structs including high-quantile chi2_ppf bracket doubling",
        options={"df_t": 5.5, "df_chi2": 12.0},
    )

    egb_x = np.array([0.25, 1.0, 2.5, 5.0], dtype=np.float64)
    egb_u = np.array([0.1, 0.35, 0.65, 0.9], dtype=np.float64)
    egb_p = np.array([0.05, 0.25, 0.5, 0.75, 0.95], dtype=np.float64)
    rv_e = spstats.expon(scale=2.5)
    rv_g = spstats.gamma(a=2.4, scale=1.5)
    rv_b = spstats.beta(a=2.2, b=3.8)
    add(
        "dist_expon_gamma_beta",
        "scipy.stats.gamma",
        "dist_expon_gamma_beta",
        {"pos_x": arr(egb_x, "f64"), "unit_x": arr(egb_u, "f64"), "p": arr(egb_p, "f64")},
        {
            "expon_pdf": arr(rv_e.pdf(egb_x), "f64"),
            "expon_logpdf": arr(rv_e.logpdf(egb_x), "f64"),
            "expon_cdf": arr(rv_e.cdf(egb_x), "f64"),
            "expon_ppf": arr(rv_e.ppf(egb_p), "f64"),
            "expon_mean": scalar(float(rv_e.mean()), "f64"),
            "expon_var": scalar(float(rv_e.var()), "f64"),
            "gamma_pdf": arr(rv_g.pdf(egb_x), "f64"),
            "gamma_logpdf": arr(rv_g.logpdf(egb_x), "f64"),
            "gamma_cdf": arr(rv_g.cdf(egb_x), "f64"),
            "gamma_ppf": arr(rv_g.ppf(egb_p), "f64"),
            "gamma_mean": scalar(float(rv_g.mean()), "f64"),
            "gamma_var": scalar(float(rv_g.var()), "f64"),
            "beta_pdf": arr(rv_b.pdf(egb_u), "f64"),
            "beta_logpdf": arr(rv_b.logpdf(egb_u), "f64"),
            "beta_cdf": arr(rv_b.cdf(egb_u), "f64"),
            "beta_ppf": arr(rv_b.ppf(egb_p), "f64"),
            "beta_mean": scalar(float(rv_b.mean()), "f64"),
            "beta_var": scalar(float(rv_b.var()), "f64"),
        },
        {"rtol": 1e-6, "atol": 1e-7},
        "Exponential.from_scale(2.5), GammaDist(2.4, 1.5), and BetaDist(2.2, 3.8) pdf, logpdf, cdf, ppf, mean, var.",
        "Exponential, Gamma, and Beta distributions",
        options={"expon_scale": 2.5, "gamma_shape": 2.4, "gamma_scale": 1.5, "beta_a": 2.2, "beta_b": 3.8},
    )

    pb_k = np.array([0, 1, 3, 5, 8], dtype=np.int64)
    pb_cx = np.array([0.0, 1.7, 4.0, 6.5, 10.0], dtype=np.float64)
    pb_p = np.array([0.05, 0.25, 0.5, 0.75, 0.95], dtype=np.float64)
    rv_po = spstats.poisson(mu=4.2)
    rv_bi = spstats.binom(n=12, p=0.35)
    add(
        "dist_poisson_and_binomial",
        "scipy.stats.poisson",
        "dist_poisson_binom",
        {"k": arr(pb_k, "i64"), "cdf_x": arr(pb_cx, "f64"), "p": arr(pb_p, "f64")},
        {
            "poisson_pmf": arr(rv_po.pmf(pb_k), "f64"),
            "poisson_logpmf": arr(rv_po.logpmf(pb_k), "f64"),
            "poisson_cdf": arr(rv_po.cdf(pb_cx), "f64"),
            "poisson_ppf": arr(rv_po.ppf(pb_p), "f64"),
            "poisson_mean": scalar(float(rv_po.mean()), "f64"),
            "poisson_var": scalar(float(rv_po.var()), "f64"),
            "binom_pmf": arr(rv_bi.pmf(pb_k), "f64"),
            "binom_logpmf": arr(rv_bi.logpmf(pb_k), "f64"),
            "binom_cdf": arr(rv_bi.cdf(pb_cx), "f64"),
            "binom_ppf": arr(rv_bi.ppf(pb_p), "f64"),
            "binom_mean": scalar(float(rv_bi.mean()), "f64"),
            "binom_var": scalar(float(rv_bi.var()), "f64"),
        },
        TOL_SPECIAL,
        "PoissonDist(mu=4.2) and BinomialDist(n=12, p=0.35) pmf, logpmf, cdf, ppf, mean, var.",
        "discrete Poisson and Binomial distributions",
        options={"poisson_mu": 4.2, "binom_n": 12, "binom_p": 0.35},
    )

    tt_x1 = np.array([2.1, 2.5, 1.9, 2.8, 2.4, 2.7, 2.3], dtype=np.float64)
    tt_a = np.array([5.2, 4.8, 5.5, 5.1, 5.9, 5.4], dtype=np.float64)
    tt_b = np.array([4.1, 3.6, 4.4, 2.9, 3.8, 4.7, 3.3], dtype=np.float64)
    r_t1 = spstats.ttest_1samp(tt_x1, popmean=2.0)
    r_eq = spstats.ttest_ind(tt_a, tt_b, equal_var=True)
    r_we = spstats.ttest_ind(tt_a, tt_b, equal_var=False)
    add(
        "hypothesis_ttest_1samp_and_ind",
        "scipy.stats.ttest_ind",
        "hypothesis_ttest",
        {"x1": arr(tt_x1, "f64"), "a": arr(tt_a, "f64"), "b": arr(tt_b, "f64")},
        {
            "t1_stat": scalar(float(r_t1.statistic), "f64"),
            "t1_pval": scalar(float(r_t1.pvalue), "f64"),
            "t1_df": scalar(float(r_t1.df), "f64"),
            "ind_eq_stat": scalar(float(r_eq.statistic), "f64"),
            "ind_eq_pval": scalar(float(r_eq.pvalue), "f64"),
            "ind_eq_df": scalar(float(r_eq.df), "f64"),
            "ind_welch_stat": scalar(float(r_we.statistic), "f64"),
            "ind_welch_pval": scalar(float(r_we.pvalue), "f64"),
            "ind_welch_df": scalar(float(r_we.df), "f64"),
        },
        TOL_SPECIAL,
        "scipy.stats.ttest_1samp(x1, 2.0) and ttest_ind(a, b, equal_var=True/False).",
        "one-sample, pooled two-sample, and Welch-Satterthwaite t-tests",
        options={"popmean": 2.0},
    )

    c_2x2 = np.array([[18.0, 7.0], [6.0, 19.0]], dtype=np.float64)
    c_2x3 = np.array([[12.0, 18.0, 10.0], [20.0, 10.0, 15.0]], dtype=np.float64)
    cy_stat, cy_p, cy_df, cy_exp = spstats.chi2_contingency(c_2x2, correction=True)
    cn_stat, cn_p, _, _ = spstats.chi2_contingency(c_2x2, correction=False)
    cr_stat, cr_p, cr_df, cr_exp = spstats.chi2_contingency(c_2x3, correction=False)
    add(
        "hypothesis_chi2_contingency",
        "scipy.stats.chi2_contingency",
        "hypothesis_chi2",
        {"obs_2x2": arr(c_2x2, "f64"), "obs_2x3": arr(c_2x3, "f64")},
        {
            "yates_stat": scalar(float(cy_stat), "f64"),
            "yates_pval": scalar(float(cy_p), "f64"),
            "yates_df": scalar(float(cy_df), "f64"),
            "yates_expected": arr(cy_exp, "f64"),
            "noyates_stat": scalar(float(cn_stat), "f64"),
            "noyates_pval": scalar(float(cn_p), "f64"),
            "rect_stat": scalar(float(cr_stat), "f64"),
            "rect_pval": scalar(float(cr_p), "f64"),
            "rect_df": scalar(float(cr_df), "f64"),
            "rect_expected": arr(cr_exp, "f64"),
        },
        TOL_SPECIAL,
        "scipy.stats.chi2_contingency on 2x2 (with and without Yates correction) and 2x3 contingency tables.",
        "Pearson chi-square independence test",
    )

    ks_x = np.array([-1.2, -0.3, 0.4, 0.9, 1.1, 1.6, 2.0, 2.5, 3.1, 3.8], dtype=np.float64)
    mw_x = np.array([1.5, 2.0, 3.5, 2.0, 4.5, 5.0], dtype=np.float64)
    mw_y = np.array([1.0, 2.0, 2.5, 3.0, 1.5, 2.2, 2.8], dtype=np.float64)
    r_ks = spstats.ks_1samp(ks_x, spstats.norm(loc=1.0, scale=2.0).cdf, method="asymp")
    r_mwc = spstats.mannwhitneyu(mw_x, mw_y, use_continuity=True, method="asymptotic")
    r_mwnc = spstats.mannwhitneyu(mw_x, mw_y, use_continuity=False, method="asymptotic")
    add(
        "hypothesis_ks_1samp_and_mannwhitneyu",
        "scipy.stats.mannwhitneyu",
        "hypothesis_ks_mwu",
        {"ks_x": arr(ks_x, "f64"), "mw_x": arr(mw_x, "f64"), "mw_y": arr(mw_y, "f64")},
        {
            "ks_stat": scalar(float(r_ks.statistic), "f64"),
            "ks_pval": scalar(float(r_ks.pvalue), "f64"),
            "mwu_cont_u": scalar(float(r_mwc.statistic), "f64"),
            "mwu_cont_pval": scalar(float(r_mwc.pvalue), "f64"),
            "mwu_nocont_u": scalar(float(r_mwnc.statistic), "f64"),
            "mwu_nocont_pval": scalar(float(r_mwnc.pvalue), "f64"),
        },
        TOL_SPECIAL,
        "scipy.stats.ks_1samp(..., method='asymp') against Normal(1, 2) and mannwhitneyu with ties.",
        "asymptotic KS one-sample test and Mann-Whitney U rank test",
        options={"norm_mean": 1.0, "norm_std": 2.0},
    )

    br_brackets = np.array([[1.0, 2.0], [0.0, 1.0], [0.0, 3.0], [2.0, 3.0]], dtype=np.float64)
    r_poly = spopt.brentq(lambda t: -2.0 - t + t ** 3, 1.0, 2.0, xtol=1e-14)
    r_dottie = spopt.brentq(lambda t: np.cos(t) - t, 0.0, 1.0, xtol=1e-14)
    r_exp = spopt.brentq(lambda t: np.exp(t) - 5.0, 0.0, 3.0, xtol=1e-14)
    r_wallis = spopt.brentq(lambda t: t ** 3 - 2.0 * t - 5.0, 2.0, 3.0, xtol=1e-14)
    add(
        "brentq_roots",
        "scipy.optimize.brentq",
        "brentq_roots",
        {"brackets": arr(br_brackets, "f64")},
        {
            "root_poly": scalar(float(r_poly), "f64"),
            "root_dottie": scalar(float(r_dottie), "f64"),
            "root_exp": scalar(float(r_exp), "f64"),
            "root_closure": scalar(float(r_wallis), "f64"),
        },
        TOL_SPECIAL,
        "scipy.optimize.brentq on x^3-x-2, cos(x)-x, exp(x)-5, and Wallis cubic x^3-2x-5.",
        "Brent inverse-quadratic/secant/bisection root finding via ScalarFn and direct closure",
        options={"poly_coeffs": [-2.0, -1.0, 0.0, 1.0], "exp_c": 5.0, "xtol": 1e-13, "max_iter": 100},
    )

    qd_iv = np.array([[-2.0, 3.0], [0.0, 2.0], [0.0, 2.0]], dtype=np.float64)
    q_gauss, _ = spintegrate.quad(lambda t: np.exp(-0.5 * ((t - 0.5) / 1.2) ** 2), -2.0, 3.0, epsabs=1e-13, epsrel=1e-13)
    q_sin, _ = spintegrate.quad(lambda t: np.sin(2.5 * t + 0.3) + 0.4, 0.0, 2.0, epsabs=1e-13, epsrel=1e-13)
    q_atan, _ = spintegrate.quad(lambda t: 1.0 / (1.0 + t * t), 0.0, 2.0, epsabs=1e-13, epsrel=1e-13)
    add(
        "quad_adaptive_simpson",
        "scipy.integrate.quad",
        "quad_adaptive",
        {"intervals": arr(qd_iv, "f64")},
        {
            "val_gauss": scalar(float(q_gauss), "f64"),
            "val_sin": scalar(float(q_sin), "f64"),
            "val_atan_closure": scalar(float(q_atan), "f64"),
        },
        TOL_ALG,
        "scipy.integrate.quad on GaussianBell(0.5, 1.2), SinWave(2.5, 0.3, 0.4), and 1/(1+x^2).",
        "iterative adaptive Simpson quadrature with Lyness-Richardson extrapolation",
        options={
            "gauss_mean": 0.5,
            "gauss_std": 1.2,
            "sin_freq": 2.5,
            "sin_phase": 0.3,
            "sin_bias": 0.4,
            "tol": 1e-12,
            "max_subdivisions": 2000,
        },
    )

    ho_y0 = np.array([1.0, 0.0], dtype=np.float64)
    lv_y0 = np.array([10.0, 5.0], dtype=np.float64)
    sol_ho = spintegrate.solve_ivp(
        lambda _t, y: [y[1], -4.0 * y[0] - 2.0 * 0.15 * 2.0 * y[1]],
        t_span=(0.0, 2.0),
        y0=ho_y0,
        method="RK45",
        t_eval=[1.0, 2.0],
        rtol=1e-12,
        atol=1e-13,
    )
    sol_lv = spintegrate.solve_ivp(
        lambda _t, y: [1.1 * y[0] - 0.4 * y[0] * y[1], 0.1 * y[0] * y[1] - 0.4 * y[1]],
        t_span=(0.0, 4.0),
        y0=lv_y0,
        method="RK45",
        t_eval=[2.0, 4.0],
        rtol=1e-12,
        atol=1e-13,
    )
    add(
        "solve_ivp_rk4_systems",
        "scipy.integrate.solve_ivp",
        "solve_ivp_rk4",
        {"ho_y0": arr(ho_y0, "f64"), "lv_y0": arr(lv_y0, "f64")},
        {
            "ho_mid": arr(sol_ho.y[:, 0], "f64"),
            "ho_final": arr(sol_ho.y[:, 1], "f64"),
            "lv_mid": arr(sol_lv.y[:, 0], "f64"),
            "lv_final": arr(sol_lv.y[:, 1], "f64"),
        },
        {"rtol": 1e-6, "atol": 1e-7},
        "scipy.integrate.solve_ivp on damped HarmonicOscillator(omega=2, damping=0.15) and LotkaVolterra(1.1, 0.4, 0.1, 0.4).",
        "4th-order Runge-Kutta IVP trajectories at midpoint and endpoint",
        options={
            "ho_omega": 2.0,
            "ho_damping": 0.15,
            "ho_t1": 2.0,
            "ho_steps": 200,
            "lv_alpha": 1.1,
            "lv_beta": 0.4,
            "lv_delta": 0.1,
            "lv_gamma": 0.4,
            "lv_t1": 4.0,
            "lv_steps": 400,
        },
    )
    return fx


def main() -> int:
    counts = {
        "linalg": write_module_fixtures("linalg", linalg_fixtures()),
        "sci": write_module_fixtures("sci", sci_fixtures()),
    }
    for module, count in counts.items():
        print(f"[{module}] wrote {count} fixtures")
    print(f"TOTAL {sum(counts.values())} numeric-core fixtures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
