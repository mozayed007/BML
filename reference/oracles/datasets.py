"""Fixed Stage 1 datasets shared by generators.

Every dataset is either hard-coded or authored here with an explicit NumPy
``RandomState`` seed. Expected fixture inputs are always embedded in the
fixture JSON; Blood never reproduces these generators or their RNG.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linprog


# ---------------------------------------------------------------------------
# Array module
# ---------------------------------------------------------------------------

ARRAY_A = [
    [1.0, 2.5, -3.0],
    [4.5, -1.5, 0.5],
]
ARRAY_B_SAME = [
    [0.5, -1.0, 2.0],
    [1.5, 3.0, -0.5],
]
ARRAY_B_ROW = [[2.0, -0.5, 1.5]]           # shape (1, 3): broadcasts across rows
ARRAY_B_COL = [[-2.0], [4.0]]              # shape (2, 1): broadcasts across columns
ARRAY_B_MIXED_F32 = [
    [0.5, 1.5, -2.5],
    [3.0, -0.5, 1.0],
]
ARRAY_MM_B = [
    [0.3, -1.7],
    [0.7, 2.1],
    [-0.9, 0.4],
]
ARRAY_MV_X = [0.3, -1.7, 2.2]


# ---------------------------------------------------------------------------
# Preprocessing module
# ---------------------------------------------------------------------------

def scaler_data() -> np.ndarray:
    """5x3 matrix; column 1 is constant (2.5) so its variance is zero."""
    return np.array(
        [
            [1.0, 2.5, -1.0],
            [2.0, 2.5, 0.0],
            [3.0, 2.5, 1.0],
            [4.0, 2.5, 2.0],
            [5.0, 2.5, 6.0],
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Linear module
# ---------------------------------------------------------------------------

LINEAR_W_TRUE = [1.5, -2.0, 0.75]
LINEAR_B_TRUE = 0.6


def linear_data() -> dict[str, Any]:
    """8x3 full-rank design matrix, y = X w + b + small noise (f64)."""
    rng = np.random.RandomState(4101)
    X = np.round(rng.normal(size=(8, 3)), 4)
    noise = np.round(rng.normal(size=8) * 0.15, 6)
    w = np.array(LINEAR_W_TRUE, dtype=np.float64)
    b = np.float64(LINEAR_B_TRUE)
    y = np.round(X @ w + b + noise, 6)
    rank = int(np.linalg.matrix_rank(X))
    cond = float(np.linalg.cond(X))
    if rank != 3:
        raise RuntimeError(f"linear_data X is rank deficient: rank={rank}")
    if cond >= 10.0:
        raise RuntimeError(f"linear_data X is ill-conditioned: cond={cond}")
    return {"X": X, "y": y, "w_true": w, "b_true": b, "seed": 4101, "rank": rank, "cond": cond}


def linear_eval_data() -> dict[str, Any]:
    """4x3 evaluation set drawn from the same generative model (seed 4102)."""
    rng = np.random.RandomState(4102)
    X_eval = np.round(rng.normal(size=(4, 3)), 4)
    noise = np.round(rng.normal(size=4) * 0.15, 6)
    w = np.array(LINEAR_W_TRUE, dtype=np.float64)
    b = np.float64(LINEAR_B_TRUE)
    y_eval = np.round(X_eval @ w + b + noise, 6)
    return {"X_eval": X_eval, "y_eval": y_eval, "seed": 4102}


# ---------------------------------------------------------------------------
# Logistic module
# ---------------------------------------------------------------------------

def _linearly_separable(X: np.ndarray, y: np.ndarray) -> bool:
    """True iff some (w, b) satisfies s_i (x_i . w + b) >= 1 for all i."""
    n, p = X.shape
    s = np.where(y == 1, 1.0, -1.0)
    A_ub = -s[:, None] * np.hstack([X, np.ones((n, 1), dtype=X.dtype)])
    res = linprog(
        c=np.zeros(p + 1),
        A_ub=A_ub,
        b_ub=-np.ones(n),
        bounds=[(None, None)] * (p + 1),
        method="highs",
    )
    if res.status not in (0, 2):
        raise RuntimeError(f"separability LP failed: status={res.status} message={res.message}")
    return bool(res.status == 0)


def logistic_data() -> dict[str, Any]:
    """16x2 binary dataset with overlap (not linearly separable).

    Deterministic scan over RandomState seeds 5201..5299; the first seed whose
    data has both classes well represented, condition number < 8, and no
    separating hyperplane is selected. The chosen seed is recorded in the
    fixture provenance.
    """
    for seed in range(5201, 5300):
        rng = np.random.RandomState(seed)
        X = np.round(rng.normal(size=(16, 2)), 4)
        noise = rng.normal(size=16)
        logits = 1.4 * X[:, 0] - 1.1 * X[:, 1] + 0.35 + 0.6 * noise
        y = (logits > 0.0).astype(np.int64)
        counts = np.bincount(y, minlength=2)
        if counts.min() < 6:
            continue
        cond = float(np.linalg.cond(X))
        if cond >= 8.0:
            continue
        if _linearly_separable(X, y):
            continue
        return {
            "X": X,
            "y": y,
            "seed": seed,
            "cond": cond,
            "class_counts": [int(counts[0]), int(counts[1])],
        }
    raise RuntimeError("no suitable deterministic logistic dataset found")


def logistic_eval_data() -> dict[str, Any]:
    """6x2 hard-coded evaluation points with labels from the noise-free logit."""
    X_eval = np.array(
        [
            [-0.9, 1.2],
            [1.1, 0.9],
            [-1.0, 0.8],
            [1.3, -1.1],
            [0.2, -0.4],
            [-1.5, 2.0],
        ],
        dtype=np.float64,
    )
    logits = 1.4 * X_eval[:, 0] - 1.1 * X_eval[:, 1] + 0.35
    y_eval = (logits > 0.0).astype(np.int64)
    return {"X_eval": X_eval, "y_eval": y_eval}


# ---------------------------------------------------------------------------
# Metrics module
# ---------------------------------------------------------------------------

def metrics_data() -> dict[str, Any]:
    return {
        "accuracy": {
            "y_true": np.array([0, 1, 2, 2, 1, 0], dtype=np.int64),
            "y_pred": np.array([0, 2, 1, 2, 1, 0], dtype=np.int64),
        },
        "mse": {
            "y_true": np.array([1.0, 2.0, 3.5, -1.0, 0.5], dtype=np.float64),
            "y_pred": np.array([1.5, 2.0, 2.0, 0.0, 1.0], dtype=np.float64),
        },
        "r2": {
            "y_true": np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=np.float64),
            "y_pred": np.array([1.2, 1.8, 3.1, 3.9, 5.4, 5.6], dtype=np.float64),
        },
        "r2_constant": {
            "y_true": np.array([3.0, 3.0, 3.0, 3.0], dtype=np.float64),
            "y_pred": np.array([2.5, 3.0, 3.5, 3.0], dtype=np.float64),
        },
        "r2_constant_perfect": {
            "y_true": np.array([3.0, 3.0, 3.0, 3.0], dtype=np.float64),
            "y_pred": np.array([3.0, 3.0, 3.0, 3.0], dtype=np.float64),
        },
    }


# ---------------------------------------------------------------------------
# Selection module
# ---------------------------------------------------------------------------

def selection_data() -> dict[str, Any]:
    X = np.array(
        [
            [0.0, 1.0],
            [1.0, 2.5],
            [2.0, -1.0],
            [3.0, 0.5],
            [4.0, 3.0],
            [5.0, -2.5],
            [6.0, 1.5],
            [7.0, -0.5],
            [8.0, 2.0],
            [9.0, 4.0],
        ],
        dtype=np.float64,
    )
    y = np.arange(10, dtype=np.int64)
    return {"X": X, "y": y}
