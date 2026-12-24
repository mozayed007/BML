"""Generate Stage 1 binary logistic-regression fixtures.

Also verifies numerically that scikit-learn's lbfgs solution minimizes the
Blood objective:

    L(w, b) = sum_i log(1 + exp(-y_i * z_i)) + (1 / (2C)) * ||w||^2
    z_i = x_i . w + b,   y_i in {-1, +1},   b unpenalized.

The observed difference against an independent SciPy optimum is recorded in
each logistic fixture under ``metadata.objective_check``.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from common import (
    TOL_LOGISTIC,
    TOL_LOGISTIC_SCORE,
    arr,
    make_fixture,
    package_version,
    scalar,
    write_module_fixtures,
)
from datasets import logistic_data

MODULE = "logistic"
GENERATOR = "reference/oracles/gen_logistic.py"
UPSTREAM = "scikit-learn"
VERSION = package_version("scikit-learn")

OBJECTIVE_TEXT = (
    "sum_i log(1 + exp(-y_i * (x_i . w + b))) + (1 / (2C)) * ||w||^2, "
    "y_i = +1 if class 1 else -1, intercept b unpenalized"
)


def task_objective(theta: np.ndarray, X: np.ndarray, y01: np.ndarray, C: float) -> tuple[float, np.ndarray]:
    """Blood binary L2 logistic objective and its gradient (theta = [w..., b])."""
    w = theta[:-1]
    b = theta[-1]
    s = np.where(y01 == 1, 1.0, -1.0)
    z = X @ w + b
    loss = float(np.logaddexp(0.0, -s * z).sum() + (0.5 / C) * np.dot(w, w))
    r = -s * expit(-s * z)
    grad = np.concatenate([X.T @ r + w / C, [r.sum()]])
    return loss, grad


def _check_gradient(X: np.ndarray, y: np.ndarray, C: float) -> float:
    rng = np.random.RandomState(7)
    theta = np.round(rng.uniform(-1.0, 1.0, size=X.shape[1] + 1), 3)
    _, grad = task_objective(theta, X, y, C)
    eps = 1e-6
    num = np.zeros_like(theta)
    for i in range(theta.size):
        step = np.zeros_like(theta)
        step[i] = eps
        plus, _ = task_objective(theta + step, X, y, C)
        minus, _ = task_objective(theta - step, X, y, C)
        num[i] = (plus - minus) / (2.0 * eps)
    err = float(np.max(np.abs(grad - num)))
    if err > 1e-4:
        raise AssertionError(f"objective gradient check failed: max abs err {err}")
    return err


def objective_check(X: np.ndarray, y: np.ndarray, C: float, clf: LogisticRegression) -> dict[str, Any]:
    """Compare sklearn's lbfgs solution with an independent SciPy optimum."""
    grad_check_err = _check_gradient(X, y, C)
    theta_sk = np.concatenate([clf.coef_.ravel(), clf.intercept_.ravel()])
    res = minimize(
        task_objective,
        np.zeros(X.shape[1] + 1, dtype=np.float64),
        args=(X, y, C),
        jac=True,
        method="BFGS",
        options={"gtol": 1e-12, "maxiter": 5000},
    )
    theta_opt = np.asarray(res.x, dtype=np.float64)
    opt_grad_inf = float(np.max(np.abs(task_objective(theta_opt, X, y, C)[1])))
    sk_loss, sk_grad = task_objective(theta_sk, X, y, C)
    sk_grad_inf = float(np.max(np.abs(sk_grad)))
    opt_loss = float(task_objective(theta_opt, X, y, C)[0])
    max_diff_coef = float(np.max(np.abs(theta_sk[:-1] - theta_opt[:-1])))
    max_diff_intercept = float(abs(theta_sk[-1] - theta_opt[-1]))

    check: dict[str, Any] = {
        "objective": OBJECTIVE_TEXT,
        "reference_minimizer": (
            "scipy.optimize.minimize(method='BFGS', jac=True, gtol=1e-12, maxiter=5000) "
            "started from zeros"
        ),
        "scipy_success": bool(res.success),
        "scipy_message": str(res.message),
        "scipy_grad_inf_norm": opt_grad_inf,
        "finite_difference_gradient_max_abs_err": grad_check_err,
        "max_abs_diff_coef": max_diff_coef,
        "max_abs_diff_intercept": max_diff_intercept,
        "objective_at_sklearn": sk_loss,
        "objective_at_scipy": opt_loss,
        "objective_gap": float(abs(sk_loss - opt_loss)),
        "grad_inf_norm_at_sklearn": sk_grad_inf,
        "matches_task_objective": bool(max_diff_coef < 1e-5 and max_diff_intercept < 1e-5),
        "sklearn_effective_scaling": (
            "scikit-learn 1.10 minimizes (1/n) * sum loss + alpha/(2n) * ||w||^2 with "
            "l1_ratio=0, i.e. (1/n) * [sum loss + (alpha/2) * ||w||^2]. With alpha = 1/C "
            "(the 1.10 replacement for deprecated C) this is (1/n) times the Blood objective, "
            "so it has the same minimizer and C is used unchanged."
        ),
        "sklearn_alpha_used": 1.0 / C,
    }
    if not check["matches_task_objective"]:
        # Diagnose whether a different C scaling explains the mismatch.
        diagnostics = {}
        for label, factor in (("C", 1.0), ("C*n", float(X.shape[0])), ("C/n", 1.0 / X.shape[0])):
            r = minimize(
                task_objective,
                np.zeros(X.shape[1] + 1, dtype=np.float64),
                args=(X, y, C * factor),
                jac=True,
                method="BFGS",
                options={"gtol": 1e-12, "maxiter": 5000},
            )
            diagnostics[label] = {
                "max_abs_diff_coef": float(np.max(np.abs(theta_sk[:-1] - r.x[:-1]))),
                "max_abs_diff_intercept": float(abs(theta_sk[-1] - r.x[-1])),
            }
        raise AssertionError(
            "sklearn lbfgs solution does not match the task objective; "
            f"C-scaling diagnostics: {diagnostics}; check={check}"
        )
    return check


def build() -> list[dict[str, Any]]:
    data = logistic_data()
    X, y = data["X"], data["y"]
    n, p = X.shape
    base_meta: dict[str, Any] = {
        "dataset_seed": data["seed"],
        "dataset_recipe": (
            "First RandomState seed in 5201..5299 with both classes >= 6 samples, cond(X) < 8, "
            "and no separating hyperplane: X=round(normal((16,2)),4); "
            "y=(1.4*X0 - 1.1*X1 + 0.35 + 0.6*normal(16) > 0)"
        ),
        "class_counts": data["class_counts"],
        "design_condition_number": data["cond"],
        "n_samples": n,
        "n_features": p,
        "positive_class": 1,
        "classes_order": [0, 1],
        "decision_function_definition": "X @ coef[0] + intercept[0]",
        "predict_proba_definition": "sigmoid(decision_function) for column 1, 1 - p for column 0",
        "score_definition": "accuracy on the training data",
    }

    fixtures: list[dict[str, Any]] = []
    for C, c_label in ((1.0, "1p0"), (10.0, "10p0")):
        alpha = 1.0 / C
        # scikit-learn 1.10 deprecated C in favor of alpha = 1/C (pure L2 when
        # l1_ratio=0). Fit through the supported alpha path and verify the
        # deprecated C= path gives the same solution.
        clf = LogisticRegression(
            alpha=alpha,
            l1_ratio=0.0,
            fit_intercept=True,
            solver="lbfgs",
            tol=1e-10,
            max_iter=1000,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            clf.fit(X, y)
        convergence = [str(w.message) for w in caught if issubclass(w.category, ConvergenceWarning)]
        if convergence:
            raise AssertionError(f"LogisticRegression alpha={alpha} did not converge: {convergence}")

        with warnings.catch_warnings(record=True) as legacy_caught:
            warnings.simplefilter("always")
            legacy = LogisticRegression(
                C=C,
                fit_intercept=True,
                solver="lbfgs",
                tol=1e-10,
                max_iter=1000,
            ).fit(X, y)
        legacy_future_warnings = [
            str(w.message) for w in legacy_caught if issubclass(w.category, FutureWarning)
        ]
        legacy_diff_coef = float(np.max(np.abs(np.asarray(legacy.coef_) - np.asarray(clf.coef_))))
        legacy_diff_intercept = float(
            np.max(np.abs(np.asarray(legacy.intercept_) - np.asarray(clf.intercept_)))
        )
        if legacy_diff_coef > 1e-12 or legacy_diff_intercept > 1e-12:
            raise AssertionError(
                f"sklearn 1.10 alpha={alpha} and legacy C={C} paths disagree: "
                f"{legacy_diff_coef}, {legacy_diff_intercept}"
            )

        check = objective_check(X, y, C, clf)

        decision = np.asarray(clf.decision_function(X), dtype=np.float64)
        proba = np.asarray(clf.predict_proba(X), dtype=np.float64)
        predict = np.asarray(clf.predict(X), dtype=np.int64)
        classes = np.asarray(clf.classes_, dtype=np.int64)
        coef = np.asarray(clf.coef_, dtype=np.float64)
        intercept = np.asarray(clf.intercept_, dtype=np.float64)
        score = float(clf.score(X, y)) + 0.0

        if classes.tolist() != [0, 1]:
            raise AssertionError(f"unexpected classes order: {classes.tolist()}")
        if coef.shape != (1, p) or intercept.shape != (1,):
            raise AssertionError(f"unexpected coef/intercept shapes: {coef.shape}, {intercept.shape}")
        min_abs_decision = float(np.min(np.abs(decision)))
        if min_abs_decision < 0.05:
            raise AssertionError(f"training point too close to decision boundary: {min_abs_decision}")
        if float(np.max(np.abs(coef))) > 5.0:
            raise AssertionError(f"C={C} coefficients unexpectedly large: {coef}")
        proba_identity_diff = float(np.max(np.abs(proba[:, 1] - expit(decision))))

        outputs = {
            "classes": arr(classes, "i64"),
            "coef": arr(coef, "f64"),
            "intercept": arr(intercept, "f64"),
            "decision_function": arr(decision, "f64"),
            "predict_proba": arr(proba, "f64"),
            "predict": arr(predict, "i64"),
            "score": scalar(score, "f64"),
        }
        comparators = {
            "classes": {"kind": "int_exact"},
            "coef": {"kind": "close", **TOL_LOGISTIC},
            "intercept": {"kind": "close", **TOL_LOGISTIC},
            "decision_function": {"kind": "close", **TOL_LOGISTIC},
            "predict_proba": {"kind": "close", **TOL_LOGISTIC},
            "predict": {"kind": "int_exact"},
            "score": {"kind": "close", **TOL_LOGISTIC_SCORE},
        }
        fixtures.append(
            make_fixture(
                id=f"{MODULE}/logistic_c{c_label}",
                upstream_package=UPSTREAM,
                upstream_version=VERSION,
                upstream_function="sklearn.linear_model.LogisticRegression",
                operation="logistic_regression",
                inputs={"X": arr(X, "f64"), "y": arr(y, "i64")},
                options={
                    "C": C,
                    "alpha": alpha,
                    "fit_intercept": True,
                    "penalty": "l2",
                    "l1_ratio": 0.0,
                    "solver": "lbfgs",
                    "tol": 1e-10,
                    "max_iter": 1000,
                },
                outputs=outputs,
                comparators=comparators,
                tolerance=TOL_LOGISTIC,
                generator=GENERATOR,
                recipe=(
                    f"LogisticRegression(alpha={alpha} (=1/C for C={C}), l1_ratio=0.0, "
                    "fit_intercept=True, solver='lbfgs', tol=1e-10, max_iter=1000).fit(X, y) "
                    f"on deterministic overlapping 16x2 data (seed {data['seed']}); expected "
                    "classes/coef/intercept/decision_function/predict_proba/predict/score from "
                    "sklearn. Objective verified against SciPy."
                ),
                notes=(
                    "Binary L2 logistic regression, positive class = classes[1] = 1, "
                    "intercept unpenalized. Tolerance rtol=1e-6/atol=1e-7 covers optimizer-path "
                    "differences; observed sklearn-vs-SciPy optimum difference is recorded in "
                    "metadata.objective_check."
                ),
                metadata={
                    **base_meta,
                    "sklearn_n_iter": [int(v) for v in np.atleast_1d(clf.n_iter_)],
                    "sklearn_converged_without_warning": True,
                    "sklearn_1_10_api": {
                        "note": (
                            "scikit-learn 1.10.0 deprecated C in favor of alpha = 1/C with "
                            "l1_ratio=0 for pure L2. The fixture was fit through alpha; the "
                            "deprecated C= path was fit separately and compared."
                        ),
                        "legacy_C": C,
                        "alpha": alpha,
                        "legacy_C_future_warning": legacy_future_warnings[0] if legacy_future_warnings else None,
                        "max_abs_diff_coef_alpha_vs_C_path": legacy_diff_coef,
                        "max_abs_diff_intercept_alpha_vs_C_path": legacy_diff_intercept,
                    },
                    "min_abs_decision_on_train": min_abs_decision,
                    "predict_proba_vs_expit_decision_max_abs_diff": proba_identity_diff,
                    "objective_check": check,
                },
            )
        )
    ids = [f["id"] for f in fixtures]
    assert len(ids) == len(set(ids)) == 2, ids
    return fixtures


def main() -> int:
    fixtures = build()
    count = write_module_fixtures(MODULE, fixtures)
    print(f"[{MODULE}] wrote {count} fixtures")
    for f in fixtures:
        oc = f["metadata"]["objective_check"]
        print(
            f"  {f['id']}: max|dcoef|={oc['max_abs_diff_coef']:.3e} "
            f"max|dintercept|={oc['max_abs_diff_intercept']:.3e} "
            f"grad_inf(sklearn)={oc['grad_inf_norm_at_sklearn']:.3e} "
            f"matches={oc['matches_task_objective']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
