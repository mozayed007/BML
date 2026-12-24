"""Generate Stage 1 end-to-end pipeline fixtures (scikit-learn Pipeline oracle)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from common import (
    TOL_LINEAR,
    TOL_LOGISTIC,
    TOL_LOGISTIC_SCORE,
    arr,
    make_fixture,
    package_version,
    scalar,
    write_module_fixtures,
)
from datasets import linear_data, linear_eval_data, logistic_data, logistic_eval_data
from gen_logistic import OBJECTIVE_TEXT, objective_check

MODULE = "pipeline"
GENERATOR = "reference/oracles/gen_pipeline.py"
UPSTREAM = "scikit-learn"
VERSION = package_version("scikit-learn")

SAVE_RELOAD_FIELDS_COMMON = ["scaler_mean", "scaler_scale", "coef", "intercept", "predict", "score"]


def _save_reload_metadata(fields: list[str]) -> dict[str, Any]:
    return {
        "save_reload": {
            "required": True,
            "expectation": "bit_identical",
            "description": (
                "The conformance binary must fit the pipeline, emit outputs, serialize the "
                "fitted pipeline with Blood's own save format, reload it, and recompute all "
                "outputs. Reloaded outputs must be bit-identical to the pre-save outputs and "
                "match the expected values within tolerance."
            ),
            "fields_checked": fields,
        }
    }


def _logistic_fixture() -> dict[str, Any]:
    data = logistic_data()
    ev = logistic_eval_data()
    X_train, y_train = data["X"], data["y"]
    X_eval, y_eval = ev["X_eval"], ev["y_eval"]

    pipe = Pipeline(
        [
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            (
                "logistic",
                # scikit-learn 1.10: C=1.0 is expressed as alpha=1/C=1.0 with
                # l1_ratio=0.0 (pure L2); the deprecated C= path is equivalent.
                LogisticRegression(
                    alpha=1.0,
                    l1_ratio=0.0,
                    fit_intercept=True,
                    solver="lbfgs",
                    tol=1e-10,
                    max_iter=1000,
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    scaler: StandardScaler = pipe.named_steps["scaler"]
    clf: LogisticRegression = pipe.named_steps["logistic"]
    X_train_scaled = scaler.transform(X_train)

    decision = np.asarray(pipe.decision_function(X_eval), dtype=np.float64)
    proba = np.asarray(pipe.predict_proba(X_eval), dtype=np.float64)
    predict = np.asarray(pipe.predict(X_eval), dtype=np.int64)
    score = float(pipe.score(X_eval, y_eval)) + 0.0
    classes = np.asarray(clf.classes_, dtype=np.int64)
    if classes.tolist() != [0, 1]:
        raise AssertionError(f"unexpected classes order: {classes.tolist()}")
    min_abs_decision = float(np.min(np.abs(decision)))
    if min_abs_decision < 0.05:
        raise AssertionError(f"eval point too close to boundary: {min_abs_decision}")
    check = objective_check(X_train_scaled, y_train, 1.0, clf)

    outputs = {
        "scaler_mean": arr(np.asarray(scaler.mean_, dtype=np.float64), "f64"),
        "scaler_scale": arr(np.asarray(scaler.scale_, dtype=np.float64), "f64"),
        "coef": arr(np.asarray(clf.coef_, dtype=np.float64), "f64"),
        "intercept": arr(np.asarray(clf.intercept_, dtype=np.float64), "f64"),
        "decision_function": arr(decision, "f64"),
        "predict_proba": arr(proba, "f64"),
        "predict": arr(predict, "i64"),
        "score": scalar(score, "f64"),
    }
    comparators = {
        "scaler_mean": {"kind": "close", **TOL_LOGISTIC},
        "scaler_scale": {"kind": "close", **TOL_LOGISTIC},
        "coef": {"kind": "close", **TOL_LOGISTIC},
        "intercept": {"kind": "close", **TOL_LOGISTIC},
        "decision_function": {"kind": "close", **TOL_LOGISTIC},
        "predict_proba": {"kind": "close", **TOL_LOGISTIC},
        "predict": {"kind": "int_exact"},
        "score": {"kind": "close", **TOL_LOGISTIC_SCORE},
    }
    fields = [
        "scaler_mean", "scaler_scale", "coef", "intercept",
        "decision_function", "predict_proba", "predict", "score",
    ]
    return make_fixture(
        id=f"{MODULE}/scaler_logistic",
        upstream_package=UPSTREAM,
        upstream_version=VERSION,
        upstream_function="sklearn.pipeline.Pipeline",
        operation="pipeline_scaler_logistic",
        inputs={
            "X_train": arr(X_train, "f64"),
            "y_train": arr(y_train, "i64"),
            "X_eval": arr(X_eval, "f64"),
            "y_eval": arr(y_eval, "i64"),
        },
        options={
            "steps": ["standard_scaler", "logistic_regression"],
            "scaler": {"with_mean": True, "with_std": True},
            "model": {
                "C": 1.0,
                "alpha": 1.0,
                "fit_intercept": True,
                "penalty": "l2",
                "l1_ratio": 0.0,
                "solver": "lbfgs",
                "tol": 1e-10,
                "max_iter": 1000,
            },
            "save_reload_check": True,
        },
        outputs=outputs,
        comparators=comparators,
        tolerance=TOL_LOGISTIC,
        generator=GENERATOR,
        recipe=(
            "Pipeline([('scaler', StandardScaler()), ('logistic', LogisticRegression(alpha=1.0 "
            "(=1/C for C=1.0), l1_ratio=0.0, fit_intercept=True, solver='lbfgs', tol=1e-10, "
            "max_iter=1000))]).fit(X_train, y_train); evaluate decision_function/predict_proba/"
            "predict/score on deterministic 6x2 X_eval; coef/intercept are weights on standardized "
            "features; scaler_mean/scaler_scale from the fitted scaler. Scaled training problem "
            "verified against SciPy objective."
        ),
        notes=(
            "End-to-end pipeline: scaler is fit on X_train only, then logistic regression on "
            "scaled X_train; evaluation uses the fitted scaler on X_eval. Save/reload must be "
            "bit-identical (see metadata.save_reload)."
        ),
        metadata={
            "dataset_seed": data["seed"],
            "class_counts": data["class_counts"],
            "design_condition_number": data["cond"],
            "eval_recipe": (
                "Hard-coded 6x2 X_eval=[[-0.9,1.2],[1.1,0.9],[-1.0,0.8],[1.3,-1.1],[0.2,-0.4],"
                "[-1.5,2.0]]; y_eval=(1.4*X_eval0 - 1.1*X_eval1 + 0.35 > 0)"
            ),
            "min_abs_decision_on_eval": min_abs_decision,
            "objective": OBJECTIVE_TEXT,
            "objective_check": check,
            "sklearn_1_10_api": {
                "note": (
                    "scikit-learn 1.10.0 deprecated C in favor of alpha = 1/C with l1_ratio=0; "
                    "C=1.0 maps to alpha=1.0, so the fixture uses the supported alpha path."
                ),
                "legacy_C": 1.0,
                "alpha": 1.0,
            },
            "coef_definition": "logistic weights on standardized features (w_scaled)",
            "predict_proba_definition": "sigmoid(decision_function) for column 1, 1 - p for column 0",
            "score_definition": "accuracy on (X_eval, y_eval)",
            **_save_reload_metadata(fields),
        },
    )


def _ridge_fixture() -> dict[str, Any]:
    data = linear_data()
    ev = linear_eval_data()
    X_train, y_train = data["X"], data["y"]
    X_eval, y_eval = ev["X_eval"], ev["y_eval"]

    pipe = Pipeline(
        [
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("ridge", Ridge(alpha=1.0, fit_intercept=True)),
        ]
    )
    pipe.fit(X_train, y_train)
    scaler: StandardScaler = pipe.named_steps["scaler"]
    ridge: Ridge = pipe.named_steps["ridge"]

    predict = np.asarray(pipe.predict(X_eval), dtype=np.float64)
    score = float(pipe.score(X_eval, y_eval)) + 0.0
    intercept = float(ridge.intercept_) + 0.0

    outputs = {
        "scaler_mean": arr(np.asarray(scaler.mean_, dtype=np.float64), "f64"),
        "scaler_scale": arr(np.asarray(scaler.scale_, dtype=np.float64), "f64"),
        "coef": arr(np.asarray(ridge.coef_, dtype=np.float64), "f64"),
        "intercept": scalar(intercept, "f64"),
        "predict": arr(predict, "f64"),
        "score": scalar(score, "f64"),
    }
    comparators = {
        "scaler_mean": {"kind": "close", **TOL_LINEAR},
        "scaler_scale": {"kind": "close", **TOL_LINEAR},
        "coef": {"kind": "close", **TOL_LINEAR},
        "intercept": {"kind": "close", **TOL_LINEAR},
        "predict": {"kind": "close", **TOL_LINEAR},
        "score": {"kind": "close", **TOL_LINEAR},
    }
    fields = ["scaler_mean", "scaler_scale", "coef", "intercept", "predict", "score"]
    return make_fixture(
        id=f"{MODULE}/scaler_ridge",
        upstream_package=UPSTREAM,
        upstream_version=VERSION,
        upstream_function="sklearn.pipeline.Pipeline",
        operation="pipeline_scaler_ridge",
        inputs={
            "X_train": arr(X_train, "f64"),
            "y_train": arr(y_train, "f64"),
            "X_eval": arr(X_eval, "f64"),
            "y_eval": arr(y_eval, "f64"),
        },
        options={
            "steps": ["standard_scaler", "ridge"],
            "scaler": {"with_mean": True, "with_std": True},
            "model": {"alpha": 1.0, "fit_intercept": True},
            "save_reload_check": True,
        },
        outputs=outputs,
        comparators=comparators,
        tolerance=TOL_LINEAR,
        generator=GENERATOR,
        recipe=(
            "Pipeline([('scaler', StandardScaler()), ('ridge', Ridge(alpha=1.0, "
            "fit_intercept=True))]).fit(X_train, y_train) on deterministic 8x3 data (seed 4101); "
            "evaluate predict/score on deterministic 4x3 X_eval (seed 4102); coef is on "
            "standardized features; intercept is on the original y scale."
        ),
        notes=(
            "End-to-end pipeline: scaler fit on X_train only, ridge fit on scaled X_train with "
            "unpenalized intercept; evaluation transforms X_eval with the fitted scaler. "
            "Save/reload must be bit-identical (see metadata.save_reload)."
        ),
        metadata={
            "dataset_seed": data["seed"],
            "eval_seed": ev["seed"],
            "design_rank": data["rank"],
            "design_condition_number": data["cond"],
            "eval_recipe": (
                "RandomState(4102); X_eval=round(normal((4,3)),4); "
                "y_eval=round(X_eval@[1.5,-2.0,0.75]+0.6+round(0.15*normal(4),6),6)"
            ),
            "coef_definition": "ridge weights on standardized features (w_scaled)",
            "score_definition": "R^2 on (X_eval, y_eval)",
            **_save_reload_metadata(fields),
        },
    )


def build() -> list[dict[str, Any]]:
    fixtures = [_logistic_fixture(), _ridge_fixture()]
    ids = [f["id"] for f in fixtures]
    assert len(ids) == len(set(ids)) == 2, ids
    return fixtures


def main() -> int:
    fixtures = build()
    count = write_module_fixtures(MODULE, fixtures)
    print(f"[{MODULE}] wrote {count} fixtures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
