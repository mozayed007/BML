"""Generate Stage 1 metrics fixtures (scikit-learn metrics oracle)."""

from __future__ import annotations

from typing import Any

from sklearn.metrics import accuracy_score, mean_squared_error, r2_score

from common import (
    TOL_METRICS,
    arr,
    make_fixture,
    package_version,
    scalar,
    write_module_fixtures,
)
from datasets import metrics_data

MODULE = "metrics"
GENERATOR = "reference/oracles/gen_metrics.py"
UPSTREAM = "scikit-learn"
VERSION = package_version("scikit-learn")


def _case(
    *,
    fid: str,
    operation: str,
    function: str,
    fn: Any,
    y_true: Any,
    y_pred: Any,
    y_dtype: str,
    recipe: str,
    notes: str,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    score = float(fn(y_true, y_pred)) + 0.0
    outputs = {"score": scalar(score, "f64")}
    return make_fixture(
        id=f"{MODULE}/{fid}",
        upstream_package=UPSTREAM,
        upstream_version=VERSION,
        upstream_function=function,
        operation=operation,
        inputs={"y_true": arr(y_true, y_dtype), "y_pred": arr(y_pred, y_dtype)},
        options={},
        outputs=outputs,
        comparators={"score": {"kind": "close", **TOL_METRICS}},
        tolerance=TOL_METRICS,
        generator=GENERATOR,
        recipe=recipe,
        notes=notes,
        metadata=metadata,
    )


def build() -> list[dict[str, Any]]:
    data = metrics_data()
    fixtures: list[dict[str, Any]] = []

    acc = data["accuracy"]
    fixtures.append(
        _case(
            fid="accuracy_score_basic",
            operation="accuracy_score",
            function="sklearn.metrics.accuracy_score",
            fn=accuracy_score,
            y_true=acc["y_true"],
            y_pred=acc["y_pred"],
            y_dtype="i64",
            recipe=(
                "Hard-coded 3-class integer labels y_true=[0,1,2,2,1,0], "
                "y_pred=[0,2,1,2,1,0]; accuracy_score(y_true, y_pred) = 4/6."
            ),
            notes="multiclass accuracy, default normalize=True",
            metadata={"correct": 4, "total": 6},
        )
    )

    mse = data["mse"]
    fixtures.append(
        _case(
            fid="mean_squared_error_basic",
            operation="mean_squared_error",
            function="sklearn.metrics.mean_squared_error",
            fn=mean_squared_error,
            y_true=mse["y_true"],
            y_pred=mse["y_pred"],
            y_dtype="f64",
            recipe=(
                "Hard-coded y_true=[1.0,2.0,3.5,-1.0,0.5], y_pred=[1.5,2.0,2.0,0.0,1.0]; "
                "mean_squared_error(y_true, y_pred) = mean((y_true - y_pred)^2)."
            ),
            notes="regression MSE with negative targets",
        )
    )

    r2 = data["r2"]
    fixtures.append(
        _case(
            fid="r2_score_basic",
            operation="r2_score",
            function="sklearn.metrics.r2_score",
            fn=r2_score,
            y_true=r2["y_true"],
            y_pred=r2["y_pred"],
            y_dtype="f64",
            recipe=(
                "Hard-coded y_true=[1,2,3,4,5,6], y_pred=[1.2,1.8,3.1,3.9,5.4,5.6]; "
                "r2_score(y_true, y_pred), default force_finite=True."
            ),
            notes="R^2 = 1 - SS_res / SS_tot",
        )
    )

    rc = data["r2_constant"]
    const_val = float(r2_score(rc["y_true"], rc["y_pred"])) + 0.0
    fixtures.append(
        _case(
            fid="r2_score_constant_y_true",
            operation="r2_score",
            function="sklearn.metrics.r2_score",
            fn=r2_score,
            y_true=rc["y_true"],
            y_pred=rc["y_pred"],
            y_dtype="f64",
            recipe=(
                "Hard-coded constant y_true=[3,3,3,3], imperfect y_pred=[2.5,3.0,3.5,3.0]; "
                "r2_score(y_true, y_pred) with default force_finite=True."
            ),
            notes=(
                "Edge case: SS_tot = 0 and SS_res != 0. sklearn (force_finite=True) returns 0.0, "
                "not -inf. Blood must match 0.0."
            ),
            metadata={
                "edge_case": "constant_y_true_imperfect_prediction",
                "sklearn_force_finite_default": True,
                "expected_behavior": "0.0",
            },
        )
    )
    if const_val != 0.0:
        raise AssertionError(f"expected sklearn r2 constant-y_true edge case 0.0, got {const_val}")

    rcp = data["r2_constant_perfect"]
    fixtures.append(
        _case(
            fid="r2_score_constant_y_true_perfect",
            operation="r2_score",
            function="sklearn.metrics.r2_score",
            fn=r2_score,
            y_true=rcp["y_true"],
            y_pred=rcp["y_pred"],
            y_dtype="f64",
            recipe=(
                "Hard-coded constant y_true=[3,3,3,3], perfect y_pred=[3,3,3,3]; "
                "r2_score(y_true, y_pred) with default force_finite=True."
            ),
            notes="Edge case: SS_tot = 0 and SS_res = 0. sklearn returns 1.0 (not NaN).",
            metadata={
                "edge_case": "constant_y_true_perfect_prediction",
                "sklearn_force_finite_default": True,
                "expected_behavior": "1.0",
            },
        )
    )

    ids = [f["id"] for f in fixtures]
    assert len(ids) == len(set(ids)) == 5, ids
    return fixtures


def main() -> int:
    fixtures = build()
    count = write_module_fixtures(MODULE, fixtures)
    print(f"[{MODULE}] wrote {count} fixtures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
