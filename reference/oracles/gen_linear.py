"""Generate Stage 1 linear-model fixtures (scikit-learn LinearRegression / Ridge)."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge

from common import (
    TOL_LINEAR,
    arr,
    make_fixture,
    package_version,
    scalar,
    write_module_fixtures,
)
from datasets import linear_data

MODULE = "linear"
GENERATOR = "reference/oracles/gen_linear.py"
UPSTREAM = "scikit-learn"
VERSION = package_version("scikit-learn")


def _case(
    *,
    model: Any,
    fid: str,
    operation: str,
    function: str,
    options: dict[str, Any],
    data: dict[str, Any],
    recipe: str,
    notes: str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    X, y = data["X"], data["y"]
    model.fit(X, y)
    coef = np.asarray(model.coef_, dtype=np.float64)
    intercept = float(model.intercept_) + 0.0
    predict = np.asarray(model.predict(X), dtype=np.float64)
    score = float(model.score(X, y)) + 0.0
    outputs = {
        "coef": arr(coef, "f64"),
        "intercept": scalar(intercept, "f64"),
        "predict": arr(predict, "f64"),
        "score": scalar(score, "f64"),
    }
    comparators = {name: {"kind": "close", **TOL_LINEAR} for name in outputs}
    return make_fixture(
        id=f"{MODULE}/{fid}",
        upstream_package=UPSTREAM,
        upstream_version=VERSION,
        upstream_function=function,
        operation=operation,
        inputs={"X": arr(X, "f64"), "y": arr(y, "f64")},
        options=options,
        outputs=outputs,
        comparators=comparators,
        tolerance=TOL_LINEAR,
        generator=GENERATOR,
        recipe=recipe,
        notes=notes,
        metadata=metadata,
    )


def build() -> list[dict[str, Any]]:
    data = linear_data()
    X, y = data["X"], data["y"]
    base_meta = {
        "dataset_seed": data["seed"],
        "dataset_recipe": "RandomState(4101); X=round(normal(8,3),4); y=round(X@[1.5,-2.0,0.75]+0.6+round(0.15*normal(8),6),6)",
        "design_rank": data["rank"],
        "design_condition_number": data["cond"],
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "score_definition": "R^2 = 1 - SS_res / SS_tot evaluated on the training data",
    }

    fixtures: list[dict[str, Any]] = []
    for fit_intercept in (True, False):
        model = LinearRegression(fit_intercept=fit_intercept)
        fixtures.append(
            _case(
                model=model,
                fid=f"linear_regression_intercept_{str(fit_intercept).lower()}",
                operation="linear_regression",
                function="sklearn.linear_model.LinearRegression",
                options={"fit_intercept": fit_intercept},
                data=data,
                recipe=(
                    "LinearRegression(fit_intercept="
                    f"{fit_intercept}).fit(X, y) on deterministic full-rank data (seed 4101)."
                ),
                notes=(
                    "Ordinary least squares: minimize ||y - X w - b||^2; intercept output is 0.0 "
                    "when fit_intercept=False."
                ),
                metadata={**base_meta, "fit_intercept": fit_intercept, "alpha": None},
            )
        )

    for alpha, alpha_label in ((0.1, "0p1"), (1.0, "1")):
        for fit_intercept in (True, False):
            model = Ridge(alpha=alpha, fit_intercept=fit_intercept)
            fixtures.append(
                _case(
                    model=model,
                    fid=f"ridge_alpha{alpha_label}_intercept_{str(fit_intercept).lower()}",
                    operation="ridge",
                    function="sklearn.linear_model.Ridge",
                    options={"alpha": alpha, "fit_intercept": fit_intercept},
                    data=data,
                    recipe=(
                        f"Ridge(alpha={alpha}, fit_intercept={fit_intercept}).fit(X, y) "
                        "on deterministic full-rank data (seed 4101)."
                    ),
                    notes=(
                        "Minimizes ||y - X w - b||^2 + alpha ||w||^2 with the intercept "
                        "unpenalized when fit_intercept=True; intercept output is 0.0 when False."
                    ),
                    metadata={**base_meta, "fit_intercept": fit_intercept, "alpha": alpha},
                )
            )

    ids = [f["id"] for f in fixtures]
    assert len(ids) == len(set(ids)) == 6, ids
    return fixtures


def main() -> int:
    fixtures = build()
    count = write_module_fixtures(MODULE, fixtures)
    print(f"[{MODULE}] wrote {count} fixtures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
